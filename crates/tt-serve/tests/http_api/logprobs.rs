//! Log probabilities and the presence penalty, from the request through the scheduler to the reply, over the
//! scripted generator: its written token has a logit of 20 and every other 0.

use tt_serve::engine::OfLogits;
use tt_serve::scripted::{Call, Pace, Player, Rule};

use super::*;

const MODELS: [(&str, Family); 5] = [
    ("smollm2-1.7b-instruct", Family::Plain),
    ("qwen3.5-4b", Family::Think),
    ("qwen4-35b-a3b", Family::ThinkLiteral),
    ("inkling-2-mini", Family::Channels),
    ("muse-glimmer-1.5", Family::Recipients),
];

/// Characters of several tokens among them.
const SAID: &str = "I'll look at \"é\", \u{1f980} and \u{2a6d6}.";

fn open(name: &str, family: Family) -> Text {
    Text::open(
        tt_models::load::weights_path(name).parent().unwrap(),
        family,
    )
    .unwrap()
}

fn state(name: &str, text: Text, chooses_again: bool) -> (Arc<AppState>, mpsc::Receiver<Job>) {
    let (jobs, rx) = mpsc::channel();
    let state = AppState {
        model: name.into(),
        text,
        jobs,
        max_len: 4096,
        chooses_again,
        created: 0,
        watch: Watch::default(),
        stop: Stop::never(),
    };
    (Arc::new(state), rx)
}

/// The server of `name` over a generator that says [`SAID`], after some reasoning where the model reasons, and
/// calls a tool where the message asks it to.
fn scripted(name: &'static str, family: Family) -> axum::Router {
    let (state, jobs) = state(name, open(name, family), true);
    std::thread::spawn(move || {
        let reasons = family != Family::Plain;
        let rule = |when: &str, calls: Vec<Call>| Rule {
            when: vec![when.into()],
            reasoning: if reasons {
                "Hm, two.".into()
            } else {
                String::new()
            },
            content: SAID.into(),
            calls,
        };
        let call = Call {
            name: "bash".into(),
            arguments: json!({"command": "ls"}).as_object().unwrap().clone(),
        };
        let pace = Pace {
            read: 1e9,
            write: 1e9,
        };
        let rules = match reasons {
            true => vec![rule("Call", vec![call]), rule("", Vec::new())],
            false => vec![rule("", Vec::new())],
        };
        let player = Player::new(open(name, family), &rules, 4096, pace).unwrap();
        engine::run(&player, jobs, Policy::default(), &|_| None)
    });
    router(state)
}

fn joined(tokens: &[Value]) -> Vec<u8> {
    let bytes = tokens.iter().flat_map(|t| t["bytes"].as_array().unwrap());
    bytes.map(|b| b.as_u64().unwrap() as u8).collect()
}

/// A chat's `logprobs` are of the content's tokens, all of them and no other: their bytes are its text, whole
/// and streamed, beside reasoning, a call and a stop string.
#[tokio::test]
#[cfg_attr(not(feature = "weights"), ignore = "reads every model's tokenizer")]
async fn a_chat_s_logprobs_are_of_its_content() {
    for (name, family) in MODELS {
        let app = scripted(name, family);
        let ask = |message: &str, extra: Value| {
            let mut v = json!({"model": name, "temperature": 0, "logprobs": true, "top_logprobs": 3,
                "presence_penalty": 2, "messages": [{"role": "user", "content": message}]});
            for (k, x) in extra.as_object().unwrap() {
                v[k] = x.clone();
            }
            v
        };
        let tools = json!({"tools": [{"type": "function", "function": {"name": "bash",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]});
        let mut cases = vec![
            ("Say", json!({}), SAID),
            (
                "Say",
                json!({"stop": "é\", \u{1f980} an"}),
                "I'll look at \"",
            ),
        ];
        if family != Family::Plain {
            cases.push(("Call", tools, SAID));
        }
        for (message, extra, want) in cases {
            let what = format!("{name}: {message} {extra}");
            let (status, body) =
                post(&app, "/v1/chat/completions", ask(message, extra.clone())).await;
            assert_eq!(status, StatusCode::OK, "{what}: {body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            let choice = &v["choices"][0];
            // Before a call some templates part it from the text.
            let content = choice["message"]["content"].as_str().unwrap();
            assert_eq!(content.trim_end_matches('\n'), want, "{what}");
            let want = content;
            let calls = choice["message"]["tool_calls"].as_array();
            assert_eq!(
                calls.map_or(0, Vec::len),
                usize::from(message == "Call"),
                "{what}"
            );
            let tokens = choice["logprobs"]["content"].as_array().unwrap();
            let got = joined(tokens);
            match extra.get("stop") {
                // The last token's text goes on into the stop string, or does not.
                Some(_) => assert!(got.starts_with(want.as_bytes()), "{what}: {tokens:?}"),
                None => assert_eq!(got, want.as_bytes(), "{what}: {tokens:?}"),
            }
            for t in tokens {
                // ln(e^20 / (e^20 + the others)), of a vocabulary of up to 2^18: -5.5e-4 at most.
                let p = t["logprob"].as_f64().unwrap();
                assert!(p < 0.0 && p > -6e-4, "{what}: {t}");
                let top = t["top_logprobs"].as_array().unwrap();
                assert_eq!(top.len(), 3, "{what}");
                let own = json!({"token": t["token"], "logprob": p, "bytes": t["bytes"]});
                assert_eq!(top[0], own, "{what}");
                assert!((top[1]["logprob"].as_f64().unwrap() - p + 20.0).abs() < 1e-4);
            }
            // Parts of a character are no text, and their bytes say what they are.
            let part = |t: &&Value| t["token"].as_str().unwrap().contains('\u{fffd}');
            if extra.get("stop").is_none() {
                assert!(tokens.iter().filter(part).count() > 1, "{what}: {tokens:?}");
            }

            let mut streamed = ask(message, extra);
            streamed["stream"] = true.into();
            let (_, body) = post(&app, "/v1/chat/completions", streamed).await;
            let (mut text, mut all) = (String::new(), Vec::new());
            for e in events(&body) {
                let choice = &e["choices"][0];
                let content = choice["delta"]["content"].as_str().unwrap_or("");
                text.push_str(content);
                match choice["logprobs"]["content"].as_array() {
                    Some(of) => all.extend(of.clone()),
                    None => assert!(content.is_empty(), "{what}: {e}"),
                }
                // None before its text.
                assert!(joined(&all).len() >= text.len(), "{what}: {e}");
            }
            assert_eq!((text.as_str(), &all), (want, tokens), "{what}");
        }
        // Who does not ask is told nothing.
        let (_, body) = post(
            &app,
            "/v1/chat/completions",
            ask("Say", json!({"logprobs": false, "top_logprobs": 0})),
        )
        .await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["logprobs"], Value::Null, "{name}");
    }
}

/// Completions has them as four lists side by side.
#[tokio::test]
#[cfg_attr(not(feature = "weights"), ignore = "reads every model's tokenizer")]
async fn a_completion_s_logprobs_are_lists_side_by_side() {
    let app = scripted("smollm2-1.7b-instruct", Family::Plain);
    for (stream, n) in [(false, 2), (true, 2), (false, 0)] {
        let (status, body) = post(
            &app,
            "/v1/completions",
            json!({"model": "smollm2-1.7b-instruct", "prompt": "Say", "max_tokens": 100,
                "temperature": 0, "logprobs": n, "stream": stream}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let all = match stream {
            true => events(&body),
            false => vec![serde_json::from_str(&body).unwrap()],
        };
        let (mut text, mut told) = (String::new(), 0);
        for v in all {
            let choice = &v["choices"][0];
            text.push_str(choice["text"].as_str().unwrap());
            let of = |k: &str| {
                choice["logprobs"][k]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
            };
            let lists = ["tokens", "token_logprobs", "top_logprobs", "text_offset"].map(of);
            let [tokens, logprobs, top, offsets] = &lists;
            assert!(lists.iter().all(|l| l.len() == tokens.len()), "{v}");
            for i in 0..tokens.len() {
                let token = tokens[i].as_str().unwrap();
                let at = offsets[i].as_u64().unwrap() as usize;
                let from: String = text.chars().skip(at).collect();
                assert!(token.contains('\u{fffd}') || from.starts_with(token), "{v}");
                let of = top[i].as_object().unwrap();
                assert_eq!(of.len(), n.max(1), "{v}");
                assert_eq!(of[token], logprobs[i], "{v}");
                told += 1;
            }
        }
        assert_eq!(text, SAID);
        assert!(told > 8, "{told}");
    }
}

/// What is asked reaches the engine; what is no number of them, or no penalty, is refused by its name, and so
/// is all of it by a model whose logits cannot be read.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn what_is_asked_of_the_logits_is_checked() {
    let model = ("smollm2-1.7b-instruct", Family::Plain);
    let (able, jobs) = state(model.0, open(model.0, model.1), true);
    let (unable, _jobs) = state(model.0, open(model.0, model.1), false);
    let (able, unable) = (router(able), router(unable));
    let (tx, asked) = mpsc::channel();
    std::thread::spawn(move || {
        for job in jobs {
            tx.send(job.of_logits).unwrap();
            job.events.send(Event::End(Finish::Stop)).unwrap();
        }
    });
    let (chat_at, text_at) = ("/v1/chat/completions", "/v1/completions");
    let body = |path: &str, extra: &Value| match path == chat_at {
        true => chat(extra.clone()),
        false => {
            let mut v = json!({"model": model.0, "prompt": "Hi"});
            for (k, x) in extra.as_object().unwrap() {
                v[k] = x.clone();
            }
            v
        }
    };
    let of = |presence_penalty, logprobs| OfLogits {
        presence_penalty,
        logprobs,
    };
    for (path, extra, want) in [
        (chat_at, json!({}), of(0.0, None)),
        (
            chat_at,
            json!({"presence_penalty": null, "logprobs": null}),
            of(0.0, None),
        ),
        (chat_at, json!({"presence_penalty": 1.5}), of(1.5, None)),
        (chat_at, json!({"presence_penalty": -2}), of(-2.0, None)),
        (chat_at, json!({"logprobs": true}), of(0.0, Some(0))),
        (
            chat_at,
            json!({"logprobs": true, "top_logprobs": 20}),
            of(0.0, Some(20)),
        ),
        (
            chat_at,
            json!({"logprobs": false, "top_logprobs": 0}),
            of(0.0, None),
        ),
        (text_at, json!({"presence_penalty": 0.5}), of(0.5, None)),
        (text_at, json!({"logprobs": 0}), of(0.0, Some(0))),
        (text_at, json!({"logprobs": 5}), of(0.0, Some(5))),
    ] {
        let (status, got) = post(&able, path, body(path, &extra)).await;
        assert_eq!(status, StatusCode::OK, "{extra}: {got}");
        assert_eq!(asked.recv().unwrap(), want, "{path} {extra}");
        if want == OfLogits::default() {
            continue;
        }
        let (status, got) = post(&unable, path, body(path, &extra)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{extra}: {got}");
        let v: Value = serde_json::from_str(&got).unwrap();
        assert_eq!(v["error"]["code"], "unsupported_parameter", "{got}");
        let name = v["error"]["param"].as_str().unwrap();
        assert!(extra.get(name).is_some(), "{extra}: {got}");
    }
    for (path, extra, param) in [
        (
            chat_at,
            json!({"presence_penalty": 2.5}),
            "presence_penalty",
        ),
        (
            chat_at,
            json!({"presence_penalty": -2.5}),
            "presence_penalty",
        ),
        (chat_at, json!({"logprobs": 3}), "logprobs"),
        (chat_at, json!({"top_logprobs": 3}), "top_logprobs"),
        (
            chat_at,
            json!({"logprobs": true, "top_logprobs": 21}),
            "top_logprobs",
        ),
        (
            chat_at,
            json!({"logprobs": true, "top_logprobs": -1}),
            "top_logprobs",
        ),
        (
            chat_at,
            json!({"logprobs": true, "top_logprobs": "all"}),
            "top_logprobs",
        ),
        (text_at, json!({"logprobs": true}), "logprobs"),
        (text_at, json!({"logprobs": 21}), "logprobs"),
        (
            text_at,
            json!({"logprobs": 1, "top_logprobs": 3}),
            "top_logprobs",
        ),
        (
            "/v1/responses",
            json!({"input": "Hi", "top_logprobs": 3}),
            "top_logprobs",
        ),
    ] {
        let (status, got) = post(&able, path, body(path, &extra)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {extra}: {got}");
        let v: Value = serde_json::from_str(&got).unwrap();
        assert_eq!(v["error"]["param"], param, "{path} {extra}: {got}");
    }
}
