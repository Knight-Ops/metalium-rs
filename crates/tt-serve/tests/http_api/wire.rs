//! Every byte a client is sent, on each API, whole and streamed, served and refused: `wire.txt` holds them. What
//! differs from run to run is written as a number in order of appearance (ids) or as 0 (times).
//!
//! `TT_BLESS=1 cargo test -p tt-serve --features weights --test http_api wire` writes the file anew.

use std::time::Duration;

use tt_serve::switch::{switch, Config, Served};

use super::*;

const WIRE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/http_api/wire.txt");

/// What the engine sends for a request that comes to it.
#[derive(Clone, Copy, Debug)]
enum Plays {
    /// Reasoning, text and two calls.
    Calls,
    /// The same with no calls, up to its end or the longest it may be.
    Says(Finish),
    Fails,
}

/// `body` with its ids (`-` and 20 hexadecimal digits) numbered and its times 0.
fn steady(body: &str) -> String {
    let mut ids: Vec<&str> = Vec::new();
    let mut out = String::new();
    let mut rest = body;
    while let Some(c) = rest.chars().next() {
        let id = rest.strip_prefix('-').and_then(|r| r.get(..20));
        if let Some(id) = id.filter(|i| i.chars().all(|c| c.is_ascii_hexdigit())) {
            let n = ids.iter().position(|&i| i == id).unwrap_or(ids.len());
            if n == ids.len() {
                ids.push(id);
            }
            out.push_str(&format!("-ID{n}"));
            rest = &rest[21..];
            continue;
        }
        let time = ["\"created\":", "\"created_at\":"];
        if let Some(key) = time.into_iter().find(|k| rest.starts_with(k)) {
            out.push_str(key);
            out.push('0');
            rest = rest[key.len()..].trim_start_matches(|c: char| c.is_ascii_digit());
            continue;
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

/// An app of `name` whose engine plays what it is told to.
fn playing(name: &str, family: Family, max_len: usize) -> (axum::Router, mpsc::Sender<Plays>) {
    let file = tt_models::load::weights_path(name);
    let text = Text::open(file.parent().unwrap(), family).unwrap();
    let call = |name: &str, arguments: &str| json!({"id": name, "type": "function", "function": {"name": name, "arguments": arguments}});
    let user = [json!({"role": "user", "content": "Look."})];
    let ids = |calls: bool| {
        let mut said = json!({"role": "assistant", "content": "I'll look at \"é\"."});
        if calls {
            said["reasoning_content"] = "Two files.".into();
            said["tool_calls"] = json!([
                call("read_file", "{\"path\":\"x.rs\"}"),
                call("agents__wait", "{\"s\":\"1\"}"),
            ]);
        } else if family != Family::Plain {
            said["reasoning_content"] = "Hm.".into();
        }
        text.reply_ids(&user, &[], &serde_json::Map::new(), &said)
            .unwrap()
    };
    let says = ids(false);
    let calls = match family {
        Family::Plain => says.clone(),
        _ => ids(true),
    };
    let (app, jobs) = app(name, text, max_len);
    let (tx, plays) = mpsc::channel();
    std::thread::spawn(move || {
        for job in jobs {
            // Sent before its request; one that should have been refused gets a reply, which shows.
            let plays = plays.try_recv().unwrap_or(Plays::Says(Finish::Stop));
            let (ids, end) = match plays {
                Plays::Calls => (&calls[..], Event::End(Finish::Stop)),
                Plays::Says(f) => (&says[..], Event::End(f)),
                Plays::Fails => (&says[..3], Event::Failed("device: the tile hung".into())),
            };
            let tokens = ids.iter().map(|&t| Event::Token(t));
            for e in tokens.chain([end]) {
                let _ = job.events.send(e);
            }
        }
    });
    (app, tx)
}

/// `body` with `extra`'s fields put in, or taken out where they are `null`.
fn with(body: &Value, extra: &Value) -> Value {
    let mut body = body.clone();
    let fields = body.as_object_mut().unwrap();
    for (k, v) in extra.as_object().unwrap() {
        match v {
            Value::Null => drop(fields.shift_remove(k)),
            v => drop(fields.insert(k.clone(), v.clone())),
        }
    }
    body
}

async fn told(out: &mut String, app: &axum::Router, what: &str, r: Request<Body>) {
    let r = app.clone().oneshot(r).await.unwrap();
    let (status, headers) = (r.status(), r.headers().clone());
    let body = r.into_body().collect().await.unwrap().to_bytes();
    let body = steady(std::str::from_utf8(&body).unwrap());
    // An event that says nothing is sent as often as there is time for.
    let mut events: Vec<&str> = body.trim_end().split("\n\n").collect();
    let idle = [": ", "event: ping", "event: keepalive"];
    events.dedup_by(|a, b| a == b && idle.iter().any(|i| a.starts_with(i)));
    let of = |name: &str| headers.get(name).map(|v| v.to_str().unwrap().to_owned());
    let kind = of("content-type").unwrap_or_default();
    let again = of("retry-after").map_or_else(String::new, |s| format!(", again in {s}"));
    out.push_str(&format!(
        "### {}\n{status}, {kind}{again}\n{}\n\n",
        what.trim_end(),
        events.join("\n\n")
    ));
}

fn asking(path: &str, body: impl Into<Body>) -> Request<Body> {
    let r = Request::post(path).header("content-type", "application/json");
    r.body(body.into()).unwrap()
}

/// Each API's request, and its two tools.
fn served() -> [(&'static str, Value, Value); 3] {
    let schema = json!({"type": "object", "properties": {"path": {"type": "string"}}});
    let user = json!([{"role": "user", "content": "Look."}]);
    let function = |name: &str| json!({"name": name, "description": "D", "parameters": schema});
    let flat = |name: &str| with(&json!({"type": "function"}), &function(name));
    [
        (
            "/v1/chat/completions",
            json!({"messages": user}),
            json!([{"type": "function", "function": function("read_file")},
                {"type": "function", "function": function("agents__wait")}]),
        ),
        (
            "/v1/responses",
            json!({"input": "Look.", "include": ["reasoning.encrypted_content"]}),
            json!([flat("read_file"),
                {"type": "namespace", "name": "agents", "tools": [flat("wait")]}]),
        ),
        (
            "/v1/messages",
            json!({"messages": user, "max_tokens": 100}),
            json!([{"name": "read_file", "description": "D", "input_schema": schema},
                {"name": "agents__wait", "input_schema": schema}]),
        ),
    ]
}

/// What each API is asked that is not served, or not well made: fields put into its request.
fn refused(path: &str) -> Vec<Value> {
    let common = [
        json!({"model": "gpt-5"}),
        json!({"model": null}),
        json!({"model": 7}),
        json!({"stream": "yes"}),
        json!({"temperature": -1}),
        json!({"temperature": "hot"}),
        json!({"top_p": 0}),
        json!({"top_p": 1.5}),
    ];
    let messages = |all: Value| json!({"messages": all});
    let user = |content: Value| json!([{"role": "user", "content": content}]);
    let own = match path {
        "/v1/chat/completions" => vec![
            json!({"n": 2}),
            json!({"logprobs": true}),
            json!({"top_logprobs": 3}),
            json!({"presence_penalty": 0.5}),
            json!({"frequency_penalty": 1}),
            json!({"repetition_penalty": 1.1}),
            json!({"min_p": 0.1}),
            json!({"max_tokens": 0}),
            json!({"top_k": 0}),
            json!({"stop": 7}),
            messages(json!([])),
            messages(json!(null)),
            messages(json!("Hi")),
            messages(json!([7])),
            messages(json!([{"content": "Hi"}])),
            messages(user(json!([{"type": "image_url", "image_url": {}}]))),
            messages(user(json!([{"text": "Hi"}]))),
            json!({"tool_choice": "maybe"}),
            json!({"tool_choice": {"type": "function"}}),
            json!({"tool_choice": {"type": "custom", "name": "x"}}),
            json!({"tool_choice": "required"}),
            json!({"response_format": {"type": "yaml"}}),
            json!({"response_format": {"type": "json_schema"}}),
            json!({"response_format": {"type": "json_object"}}),
            json!({"response_format": "json"}),
            messages(user(json!("word ".repeat(600)))),
        ],
        "/v1/responses" => vec![
            json!({"max_output_tokens": 0}),
            json!({"top_logprobs": 3}),
            json!({"previous_response_id": "resp_1"}),
            json!({"conversation": {"id": "c"}}),
            json!({"background": true}),
            json!({"text": {"format": {"type": "yaml"}}}),
            json!({"text": {"format": {"type": "json_schema", "schema": 7}}}),
            json!({"tools": [{"type": "custom", "name": "apply_patch"}]}),
            json!({"tools": [{"type": "function"}]}),
            json!({"tools": [7]}),
            json!({"tool_choice": {"type": "function"}}),
            json!({"tool_choice": "maybe"}),
            json!({"input": null}),
            json!({"input": 7}),
            json!({"input": []}),
            json!({"input": [7]}),
            json!({"input": [{"type": "computer_call"}]}),
            json!({"input": [{"role": "critic", "content": "Hi"}]}),
            json!({"input": [{"role": "assistant", "content": "He"}]}),
            json!({"input": [{"role": "user", "content": 7}]}),
            json!({"input": [{"role": "user", "content": [{"type": "smell"}]}]}),
            json!({"input": [{"role": "user", "content": [{"type": "input_text"}]}]}),
            json!({"input": [{"role": "user", "content": ["Hi"]}]}),
            json!({"input": [{"type": "function_call", "call_id": "c"}]}),
            json!({"input": [{"type": "function_call", "name": "f", "call_id": "c"}]}),
            json!({"input": [{"type": "function_call", "name": "f", "arguments": "{}"}]}),
            json!({"input": [{"type": "function_call_output", "output": "x"}]}),
            json!({"input": "word ".repeat(600)}),
        ],
        "/v1/messages" => vec![
            json!({"max_tokens": 0}),
            json!({"output_config": {"format": {"type": "yaml"}}}),
            json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
            json!({"tool_choice": {"type": "tool"}}),
            json!({"tool_choice": {"type": "maybe"}}),
            messages(json!([])),
            messages(json!([7])),
            messages(json!([{"content": "Hi"}])),
            messages(json!([{"role": "critic", "content": "Hi"}])),
            messages(json!([{"role": "assistant", "content": "He"}])),
            messages(user(json!(7))),
            messages(user(json!([{"type": "smell"}]))),
            messages(user(json!([{"type": "text"}]))),
            messages(user(json!(["Hi"]))),
            messages(user(json!([{"type": "tool_result", "content": "x"}]))),
            messages(user(json!([{"type": "tool_reference"}]))),
            messages(user(
                json!([{"type": "document", "source": {"type": "text"}}]),
            )),
            messages(json!([{"role": "assistant", "content": [{"type": "thinking"}]}])),
            messages(
                json!([{"role": "assistant", "content": [{"type": "tool_use", "name": "f"}]}]),
            ),
            messages(json!([{"role": "assistant", "content": [{"type": "tool_use", "id": "t"}]}])),
            json!({"system": 7}),
            messages(user(json!("word ".repeat(600)))),
        ],
        _ => vec![
            json!({"echo": true}),
            json!({"suffix": "x"}),
            json!({"best_of": 2}),
            json!({"prompt": ["a", "b"]}),
            json!({"prompt": [1, 2]}),
            json!({"prompt": null}),
        ],
    };
    common.into_iter().chain(own).collect()
}

/// What is answered around the routes: by the switch over a server that does not start, and to a client
/// without the key.
async fn around(out: &mut String) {
    let a_model = Served {
        file: "a-model.toml".into(),
        layout: burn_tt::LayoutSpec::single(0),
    };
    let config = Config {
        models: [("a-model".to_owned(), a_model)].into(),
        cards: vec![0],
        server: "/no/such/server".into(),
        inner: ([127, 0, 0, 1], 0).into(),
        hold: Duration::ZERO,
        silence: Duration::ZERO,
        reset: None,
    };
    let (end, stop) = Stop::channel();
    let (switched, keeper) = switch(config, stop).unwrap();
    let paths = ["/v1/chat/completions", "/v1/responses", "/v1/messages"];
    for path in paths {
        for body in [
            json!({"model": "a-model"}),
            json!({"model": "a-model", "stream": true}),
            json!({"model": "gpt-5"}),
        ] {
            let what = format!("the switch at {path}: {body}");
            // The keeper that happens to look at once answers before there is a stream.
            for _ in 0..20 {
                let mut one = String::new();
                told(&mut one, &switched, &what, asking(path, body.to_string())).await;
                if body["stream"] != true || one.contains("event-stream") {
                    out.push_str(&one);
                    break;
                }
            }
        }
    }
    end.send_replace(Phase::Stopping);
    let body = json!({"model": "a-model"}).to_string();
    told(
        out,
        &switched,
        "the switch, stopping",
        asking(paths[0], body),
    )
    .await;
    keeper.join().unwrap().unwrap();
    let guarded = tt_serve::service::guarded(axum::Router::new(), "s3cret".into());
    told(out, &guarded, "no key", asking(paths[0], "{}")).await;
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/{smollm2-1.7b-instruct,qwen4-35b-a3b}"
)]
async fn every_api_s_bytes_are_as_they_were() {
    let out = &mut String::new();
    let (qwen, play) = playing("qwen4-35b-a3b", Family::ThinkLiteral, 512);
    let of = |model: &str, body: &Value| with(&json!({"model": model}), body);
    let says = Plays::Says(Finish::Stop);
    for (path, body, tools) in served() {
        let body = of("qwen4-35b-a3b", &body);
        let stops = match path {
            "/v1/chat/completions" => Some("stop"),
            "/v1/messages" => Some("stop_sequences"),
            _ => None,
        };
        let one = match path {
            "/v1/messages" => {
                json!({"tools": tools, "tool_choice": {"type": "auto", "disable_parallel_tool_use": true}})
            }
            _ => json!({"tools": tools, "parallel_tool_calls": false}),
        };
        let unasked = match path {
            "/v1/messages" => json!({"thinking": {"type": "adaptive", "display": "omitted"}}),
            "/v1/responses" => json!({"include": null}),
            _ => json!({"stream_options": {"include_usage": true}}),
        };
        let mut asked = vec![
            ("two calls", Plays::Calls, json!({"tools": tools})),
            ("one call", Plays::Calls, one),
            ("a text", says, json!({})),
            ("cut short", Plays::Says(Finish::Length), json!({})),
            ("its own option", says, unasked),
            ("failed", Plays::Fails, json!({})),
        ];
        if let Some(stop) = stops {
            asked.push(("a stop string", says, json!({stop: ["look"]})));
        }
        for (what, plays, extra) in asked {
            for stream in [false, true] {
                play.send(plays).unwrap();
                let body = with(&with(&body, &extra), &json!({"stream": stream}));
                let what = format!("{path}: {what}{}", if stream { ", streamed" } else { "" });
                told(out, &qwen, &what, asking(path, body.to_string())).await;
            }
        }
    }

    let (small, play) = playing("smollm2-1.7b-instruct", Family::Plain, 512);
    let raw = of("smollm2-1.7b-instruct", &json!({"prompt": "Look."}));
    for (extra, plays) in [
        (json!({}), says),
        (json!({"stream": true}), says),
        (
            json!({"stream": true, "stream_options": {"include_usage": true}}),
            says,
        ),
        (json!({"stream": true}), Plays::Fails),
        (json!({}), Plays::Fails),
    ] {
        play.send(plays).unwrap();
        let what = format!("/v1/completions {extra} {plays:?}");
        let body = with(&raw, &extra).to_string();
        told(out, &small, &what, asking("/v1/completions", body)).await;
    }

    let mut paths = served().map(|(path, body, _)| (path, of("smollm2-1.7b-instruct", &body)));
    for (path, body) in paths
        .iter_mut()
        .map(|p| (p.0, &p.1))
        .chain([("/v1/completions", &raw)])
    {
        for extra in refused(path) {
            let mut said = extra.to_string();
            said.truncate(150);
            let what = format!("{path} refuses {said}");
            told(
                out,
                &small,
                &what,
                asking(path, with(body, &extra).to_string()),
            )
            .await;
        }
        told(
            out,
            &small,
            &format!("{path} refuses no JSON"),
            asking(path, "{"),
        )
        .await;
        let with_tool = with(body, &json!({"tools": served().map(|s| s.2)[0]}));
        if path == "/v1/chat/completions" {
            let what = format!("{path} refuses tools");
            told(out, &small, &what, asking(path, with_tool.to_string())).await;
        }
        let r = Request::get(path).body(Body::empty()).unwrap();
        told(out, &small, &format!("{path} is no GET"), r).await;
    }
    for path in ["/health", "/v1/models", "/chat/completions"] {
        let r = Request::get(path).body(Body::empty()).unwrap();
        told(out, &small, &format!("GET {path}"), r).await;
    }
    let count = served()[2].1.clone();
    let count = of("smollm2-1.7b-instruct", &count).to_string();
    told(
        out,
        &small,
        "a count",
        asking("/v1/messages/count_tokens", count),
    )
    .await;

    around(out).await;

    out.truncate(out.trim_end().len() + 1);
    if std::env::var_os("TT_BLESS").is_some() {
        return std::fs::write(WIRE, out).unwrap();
    }
    let want = std::fs::read_to_string(WIRE).unwrap();
    for (got, want) in out.split("### ").zip(want.split("### ")) {
        assert_eq!(got, want);
    }
    assert_eq!(out.len(), want.len());
}
