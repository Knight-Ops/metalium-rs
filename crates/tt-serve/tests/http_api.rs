//! The HTTP API over a canned decoder (no card): OpenAI's request and response shapes, streams,
//! stop strings, usage, and the refusals by name. The text is SmolLM2-1.7B-Instruct's, so a chat
//! prompt's ids are HuggingFace's (`text_against_huggingface`).
//!
//! `cargo xtask fetch-weights --model smollm2-1.7b-instruct`, then
//! `cargo test -p tt-serve --features weights`.

use std::cell::Cell;
use std::sync::{mpsc, Arc};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;
use tt_models::generate::GenerateError;
use tt_models::prompt_sets::smollm2_1_7b::CASES;
use tt_serve::api::{router, AppState};
use tt_serve::engine::{self, Decoder, Event, Finish, Job};
use tt_serve::models::Model;
use tt_serve::slots::{self, Pick, Policy, SlotDecoder};
use tt_serve::stop::{Phase, Stop};
use tt_serve::text::{Family, Text};

const REPLY: &str = "Hello there! How can I help?";
/// `<|im_end|>`: SmolLM2's end of a turn.
const END: i32 = 2;

/// A decoder that replies `reply` whatever it is asked, checking that each token it is fed back
/// is the one it chose, at the next position.
struct Canned {
    reply: Vec<i32>,
    max_len: usize,
    prompt: Cell<usize>,
}

impl Decoder for Canned {
    fn max_len(&self) -> usize {
        self.max_len
    }
    fn chunk_rows(&self) -> usize {
        self.max_len
    }
    fn read(
        &self,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        assert_eq!(start, 0);
        self.prompt.set(tokens.len());
        Ok(last.map(|_| self.reply[0]))
    }
    fn next(&self, token: i32, position: usize, _: Pick<'_>) -> Result<i32, GenerateError> {
        let i = position + 1 - self.prompt.get();
        assert_eq!(
            token,
            self.reply[i - 1],
            "fed back a token it did not choose"
        );
        assert!(position < self.max_len);
        Ok(self.reply[i])
    }
}

fn server(max_len: usize) -> (axum::Router, Vec<u32>) {
    let m = Model::Smollm2_1_7bInstruct;
    let text = Text::open(&m.dir(), m.family()).expect("cargo xtask fetch-weights first");
    let ids = text.encode(REPLY).unwrap();
    let mut reply: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
    reply.push(END);
    reply.extend([7; 64]);
    let (jobs, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let d = Canned {
            reply,
            max_len,
            prompt: Cell::new(0),
        };
        engine::run(&d, rx, &|_| None)
    });
    let state = Arc::new(AppState {
        model: m.name().into(),
        text,
        jobs,
        max_len,
        created: 0,
        stop: Stop::never(),
    });
    (router(state), ids)
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, String) {
    let r = app
        .clone()
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = r.status();
    let bytes = r.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

fn chat(extra: Value) -> Value {
    let mut v = json!({
        "model": "smollm2-1.7b-instruct",
        "messages": [{"role": "user", "content": CASES[0].chat}],
        "temperature": 0,
    });
    for (k, x) in extra.as_object().unwrap() {
        v[k] = x.clone();
    }
    v
}

/// A stream's events' JSON, `[DONE]` last.
fn events(body: &str) -> Vec<Value> {
    let data: Vec<&str> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(data.last(), Some(&"[DONE]"), "{body}");
    data[..data.len() - 1]
        .iter()
        .map(|d| serde_json::from_str(d).unwrap())
        .collect()
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn the_model_is_listed() {
    let (app, _) = server(512);
    let r = app
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let v: Value =
        serde_json::from_slice(&r.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v["data"][0]["id"], "smollm2-1.7b-instruct");
    assert_eq!(v["data"][0]["max_model_len"], 512);
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_chat_completion_is_the_reply_up_to_its_end_of_turn() {
    let (app, ids) = server(512);
    let (status, body) = post(&app, "/v1/chat/completions", chat(json!({}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["model"], "smollm2-1.7b-instruct");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["choices"][0]["message"]["content"], REPLY);
    assert!(v["choices"][0]["message"]
        .get("reasoning_content")
        .is_none());
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    // The prompt is HuggingFace's ids for the message; the end of turn is not counted.
    assert_eq!(v["usage"]["prompt_tokens"], CASES[0].prompt.len());
    assert_eq!(v["usage"]["completion_tokens"], ids.len());
    assert_eq!(
        v["usage"]["total_tokens"],
        CASES[0].prompt.len() + ids.len()
    );
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_stream_is_the_same_reply_a_chunk_at_a_time() {
    let (app, ids) = server(512);
    let (status, body) = post(
        &app,
        "/v1/chat/completions",
        chat(json!({"stream": true, "stream_options": {"include_usage": true}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let ev = events(&body);
    assert!(ev.iter().all(|e| e["object"] == "chat.completion.chunk"));
    assert!(ev.iter().all(|e| e["id"] == ev[0]["id"]));
    assert_eq!(ev[0]["choices"][0]["delta"]["role"], "assistant");
    let text: String = ev
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, REPLY);
    // More than one chunk of text: it streamed.
    assert!(ev.len() > 4, "{} events", ev.len());
    let last = &ev[ev.len() - 2];
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    let usage = &ev[ev.len() - 1];
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], ids.len());
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_stop_string_ends_the_reply_and_is_left_out() {
    let (app, _) = server(512);
    for stream in [false, true] {
        let (_, body) = post(
            &app,
            "/v1/chat/completions",
            chat(json!({"stop": ["! How", "zzz"], "stream": stream})),
        )
        .await;
        let (text, finish) = if stream {
            let ev = events(&body);
            (
                ev.iter()
                    .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>(),
                ev.last().unwrap()["choices"][0]["finish_reason"].clone(),
            )
        } else {
            let v: Value = serde_json::from_str(&body).unwrap();
            (
                v["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                v["choices"][0]["finish_reason"].clone(),
            )
        };
        assert_eq!(text, "Hello there", "stream {stream}");
        assert_eq!(finish, "stop");
    }
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn max_tokens_and_the_context_end_a_reply_with_length() {
    let (app, ids) = server(512);
    let (_, body) = post(&app, "/v1/chat/completions", chat(json!({"max_tokens": 3}))).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 3);
    let m = Model::Smollm2_1_7bInstruct;
    let text = Text::open(&m.dir(), m.family()).unwrap();
    assert_eq!(
        v["choices"][0]["message"]["content"],
        text.decode(&ids[..3]).unwrap()
    );

    // A context of the prompt and 3 more positions: 4 tokens.
    let (app, _) = server(CASES[0].prompt.len() + 3);
    let (_, body) = post(&app, "/v1/chat/completions", chat(json!({}))).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 4);
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_completion_continues_the_raw_prompt() {
    let (app, _) = server(512);
    let (status, body) = post(
        &app,
        "/v1/completions",
        json!({"model": "smollm2-1.7b-instruct", "prompt": "Say hello:", "temperature": 0}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["choices"][0]["text"], REPLY);
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn what_is_not_served_is_refused_by_name() {
    let (app, _) = server(64);
    let cases = [
        (
            chat(json!({"model": "gpt-4o"})),
            StatusCode::NOT_FOUND,
            "model_not_found",
        ),
        (
            chat(json!({"n": 2})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"presence_penalty": 1.5})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"frequency_penalty": 0, "min_p": 0.05})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"repetition_penalty": 1.1})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"logprobs": true})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"tools": [{"type": "function", "function": {"name": "f"}}]})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"response_format": {"type": "json_object"}})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "x"}}]}]})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"messages": [{"role": "user", "content": "word ".repeat(80)}]})),
            StatusCode::BAD_REQUEST,
            "context_length_exceeded",
        ),
    ];
    for (req, status, code) in cases {
        let (got, body) = post(&app, "/v1/chat/completions", req.clone()).await;
        assert_eq!(got, status, "{req}: {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], code, "{body}");
        assert!(!v["error"]["message"].as_str().unwrap().is_empty());
    }
    for (req, why) in [
        (chat(json!({"temperature": -1})), "temperature"),
        (chat(json!({"top_p": 0})), "top_p"),
        (chat(json!({"top_k": 0, "temperature": 1})), "top_k"),
        (chat(json!({"max_tokens": 0})), "max_tokens"),
        (json!({"model": "smollm2-1.7b-instruct"}), "messages"),
    ] {
        let (got, body) = post(&app, "/v1/chat/completions", req.clone()).await;
        assert_eq!(got, StatusCode::BAD_REQUEST, "{req}: {body}");
        assert!(body.contains(why), "{req}: {body}");
    }
    // A text content part is served.
    let (got, body) = post(
        &app,
        "/v1/chat/completions",
        chat(json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]})),
    )
    .await;
    assert_eq!(got, StatusCode::OK, "{body}");
}

/// Three slots whose replies are `Canned`'s, each slot on its own: a slot is fed back the token it
/// was given, at the position after its last. Its requests' tokens come in the same steps.
struct CannedSlots {
    reply: Vec<i32>,
    staged: Cell<usize>,
    /// Each slot's prompt.
    prompts: [Cell<usize>; 3],
    most: Arc<std::sync::atomic::AtomicUsize>,
}

impl SlotDecoder for CannedSlots {
    fn slots(&self) -> usize {
        3
    }
    fn max_len(&self) -> usize {
        512
    }
    fn chunk_rows(&self) -> usize {
        16
    }
    fn chunk(
        &self,
        _: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        // Long enough for the other requests to arrive.
        std::thread::sleep(std::time::Duration::from_millis(20));
        self.staged.set(start + tokens.len());
        Ok(last.map(|_| self.reply[0]))
    }
    fn commit(&self, _: usize, slot: usize, len: usize) -> Result<(), GenerateError> {
        assert_eq!(len, self.staged.get());
        self.prompts[slot].set(len);
        Ok(())
    }
    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<i32>, GenerateError> {
        let live = picks.iter().flatten().count();
        self.most
            .fetch_max(live, std::sync::atomic::Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(20));
        let next = |s: usize| {
            let i = positions[s] + 1 - self.prompts[s].get();
            assert_eq!(tokens[s], self.reply[i - 1], "slot {s}");
            self.reply[i]
        };
        Ok((0..3)
            .map(|s| if picks[s].is_some() { next(s) } else { 0 })
            .collect())
    }
}

/// An app whose engine is whatever reads the jobs returned.
fn app(name: &str, text: Text, max_len: usize) -> (axum::Router, mpsc::Receiver<Job>) {
    app_until(name, text, max_len, Stop::never())
}

fn app_until(
    name: &str,
    text: Text,
    max_len: usize,
    stop: Stop,
) -> (axum::Router, mpsc::Receiver<Job>) {
    let (jobs, rx) = mpsc::channel();
    let state = Arc::new(AppState {
        model: name.into(),
        text,
        jobs,
        max_len,
        created: 0,
        stop,
    });
    (router(state), rx)
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn several_clients_are_answered_at_once() {
    let m = Model::Smollm2_1_7bInstruct;
    let text = Text::open(&m.dir(), m.family()).unwrap();
    let mut reply: Vec<i32> = text
        .encode(REPLY)
        .unwrap()
        .iter()
        .map(|&t| t as i32)
        .collect();
    reply.push(END);
    let (app, jobs) = app(m.name(), text, 512);
    let most = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = most.clone();
    std::thread::spawn(move || {
        let d = CannedSlots {
            reply,
            staged: Cell::new(0),
            prompts: Default::default(),
            most: seen,
        };
        slots::run(&d, jobs, Policy::default(), &|_| None)
    });
    let ask = |i: usize| {
        let words = "word ".repeat(10 * i);
        let body = json!({"messages": [{"role": "user", "content": words}], "stream": i % 2 == 0});
        let app = app.clone();
        async move { post(&app, "/v1/chat/completions", chat(body)).await }
    };
    let (a, b, c, d) = tokio::join!(ask(1), ask(2), ask(3), ask(4));
    for (i, (status, body)) in [a, b, c, d].into_iter().enumerate() {
        assert_eq!(status, StatusCode::OK, "{body}");
        let text: String = if i % 2 == 0 {
            let v: Value = serde_json::from_str(&body).unwrap();
            v["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .into()
        } else {
            let of = |e: &Value| {
                e["choices"][0]["delta"]["content"]
                    .as_str()
                    .map(String::from)
            };
            events(&body).iter().filter_map(of).collect()
        };
        assert_eq!(text, REPLY, "request {i}");
    }
    let most = most.load(std::sync::atomic::Ordering::Relaxed);
    assert!(most >= 2, "{most} at once");
}

/// A client that leaves before its first token (in the queue, in a long prefill) is seen to leave.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_streaming_client_that_leaves_before_a_token_is_seen_to_leave() {
    let m = Model::Smollm2_1_7bInstruct;
    let text = Text::open(&m.dir(), m.family()).unwrap();
    let (app, jobs) = app(m.name(), text, 512);
    let r = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .body(Body::from(chat(json!({"stream": true})).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    // The first event (the role) read: the server now waits for a token.
    let mut body = r.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert!(first.starts_with(b"data: "), "{first:?}");
    let job = jobs.recv().unwrap();
    assert!(!job.events.is_closed());
    drop(body);
    tokio::time::timeout(std::time::Duration::from_secs(10), job.events.closed())
        .await
        .expect("the engine was not told");
}

/// A server being stopped lets the replies under way go on and takes no other; cut, it ends them with
/// an error their clients can read, and tells the engine.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_stopped_server_finishes_or_cuts_its_replies_and_takes_no_more() {
    let m = Model::Smollm2_1_7bInstruct;
    let text = Text::open(&m.dir(), m.family()).unwrap();
    let hello = text.encode("Hello").unwrap()[0];
    let (end, stop) = Stop::channel();
    let (app, jobs) = app_until(m.name(), text, 512, stop);
    let ask = |stream: bool| {
        let (app, body) = (app.clone(), chat(json!({"stream": stream})));
        tokio::spawn(async move { post(&app, "/v1/chat/completions", body).await })
    };
    let next = || async {
        loop {
            match jobs.try_recv() {
                Ok(job) => return job,
                Err(_) => tokio::time::sleep(std::time::Duration::from_millis(1)).await,
            }
        }
    };
    let finishes = ask(true);
    let job = next().await;
    let (streamed, whole) = (ask(true), ask(false));
    let cut = [next().await, next().await];

    end.send_replace(Phase::Stopping);
    let (status, body) = ask(false).await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("the server is stopping"), "{body}");
    assert!(jobs.try_recv().is_err(), "a refused request was queued");
    for j in [&job, &cut[0], &cut[1]] {
        j.events.send(Event::Token(hello)).unwrap();
    }
    job.events.send(Event::End(Finish::Stop)).unwrap();
    let (_, body) = finishes.await.unwrap();
    assert!(body.contains("Hello") && !body.contains("error"), "{body}");
    assert!(!streamed.is_finished() && !whole.is_finished());

    end.send_replace(Phase::Cut);
    let (_, body) = streamed.await.unwrap();
    assert!(body.contains("the server is stopping"), "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    let (status, body) = whole.await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(cut.iter().all(|j| j.events.is_closed()));
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/muse-glimmer-1.5"
)]
async fn glimmer_s_chat_is_its_ids_in_and_its_fields_out() {
    let file = tt_models::load::weights_path("muse-glimmer-1.5");
    let text = Text::open(file.parent().unwrap(), Family::Recipients).unwrap();
    let reply = text
        .encode(" to=self<|message|>Simple.<|eom|><|start|>assistant to=user<|message|>Paris.")
        .unwrap();
    let cases: Vec<Value> = serde_json::from_str(include_str!("glimmer_chat_ids.json")).unwrap();
    let want: Vec<u32> = serde_json::from_value(cases[0]["ids"].clone()).unwrap();
    let (app, jobs) = app("muse-glimmer-1.5", text, 512);
    let engine = std::thread::spawn(move || {
        let job = jobs.recv().unwrap();
        for t in reply {
            job.events.send(Event::Token(t)).unwrap();
        }
        job.events.send(Event::End(Finish::Stop)).unwrap();
        (job.prompt, job.stops)
    });
    let body = json!({
        "model": "muse-glimmer-1.5",
        "messages": cases[0]["messages"],
        "reasoning_effort": "low",
        "chat_template_kwargs": {"current_date": "2026-12-19"},
    });
    let (status, body) = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let message = &v["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "Simple.");
    assert_eq!(message["content"], "Paris.");
    let (prompt, stops) = engine.join().unwrap();
    assert_eq!(prompt, want);
    assert_eq!(stops, [200_001, 200_008]);
}

/// Tool calls over HTTP, each model's own markup in OpenAI's shapes: whole, streamed, and one at a time.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/{qwen3.5-4b,inkling-2-mini,muse-glimmer-1.5}"
)]
async fn tool_calls_are_openai_s_whatever_the_model_writes() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("tool_chat_ids.json")).unwrap();
    for (name, family) in [
        ("qwen3.5-4b", Family::Think),
        ("inkling-2-mini", Family::Channels),
        ("muse-glimmer-1.5", Family::Recipients),
    ] {
        let of = |case: &str| {
            let c = cases
                .iter()
                .find(|c| c["model"] == name && c["name"] == case);
            c.unwrap().clone()
        };
        let (asked, said) = (of("two calls"), of("a reply"));
        let reply: Vec<u32> = serde_json::from_value(said["ids"].clone()).unwrap();
        let want: Vec<u32> = serde_json::from_value(asked["ids"].clone()).unwrap();
        let file = tt_models::load::weights_path(name);
        let text = Text::open(file.parent().unwrap(), family).unwrap();
        let (app, jobs) = app(name, text, 2048);
        let engine = std::thread::spawn(move || {
            for job in jobs {
                assert_eq!(job.prompt, want);
                // A client that has its one call leaves.
                let sent = reply
                    .iter()
                    .all(|&t| job.events.send(Event::Token(t)).is_ok());
                if sent {
                    let _ = job.events.send(Event::End(Finish::Stop));
                }
            }
        });
        let ask = |extra: Value| {
            let mut body = json!({
                "model": name,
                "messages": asked["messages"],
                "tools": asked["tools"],
                "chat_template_kwargs": asked["vars"],
            });
            let more = extra.as_object().unwrap().clone();
            body.as_object_mut().unwrap().extend(more);
            body
        };
        // Each call's name and arguments; every call has an id of its own.
        let read = |calls: &Value| -> Vec<(String, Value)> {
            let calls = calls.as_array().unwrap();
            assert!(calls.iter().all(|c| c["type"] == "function"));
            let ids: Vec<&str> = calls.iter().map(|c| c["id"].as_str().unwrap()).collect();
            assert!(ids
                .iter()
                .all(|i| i.starts_with("call") && ids.iter().filter(|j| i == *j).count() == 1));
            let one = |c: &Value| {
                let f = &c["function"];
                let arguments = serde_json::from_str(f["arguments"].as_str().unwrap()).unwrap();
                (f["name"].as_str().unwrap().to_owned(), arguments)
            };
            calls.iter().map(one).collect()
        };
        let both = [
            (
                "read_file".to_owned(),
                json!({"path": "x.rs", "lines": [1, 2]}),
            ),
            ("bash".to_owned(), json!({"command": "ls \"$HOME\"\n | wc"})),
        ];
        for (extra, want) in [
            (json!({}), &both[..]),
            (
                json!({"tool_choice": "auto", "parallel_tool_calls": true}),
                &both[..],
            ),
            (json!({"parallel_tool_calls": false}), &both[..1]),
        ] {
            let (status, body) = post(&app, "/v1/chat/completions", ask(extra.clone())).await;
            assert_eq!(status, StatusCode::OK, "{name}: {body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            let choice = &v["choices"][0];
            assert_eq!(choice["finish_reason"], "tool_calls", "{name}");
            assert_eq!(read(&choice["message"]["tool_calls"]), want, "{name}");
            let content = choice["message"]["content"].as_str().unwrap();
            assert_eq!(content.trim_end(), "I'll look.", "{name}");

            let mut streamed = extra;
            streamed["stream"] = true.into();
            let (status, body) = post(&app, "/v1/chat/completions", ask(streamed)).await;
            assert_eq!(status, StatusCode::OK, "{name}: {body}");
            let events = events(&body);
            let deltas = events
                .iter()
                .map(|e| &e["choices"][0]["delta"]["tool_calls"]);
            let calls: Value = deltas
                .filter_map(Value::as_array)
                .flatten()
                .cloned()
                .collect();
            assert_eq!(read(&calls), want, "{name}, streamed");
            let indices: Vec<_> = calls
                .as_array()
                .unwrap()
                .iter()
                .map(|c| &c["index"])
                .collect();
            assert_eq!(indices, (0..want.len()).collect::<Vec<_>>());
            let ends: Vec<_> = events
                .iter()
                .map(|e| &e["choices"][0]["finish_reason"])
                .filter(|r| r.is_string())
                .collect();
            assert_eq!(ends, ["tool_calls"], "{name}, streamed");
        }
        // A call that must be made cannot be promised.
        for choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "bash"}}),
        ] {
            let body = ask(json!({"tool_choice": choice}));
            let (status, body) = post(&app, "/v1/chat/completions", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(
                body.contains("tool_choice") && body.contains("unsupported_parameter"),
                "{body}"
            );
        }
        drop(app);
        engine.join().unwrap();
    }
}
