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
use tt_models::generate::{GenerateError, Sampler};
use tt_models::prompt_sets::smollm2_1_7b::CASES;
use tt_serve::api::{router, AppState};
use tt_serve::engine::{self, Decoder, Event, Finish, Job};
use tt_serve::models::Model;
use tt_serve::slots::{self, Pick, Policy, SlotDecoder};
use tt_serve::stop::{Phase, Stop};
use tt_serve::text::{Family, Text};
use tt_serve::watch::{Limits, Watch};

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
        chooses_again: false,
        created: 0,
        watch: Watch::default(),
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
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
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
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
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
            .map(|s| vec![if picks[s].is_some() { next(s) } else { 0 }])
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
        chooses_again: false,
        created: 0,
        watch: Watch::default(),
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
        // A call that must be made cannot be promised by an engine that does not choose again.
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

/// A stream's events, each named as its data's `type` is.
fn named(body: &str) -> Vec<Value> {
    let (mut name, mut out) = ("", Vec::new());
    for l in body.lines() {
        if let Some(n) = l.strip_prefix("event: ") {
            name = n;
        } else if let Some(d) = l.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(d).unwrap();
            assert_eq!(v["type"], name, "{body}");
            out.push(v);
        }
    }
    out
}

/// An agent's turn over Anthropic's Messages and OpenAI's Responses, on each model: the prompt is the
/// one Chat Completions gives for the same conversation, the calls are told whole and streamed, and
/// what a client is given comes back as the same conversation.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/{qwen3.5-4b,qwen4-35b-a3b,inkling-2-mini,muse-glimmer-1.5}"
)]
async fn agents_apis_ask_and_answer_as_chat_completions_does() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("tool_chat_ids.json")).unwrap();
    for (name, family) in [
        ("qwen3.5-4b", Family::Think),
        ("qwen4-35b-a3b", Family::ThinkLiteral),
        ("inkling-2-mini", Family::Channels),
        ("muse-glimmer-1.5", Family::Recipients),
    ] {
        let file = tt_models::load::weights_path(name);
        let text = Text::open(file.parent().unwrap(), family).unwrap();
        // The reply recorded of the model, or as its template writes one.
        let a_reply = |c: &&Value| c["model"] == name && c["name"] == "a reply";
        let reply: Vec<u32> = match cases.iter().find(a_reply) {
            Some(said) => serde_json::from_value(said["ids"].clone()).unwrap(),
            None => {
                let call = |name: &str, arguments: &str| {
                    json!({"id": name, "type": "function",
                        "function": {"name": name, "arguments": arguments}})
                };
                let said = json!({"role": "assistant", "content": "I'll look.",
                "reasoning_content": "Two files.", "tool_calls": [
                    call("read_file", "{\"path\":\"x.rs\",\"lines\":[1,2]}"),
                    call("bash", "{\"command\":\"ls \\\"$HOME\\\"\\n | wc\"}"),
                ]});
                let user = [json!({"role": "user", "content": "Look."})];
                text.reply_ids(&user, &[], &serde_json::Map::new(), &said)
                    .unwrap()
            }
        };
        let (app, jobs) = app(name, text, 4096);
        let (prompts_tx, prompts) = mpsc::channel();
        let engine = std::thread::spawn(move || {
            for job in jobs {
                prompts_tx.send(job.prompt.clone()).unwrap();
                let sent = reply
                    .iter()
                    .all(|&t| job.events.send(Event::Token(t)).is_ok());
                if sent {
                    let _ = job.events.send(Event::End(Finish::Stop));
                }
            }
        });
        let schema = |keys: &[&str]| {
            let of = |k: &&str| {
                (
                    k.to_string(),
                    json!({"type": if *k == "lines" { "array" } else { "string" }}),
                )
            };
            json!({"type": "object", "properties": keys.iter().map(of).collect::<serde_json::Map<_, _>>()})
        };
        let tools = [
            ("read_file", schema(&["path", "lines"])),
            ("bash", schema(&["command"])),
        ];
        let chat_tools: Vec<Value> = tools
            .iter()
            .map(|(n, s)| json!({"type": "function", "function": {"name": n, "description": "D", "parameters": s}}))
            .collect();
        let both = [
            ("read_file", json!({"path": "x.rs", "lines": [1, 2]})),
            ("bash", json!({"command": "ls \"$HOME\"\n | wc"})),
        ];

        // Anthropic's.
        let ask = json!({
            "model": name, "max_tokens": 1024, "system": "Be brief.",
            "messages": [{"role": "user", "content": "Look."}],
            "tools": tools.iter().map(|(n, s)| json!({"name": n, "description": "D", "input_schema": s})).collect::<Vec<_>>(),
        });
        let (status, body) = post(&app, "/v1/messages?beta=true", ask.clone()).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        let whole: Value = serde_json::from_str(&body).unwrap();
        let asked = prompts.recv().unwrap();
        assert_eq!(whole["stop_reason"], "tool_use", "{name}");
        assert_eq!(whole["usage"]["input_tokens"], asked.len());
        let (status, body) = post(&app, "/v1/messages/count_tokens", ask.clone()).await;
        assert_eq!(
            (status, serde_json::from_str::<Value>(&body).unwrap()),
            (StatusCode::OK, json!({"input_tokens": asked.len()}))
        );
        let content = whole["content"].as_array().unwrap();
        let uses: Vec<_> = content.iter().filter(|b| b["type"] == "tool_use").collect();
        assert_eq!(uses.len(), 2, "{name}: {body}");
        for (u, (n, input)) in uses.iter().zip(&both) {
            assert_eq!((&u["name"], &u["input"]), (&json!(n), input), "{name}");
        }
        let mut stream = ask.clone();
        stream["stream"] = true.into();
        let (_, body) = post(&app, "/v1/messages", stream).await;
        assert_eq!(prompts.recv().unwrap(), asked);
        let events = named(&body);
        assert_eq!(events[0]["type"], "message_start");
        assert_eq!(events.last().unwrap()["type"], "message_stop");
        assert_eq!(events[events.len() - 2]["delta"]["stop_reason"], "tool_use");
        // The blocks put together again are the whole reply's.
        let mut blocks: Vec<Value> = Vec::new();
        for e in &events {
            match e["type"].as_str().unwrap() {
                "content_block_start" => {
                    assert_eq!(e["index"], blocks.len());
                    blocks.push(e["content_block"].clone());
                }
                "content_block_delta" => {
                    assert_eq!(e["index"], blocks.len() - 1);
                    let (b, d) = (blocks.last_mut().unwrap(), &e["delta"]);
                    let (key, more) = match d["type"].as_str().unwrap() {
                        "text_delta" => ("text", &d["text"]),
                        "thinking_delta" => ("thinking", &d["thinking"]),
                        "signature_delta" => ("signature", &d["signature"]),
                        "input_json_delta" => {
                            b["input"] =
                                serde_json::from_str(d["partial_json"].as_str().unwrap()).unwrap();
                            continue;
                        }
                        other => panic!("{other}"),
                    };
                    b[key] =
                        format!("{}{}", b[key].as_str().unwrap(), more.as_str().unwrap()).into();
                }
                _ => {}
            }
        }
        let no_ids = |blocks: &[Value]| -> Vec<Value> {
            let mut blocks = blocks.to_vec();
            for b in &mut blocks {
                b.as_object_mut().unwrap().remove("id");
            }
            blocks
        };
        assert_eq!(no_ids(&blocks), no_ids(content), "{name}");

        // OpenAI's, its prompt the same.
        let ask = json!({
            "model": name, "instructions": "Be brief.", "input": "Look.",
            "include": ["reasoning.encrypted_content"],
            "tools": tools.iter().map(|(n, s)| json!({"type": "function", "name": n, "description": "D", "parameters": s, "strict": false})).collect::<Vec<_>>(),
        });
        let (status, body) = post(&app, "/v1/responses", ask.clone()).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        assert_eq!(prompts.recv().unwrap(), asked, "{name}");
        let response: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(response["status"], "completed");
        let output = response["output"].as_array().unwrap();
        let calls: Vec<_> = output
            .iter()
            .filter(|i| i["type"] == "function_call")
            .collect();
        assert_eq!(calls.len(), 2, "{name}: {body}");
        for (c, (n, input)) in calls.iter().zip(&both) {
            let arguments: Value = serde_json::from_str(c["arguments"].as_str().unwrap()).unwrap();
            assert_eq!((&c["name"], &arguments), (&json!(n), input), "{name}");
        }
        let mut stream = ask.clone();
        stream["stream"] = true.into();
        let (_, body) = post(&app, "/v1/responses", stream).await;
        assert_eq!(prompts.recv().unwrap(), asked);
        let events = named(&body);
        let numbers: Vec<_> = events
            .iter()
            .map(|e| e["sequence_number"].as_u64().unwrap())
            .collect();
        assert_eq!(numbers, (0..events.len() as u64).collect::<Vec<_>>());
        let last = events.last().unwrap();
        assert_eq!(last["type"], "response.completed");
        let done: Vec<Value> = events
            .iter()
            .filter(|e| e["type"] == "response.output_item.done")
            .map(|e| e["item"].clone())
            .collect();
        assert_eq!(Value::from(done), last["response"]["output"], "{name}");

        // The next turn: each API hands back what it was given, and the three prompts are one.
        let results = ["one", "two"];
        let message = |b: &Value, key: &str| b[key].as_str().unwrap_or_default().to_owned();
        let of = |kind: &str, key: &str| -> String {
            content
                .iter()
                .filter(|b| b["type"] == kind)
                .map(|b| message(b, key))
                .collect()
        };
        let mut turn = json!({"role": "assistant", "content": of("text", "text"),
            "tool_calls": uses.iter().map(|u| json!({"id": u["id"], "type": "function",
                "function": {"name": u["name"], "arguments": u["input"].to_string()}})).collect::<Vec<_>>()});
        if !of("thinking", "thinking").is_empty() {
            turn["reasoning_content"] = of("thinking", "thinking").into();
        }
        let mut messages = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Look."}),
            turn,
        ];
        messages.extend(
            uses.iter()
                .zip(results)
                .map(|(u, r)| json!({"role": "tool", "tool_call_id": u["id"], "content": r})),
        );
        let body = json!({"model": name, "messages": messages, "tools": chat_tools});
        let (status, body) = post(&app, "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        let want = prompts.recv().unwrap();
        assert!(want.len() > asked.len());

        let body = json!({
            "model": name, "max_tokens": 1024, "system": "Be brief.",
            "tools": tools.iter().map(|(n, s)| json!({"name": n, "description": "D", "input_schema": s})).collect::<Vec<_>>(),
            "messages": [
                {"role": "user", "content": "Look."},
                {"role": "assistant", "content": content},
                {"role": "user", "content": uses.iter().zip(results).map(|(u, r)|
                    json!({"type": "tool_result", "tool_use_id": u["id"], "content": r})).collect::<Vec<_>>()},
            ],
        });
        let (status, body) = post(&app, "/v1/messages", body).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        assert_eq!(prompts.recv().unwrap(), want, "{name}: Messages' next turn");

        let mut input = vec![json!({"role": "user", "content": "Look."})];
        input.extend(output.iter().cloned().map(|mut i| {
            // Codex hands reasoning back without the text it was shown.
            if i["type"] == "reasoning" {
                i.as_object_mut().unwrap().remove("content");
            }
            i
        }));
        input.extend(calls.iter().zip(results).map(
            |(c, r)| json!({"type": "function_call_output", "call_id": c["call_id"], "output": r}),
        ));
        let mut body = ask.clone();
        body["input"] = input.into();
        let (status, body) = post(&app, "/v1/responses", body).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        assert_eq!(
            prompts.recv().unwrap(),
            want,
            "{name}: Responses' next turn"
        );

        // Errors in each API's shape.
        let (status, body) = post(
            &app,
            "/v1/messages",
            json!({"model": "other", "messages": []}),
        )
        .await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (status, &v["error"]["type"]),
            (StatusCode::NOT_FOUND, &json!("not_found_error"))
        );
        let long = "word ".repeat(5000);
        let (_, body) = post(
            &app,
            "/v1/messages",
            json!({"model": name, "messages": [{"role": "user", "content": long}]}),
        )
        .await;
        assert!(body.contains("prompt is too long"), "{body}");
        let (_, body) = post(&app, "/v1/responses", json!({"model": name, "input": long})).await;
        assert!(body.contains("context_length_exceeded"), "{body}");
        // Every name for an effort is taken, whatever the model has.
        for effort in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
            let (status, body) = post(&app, "/v1/messages/count_tokens", json!({"model": name,
                "messages": [{"role": "user", "content": "Hi"}], "output_config": {"effort": effort}})).await;
            assert_eq!(status, StatusCode::OK, "{name}, {effort}: {body}");
        }
        drop(app);
        engine.join().unwrap();
    }
}

/// A request that does not say how to sample is sampled as the model's makers suggest; what it says
/// stands. An effort named as another model's is taken as the nearest.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/{qwen4-35b-a3b,inkling-2-mini,muse-glimmer-1.5}"
)]
async fn a_request_is_sampled_as_the_model_s_makers_suggest() {
    let (none, one) = (json!({}), json!({"top_p": 1, "temperature": 0.5}));
    let off = json!({"reasoning_effort": "none"});
    let medium = json!({"reasoning_effort": "medium", "top_k": 7});
    for (name, family, cases) in [
        (
            "qwen4-35b-a3b",
            Family::ThinkLiteral,
            vec![
                (&none, (1.0, Some(0.95), Some(20))),
                (&one, (0.5, None, Some(20))),
                (&off, (0.7, Some(0.8), Some(20))),
                (&medium, (1.0, Some(0.95), Some(7))),
            ],
        ),
        (
            "inkling-2-mini",
            Family::Channels,
            vec![(&none, (1.0, None, None)), (&medium, (1.0, None, Some(7)))],
        ),
        (
            "muse-glimmer-1.5",
            Family::Recipients,
            vec![
                (&none, (1.0, Some(0.95), Some(64))),
                (&one, (0.5, None, Some(64))),
                (&off, (1.0, Some(0.95), Some(64))),
            ],
        ),
    ] {
        let file = tt_models::load::weights_path(name);
        let text = Text::open(file.parent().unwrap(), family).unwrap();
        let (app, jobs) = app(name, text, 4096);
        let (samplers_tx, samplers) = mpsc::channel();
        let engine = std::thread::spawn(move || {
            for job in jobs {
                samplers_tx.send(job.sampler).unwrap();
                let _ = job.events.send(Event::End(Finish::Stop));
            }
        });
        let asked = |extra: &Value| {
            let mut body = json!({"model": name, "max_tokens": 9,
                "messages": [{"role": "user", "content": "Hi"}]});
            let extra = extra.as_object().unwrap().clone();
            body.as_object_mut().unwrap().extend(extra);
            body
        };
        let got = || match samplers.recv().unwrap() {
            Sampler::Sample {
                temperature,
                top_k,
                top_p,
                ..
            } => (temperature, top_p, top_k),
            Sampler::Greedy => panic!("greedy"),
        };
        for (extra, want) in cases {
            let (status, body) = post(&app, "/v1/chat/completions", asked(extra)).await;
            assert_eq!(status, StatusCode::OK, "{name}, {extra}: {body}");
            assert_eq!(got(), want, "{name}, {extra}");
        }
        // The agents' APIs, which send no sampler, get the same.
        let (status, body) = post(&app, "/v1/messages", asked(&none)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let ask = json!({"model": name, "input": "Hi"});
        let (status, body) = post(&app, "/v1/responses", ask).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(got(), got(), "{name}");
        let (_, body) = post(
            &app,
            "/v1/chat/completions",
            asked(&json!({"temperature": 0})),
        )
        .await;
        assert!(matches!(samplers.recv(), Ok(Sampler::Greedy)), "{body}");
        drop(app);
        engine.join().unwrap();
    }
}

/// Past its limit a queue refuses, in each API's shape and with when to come again; the requests are
/// counted; and a reply whose length nobody gave has the server's.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_full_queue_refuses_and_the_requests_are_counted() {
    let m = Model::Smollm2_1_7bInstruct;
    let (jobs, held) = mpsc::channel::<Job>();
    let app = router(Arc::new(AppState {
        model: m.name().into(),
        text: Text::open(&m.dir(), m.family()).unwrap(),
        jobs,
        max_len: 100_000,
        chooses_again: false,
        created: 0,
        watch: Watch::new(Limits {
            waiting: 1,
            reply: 123,
            same_calls: None,
        }),
        stop: Stop::never(),
    }));
    let first = tokio::spawn({
        let app = app.clone();
        async move { post(&app, "/v1/chat/completions", chat(json!({}))).await }
    });
    let job = tokio::task::spawn_blocking(move || (held.recv().unwrap(), held));
    let (job, _held) = job.await.unwrap();
    assert_eq!(job.max_tokens, 123);
    for (path, kind) in [
        ("/v1/chat/completions", "rate_limit_exceeded"),
        ("/v1/messages", "rate_limit_error"),
    ] {
        let ask = Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from(chat(json!({})).to_string()));
        let r = app.clone().oneshot(ask.unwrap()).await.unwrap();
        assert_eq!(r.status(), StatusCode::TOO_MANY_REQUESTS, "{path}");
        assert_eq!(r.headers()["retry-after"], "10");
        let body = r.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&body).contains(kind), "{path}");
    }
    job.events.send(Event::Token(7)).unwrap();
    job.events.send(Event::End(Finish::Stop)).unwrap();
    assert_eq!(first.await.unwrap().0, StatusCode::OK);
    let r = Request::get("/metrics").body(Body::empty()).unwrap();
    let r = app.clone().oneshot(r).await.unwrap();
    let body = r.into_body().collect().await.unwrap().to_bytes();
    let said = String::from_utf8_lossy(&body);
    for line in [
        "tt_serve_refused_total 2",
        "tt_serve_requests_total{end=\"stop\"} 1",
        "tt_serve_reply_tokens_total 1",
        "tt_serve_waiting 0",
    ] {
        assert!(said.lines().any(|l| l == line), "{line} in\n{said}");
    }
}

/// In each protocol, a conversation of the same call `n` times over, answered the same.
fn going_round(path: &str, n: usize) -> Value {
    let mut said = vec![json!({"role": "user", "content": "Look"})];
    for i in 0..n {
        let id = format!("c{i}");
        said.extend(match path {
            "/v1/messages" => vec![
                json!({"role": "assistant", "content": [
                    {"type": "tool_use", "id": id, "name": "read", "input": {"p": "a"}}]}),
                json!({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": id, "content": "none"}]}),
            ],
            "/v1/responses" => vec![
                json!({"type": "function_call", "call_id": id, "name": "read",
                    "arguments": "{\"p\":\"a\"}"}),
                json!({"type": "function_call_output", "call_id": id,
                    "output": format!("Chunk ID: {i}\nWall time: {i} seconds\nnone")}),
            ],
            _ => vec![
                json!({"role": "assistant", "content": null, "tool_calls": [{"id": id, "type":
                    "function", "function": {"name": "read", "arguments": "{\"p\":\"a\"}"}}]}),
                json!({"role": "tool", "tool_call_id": id, "content": "none"}),
            ],
        });
    }
    let list = match path {
        "/v1/responses" => "input",
        _ => "messages",
    };
    let model = Model::Qwen4_35bA3b.name();
    json!({"model": model, "max_tokens": 9, "max_output_tokens": 9, list: said})
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/qwen4-35b-a3b"
)]
async fn an_agent_that_goes_round_in_a_circle_is_refused_where_asked() {
    let m = Model::Qwen4_35bA3b;
    let app = |same_calls| {
        // No engine: a request that is let in fails after that.
        let (jobs, _) = mpsc::channel::<Job>();
        router(Arc::new(AppState {
            model: m.name().into(),
            text: Text::open(&m.dir(), m.family()).unwrap(),
            jobs,
            max_len: 100_000,
            chooses_again: false,
            created: 0,
            watch: Watch::new(Limits {
                same_calls,
                ..Limits::default()
            }),
            stop: Stop::never(),
        }))
    };
    let (strict, lax) = (app(Some(3)), app(None));
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
        for (app, n, status) in [(&strict, 2, 500), (&strict, 3, 400), (&lax, 9, 500)] {
            let r = Request::post(path).header("content-type", "application/json");
            let r = r
                .body(Body::from(going_round(path, n).to_string()))
                .unwrap();
            let r = app.clone().oneshot(r).await.unwrap();
            let got = r.status();
            let body = r.into_body().collect().await.unwrap().to_bytes();
            let said = String::from_utf8_lossy(&body);
            assert_eq!(got, status, "{path}, {n} times: {said}");
            assert_eq!(said.contains("3 times in a row"), status == 400, "{said}");
        }
    }
}

/// The three APIs' requests for a call, for one call, for a call by name and for JSON, over a decoder that
/// would rather say something else first, on each model whose calls are read.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/{qwen3.5-4b,qwen4-35b-a3b,inkling-2-mini,muse-glimmer-1.5}"
)]
async fn a_call_that_is_asked_for_is_made_and_json_is_json() {
    use tt_serve::scripted::{Pace, Player, Rule};
    let parameters = json!({"type": "object", "properties": {"city": {"type": "string"},
        "days": {"type": "integer"}}, "required": ["city"], "additionalProperties": false});
    let answer = json!({"type": "object", "properties": {"title": {"type": "string"},
        "sure": {"type": "boolean"}}, "required": ["title", "sure"], "additionalProperties": false});
    let script: Vec<Rule> = serde_json::from_value(json!([
        {"when": ["the day, for a parser"], "reasoning": "Hm.", "content": "Sure!\n{\"title\": \"A day\", \"sure\": true}"},
        {"reasoning": "Let me see.", "content": "I would rather talk.", "calls": [
            {"name": "weather", "arguments": {"city": "Oslo", "days": 2}},
            {"name": "weather", "arguments": {"city": "Rome"}}]},
    ]))
    .unwrap();
    for m in [
        Model::Qwen3_5_4b,
        Model::Qwen4_35bA3b,
        Model::Inkling2Mini,
        Model::MuseGlimmer1_5,
    ] {
        let name = m.name();
        let open = || Text::open(&m.dir(), m.family()).unwrap();
        let (jobs, rx) = mpsc::channel();
        let pace = Pace {
            read: 1e9,
            write: 1e9,
        };
        let (text, script) = (open(), script.clone());
        std::thread::spawn(move || {
            let player = Player::new(text, &script, 100_000, pace).unwrap();
            engine::run(&player, rx, &|_| None)
        });
        let app = router(Arc::new(AppState {
            model: name.into(),
            text: open(),
            jobs,
            max_len: 100_000,
            chooses_again: true,
            created: 0,
            watch: Watch::default(),
            stop: Stop::never(),
        }));
        // Each API's request, and what its reply says and calls.
        let ask = |api: &str, say: &str, more: Value| {
            let mut body = json!({"model": name, "max_tokens": 4000, "temperature": 0});
            let of = json!({"name": "weather", "description": "d"});
            let (path, tool) = match api {
                "chat" => {
                    let mut f = of;
                    f["parameters"] = parameters.clone();
                    (
                        "/v1/chat/completions",
                        json!({"type": "function", "function": f}),
                    )
                }
                "messages" => {
                    let mut f = of;
                    f["input_schema"] = parameters.clone();
                    ("/v1/messages", f)
                }
                _ => {
                    let mut f = of;
                    (f["type"], f["parameters"]) = ("function".into(), parameters.clone());
                    ("/v1/responses", f)
                }
            };
            let said = json!([{"role": "user", "content": say}]);
            body[if api == "responses" {
                "input"
            } else {
                "messages"
            }] = said;
            if api == "responses" {
                body.as_object_mut().unwrap().remove("max_tokens");
            }
            body["tools"] = json!([tool]);
            body.as_object_mut()
                .unwrap()
                .extend(more.as_object().unwrap().clone());
            (path, body)
        };
        let read = |api: &str, body: &str| -> (String, Vec<Value>) {
            let v: Value = serde_json::from_str(body).unwrap();
            let args = |a: &Value| serde_json::from_str::<Value>(a.as_str().unwrap()).unwrap();
            let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
            let (mut said, mut calls) = (String::new(), Vec::new());
            match api {
                "chat" => {
                    let m = &v["choices"][0]["message"];
                    said += m["content"].as_str().unwrap_or_default();
                    let of = list(&m["tool_calls"]);
                    calls.extend(of.iter().map(|c| args(&c["function"]["arguments"])));
                }
                "messages" => {
                    for b in list(&v["content"]) {
                        said += b["text"].as_str().unwrap_or_default();
                        calls.extend(b.get("input").cloned());
                    }
                }
                _ => {
                    for i in list(&v["output"]) {
                        match i["type"].as_str() {
                            Some("message") => said += i["content"][0]["text"].as_str().unwrap(),
                            Some("function_call") => calls.push(args(&i["arguments"])),
                            _ => {}
                        }
                    }
                }
            }
            (said.trim().to_owned(), calls)
        };
        let both = [json!({"city": "Oslo", "days": 2}), json!({"city": "Rome"})];
        for (api, required, one, by_name, nameless) in [
            (
                "chat",
                json!({"tool_choice": "required"}),
                json!({"tool_choice": "required", "parallel_tool_calls": false}),
                json!({"tool_choice": {"type": "function", "function": {"name": "weather"}}}),
                json!({"tool_choice": {"type": "function", "function": {"name": "nothing"}}}),
            ),
            (
                "messages",
                json!({"tool_choice": {"type": "any"}}),
                json!({"tool_choice": {"type": "any", "disable_parallel_tool_use": true}}),
                json!({"tool_choice": {"type": "tool", "name": "weather"}}),
                json!({"tool_choice": {"type": "tool", "name": "nothing"}}),
            ),
            (
                "responses",
                json!({"tool_choice": "required"}),
                json!({"tool_choice": "required", "parallel_tool_calls": false}),
                json!({"tool_choice": {"type": "function", "name": "weather"}}),
                json!({"tool_choice": {"type": "function", "name": "nothing"}}),
            ),
        ] {
            let of = format!("{name}, {api}");
            for (more, text, want) in [
                // Left to itself it talks first.
                (json!({}), "I would rather talk.", &both[..]),
                (required, "", &both[..]),
                (one, "", &both[..1]),
                (by_name, "", &both[..1]),
            ] {
                let (path, body) = ask(api, "Oslo?", more.clone());
                let (status, body) = post(&app, path, body).await;
                assert_eq!(status, StatusCode::OK, "{of}, {more}: {body}");
                assert_eq!(
                    read(api, &body),
                    (text.to_owned(), want.to_vec()),
                    "{of}, {more}"
                );
            }
            let (path, body) = ask(api, "Oslo?", nameless);
            let (status, body) = post(&app, path, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{of}: {body}");
            assert!(body.contains("nothing"), "{of}: {body}");
            // JSON, with tools beside it and without.
            let formats = match api {
                "chat" => vec![
                    json!({"response_format": {"type": "json_schema", "json_schema": {
                        "name": "a", "strict": true, "schema": answer}}}),
                    json!({"response_format": {"type": "json_object"}}),
                ],
                "messages" => {
                    vec![
                        json!({"output_config": {"format": {"type": "json_schema", "schema": answer}}}),
                    ]
                }
                _ => vec![
                    json!({"text": {"format": {"type": "json_schema", "name": "a", "schema": answer}}}),
                    json!({"text": {"format": {"type": "json_object"}}}),
                ],
            };
            for more in formats {
                for tools in [true, false] {
                    let (path, mut body) = ask(api, "Name the day, for a parser", more.clone());
                    if !tools {
                        body.as_object_mut().unwrap().remove("tools");
                    }
                    let (status, body) = post(&app, path, body).await;
                    assert_eq!(status, StatusCode::OK, "{of}, {more}: {body}");
                    let (said, calls) = read(api, &body);
                    let said: Value = serde_json::from_str(&said)
                        .unwrap_or_else(|e| panic!("{of}, {more}: {e}: {said:?}"));
                    assert_eq!(
                        said,
                        json!({"title": "A day", "sure": true}),
                        "{of}, {more}"
                    );
                    assert!(calls.is_empty());
                }
            }
            // The same again: all of the prompt but what comes after its last whole chunk was read before.
            for again in [false, true] {
                let (path, body) = ask(api, "Oslo?", json!({}));
                let (_, body) = post(&app, path, body).await;
                let v: Value = serde_json::from_str(&body).unwrap();
                let n = |at: &str| v["usage"].pointer(at).and_then(Value::as_u64).unwrap();
                let (prompt, cached) = match api {
                    "chat" => (
                        n("/prompt_tokens"),
                        n("/prompt_tokens_details/cached_tokens"),
                    ),
                    "messages" => {
                        let kept = n("/cache_read_input_tokens");
                        (n("/input_tokens") + kept, kept)
                    }
                    _ => (n("/input_tokens"), n("/input_tokens_details/cached_tokens")),
                };
                assert!(prompt > 64, "{of}: a prompt of {prompt} tokens");
                if again {
                    assert_eq!(cached, (prompt - 1) / 64 * 64, "{of}");
                }
            }
        }
    }
}
