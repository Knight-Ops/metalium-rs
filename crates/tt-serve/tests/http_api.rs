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
use tt_models::generate::{Draws, GenerateError, Sampler};
use tt_models::prompt_sets::smollm2_1_7b::CASES;
use tt_serve::api::{router, AppState};
use tt_serve::engine::{self, Decoder};
use tt_serve::models::Model;
use tt_serve::text::Text;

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
    fn first(&self, prompt: &[i32], _: &Sampler, _: &mut Draws) -> Result<i32, GenerateError> {
        self.prompt.set(prompt.len());
        Ok(self.reply[0])
    }
    fn next(
        &self,
        token: i32,
        position: usize,
        _: &Sampler,
        _: &mut Draws,
    ) -> Result<i32, GenerateError> {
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
        engine::run(&d, rx);
    });
    let state = Arc::new(AppState {
        model: m.name().into(),
        text,
        jobs,
        max_len,
        created: 0,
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
