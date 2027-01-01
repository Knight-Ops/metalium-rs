//! OpenAI's `/v1/chat/completions` and `/v1/completions`, whole or streamed.

use std::sync::Arc;

use axum::extract::State;
use axum::response::sse::{Event as SseEvent, KeepAlive};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::reply::{answer, End, Telling, Used};
use super::request::{json_format, normalized, parse, tool_choice, Body, Common, Settings};
use super::{response_id, unix_now, ApiError, AppState};
use crate::stuck::circle;
use crate::text::{Delta, Said, Spelled};
use crate::tools::ToolCall;
use crate::watch::FinishReason;

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(flatten)]
    common: Common,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<Value>,
    /// OpenAI's reasoning control; passed to the chat template (Inkling 2, Qwen4 and Muse Glimmer
    /// read it).
    reasoning_effort: Option<Value>,
    /// Not OpenAI's (vLLM's): variables for the chat template, e.g. Qwen3.5's `enable_thinking`.
    chat_template_kwargs: Option<Map<String, Value>>,
}

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(flatten)]
    common: Common,
    prompt: Value,
    echo: Option<bool>,
    suffix: Option<Value>,
    best_of: Option<usize>,
}

fn usage(used: Used) -> Value {
    json!({
        "prompt_tokens": used.prompt,
        "prompt_tokens_details": {"cached_tokens": used.cached},
        "completion_tokens": used.completion,
        "total_tokens": used.prompt + used.completion,
    })
}

/// A call as OpenAI gives it, under an id of its own.
fn tool_call(c: &ToolCall) -> Value {
    json!({
        "id": response_id("call"),
        "type": "function",
        "function": {"name": c.name, "arguments": c.arguments},
    })
}

/// Which endpoint a reply is shaped for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Chat,
    Text,
}

/// A reply in the shape of its endpoint.
struct Completion {
    shape: Shape,
    id: String,
    created: u64,
    model: String,
    /// How likely each token was is told.
    logprobs: bool,
    /// A stream ends with the tokens counted.
    include_usage: bool,
    /// The whole reply, where it is not streamed.
    all: Delta,
}

impl Completion {
    fn new(shape: Shape, state: &AppState, settings: &Settings) -> Self {
        Completion {
            shape,
            id: response_id(match shape {
                Shape::Chat => "chatcmpl",
                Shape::Text => "cmpl",
            }),
            created: unix_now(),
            model: state.model.clone(),
            logprobs: settings.of_logits.logprobs.is_some(),
            include_usage: settings.include_usage,
            all: Delta::default(),
        }
    }

    /// The reply's object, or a chunk of it.
    fn object(&self, kind: &str, choices: Value) -> Value {
        json!({
            "id": self.id,
            "object": kind,
            "created": self.created,
            "model": self.model,
            "choices": choices,
        })
    }

    fn chunk(&self, choices: Value, used: Option<Used>) -> SseEvent {
        let kind = match self.shape {
            Shape::Chat => "chat.completion.chunk",
            Shape::Text => "text_completion",
        };
        let mut v = self.object(kind, choices);
        if let Some(u) = used {
            v["usage"] = usage(u);
        }
        SseEvent::default().data(v.to_string())
    }

    /// A chunk carrying `d` (and `role` on a chat's first).
    fn delta(&self, d: &Delta, role: bool, finish: Option<FinishReason>) -> SseEvent {
        let finish = finish.map(FinishReason::as_str);
        let choice = match self.shape {
            Shape::Chat => {
                let mut delta = Map::new();
                if role {
                    delta.insert("role".into(), "assistant".into());
                }
                if !d.reasoning.is_empty() {
                    delta.insert("reasoning_content".into(), d.reasoning.clone().into());
                }
                if !d.content.is_empty() || role {
                    delta.insert("content".into(), d.content.clone().into());
                }
                if !d.calls.is_empty() {
                    let indexed = |c: &ToolCall| {
                        let mut v = tool_call(c);
                        v["index"] = c.index.into();
                        v
                    };
                    delta.insert("tool_calls".into(), d.calls.iter().map(indexed).collect());
                }
                let logprobs = self.likely(d, false);
                json!({"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish})
            }
            Shape::Text => self.text_choice(d, finish, false),
        };
        self.chunk(json!([choice]), None)
    }

    fn text_choice(&self, d: &Delta, finish: Option<&str>, whole: bool) -> Value {
        let logprobs = self.likely(d, whole);
        json!({"index": 0, "text": d.content, "logprobs": logprobs, "finish_reason": finish})
    }

    /// `d`'s `logprobs` as the endpoint has them: of a chunk without a token of the content, nothing.
    fn likely(&self, d: &Delta, whole: bool) -> Value {
        if !self.logprobs || (d.tokens.is_empty() && !whole) {
            return Value::Null;
        }
        if self.shape == Shape::Chat {
            let all = d.tokens.iter().map(|t| {
                let mut v = spelled(&t.token);
                v["top_logprobs"] = t.top.iter().map(spelled).collect();
                v
            });
            return json!({"content": all.collect::<Vec<_>>(), "refusal": null});
        }
        // Of two tokens that read the same the likelier is told, and the one chosen always is.
        let top = |t: &Said| -> Value {
            let all = t.top.iter().rev().chain([&t.token]);
            let all = all.map(|s| (s.text.clone(), json!(s.logprob)));
            all.collect::<Map<_, _>>().into()
        };
        let of = |f: &dyn Fn(&Said) -> Value| d.tokens.iter().map(f).collect::<Value>();
        json!({
            "tokens": of(&|t| json!(t.token.text)),
            "token_logprobs": of(&|t| json!(t.token.logprob)),
            "top_logprobs": of(&top),
            "text_offset": of(&|t| json!(t.offset)),
        })
    }

    /// The events after the last piece.
    fn last(&self, used: Used) -> impl Iterator<Item = SseEvent> {
        let usage = self
            .include_usage
            .then(|| self.chunk(json!([]), Some(used)));
        usage
            .into_iter()
            .chain([SseEvent::default().data("[DONE]")])
    }
}

/// A token of a chat's `logprobs`.
fn spelled(s: &Spelled) -> Value {
    json!({"token": s.text, "logprob": s.logprob, "bytes": s.bytes})
}

impl Telling for Completion {
    fn begin(&mut self, _: Used) -> Vec<SseEvent> {
        match self.shape {
            Shape::Chat => vec![self.delta(&Delta::default(), true, None)],
            Shape::Text => Vec::new(),
        }
    }

    fn more(&mut self, d: Delta) -> Vec<SseEvent> {
        // A reply's markup says nothing.
        match d.is_empty() {
            true => Vec::new(),
            false => vec![self.delta(&d, false, None)],
        }
    }

    fn end(&mut self, d: Delta, end: End) -> Vec<SseEvent> {
        let mut out = vec![self.delta(&d, false, Some(end.finish))];
        out.extend(self.last(end.used));
        out
    }

    fn failed(&mut self, message: &str, used: Used) -> Vec<SseEvent> {
        let body = json!({"error": ApiError::server(message).body()});
        let mut out = vec![SseEvent::default().data(body.to_string())];
        out.extend(self.last(used));
        out
    }

    fn idle() -> KeepAlive {
        KeepAlive::default()
    }

    fn add(&mut self, d: Delta) {
        self.all.content.push_str(&d.content);
        self.all.reasoning.push_str(&d.reasoning);
        self.all.calls.extend(d.calls);
        self.all.tokens.extend(d.tokens);
    }

    fn whole(&mut self, end: End) -> Value {
        let (d, finish) = (&self.all, end.finish.as_str());
        let (kind, choice) = match self.shape {
            Shape::Chat => {
                let mut message = Map::new();
                message.insert("role".into(), "assistant".into());
                let silent = d.content.is_empty() && !d.calls.is_empty();
                let content = (!silent).then(|| d.content.clone());
                message.insert("content".into(), content.into());
                if !d.calls.is_empty() {
                    let calls = d.calls.iter().map(tool_call).collect();
                    message.insert("tool_calls".into(), calls);
                }
                if !d.reasoning.is_empty() {
                    message.insert("reasoning_content".into(), d.reasoning.clone().into());
                }
                let logprobs = self.likely(d, true);
                let choice = json!({"index": 0, "message": message, "logprobs": logprobs, "finish_reason": finish});
                ("chat.completion", choice)
            }
            Shape::Text => ("text_completion", self.text_choice(d, Some(finish), true)),
        };
        let mut v = self.object(kind, json!([choice]));
        v["usage"] = usage(end.used);
        v
    }
}

pub(super) async fn chat_completions(State(state): State<Arc<AppState>>, body: Body) -> Response {
    async {
        let r: ChatRequest = parse(body)?;
        let mut settings = r.common.settings(&state, state.watch.limits().reply)?;
        settings.of_logits.logprobs = r.common.chat_logprobs(&state)?;
        if r.messages.is_empty() {
            return Err(ApiError::invalid("messages is empty"));
        }
        let tools = r.tools.unwrap_or_default();
        if !tools.is_empty() && !state.text.serves_tools() {
            return Err(ApiError::unsupported(
                "tools",
                "tool calls are not served for this model",
            ));
        }
        // A tool that is not declared is not called.
        let named = |c: &Value| c["function"]["name"].as_str().map(str::to_owned);
        if let Some(choice) = tool_choice(r.tool_choice.as_ref(), named)? {
            (settings.tools, settings.choice) = (tools, choice);
        }
        settings.one_call = r.parallel_tool_calls == Some(false);
        settings.format = json_format("response_format", r.response_format.as_ref(), |f| {
            &f["json_schema"]["schema"]
        })?;
        let mut vars = Map::new();
        if let Some(e) = r.reasoning_effort.filter(|e| !e.is_null()) {
            state.text.set_effort(&e, &mut vars);
        }
        vars.extend(r.chat_template_kwargs.unwrap_or_default());
        let messages = normalized(&r.messages)?;
        settings.circle = circle(&messages);
        let prompt = state
            .text
            .chat_ids_with(&messages, &settings.tools, &vars)
            .map_err(|e| ApiError::invalid(e.to_string()))?;
        settings.suggest(&state, &prompt);
        let told = Completion::new(Shape::Chat, &state, &settings);
        answer(state, told, prompt, settings).await
    }
    .await
    .unwrap_or_else(IntoResponse::into_response)
}

pub(super) async fn completions(State(state): State<Arc<AppState>>, body: Body) -> Response {
    async {
        let r: CompletionRequest = parse(body)?;
        // OpenAI's default for this endpoint.
        let mut settings = r.common.settings(&state, 16)?;
        settings.raw = true;
        settings.of_logits.logprobs = r.common.text_logprobs(&state)?;
        if r.echo == Some(true) {
            return Err(ApiError::unsupported("echo", "echo is not served"));
        }
        if r.suffix.as_ref().is_some_and(|s| !s.is_null()) {
            return Err(ApiError::unsupported("suffix", "suffix is not served"));
        }
        if r.best_of.is_some_and(|b| b != 1) {
            return Err(ApiError::unsupported("best_of", "best_of is not served"));
        }
        let one = match &r.prompt {
            Value::Array(a) if a.len() == 1 => &a[0],
            p => p,
        };
        let Some(text) = one.as_str() else {
            let message = "one prompt a request, as a string";
            return Err(ApiError::unsupported("prompt", message));
        };
        let prompt = state
            .text
            .raw_ids(text)
            .map_err(|e| ApiError::server(e.to_string()))?;
        let told = Completion::new(Shape::Text, &state, &settings);
        answer(state, told, prompt, settings).await
    }
    .await
    .unwrap_or_else(IntoResponse::into_response)
}
