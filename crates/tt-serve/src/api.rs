//! OpenAI's HTTP API over the engine: `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
//! each streamed as server-sent events when asked.
//!
//! What is not served is refused by name (HTTP 400), never ignored: more than one choice (`n`),
//! log probabilities, penalties and `min_p` other than their neutral values, `echo`, `suffix`,
//! `best_of`, a prompt of several strings; and, for a model whose replies cannot be held to a
//! grammar, a `tool_choice` that forces a call and JSON modes.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::header::{CONTENT_TYPE, RETRY_AFTER};
use axum::http::{HeaderValue, Method, StatusCode, Uri};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc::unbounded_channel;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tower::ServiceExt;
use tracing::{debug, info, warn};
use tt_models::generate::{check_sampler, Sampler};

use crate::engine::{room, Event, Finish, Job};
use crate::grammar::{Choice, Rules};
use crate::log::{logged, Why};
use crate::stop::{Phase, Stop};
use crate::stuck::{circle, Circle};
use crate::text::{Delta, Reply, StopStrings, Text};
use crate::tools::ToolCall;
use crate::watch::{Running, Watch};

mod messages;
mod reply;
mod responses;

/// How long clients have to read how their replies ended, once the engine has or they were cut.
const LAST_WORDS: Duration = Duration::from_secs(5);

/// Serve `routes` at `bind` until `stop` or the engine's own end, then return once the engine's thread
/// has ended.
///
/// A stopped server lets the replies under way finish until [`Phase::Cut`]; handlers end them there. A
/// client that does not read its own, or never sends the rest of its request, holds the server for
/// [`LAST_WORDS`] more at most.
///
/// An engine that ends by itself has lost its cards or panicked. That is an error: a server that went
/// on would refuse every request, and look alive to whoever should start it again. The replies under way
/// have failed by then; a client that does not read its own holds the server for [`LAST_WORDS`] at most.
///
/// The thread owns the cards, and closes them as it ends: a process that exits before that takes its
/// pinned memory from cards that may still be reading it. The thread ends when the last sender of
/// its queue is gone, so `routes` must hold the only ones.
pub fn serve(
    bind: SocketAddr,
    routes: Router,
    engine: JoinHandle<Result<(), String>>,
    stop: Stop,
) -> Result<(), String> {
    match open(bind, stop, "") {
        Ok(open) => open.serve(routes, engine),
        Err(e) => {
            // The engine ends with its queue.
            drop(routes);
            let _ = engine.join();
            Err(e)
        }
    }
}

/// An address that answers before there is an engine: every request is told that `model` is loading
/// ([`loading`]), until [`Open::serve`].
pub struct Open {
    rt: tokio::runtime::Runtime,
    bind: SocketAddr,
    routes: Arc<OnceLock<Router>>,
    ended: tokio::sync::watch::Sender<bool>,
    serving: tokio::task::JoinHandle<Result<(), String>>,
}

/// Listen at `bind` until `stop`, as [`serve`] does.
pub fn open(bind: SocketAddr, stop: Stop, model: &str) -> Result<Open, String> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("starting the runtime: {e}"))?;
    let (ended_tx, mut ended) = tokio::sync::watch::channel(false);
    let (mut over, cut) = (ended.clone(), stop.clone());
    let stop = async move {
        tokio::select! {
            () = stop.reached(Phase::Stopping) => {}
            _ = ended.wait_for(|&e| e) => {
                warn!("the engine ended by itself: stopping");
            }
        }
    };
    let late = async move {
        tokio::select! {
            _ = over.wait_for(|&e| e) => {}
            () = cut.reached(Phase::Cut) => {}
        }
        tokio::time::sleep(LAST_WORDS).await;
    };
    let listener = rt
        .block_on(tokio::net::TcpListener::bind(bind))
        .map_err(|e| format!("binding {bind}: {e}"))?;
    let routes = Arc::new(OnceLock::<Router>::new());
    let (inside, model, since) = (routes.clone(), model.to_owned(), Instant::now());
    let front = Router::new().fallback(move |r: Request| {
        let to = inside
            .get()
            .cloned()
            .ok_or_else(|| loading(&r, &model, since));
        async move {
            match to {
                Ok(routes) => routes.oneshot(r).await.unwrap_or_else(|e| match e {}),
                Err(answer) => answer,
            }
        }
    });
    // Outside of all else, so that what is refused before it comes to the routes is said too.
    let front = logged(front).into_make_service_with_connect_info::<SocketAddr>();
    let serving = rt.spawn(async move {
        let serving = axum::serve(listener, front).with_graceful_shutdown(stop);
        tokio::select! {
            r = serving => r.map_err(|e| format!("serving: {e}")),
            () = late => Ok(()),
        }
    });
    Ok(Open {
        rt,
        bind,
        routes,
        ended: ended_tx,
        serving,
    })
}

/// What a request gets while the model loads: 503, and when to come again. Clients that try again on such
/// an answer need not be started after the server.
fn loading(r: &Request, model: &str, since: Instant) -> Response {
    let secs = since.elapsed().as_secs();
    let body = match r.uri().path() {
        "/health" => json!({"status": "loading", "model": model, "seconds": secs}),
        // As both OpenAI's API and Anthropic's say an error.
        _ => json!({"type": "error", "error": {
            "message": format!("{model} is loading, for {secs} s now: try again later"),
            "type": "server_error",
            "param": null,
            "code": "model_loading",
        }}),
    };
    let after = [(RETRY_AFTER, RETRY_AFTER_SECS)];
    let answer = (StatusCode::SERVICE_UNAVAILABLE, after, Json(body)).into_response();
    Why(format!("{model} is still loading, for {secs} s now")).of(answer)
}

impl Open {
    /// `routes` from here on: [`serve`].
    pub fn serve(
        self,
        routes: Router,
        engine: JoinHandle<Result<(), String>>,
    ) -> Result<(), String> {
        let ended = self.ended;
        let engine = std::thread::spawn(move || {
            let r = engine.join();
            ended.send_replace(true);
            r
        });
        let _ = self.routes.set(routes);
        drop(self.routes);
        info!("listening on http://{}/v1", self.bind);
        let served = self.rt.block_on(self.serving);
        // What the runtime's tasks still hold of the queue goes with it.
        drop(self.rt);
        let ended = engine
            .join()
            .expect("joining a thread does not panic")
            .map_err(|_| "the engine thread panicked: the cards may need a reset".to_string());
        served
            .unwrap_or_else(|e| Err(format!("serving: {e}")))
            .and(ended?)
    }
}

/// What the handlers share.
pub struct AppState {
    /// The served model's name (`model` in requests and responses).
    pub model: String,
    pub text: Text,
    /// The engine's queue.
    pub jobs: mpsc::Sender<Job>,
    /// The engine's cache positions: a prompt and its reply fit in them.
    pub max_len: usize,
    /// The engine can hold a reply to its tools' schemas, or to one of its own ([`Rules`]).
    pub chooses_again: bool,
    pub created: u64,
    pub watch: Watch,
    /// The server's end: no request is taken from [`Phase::Stopping`] on, and none goes on past
    /// [`Phase::Cut`].
    pub stop: Stop,
}

/// Bytes of a request's body a position of the context: a token's text is a few, six times as many
/// where a client escapes it (`\u0434`).
const BODY_BYTES_A_TOKEN: usize = 64;

/// The server's routes over `state`.
pub fn router(state: Arc<AppState>) -> Router {
    let body = DefaultBodyLimit::max((1 << 20) + state.max_len * BODY_BYTES_A_TOKEN);
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/responses", post(responses::create))
        .route("/v1/messages", post(messages::create))
        .route("/v1/messages/count_tokens", post(messages::count_tokens))
        .fallback(no_route)
        .method_not_allowed_fallback(no_method)
        .layer(body)
        .with_state(state)
}

/// A path that is not served, most often for want of the `/v1` in a client's base URL.
async fn no_route(uri: Uri) -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        code: Some("unknown_url"),
        ..ApiError::invalid(format!(
            "there is no {} here: OpenAI's clients take the base URL with its /v1, Anthropic's without",
            uri.path()
        ))
    }
}

async fn no_method(method: Method, uri: Uri) -> ApiError {
    ApiError {
        status: StatusCode::METHOD_NOT_ALLOWED,
        code: Some("method_not_allowed"),
        ..ApiError::invalid(format!("{} does not take a {method}", uri.path()))
    }
}

/// An OpenAI-shaped error.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    code: Option<&'static str>,
    param: Option<&'static str>,
    message: String,
}

impl ApiError {
    fn invalid(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            code: None,
            param: None,
            message: message.into(),
        }
    }

    fn unsupported(param: &'static str, message: impl Into<String>) -> Self {
        ApiError {
            param: Some(param),
            code: Some("unsupported_parameter"),
            ..ApiError::invalid(message)
        }
    }

    fn server(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "server_error",
            code: None,
            param: None,
            message: message.into(),
        }
    }

    /// The server is being stopped: another may be there soon.
    fn stopping() -> Self {
        ApiError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            ..ApiError::server(STOPPING)
        }
    }
}

impl ApiError {
    /// What the log says of it: its code and parameter, then the message its client gets.
    fn why(&self) -> Why {
        let (code, param) = (self.code.unwrap_or(self.kind), self.param);
        let param = param.map_or_else(String::new, |p| format!(" ({p})"));
        Why(format!("{code}{param}: {}", self.message))
    }

    /// Too many requests wait.
    fn busy(waiting: usize) -> Self {
        ApiError {
            status: StatusCode::TOO_MANY_REQUESTS,
            kind: "rate_limit_error",
            code: Some("rate_limit_exceeded"),
            ..ApiError::invalid(format!(
                "{waiting} requests are waiting for this model already: try again later"
            ))
        }
    }
}

/// When to come again, in seconds, for a client that is refused for the moment.
const RETRY_AFTER_SECS: &str = "10";

const STOPPING: &str = "the server is stopping";

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let why = self.why();
        let body = json!({"error": {
            "message": self.message,
            "type": self.kind,
            "param": self.param,
            "code": self.code,
        }});
        why.of(later(
            self.status,
            (self.status, Json(body)).into_response(),
        ))
    }
}

/// `r` with when to come again, where `status` says to.
fn later(status: StatusCode, mut r: Response) -> Response {
    if status == StatusCode::TOO_MANY_REQUESTS {
        let secs = HeaderValue::from_static(RETRY_AFTER_SECS);
        r.headers_mut().insert(RETRY_AFTER, secs);
    }
    r
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A response id: unique within the process, and across restarts by its time.
fn response_id(prefix: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    format!(
        "{prefix}-{nanos:x}{:04x}",
        NEXT.fetch_add(1, Ordering::Relaxed) & 0xffff
    )
}

async fn health() -> &'static str {
    "ok"
}

async fn metrics(State(s): State<Arc<AppState>>) -> Response {
    let kind = [(CONTENT_TYPE, "text/plain; version=0.0.4")];
    (kind, s.watch.metrics()).into_response()
}

async fn models(State(s): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": s.model,
            "object": "model",
            "created": s.created,
            "owned_by": "tt-serve",
            "max_model_len": s.max_len,
        }],
    }))
}

/// `stop`: a string or a list of them.
#[derive(Deserialize)]
#[serde(untagged)]
enum StopField {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// What the endpoints take in common.
#[derive(Default, Deserialize)]
struct Common {
    model: String,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    /// Not OpenAI's: how many of the most likely tokens a draw is among (at most 512).
    top_k: Option<usize>,
    seed: Option<u64>,
    stop: Option<StopField>,
    n: Option<usize>,
    logprobs: Option<Value>,
    top_logprobs: Option<Value>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    /// Not OpenAI's, as `min_p`.
    repetition_penalty: Option<f32>,
    min_p: Option<f32>,
}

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

/// A request's body, or why it could not be read.
type Body = Result<Bytes, BytesRejection>;

fn parse<T: for<'de> Deserialize<'de>>(body: Body) -> Result<T, ApiError> {
    let body = body.map_err(|e| ApiError {
        status: e.status(),
        ..ApiError::invalid(format!("the request body: {}", e.body_text()))
    })?;
    serde_json::from_slice(&body).map_err(|e| ApiError::invalid(format!("the request body: {e}")))
}

/// A request's generation settings, checked.
struct Settings {
    /// As OpenAI's API has it: what is not given is 1.0, or keeps every token.
    sampler: Sampler,
    /// Which of the sampler's settings the request gave: temperature, `top_p`, `top_k`.
    given: [bool; 3],
    max_tokens: usize,
    stops: Vec<String>,
    stream: bool,
    include_usage: bool,
    /// The tools declared to the model, whose calls are read.
    tools: Vec<Value>,
    /// Whether the reply has to call.
    choice: Choice,
    /// The JSON schema of the reply's text.
    format: Option<Value>,
    /// The reply ends at its first call.
    one_call: bool,
    /// The calls the conversation ends in, made again and again.
    circle: Option<Circle>,
}

impl Common {
    fn settings(&self, state: &AppState, default_max_tokens: usize) -> Result<Settings, ApiError> {
        if self.model != state.model {
            return Err(ApiError {
                status: StatusCode::NOT_FOUND,
                kind: "invalid_request_error",
                code: Some("model_not_found"),
                param: Some("model"),
                message: format!(
                    "the model `{}` is not served here; this server serves `{}`",
                    self.model, state.model
                ),
            });
        }
        if self.n.is_some_and(|n| n != 1) {
            return Err(ApiError::unsupported("n", "one choice a request (n = 1)"));
        }
        if self
            .logprobs
            .as_ref()
            .is_some_and(|v| *v != Value::Bool(false) && !v.is_null())
            || self.top_logprobs.as_ref().is_some_and(|v| !v.is_null())
        {
            return Err(ApiError::unsupported(
                "logprobs",
                "log probabilities are not served yet",
            ));
        }
        // Clients send these at the value that changes nothing.
        for (name, value, neutral) in [
            ("presence_penalty", self.presence_penalty, 0.0),
            ("frequency_penalty", self.frequency_penalty, 0.0),
            ("repetition_penalty", self.repetition_penalty, 1.0),
            ("min_p", self.min_p, 0.0),
        ] {
            if let Some(v) = value.filter(|&v| v != neutral) {
                return Err(ApiError::unsupported(
                    name,
                    format!("{name} of {v} is not served: only {neutral}, which changes nothing"),
                ));
            }
        }
        let temperature = self.temperature.unwrap_or(1.0);
        let sampler = if temperature == 0.0 {
            Sampler::Greedy
        } else {
            Sampler::Sample {
                temperature,
                top_k: self.top_k,
                top_p: self.top_p.filter(|&p| p < 1.0),
                seed: self.seed.unwrap_or_else(|| {
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map_or(0, |d| d.as_nanos() as u64)
                }),
            }
        };
        // `top_p` of exactly 1 keeps everything, as does no `top_p`; others are checked.
        if let Some(p) = self.top_p {
            if !(p > 0.0 && p <= 1.0) {
                return Err(ApiError::invalid(format!("top_p of {p}: in (0, 1]")));
            }
        }
        check_sampler(&sampler).map_err(|e| ApiError::invalid(e.to_string()))?;
        let max_tokens = self
            .max_completion_tokens
            .or(self.max_tokens)
            .unwrap_or(default_max_tokens);
        if max_tokens == 0 {
            return Err(ApiError::invalid("max_tokens is at least 1"));
        }
        let stops = match &self.stop {
            None => Vec::new(),
            Some(StopField::One(s)) => vec![s.clone()],
            Some(StopField::Many(v)) => v.clone(),
        };
        Ok(Settings {
            sampler,
            given: [
                self.temperature.is_some(),
                self.top_p.is_some(),
                self.top_k.is_some(),
            ],
            max_tokens,
            stops,
            stream: self.stream,
            include_usage: self
                .stream_options
                .as_ref()
                .is_some_and(|o| o.include_usage),
            tools: Vec::new(),
            choice: Choice::Auto,
            format: None,
            one_call: false,
            circle: None,
        })
    }
}

/// OpenAI's `tool_choice`, `None` where no tool may be called; `named` reads a function's name in it.
fn tool_choice(
    given: Option<&Value>,
    named: impl Fn(&Value) -> Option<String>,
) -> Result<Option<Choice>, ApiError> {
    let Some(c) = given.filter(|c| !c.is_null()) else {
        return Ok(Some(Choice::Auto));
    };
    match c.as_str() {
        Some("auto") => Ok(Some(Choice::Auto)),
        Some("none") => Ok(None),
        Some("required") => Ok(Some(Choice::Required)),
        _ if c["type"] == "function" => named(c)
            .map(|n| Some(Choice::Named(n)))
            .ok_or_else(|| ApiError::invalid("a tool_choice of a function has its name")),
        _ => Err(ApiError::unsupported(
            "tool_choice",
            format!("tool_choice {c}: \"auto\", \"none\", \"required\" or a function by name"),
        )),
    }
}

/// The JSON schema that an output's format asks for, `schema` being where it has one.
fn json_format(
    param: &'static str,
    format: Option<&Value>,
    schema: impl Fn(&Value) -> &Value,
) -> Result<Option<Value>, ApiError> {
    let Some(f) = format.filter(|f| !f.is_null()) else {
        return Ok(None);
    };
    match f["type"].as_str() {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "object"}))),
        Some("json_schema") if schema(f).is_object() => Ok(Some(schema(f).clone())),
        Some("json_schema") => Err(ApiError::invalid(format!(
            "{param} of type json_schema has a schema"
        ))),
        _ => Err(ApiError::unsupported(
            param,
            format!(
                "a {param} of type {}: text, json_object or json_schema",
                f["type"]
            ),
        )),
    }
}

impl Settings {
    /// What the reply after `prompt` is held to: valid calls where it has tools, a call where it must make
    /// one, JSON where that was asked for. `None` where nothing was asked that the engine cannot promise.
    fn rules(&self, state: &AppState, prompt: &[u32]) -> Result<Option<Rules>, ApiError> {
        let must = self.choice != Choice::Auto;
        let param = match must {
            true => "tool_choice",
            false => "response_format",
        };
        let asked = must || self.format.is_some();
        if self.tools.is_empty() && !asked {
            return Ok(None);
        }
        let made = state.text.grammars().filter(|_| state.chooses_again);
        let made = match made {
            None if asked => {
                return Err(ApiError::unsupported(
                    param,
                    "a reply of this model cannot be held to a call or a format",
                ))
            }
            None => return Ok(None),
            Some(g) => g.map_err(|e| ApiError::server(e.to_string()))?,
        };
        // One function by name is one call of it.
        let one = self.one_call || matches!(self.choice, Choice::Named(_));
        let reasoning = state.text.reply(prompt).in_reasoning();
        let format = self.format.as_ref();
        match made.rules(&self.tools, &self.choice, one, reasoning, format) {
            Ok(rules) => Ok(Some(rules)),
            Err(e) if asked || self.strict() => Err(ApiError {
                param: Some(if asked { param } else { "tools" }),
                ..ApiError::invalid(e.to_string())
            }),
            Err(e) => {
                warn!("the reply's calls are not held to its tools: {e}");
                Ok(None)
            }
        }
    }

    fn strict(&self) -> bool {
        self.tools.iter().any(|t| t["function"]["strict"] == true)
    }

    /// What the request does not say of its sampler as the model's makers suggest it for `prompt`.
    fn suggest(&mut self, state: &AppState, prompt: &[u32]) {
        let s = state.text.suggested(prompt);
        if let Sampler::Sample {
            temperature,
            top_k,
            top_p,
            ..
        } = &mut self.sampler
        {
            let [t, p, k] = self.given;
            if let Some(v) = s.temperature.filter(|&v| !t && v > 0.0) {
                *temperature = v;
            }
            if let Some(v) = s.top_p.filter(|&v| !p && v > 0.0 && v < 1.0) {
                *top_p = Some(v);
            }
            if let Some(v) = s.top_k.filter(|&v| !k && v > 0) {
                *top_k = Some(v);
            }
        }
    }
}

/// Message content as a template reads it: a list of text parts joined into one string (each
/// template here takes a string); images and audio refused.
fn normalized(messages: &[Value]) -> Result<Vec<Value>, ApiError> {
    messages
        .iter()
        .map(|m| {
            let mut m = m.clone();
            let Some(obj) = m.as_object_mut() else {
                return Err(ApiError::invalid("a message is an object"));
            };
            if !obj.get("role").is_some_and(Value::is_string) {
                return Err(ApiError::invalid("a message has a `role`"));
            }
            if let Some(Value::Array(parts)) = obj.get("content") {
                let mut text = String::new();
                for p in parts {
                    match (p.get("type").and_then(Value::as_str), p.get("text")) {
                        (Some("text"), Some(Value::String(t))) => text.push_str(t),
                        (kind, _) => {
                            return Err(ApiError::unsupported(
                                "messages",
                                format!(
                                    "a content part of type {}: only text is served",
                                    kind.unwrap_or("(none)")
                                ),
                            ))
                        }
                    }
                }
                obj.insert("content".into(), Value::String(text));
            }
            Ok(m)
        })
        .collect()
}

/// A request's reply as it arrives from the engine: text by field, OpenAI's finish reason, the
/// tokens counted.
struct Progress<'t> {
    reply: Reply<'t>,
    stops: StopStrings,
    completion_tokens: usize,
    /// Those of them that were reasoning.
    reasoning_tokens: usize,
    one_call: bool,
    /// The reply has called a tool.
    called: bool,
}

enum Step {
    More(Delta),
    Done(Delta, &'static str),
    Failed(String),
}

impl<'t> Progress<'t> {
    fn new(state: &'t AppState, prompt: &[u32], raw: bool, settings: &Settings) -> Self {
        Progress {
            reply: match raw {
                true => state.text.reply_raw(),
                false => state.text.reply_with(prompt, &settings.tools),
            },
            stops: StopStrings::new(settings.stops.clone()),
            completion_tokens: 0,
            reasoning_tokens: 0,
            one_call: settings.one_call,
            called: false,
        }
    }

    fn on(&mut self, event: Option<Event>) -> Step {
        match event {
            Some(Event::Token(id)) => {
                self.completion_tokens += 1;
                self.reasoning_tokens += usize::from(self.reply.in_reasoning());
                let mut d = match self.reply.push(id) {
                    Ok(d) => d,
                    Err(e) => return Step::Failed(e.to_string()),
                };
                let (content, hit) = self.stops.push(&d.content);
                d.content = content;
                self.called |= !d.calls.is_empty();
                if hit {
                    Step::Done(d, "stop")
                } else if self.one_call && self.called {
                    d.calls.truncate(1);
                    d.content.push_str(&self.stops.finish());
                    Step::Done(d, "tool_calls")
                } else {
                    Step::More(d)
                }
            }
            Some(Event::End(finish)) => {
                let mut d = match self.reply.finish() {
                    Ok(d) => d,
                    Err(e) => return Step::Failed(e.to_string()),
                };
                let (mut content, hit) = self.stops.push(&d.content);
                if !hit {
                    content.push_str(&self.stops.finish());
                }
                d.content = content;
                if self.one_call {
                    d.calls.truncate(1);
                }
                self.called |= !d.calls.is_empty();
                let reason = match (hit, finish) {
                    (false, Finish::Stop) if self.called => "tool_calls",
                    (true, _) | (false, Finish::Stop) => "stop",
                    (false, Finish::Length) => "length",
                };
                Step::Done(d, reason)
            }
            Some(Event::Failed(e)) => Step::Failed(e),
            None => Step::Failed("the engine stopped".into()),
        }
    }
}

/// Queue a request on the engine.
fn submit(state: &AppState, prompt: &[u32], settings: &Settings) -> Result<Running, ApiError> {
    if room(prompt.len(), state.max_len) == 0 {
        return Err(ApiError {
            code: Some("context_length_exceeded"),
            param: Some("messages"),
            ..ApiError::invalid(format!(
                "a prompt of {} tokens: this model's context holds {} positions",
                prompt.len(),
                state.max_len
            ))
        });
    }
    if state.stop.phase() >= Phase::Stopping {
        return Err(ApiError::stopping());
    }
    if let Some(c) = &settings.circle {
        if state.watch.circles(c) {
            return Err(ApiError {
                code: Some("repeated_tool_calls"),
                ..ApiError::invalid(format!(
                    "the same call ({}) was made {} times in a row with the same result: this server \
                     goes on for {} (--same-calls)",
                    c.calls,
                    c.times,
                    state.watch.limits().same_calls.unwrap_or_default()
                ))
            });
        }
    }
    debug!(
        "a prompt of {} tokens, {} at most in reply, {:?}, {} tools, streamed: {}",
        prompt.len(),
        settings.max_tokens,
        settings.sampler,
        settings.tools.len(),
        settings.stream
    );
    let rules = settings.rules(state, prompt)?;
    let (tx, rx) = unbounded_channel();
    let running = state.watch.enter(prompt.len(), rx);
    let running = running.ok_or_else(|| ApiError::busy(state.watch.limits().waiting))?;
    state
        .jobs
        .send(Job {
            prompt: prompt.to_vec(),
            max_tokens: settings.max_tokens,
            sampler: settings.sampler,
            stops: state.text.stops().to_vec(),
            rules,
            cached: running.told(),
            events: tx,
        })
        .map_err(|_| ApiError::server("the engine stopped"))?;
    Ok(running)
}

fn usage(prompt: usize, cached: usize, completion: usize) -> Value {
    json!({
        "prompt_tokens": prompt,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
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

impl Shape {
    fn object(self, chunk: bool) -> &'static str {
        match (self, chunk) {
            (Shape::Chat, false) => "chat.completion",
            (Shape::Chat, true) => "chat.completion.chunk",
            (Shape::Text, _) => "text_completion",
        }
    }

    fn prefix(self) -> &'static str {
        match self {
            Shape::Chat => "chatcmpl",
            Shape::Text => "cmpl",
        }
    }

    /// A streamed choice carrying `d` (and `role` on a chat's first chunk).
    fn delta(self, d: &Delta, role: bool, finish: Option<&str>) -> Value {
        match self {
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
                json!({"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish})
            }
            Shape::Text => {
                json!({"index": 0, "text": d.content, "logprobs": null, "finish_reason": finish})
            }
        }
    }

    /// The whole reply's choice.
    fn choice(self, d: &Delta, finish: &str) -> Value {
        match self {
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
                json!({"index": 0, "message": message, "logprobs": null, "finish_reason": finish})
            }
            Shape::Text => {
                json!({"index": 0, "text": d.content, "logprobs": null, "finish_reason": finish})
            }
        }
    }
}

/// Run a request to its end and answer with the whole reply.
async fn whole(
    state: Arc<AppState>,
    shape: Shape,
    prompt: Vec<u32>,
    raw: bool,
    settings: Settings,
) -> Result<Response, ApiError> {
    let mut rx = submit(&state, &prompt, &settings)?;
    let mut p = Progress::new(&state, &prompt, raw, &settings);
    let mut all = Delta::default();
    let finish = loop {
        let event = tokio::select! {
            e = rx.recv() => e,
            // Returning drops `rx`, which ends the engine's run.
            () = state.stop.reached(Phase::Cut) => {
                rx.end("cut");
                return Err(ApiError::stopping());
            }
        };
        match p.on(event) {
            Step::More(d) => {
                all.content.push_str(&d.content);
                all.reasoning.push_str(&d.reasoning);
                all.calls.extend(d.calls);
            }
            Step::Done(d, finish) => {
                all.content.push_str(&d.content);
                all.reasoning.push_str(&d.reasoning);
                all.calls.extend(d.calls);
                rx.end(finish);
                break finish;
            }
            Step::Failed(e) => return Err(ApiError::server(e)),
        }
    };
    let cached = rx.cached();
    // Dropping the receiver ends the engine's run where a stop string ended the reply.
    drop(rx);
    Ok(Json(json!({
        "id": response_id(shape.prefix()),
        "object": shape.object(false),
        "created": unix_now(),
        "model": state.model,
        "choices": [shape.choice(&all, finish)],
        "usage": usage(prompt.len(), cached, p.completion_tokens),
    }))
    .into_response())
}

/// Run a request, answering with its reply as server-sent events: a chunk a token's text,
/// the finish reason, the usage if asked, then `[DONE]`.
fn streamed(
    state: Arc<AppState>,
    shape: Shape,
    prompt: Vec<u32>,
    raw: bool,
    settings: Settings,
) -> Result<Response, ApiError> {
    let mut rx = submit(&state, &prompt, &settings)?;
    let (tx, events) = unbounded_channel::<Result<SseEvent, Infallible>>();
    let id = response_id(shape.prefix());
    let created = unix_now();
    tokio::spawn(async move {
        let chunk = |choices: Value, usage: Option<Value>| {
            let mut v = json!({
                "id": id,
                "object": shape.object(true),
                "created": created,
                "model": state.model,
                "choices": choices,
            });
            if let Some(u) = usage {
                v["usage"] = u;
            }
            Ok(SseEvent::default().data(v.to_string()))
        };
        let mut p = Progress::new(&state, &prompt, raw, &settings);
        if shape == Shape::Chat
            && tx
                .send(chunk(
                    json!([shape.delta(&Delta::default(), true, None)]),
                    None,
                ))
                .is_err()
        {
            return;
        }
        loop {
            // The client may leave before a token comes (in the queue, during a long prefill).
            let event = tokio::select! {
                e = rx.recv() => e,
                () = tx.closed() => return,
                () = state.stop.reached(Phase::Cut) => {
                    rx.end("cut");
                    Some(Event::Failed(STOPPING.into()))
                }
            };
            match p.on(event) {
                Step::More(d) => {
                    // The client left (checked each token: a reply's markup sends nothing):
                    // dropping `rx` ends the engine's run.
                    let sent = d.is_empty()
                        || tx
                            .send(chunk(json!([shape.delta(&d, false, None)]), None))
                            .is_ok();
                    if !sent || tx.is_closed() {
                        return;
                    }
                }
                Step::Done(d, finish) => {
                    rx.end(finish);
                    let _ = tx.send(chunk(json!([shape.delta(&d, false, Some(finish))]), None));
                    break;
                }
                Step::Failed(e) => {
                    let body = json!({"error": {"message": e, "type": "server_error",
                        "param": null, "code": null}});
                    let _ = tx.send(Ok(SseEvent::default().data(body.to_string())));
                    break;
                }
            }
        }
        let cached = rx.cached();
        drop(rx);
        if settings.include_usage {
            let _ = tx.send(chunk(
                json!([]),
                Some(usage(prompt.len(), cached, p.completion_tokens)),
            ));
        }
        let _ = tx.send(Ok(SseEvent::default().data("[DONE]")));
    });
    Ok(Sse::new(UnboundedReceiverStream::new(events))
        .keep_alive(KeepAlive::default())
        .into_response())
}

async fn chat_completions(State(state): State<Arc<AppState>>, body: Body) -> Response {
    async {
        let r: ChatRequest = parse(body)?;
        let mut settings = r.common.settings(&state, state.watch.limits().reply)?;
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
        if settings.stream {
            streamed(state, Shape::Chat, prompt, false, settings)
        } else {
            whole(state, Shape::Chat, prompt, false, settings).await
        }
    }
    .await
    .unwrap_or_else(IntoResponse::into_response)
}

async fn completions(State(state): State<Arc<AppState>>, body: Body) -> Response {
    async {
        let r: CompletionRequest = parse(body)?;
        // OpenAI's default for this endpoint.
        let settings = r.common.settings(&state, 16)?;
        if r.echo == Some(true) {
            return Err(ApiError::unsupported("echo", "echo is not served"));
        }
        if r.suffix.as_ref().is_some_and(|s| !s.is_null()) {
            return Err(ApiError::unsupported("suffix", "suffix is not served"));
        }
        if r.best_of.is_some_and(|b| b != 1) {
            return Err(ApiError::unsupported("best_of", "best_of is not served"));
        }
        let text = match &r.prompt {
            Value::String(s) => s.clone(),
            Value::Array(a) if a.len() == 1 && a[0].is_string() => {
                a[0].as_str().unwrap_or_default().to_owned()
            }
            _ => {
                return Err(ApiError::unsupported(
                    "prompt",
                    "one prompt a request, as a string",
                ))
            }
        };
        let prompt = state
            .text
            .raw_ids(&text)
            .map_err(|e| ApiError::server(e.to_string()))?;
        if settings.stream {
            streamed(state, Shape::Text, prompt, true, settings)
        } else {
            whole(state, Shape::Text, prompt, true, settings).await
        }
    }
    .await
    .unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// Routes holding the only sender of a queue, and a thread that takes a while to close its
    /// cards once the queue ends; the flag says it has.
    fn slow_to_close() -> (Router, JoinHandle<Result<(), String>>, Arc<AtomicBool>) {
        let (jobs, rx) = mpsc::channel::<()>();
        let closed = Arc::new(AtomicBool::new(false));
        let flag = closed.clone();
        let engine = std::thread::spawn(move || {
            for () in rx {}
            std::thread::sleep(Duration::from_millis(200));
            flag.store(true, Ordering::SeqCst);
            Ok(())
        });
        let routes = Router::new()
            .route("/health", get(|| async { "ok" }))
            .with_state(Arc::new(jobs));
        (routes, engine, closed)
    }

    fn stopped(at: Phase) -> Stop {
        let (end, stop) = Stop::channel();
        end.send_replace(at);
        stop
    }

    #[test]
    fn a_stopped_server_returns_once_the_cards_are_closed() {
        let (routes, engine, closed) = slow_to_close();
        serve(
            ([127, 0, 0, 1], 0).into(),
            routes,
            engine,
            stopped(Phase::Stopping),
        )
        .unwrap();
        assert!(closed.load(Ordering::SeqCst), "left before its cards");
    }

    /// The status and body of a `GET` of `path`, and when it says to come again.
    fn got(at: SocketAddr, path: &str) -> (u16, String, bool) {
        use std::io::{Read, Write};
        let mut s = std::net::TcpStream::connect(at).unwrap();
        write!(
            s,
            "GET {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n"
        )
        .unwrap();
        let mut all = String::new();
        s.read_to_string(&mut all).unwrap();
        let (head, body) = all.split_once("\r\n\r\n").unwrap();
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        (status, body.to_owned(), head.contains("retry-after"))
    }

    #[test]
    fn a_server_says_that_it_is_loading_until_it_serves() {
        let at = free_address();
        let (end, stop) = Stop::channel();
        let open = open(at, stop, "a-model").unwrap();
        let (status, body, again) = got(at, "/health");
        assert_eq!((status, again), (503, true));
        assert!(
            body.contains("loading") && body.contains("a-model"),
            "{body}"
        );
        let (status, body, again) = got(at, "/v1/models");
        assert_eq!((status, again), (503, true));
        assert!(body.contains("model_loading"), "{body}");
        let (routes, engine, closed) = slow_to_close();
        let routes = routes.route("/there", get(|| async { "served" }));
        let server = std::thread::spawn(move || open.serve(routes, engine));
        let t0 = Instant::now();
        while got(at, "/there").0 != 200 {
            assert!(t0.elapsed() < Duration::from_secs(10));
        }
        end.send_replace(Phase::Stopping);
        server.join().unwrap().unwrap();
        assert!(closed.load(Ordering::SeqCst), "left before its cards");
    }

    #[test]
    fn an_address_in_use_still_closes_the_cards() {
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (routes, engine, closed) = slow_to_close();
        let stop = Stop::never();
        let e = serve(taken.local_addr().unwrap(), routes, engine, stop).unwrap_err();
        assert!(e.contains("binding"), "{e}");
        assert!(closed.load(Ordering::SeqCst), "left before its cards");
    }

    #[test]
    fn an_engine_that_panicked_is_an_error() {
        let engine = std::thread::spawn(|| panic!("the test's own panic"));
        let bind = ([127, 0, 0, 1], 0).into();
        // Nobody stops the server: the engine's end does.
        let stop = Stop::never();
        let e = serve(bind, Router::new(), engine, stop).unwrap_err();
        assert!(e.contains("engine thread panicked"), "{e}");
    }

    #[test]
    fn a_server_ends_with_the_error_its_engine_ended_with() {
        let engine = std::thread::spawn(|| Err("the cards are lost".to_string()));
        let bind = ([127, 0, 0, 1], 0).into();
        let stop = Stop::never();
        let e = serve(bind, Router::new(), engine, stop).unwrap_err();
        assert_eq!(e, "the cards are lost");
    }

    /// An address that is free: a server says its own to nobody.
    fn free_address() -> SocketAddr {
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        free.local_addr().unwrap()
    }

    /// A client that asks for `path` at `at`, whose handler never answers, and stays until it is let go.
    fn stays(at: SocketAddr, path: &'static str) -> JoinHandle<()> {
        use std::io::{Read, Write};
        std::thread::spawn(move || loop {
            let Ok(mut s) = std::net::TcpStream::connect(at) else {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            };
            write!(s, "GET {path} HTTP/1.1\r\nhost: x\r\n\r\n").unwrap();
            // An answer is that the model is loading: the server listens before it has its routes.
            if !matches!(s.read(&mut [0]), Ok(1)) {
                return;
            }
        })
    }

    /// A reply that never ends, its client still there, does not keep a server whose engine is gone.
    #[test]
    fn a_client_that_stays_does_not_hold_a_server_whose_engine_ended() {
        let at = free_address();
        let (asked_tx, asked) = mpsc::channel::<()>();
        let engine = std::thread::spawn(move || {
            asked.recv().unwrap();
            Err("the cards are lost".to_string())
        });
        let routes = Router::new().route(
            "/health",
            get(move || {
                asked_tx.send(()).unwrap();
                std::future::pending::<&'static str>()
            }),
        );
        let client = stays(at, "/health");
        let t0 = std::time::Instant::now();
        let e = serve(at, routes, engine, Stop::never()).unwrap_err();
        assert_eq!(e, "the cards are lost");
        assert!(t0.elapsed() < LAST_WORDS + Duration::from_secs(5));
        client.join().unwrap();
    }

    /// A handler that does not see the server's end, its client still there, does not keep a server
    /// that was cut; until then it does.
    #[test]
    fn a_client_that_stays_holds_a_stopped_server_until_it_is_cut() {
        let at = free_address();
        let (asked_tx, asked) = mpsc::channel::<()>();
        let (routes, engine, closed) = slow_to_close();
        // The engine lives as long as the server's routes do.
        let held = routes.route(
            "/held",
            get(move || {
                asked_tx.send(()).unwrap();
                std::future::pending::<&'static str>()
            }),
        );
        let client = stays(at, "/held");
        let (end, stop) = Stop::channel();
        let server = std::thread::spawn(move || serve(at, held, engine, stop));
        asked.recv().unwrap();
        end.send_replace(Phase::Stopping);
        std::thread::sleep(Duration::from_millis(500));
        assert!(
            !server.is_finished(),
            "a reply under way was not let finish"
        );
        let t0 = std::time::Instant::now();
        end.send_replace(Phase::Cut);
        server.join().unwrap().unwrap();
        assert!(t0.elapsed() < LAST_WORDS + Duration::from_secs(5));
        assert!(closed.load(Ordering::SeqCst), "left before its cards");
        client.join().unwrap();
    }
}
