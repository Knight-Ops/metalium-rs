//! What the endpoints take in common, read and checked: a request's generation settings, its tools
//! and format, its messages.

use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::http::StatusCode;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};
use tracing::warn;
use tt_models::generate::{check_sampler, Sampler};

use super::{ApiError, AppState, Code};
use crate::engine::OfLogits;
use crate::grammar::{Choice, Rules};
use crate::stuck::Circle;
use crate::text::Suggested;

/// `stop`: a string or a list of them.
#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum StopField {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
pub(super) struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// What the endpoints take in common.
#[derive(Default, Deserialize)]
pub(super) struct Common {
    pub(super) model: String,
    #[serde(default)]
    pub(super) stream: bool,
    pub(super) stream_options: Option<StreamOptions>,
    pub(super) max_tokens: Option<usize>,
    pub(super) max_completion_tokens: Option<usize>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    /// Not OpenAI's: how many of the most likely tokens a draw is among (at most 512).
    pub(super) top_k: Option<usize>,
    pub(super) seed: Option<u64>,
    pub(super) stop: Option<StopField>,
    pub(super) n: Option<usize>,
    pub(super) logprobs: Option<Value>,
    pub(super) top_logprobs: Option<Value>,
    pub(super) presence_penalty: Option<f32>,
    pub(super) frequency_penalty: Option<f32>,
    /// Not OpenAI's, as `min_p`.
    pub(super) repetition_penalty: Option<f32>,
    pub(super) min_p: Option<f32>,
}

/// The most tokens whose log probabilities are told in the place of one.
const MOST_LOGPROBS: u64 = 20;

/// Why what needs the logits is refused.
const NO_LOGITS: &str = "this model's tokens are chosen where their logits cannot be read";

/// A request's body, or why it could not be read.
pub(super) type Body = Result<Bytes, BytesRejection>;

pub(super) fn parse<T: for<'de> Deserialize<'de>>(body: Body) -> Result<T, ApiError> {
    let body = body.map_err(|e| ApiError {
        status: e.status(),
        ..ApiError::invalid(format!("the request body: {}", e.body_text()))
    })?;
    serde_json::from_slice(&body).map_err(|e| ApiError::invalid(format!("the request body: {e}")))
}

/// A field that asks for something, or its default where the client wrote it in a shape that asks for
/// nothing: clients send what other servers ignore, and are not refused for it. A list is such a shape,
/// where serde would read an object's fields from it by their order.
pub(super) fn lenient<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(
    d: D,
) -> Result<T, D::Error> {
    let written = Value::deserialize(d)?;
    if written.is_array() {
        return Ok(T::default());
    }
    Ok(T::deserialize(written).unwrap_or_default())
}

/// A request's generation settings, checked.
pub(super) struct Settings {
    /// As OpenAI's API has it: what is not given is 1.0, or keeps every token.
    pub(super) sampler: Sampler,
    pub(super) of_logits: OfLogits,
    /// What the request says of the sampler.
    asked: Suggested,
    pub(super) max_tokens: usize,
    pub(super) stops: Vec<String>,
    pub(super) stream: bool,
    pub(super) include_usage: bool,
    /// The tools declared to the model, whose calls are read.
    pub(super) tools: Vec<Value>,
    /// Whether the reply has to call.
    pub(super) choice: Choice,
    /// The JSON schema of the reply's text.
    pub(super) format: Option<Value>,
    /// The reply ends at its first call.
    pub(super) one_call: bool,
    /// The calls the conversation ends in, made again and again.
    pub(super) circle: Option<Circle>,
    /// The prompt is no chat: the reply is text and nothing in it is read.
    pub(super) raw: bool,
}

impl Common {
    /// Chat Completions' `logprobs` and `top_logprobs`: how many of the likeliest tokens are told beside each,
    /// `None` where nothing was asked.
    pub(super) fn chat_logprobs(&self, state: &AppState) -> Result<Option<usize>, ApiError> {
        let top = self.top_logprobs.as_ref().filter(|v| !v.is_null());
        let asked = match &self.logprobs {
            None | Some(Value::Null | Value::Bool(false)) => false,
            Some(Value::Bool(true)) => true,
            Some(_) => return Err(logprobs_invalid("logprobs", "true or false")),
        };
        match (asked, top) {
            (true, None) => told(state, 0),
            (true, Some(n)) => told(state, count("top_logprobs", n)?),
            (false, Some(n)) if count("top_logprobs", n)? > 0 => Err(logprobs_invalid(
                "top_logprobs",
                "only with `logprobs` true",
            )),
            (false, _) => Ok(None),
        }
    }

    /// Completions' `logprobs`, which is the number itself.
    pub(super) fn text_logprobs(&self, state: &AppState) -> Result<Option<usize>, ApiError> {
        let none = |v: &Value| matches!(v, Value::Null | Value::Bool(false));
        if self.top_logprobs.as_ref().is_some_and(|v| !none(v)) {
            return Err(ApiError::unsupported(
                "top_logprobs",
                "top_logprobs is Chat Completions': here `logprobs` is the number",
            ));
        }
        match self.logprobs.as_ref().filter(|v| !none(v)) {
            None => Ok(None),
            Some(n) => told(state, count("logprobs", n)?),
        }
    }

    pub(super) fn settings(
        &self,
        state: &AppState,
        default_max_tokens: usize,
    ) -> Result<Settings, ApiError> {
        if self.model != state.model {
            return Err(ApiError {
                status: StatusCode::NOT_FOUND,
                code: Some(Code::ModelNotFound),
                param: Some("model"),
                ..ApiError::invalid(format!(
                    "the model `{}` is not served here; this server serves `{}`",
                    self.model, state.model
                ))
            });
        }
        if self.n.is_some_and(|n| n != 1) {
            return Err(ApiError::unsupported("n", "one choice a request (n = 1)"));
        }
        let presence_penalty = self.presence_penalty.unwrap_or(0.0);
        if !(-2.0..=2.0).contains(&presence_penalty) {
            return Err(ApiError {
                param: Some("presence_penalty"),
                ..ApiError::invalid(format!(
                    "presence_penalty of {presence_penalty}: from -2 to 2"
                ))
            });
        }
        if presence_penalty != 0.0 && !state.chooses_again {
            return Err(ApiError::unsupported("presence_penalty", NO_LOGITS));
        }
        // Clients send these at the value that changes nothing.
        for (name, value, neutral) in [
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
        let asked = Suggested {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
        };
        let seed = self.seed.unwrap_or_else(|| {
            let now = SystemTime::now().duration_since(UNIX_EPOCH);
            now.map_or(0, |d| d.as_nanos() as u64)
        });
        let sampler = sampler(asked, seed);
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
            of_logits: OfLogits {
                presence_penalty,
                logprobs: None,
            },
            asked,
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
            raw: false,
        })
    }
}

fn logprobs_invalid(param: &'static str, what: &str) -> ApiError {
    ApiError {
        param: Some(param),
        ..ApiError::invalid(format!("{param} is {what}"))
    }
}

/// `n` of the likeliest tokens, as `param` asks for them.
fn count(param: &'static str, n: &Value) -> Result<usize, ApiError> {
    let n = n.as_u64().filter(|&n| n <= MOST_LOGPROBS);
    let what = || format!("a number from 0 to {MOST_LOGPROBS}");
    n.map(|n| n as usize)
        .ok_or_else(|| logprobs_invalid(param, &what()))
}

/// That `n` are told, where the engine can.
fn told(state: &AppState, n: usize) -> Result<Option<usize>, ApiError> {
    match state.chooses_again {
        true => Ok(Some(n)),
        false => Err(ApiError::unsupported("logprobs", NO_LOGITS)),
    }
}

/// OpenAI's `tool_choice`, `None` where no tool may be called; `named` reads a function's name in it.
pub(super) fn tool_choice(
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
pub(super) fn json_format(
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
    pub(super) fn rules(
        &self,
        state: &AppState,
        prompt: &[u32],
    ) -> Result<Option<Rules>, ApiError> {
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
    pub(super) fn suggest(&mut self, state: &AppState, prompt: &[u32]) {
        let Sampler::Sample { seed, .. } = self.sampler else {
            return;
        };
        let (asked, s) = (self.asked, state.text.suggested(prompt));
        let all = Suggested {
            temperature: asked
                .temperature
                .or_else(|| s.temperature.filter(|&v| v > 0.0)),
            top_p: asked
                .top_p
                .or_else(|| s.top_p.filter(|&v| v > 0.0 && v < 1.0)),
            top_k: asked.top_k.or_else(|| s.top_k.filter(|&v| v > 0)),
        };
        self.sampler = sampler(all, seed);
    }
}

/// The sampler of these settings, as OpenAI's API has them: a temperature of 0 is greedy and none is 1,
/// and `top_p` of 1 keeps every token.
fn sampler(s: Suggested, seed: u64) -> Sampler {
    match s.temperature.unwrap_or(1.0) {
        0.0 => Sampler::Greedy,
        temperature => Sampler::Sample {
            temperature,
            top_k: s.top_k,
            top_p: s.top_p.filter(|&p| p < 1.0),
            seed,
        },
    }
}

/// Message content as a template reads it: a list of text parts joined into one string (each
/// template here takes a string); images and audio refused.
pub(super) fn normalized(messages: &[Value]) -> Result<Vec<Value>, ApiError> {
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
