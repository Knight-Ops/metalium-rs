//! What a request that is refused or fails is answered with.

use axum::http::header::RETRY_AFTER;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::log::Why;

/// What sort of error it is: `type` in its body, OpenAI's names and Anthropic's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    InvalidRequest,
    NotFound,
    Authentication,
    RateLimit,
    /// OpenAI's for a fault of the server's.
    Server,
    /// Anthropic's for the same.
    Api,
    TooLarge,
    Overloaded,
}

impl Kind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Kind::InvalidRequest => "invalid_request_error",
            Kind::NotFound => "not_found_error",
            Kind::Authentication => "authentication_error",
            Kind::RateLimit => "rate_limit_error",
            Kind::Server => "server_error",
            Kind::Api => "api_error",
            Kind::TooLarge => "request_too_large",
            Kind::Overloaded => "overloaded_error",
        }
    }
}

/// Which error it is, for a program to act on: `code` in OpenAI's body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Code {
    UnsupportedParameter,
    ModelNotFound,
    UnknownUrl,
    MethodNotAllowed,
    ContextLengthExceeded,
    RepeatedToolCalls,
    RateLimitExceeded,
    ModelLoading,
    InvalidApiKey,
}

impl Code {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Code::UnsupportedParameter => "unsupported_parameter",
            Code::ModelNotFound => "model_not_found",
            Code::UnknownUrl => "unknown_url",
            Code::MethodNotAllowed => "method_not_allowed",
            Code::ContextLengthExceeded => "context_length_exceeded",
            Code::RepeatedToolCalls => "repeated_tool_calls",
            Code::RateLimitExceeded => "rate_limit_exceeded",
            Code::ModelLoading => "model_loading",
            Code::InvalidApiKey => "invalid_api_key",
        }
    }
}

/// An error's body for a client of either API, where it is not known which.
pub(crate) fn either_body(kind: Kind, code: Option<Code>, message: &str) -> Value {
    json!({"type": "error", "error": {
        "type": kind.as_str(),
        "message": message,
        "param": null,
        "code": code.map(Code::as_str),
    }})
}

/// An error's body as Anthropic's API has it.
pub(crate) fn anthropic_body(kind: Kind, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind.as_str(), "message": message}})
}

/// An OpenAI-shaped error.
#[derive(Debug)]
pub struct ApiError {
    pub(super) status: StatusCode,
    pub(super) kind: Kind,
    pub(super) code: Option<Code>,
    pub(super) param: Option<&'static str>,
    pub(super) message: String,
}

impl ApiError {
    pub(super) fn invalid(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: Kind::InvalidRequest,
            code: None,
            param: None,
            message: message.into(),
        }
    }

    pub(super) fn unsupported(param: &'static str, message: impl Into<String>) -> Self {
        ApiError {
            param: Some(param),
            code: Some(Code::UnsupportedParameter),
            ..ApiError::invalid(message)
        }
    }

    pub(super) fn server(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: Kind::Server,
            code: None,
            param: None,
            message: message.into(),
        }
    }

    /// The server is being stopped: another may be there soon.
    pub(super) fn stopping() -> Self {
        ApiError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            ..ApiError::server(STOPPING)
        }
    }

    /// What the log says of it: its code and parameter, then the message its client gets.
    pub(super) fn why(&self) -> Why {
        let (code, param) = (
            self.code.map_or(self.kind.as_str(), Code::as_str),
            self.param,
        );
        let param = param.map_or_else(String::new, |p| format!(" ({p})"));
        Why(format!("{code}{param}: {}", self.message))
    }

    /// Too many requests wait.
    pub(super) fn busy(waiting: usize) -> Self {
        ApiError {
            status: StatusCode::TOO_MANY_REQUESTS,
            kind: Kind::RateLimit,
            code: Some(Code::RateLimitExceeded),
            ..ApiError::invalid(format!(
                "{waiting} requests are waiting for this model already: try again later"
            ))
        }
    }

    /// The `error` of OpenAI's body.
    pub(super) fn body(&self) -> Value {
        json!({
            "message": self.message,
            "type": self.kind.as_str(),
            "param": self.param,
            "code": self.code.map(Code::as_str),
        })
    }
}

/// When to come again, in seconds, for a client that is refused for the moment.
pub(super) const RETRY_AFTER_SECS: &str = "10";

pub(super) const STOPPING: &str = "the server is stopping";

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let why = self.why();
        let body = json!({"error": self.body()});
        why.of(later(
            self.status,
            (self.status, Json(body)).into_response(),
        ))
    }
}

/// `r` with when to come again, where `status` says to.
pub(super) fn later(status: StatusCode, mut r: Response) -> Response {
    if status == StatusCode::TOO_MANY_REQUESTS {
        let secs = HeaderValue::from_static(RETRY_AFTER_SECS);
        r.headers_mut().insert(RETRY_AFTER, secs);
    }
    r
}
