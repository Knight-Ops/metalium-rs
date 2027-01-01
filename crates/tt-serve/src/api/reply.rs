//! A request run to the end of its reply, which is told whole or as server-sent events as it comes
//! ([`answer`]), in the words of its endpoint ([`Telling`]).
//!
//! The agents' protocols tell a reply as a list of parts (reasoning, text, a tool call), each opened,
//! written and closed in turn. [`Parts`] makes that list of the engine's tokens; a [`Protocol`] writes it
//! as its own events, or whole. Anthropic's Messages ([`super::messages`]) and OpenAI's Responses
//! ([`super::responses`]) are the two.

use std::convert::Infallible;
use std::sync::Arc;

use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{Map, Value};
use tokio::sync::mpsc::unbounded_channel;
use tokio_stream::wrappers::UnboundedReceiverStream;

use super::error::STOPPING;
use super::progress::{submit, Progress, Step};
use super::request::Settings;
use super::{ApiError, AppState};
use crate::engine::Event;
use crate::stop::Phase;
use crate::text::Delta;
use crate::tools::ToolCall;
use crate::watch::{Ended, FinishReason, Running};

/// One part of a reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Part {
    Reasoning(String),
    Text(String),
    Call(ToolCall),
}

/// What a token did to the list; the number is the part's place in it.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Change<'a> {
    /// A part begins, empty but for a call, which is whole.
    Open(usize, &'a Part),
    /// Text or reasoning goes on.
    More(usize, &'a Part, &'a str),
    /// The part is whole.
    Close(usize, &'a Part),
}

/// The parts of a reply so far. Only the last can be open, and a call never is.
#[derive(Default)]
pub(super) struct Parts {
    list: Vec<Part>,
    open: bool,
}

impl Parts {
    /// Add `d`, telling `tell` what changed.
    fn push(&mut self, d: Delta, tell: &mut dyn FnMut(Change<'_>)) {
        self.write(Part::Reasoning(String::new()), &d.reasoning, tell);
        self.write(Part::Text(String::new()), &d.content, tell);
        for c in d.calls {
            self.close(tell);
            self.list.push(Part::Call(c));
            let i = self.list.len() - 1;
            tell(Change::Open(i, &self.list[i]));
            tell(Change::Close(i, &self.list[i]));
        }
    }

    /// `s` at the end of the open part, where that is one of `empty`'s kind, or of a new one.
    fn write(&mut self, empty: Part, s: &str, tell: &mut dyn FnMut(Change<'_>)) {
        if s.is_empty() {
            return;
        }
        let same = |p: &Part| std::mem::discriminant(p) == std::mem::discriminant(&empty);
        if !(self.open && self.list.last().is_some_and(same)) {
            self.close(tell);
            self.list.push(empty);
            self.open = true;
            let i = self.list.len() - 1;
            tell(Change::Open(i, &self.list[i]));
        }
        let i = self.list.len() - 1;
        if let Part::Reasoning(t) | Part::Text(t) = &mut self.list[i] {
            t.push_str(s);
        }
        tell(Change::More(i, &self.list[i], s));
    }

    fn close(&mut self, tell: &mut dyn FnMut(Change<'_>)) {
        if std::mem::take(&mut self.open) {
            let i = self.list.len() - 1;
            tell(Change::Close(i, &self.list[i]));
        }
    }
}

/// How a reply ended.
pub(super) struct End {
    pub finish: FinishReason,
    /// The stop string that ended it, if one did.
    pub stop: Option<String>,
    pub used: Used,
}

/// The tokens of a request and its reply.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Used {
    pub prompt: usize,
    /// Those of the prompt that were not read again.
    pub cached: usize,
    pub completion: usize,
    /// Those of the completion that were reasoning.
    pub reasoning: usize,
}

/// An endpoint's way of telling a reply. A stream is `begin`, `more` for each piece and `end`, or `failed`;
/// a whole reply is `add` for each piece, then `whole`.
pub(super) trait Telling: Send + 'static {
    /// The events before the first token.
    fn begin(&mut self, used: Used) -> Vec<SseEvent>;
    fn more(&mut self, d: Delta) -> Vec<SseEvent>;
    /// The events of the last piece and of the reply's end.
    fn end(&mut self, d: Delta, end: End) -> Vec<SseEvent>;
    fn failed(&mut self, message: &str, used: Used) -> Vec<SseEvent>;
    /// What is sent while there is nothing to say, for a client that gives up on a silent stream: a
    /// prompt is read, or waits its turn, for minutes.
    fn idle() -> KeepAlive;

    fn add(&mut self, d: Delta);
    fn whole(&mut self, end: End) -> Value;
}

/// How a protocol tells a reply's parts: as events, in order, or whole.
pub(super) trait Protocol: Send + 'static {
    /// The events before the first token.
    fn begin(&mut self, used: Used) -> Vec<SseEvent>;
    fn change(&mut self, c: Change<'_>) -> Vec<SseEvent>;
    fn end(&mut self, parts: &[Part], end: End) -> Vec<SseEvent>;
    fn failed(&mut self, message: &str) -> Vec<SseEvent>;
    /// An event that says nothing.
    fn idle() -> SseEvent;
    fn whole(&mut self, parts: &[Part], end: End) -> Value;
}

/// A reply told as a list of parts.
pub(super) struct Listed<P> {
    protocol: P,
    parts: Parts,
}

impl<P> Listed<P> {
    pub(super) fn new(protocol: P) -> Self {
        Listed {
            protocol,
            parts: Parts::default(),
        }
    }
}

impl<P: Protocol> Telling for Listed<P> {
    fn begin(&mut self, used: Used) -> Vec<SseEvent> {
        self.protocol.begin(used)
    }

    fn more(&mut self, d: Delta) -> Vec<SseEvent> {
        let mut out = Vec::new();
        self.parts
            .push(d, &mut |c| out.extend(self.protocol.change(c)));
        out
    }

    fn end(&mut self, d: Delta, end: End) -> Vec<SseEvent> {
        let mut out = self.more(d);
        self.parts
            .close(&mut |c| out.extend(self.protocol.change(c)));
        out.extend(self.protocol.end(&self.parts.list, end));
        out
    }

    fn failed(&mut self, message: &str, _: Used) -> Vec<SseEvent> {
        self.protocol.failed(message)
    }

    fn idle() -> KeepAlive {
        KeepAlive::new().event(P::idle())
    }

    fn add(&mut self, d: Delta) {
        self.parts.push(d, &mut |_| ());
    }

    fn whole(&mut self, end: End) -> Value {
        self.protocol.whole(&self.parts.list, end)
    }
}

fn used(prompt: &[u32], rx: &Running, p: &Progress<'_>) -> Used {
    Used {
        prompt: prompt.len(),
        cached: rx.cached(),
        completion: p.completion_tokens,
        reasoning: p.reasoning_tokens,
    }
}

fn ended(prompt: &[u32], rx: &Running, p: &Progress<'_>, finish: FinishReason) -> End {
    End {
        finish,
        stop: p.stops.hit().map(str::to_owned),
        used: used(prompt, rx, p),
    }
}

/// Run a request, and answer with its reply as `told` tells it: as events if it asked for a stream.
pub(super) async fn answer<T: Telling>(
    state: Arc<AppState>,
    told: T,
    prompt: Vec<u32>,
    settings: Settings,
) -> Result<Response, ApiError> {
    let rx = submit(&state, &prompt, &settings)?;
    match settings.stream {
        true => Ok(streamed(state, rx, told, prompt, settings)),
        false => whole(&state, rx, told, &prompt, &settings).await,
    }
}

/// The whole reply, once it has ended.
async fn whole<T: Telling>(
    state: &AppState,
    mut rx: Running,
    mut told: T,
    prompt: &[u32],
    settings: &Settings,
) -> Result<Response, ApiError> {
    let mut p = Progress::new(state, prompt, settings);
    let finish = loop {
        // Returning drops `rx`, which ends the engine's run.
        let event = tokio::select! {
            e = rx.recv() => e,
            () = state.stop.reached(Phase::Cut) => {
                rx.end(Ended::Cut);
                return Err(ApiError::stopping());
            }
        };
        match p.on(event) {
            Step::More(d) => told.add(d),
            Step::Done(d, finish) => {
                told.add(d);
                break finish;
            }
            Step::Failed(e) => return Err(ApiError::server(e)),
        }
    };
    rx.end(Ended::Whole(finish));
    let end = ended(prompt, &rx, &p, finish);
    Ok(Json(told.whole(end)).into_response())
}

/// The reply as `told`'s events, while it is made.
fn streamed<T: Telling>(
    state: Arc<AppState>,
    mut rx: Running,
    mut told: T,
    prompt: Vec<u32>,
    settings: Settings,
) -> Response {
    let (tx, events) = unbounded_channel::<Result<SseEvent, Infallible>>();
    tokio::spawn(async move {
        // Whether the client is still there: dropping `rx` where it is not ends the engine's run.
        let send = |events: Vec<SseEvent>| {
            let sent = events.into_iter().all(|e| tx.send(Ok(e)).is_ok());
            sent && !tx.is_closed()
        };
        let mut p = Progress::new(&state, &prompt, &settings);
        if !send(told.begin(used(&prompt, &rx, &p))) {
            return;
        }
        let last = loop {
            // The client may leave before a token comes (in the queue, during a long prefill).
            let event = tokio::select! {
                e = rx.recv() => e,
                () = tx.closed() => return,
                () = state.stop.reached(Phase::Cut) => {
                    rx.end(Ended::Cut);
                    Some(Event::Failed(STOPPING.into()))
                }
            };
            match p.on(event) {
                Step::More(d) => {
                    if !send(told.more(d)) {
                        return;
                    }
                }
                Step::Done(d, finish) => {
                    rx.end(Ended::Whole(finish));
                    break told.end(d, ended(&prompt, &rx, &p, finish));
                }
                Step::Failed(e) => break told.failed(&e, used(&prompt, &rx, &p)),
            }
        };
        // Counted before its client knows that it has ended.
        drop(rx);
        send(last);
    });
    Sse::new(UnboundedReceiverStream::new(events))
        .keep_alive(T::idle())
        .into_response()
}

/// `texts` as one: a line each, where they do not end their own.
pub(super) fn lines(texts: impl IntoIterator<Item = String>) -> String {
    texts.into_iter().fold(String::new(), |mut all, t| {
        if !all.is_empty() && !all.ends_with('\n') && !t.is_empty() {
            all.push('\n');
        }
        all.push_str(&t);
        all
    })
}

/// What stands in a prompt for an image or a file the model cannot be shown. A client keeps such a part
/// in the conversation, so refusing it would refuse every later turn as well.
pub(super) fn not_shown(what: &str) -> String {
    format!("[{what} not shown: this model is given text only]")
}

/// Reasoning as an opaque string a client hands back unread, for one that keeps no reasoning it can
/// see. It hides nothing: it is the text in base64.
pub(super) fn sealed(reasoning: &str) -> String {
    use base64::prelude::*;
    format!("{SEAL}{}", BASE64_STANDARD.encode(reasoning))
}

const SEAL: &str = "tt1.";

/// What [`sealed`] made it of; `None` of any other string.
pub(super) fn unsealed(s: &str) -> Option<String> {
    use base64::prelude::*;
    let bytes = BASE64_STANDARD.decode(s.strip_prefix(SEAL)?).ok()?;
    String::from_utf8(bytes).ok()
}

/// The ids of a conversation's prompt, `effort` as the nearest the model has.
pub(super) fn prompt_ids(
    state: &AppState,
    messages: &[Value],
    declared: &[Value],
    effort: Option<&Value>,
) -> Result<Vec<u32>, ApiError> {
    if !declared.is_empty() && !state.text.serves_tools() {
        return Err(ApiError::unsupported(
            "tools",
            "tool calls are not served for this model",
        ));
    }
    let mut vars = Map::new();
    if let Some(e) = effort {
        state.text.set_effort(e, &mut vars);
    }
    state
        .text
        .chat_ids_with(messages, declared, &vars)
        .map_err(|e| ApiError::invalid(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delta(reasoning: &str, content: &str, call: Option<usize>) -> Delta {
        let call = call.map(|index| ToolCall {
            index,
            name: "f".into(),
            arguments: "{}".into(),
        });
        Delta {
            reasoning: reasoning.into(),
            content: content.into(),
            calls: call.into_iter().collect(),
            tokens: Vec::new(),
        }
    }

    #[test]
    fn parts_open_and_close_in_turn() {
        let mut parts = Parts::default();
        let mut told = Vec::new();
        for d in [
            delta("a", "", None),
            delta("b", "", None),
            delta("", "", None),
            delta("c", "x", None),
            delta("", "", Some(0)),
            delta("", "", Some(1)),
            delta("", "y", None),
        ] {
            parts.push(d, &mut |c| {
                told.push(match c {
                    Change::Open(i, _) => format!("{i}("),
                    Change::More(i, _, s) => format!("{i}{s}"),
                    Change::Close(i, _) => format!("{i})"),
                });
            });
        }
        parts.close(&mut |_| told.push("end".into()));
        parts.close(&mut |_| told.push("twice".into()));
        assert_eq!(
            told.join(" "),
            "0( 0a 0b 0c 0) 1( 1x 1) 2( 2) 3( 3) 4( 4y end"
        );
        assert_eq!(parts.list[0], Part::Reasoning("abc".into()));
        assert_eq!(parts.list.len(), 5);
    }

    #[test]
    fn reasoning_comes_back_out_of_its_seal() {
        for s in ["", "Think.\n\né <|im_end|>"] {
            assert_eq!(unsealed(&sealed(s)).as_deref(), Some(s));
        }
        for other in ["", "tt1.*", "EqQBCgIYAhIM"] {
            assert_eq!(unsealed(other), None, "{other}");
        }
    }

    #[test]
    fn texts_are_joined_a_line_each() {
        let of = |t: &[&str]| lines(t.iter().map(ToString::to_string));
        assert_eq!(of(&["a", "b\n", "c", ""]), "a\nb\nc");
        assert_eq!(of(&[]), "");
    }
}
