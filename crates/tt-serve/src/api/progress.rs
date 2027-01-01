//! A request on its way: queued on the engine, and its reply as that gives it.

use std::collections::VecDeque;

use tokio::sync::mpsc::unbounded_channel;
use tracing::debug;
use tt_models::generate::Likely;

use super::request::Settings;
use super::{ApiError, AppState, Code};
use crate::engine::{room, Event, Finish, Job};
use crate::stop::Phase;
use crate::text::{Delta, Reply, Said, Spelled, StopStrings, Text, TextError};
use crate::watch::{FinishReason, Running};

/// A request's reply as it arrives from the engine: text by field, OpenAI's finish reason, the
/// tokens counted.
pub(super) struct Progress<'t> {
    text: &'t Text,
    reply: Reply<'t>,
    pub(super) stops: StopStrings,
    pub(super) completion_tokens: usize,
    /// Those of them that were reasoning.
    pub(super) reasoning_tokens: usize,
    one_call: bool,
    /// The reply has called a tool.
    called: bool,
    likely: Told,
}

/// How likely the content's tokens were, held until their text is given out: a stop string may cut it off,
/// and the tokens with it.
#[derive(Default)]
struct Told {
    /// The next token's.
    next: Option<Likely>,
    held: VecDeque<Said>,
    /// The content's characters so far, and those of them given out.
    written: usize,
    given: usize,
}

impl Told {
    /// The reply's latest token said `content`, or, where it is not `told`, was none of the content's.
    fn said(&mut self, text: &Text, id: u32, told: bool, content: &str) -> Result<(), TextError> {
        let offset = self.written;
        self.written += content.chars().count();
        let Some(of) = self.next.take().filter(|_| told) else {
            return Ok(());
        };
        let spelled = |id: u32, logprob: f32| {
            let (text, bytes) = text.token(id)?;
            Ok(Spelled {
                text,
                bytes,
                logprob,
            })
        };
        let top: Result<_, TextError> = of.top.iter().map(|&(id, p)| spelled(id, p)).collect();
        self.held.push_back(Said {
            token: spelled(id, of.token)?,
            offset,
            top: top?,
        });
        Ok(())
    }

    /// The tokens whose text begins in the content given out, `content` the last of it.
    fn given(&mut self, content: &str) -> Vec<Said> {
        self.given += content.chars().count();
        let n = self.held.partition_point(|s| s.offset < self.given);
        self.held.drain(..n).collect()
    }
}

pub(super) enum Step {
    More(Delta),
    Done(Delta, FinishReason),
    Failed(String),
}

impl<'t> Progress<'t> {
    pub(super) fn new(state: &'t AppState, prompt: &[u32], settings: &Settings) -> Self {
        Progress {
            reply: match settings.raw {
                true => state.text.reply_raw(),
                false => state.text.reply_with(prompt, &settings.tools),
            },
            stops: StopStrings::new(settings.stops.clone()),
            completion_tokens: 0,
            reasoning_tokens: 0,
            one_call: settings.one_call,
            called: false,
            likely: Told::default(),
            text: &state.text,
        }
    }

    pub(super) fn on(&mut self, event: Option<Event>) -> Step {
        let mut step = self.step(event);
        if let Step::More(d) | Step::Done(d, _) = &mut step {
            d.tokens = self.likely.given(&d.content);
        }
        step
    }

    fn step(&mut self, event: Option<Event>) -> Step {
        match event {
            Some(Event::Likely(of)) => {
                self.likely.next = Some(of);
                Step::More(Delta::default())
            }
            Some(Event::Token(id)) => {
                self.completion_tokens += 1;
                self.reasoning_tokens += usize::from(self.reply.in_reasoning());
                let mut d = match self.reply.push(id) {
                    Ok(d) => d,
                    Err(e) => return Step::Failed(e.to_string()),
                };
                let told = self.reply.told();
                if let Err(e) = self.likely.said(self.text, id, told, &d.content) {
                    return Step::Failed(e.to_string());
                }
                let (content, hit) = self.stops.push(&d.content);
                d.content = content;
                self.called |= !d.calls.is_empty();
                if hit {
                    Step::Done(d, FinishReason::Stop)
                } else if self.one_call && self.called {
                    d.calls.truncate(1);
                    d.content.push_str(&self.stops.finish());
                    Step::Done(d, FinishReason::ToolCalls)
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
                    (false, Finish::Stop) if self.called => FinishReason::ToolCalls,
                    (true, _) | (false, Finish::Stop) => FinishReason::Stop,
                    (false, Finish::Length) => FinishReason::Length,
                };
                Step::Done(d, reason)
            }
            Some(Event::Failed(e)) => Step::Failed(e),
            None => Step::Failed("the engine stopped".into()),
        }
    }
}

/// Queue a request on the engine.
pub(super) fn submit(
    state: &AppState,
    prompt: &[u32],
    settings: &Settings,
) -> Result<Running, ApiError> {
    if room(prompt.len(), state.max_len) == 0 {
        return Err(ApiError {
            code: Some(Code::ContextLengthExceeded),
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
                code: Some(Code::RepeatedToolCalls),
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
        "a prompt of {} tokens, {} at most in reply, {:?}, {:?}, {} tools, streamed: {}",
        prompt.len(),
        settings.max_tokens,
        settings.sampler,
        settings.of_logits,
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
            of_logits: settings.of_logits,
            stops: state.text.stops().to_vec(),
            rules,
            cached: running.told(),
            events: tx,
        })
        .map_err(|_| ApiError::server("the engine stopped"))?;
    Ok(running)
}
