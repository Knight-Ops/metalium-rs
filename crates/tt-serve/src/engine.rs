//! What the server's engine is given and answers with ([`Job`], [`Event`]), and a model's traced decoder as
//! the scheduler of [`crate::slots`] drives it ([`Served`]).

use std::ops::Range;
use std::sync::atomic::AtomicUsize;
use std::sync::{mpsc, Arc};

use tokio::sync::mpsc::UnboundedSender;
use tt_models::generate::{GenerateError, Likely, Prompted, Sampler, Staging, TracedDecoder};

use crate::grammar::Rules;
use crate::slots::{self, CardsLost, IsLost, Pick, Policy, SlotDecoder};

/// Any traced decoder behind the scheduler: its one staging cache, or none and prompts read
/// [in place](SlotDecoder::in_place). One slot without a staging cache is its own.
pub struct Served<'d>(pub &'d dyn TracedDecoder);

impl Served<'_> {
    /// The staging cache, of a decoder whose slots can be copied back into it.
    fn reloading(&self) -> Option<&dyn Staging> {
        self.0.staging().filter(|s| s.reloads())
    }
}

impl SlotDecoder for Served<'_> {
    fn slots(&self) -> usize {
        self.0.slots()
    }

    fn max_len(&self) -> usize {
        self.0.max_len()
    }

    fn chunk_rows(&self) -> usize {
        self.0.chunk_rows()
    }

    fn turn_rows(&self, decoding: bool) -> usize {
        self.0.turn_rows(decoding)
    }

    fn in_place(&self) -> bool {
        self.0.staging().is_none() && self.0.slots() > 1
    }

    fn parks(&self) -> bool {
        self.reloading().is_some()
    }

    fn park(&self, _staging: usize, slot: usize, at: usize) -> Result<(), GenerateError> {
        self.0.staging().map_or(Ok(()), |s| s.park(slot, at))
    }

    fn resumes(&self, held: usize, common: usize) -> usize {
        match self.0.staging() {
            Some(s) => s.resumes(held, common),
            None => self.0.resumes(0, held, common),
        }
    }

    fn keeps_slots(&self) -> bool {
        self.reloading().is_some()
    }

    fn resumes_slot(&self, slot: usize, held: usize, common: usize) -> usize {
        self.0.resumes(slot, held, common)
    }

    fn reload(
        &self,
        slot: usize,
        held: usize,
        _staging: usize,
        at: usize,
    ) -> Result<(), GenerateError> {
        match self.reloading() {
            Some(staging) => staging.reload(slot, held, at),
            None => Err(GenerateError::Refused(
                "this model's decoder copies no slot back".into(),
            )),
        }
    }

    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.0.recalls(prompt, common)
    }

    fn recall(
        &self,
        staging: usize,
        prompt: &[i32],
        common: usize,
    ) -> Result<usize, GenerateError> {
        self.0.recall(staging, prompt, common)
    }

    fn chunk(
        &self,
        staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        self.0.read(staging, tokens, start, last, go_on)
    }

    fn commit(&self, _staging: usize, slot: usize, len: usize) -> Result<(), GenerateError> {
        self.0.staging().map_or(Ok(()), |s| s.commit(slot, len))
    }

    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        self.0.step(tokens, positions, picks)
    }

    fn logits_after(
        &self,
        slot: usize,
        positions: Range<usize>,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        self.0.logits_after(slot, positions)
    }

    fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        self.0.choose_again(slot, position, allowed, pick)
    }
}

/// Serve `jobs` on `decoder` until every sender is gone ([`slots::run`]).
pub fn run(
    decoder: &dyn TracedDecoder,
    jobs: mpsc::Receiver<Job>,
    policy: Policy,
    is_lost: IsLost<'_>,
) -> Result<(), CardsLost> {
    slots::run(&Served(decoder), jobs, policy, is_lost)
}

/// Why a reply ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// An end id: OpenAI's `stop`.
    Stop,
    /// `max_tokens`, or the cache's last position: OpenAI's `length`.
    Length,
}

/// What the engine sends about a request.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// How likely the next token was, which comes right after; of a request that
    /// [asks for it](OfLogits::logprobs).
    Likely(Likely),
    /// The next token of the reply (an end id is not sent).
    Token(u32),
    /// The reply's end.
    End(Finish),
    /// The card refused or failed the request; nothing follows.
    Failed(String),
}

/// What a request asks of the logits its tokens are chosen from. For either they are read back from the card,
/// every one of the vocabulary, so it is asked only of a decoder that
/// [gives them](SlotDecoder::logits_after).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OfLogits {
    /// Taken from the logit of each token the reply holds already: OpenAI's `presence_penalty`. 0 is none.
    pub presence_penalty: f32,
    /// Tell how likely each token was, and as many of the likeliest in its place.
    pub logprobs: Option<usize>,
}

/// One request.
pub struct Job {
    pub prompt: Vec<u32>,
    /// The most tokens the reply takes; fewer where the cache ends first.
    pub max_tokens: usize,
    pub sampler: Sampler,
    pub of_logits: OfLogits,
    /// Ids that end the reply.
    pub stops: Vec<u32>,
    /// What the reply is held to, where it has tools; of a decoder that can
    /// [choose again](SlotDecoder::choose_again).
    pub rules: Option<Rules>,
    /// Told, before the first event, how many of the prompt's tokens did not have to be read: those of an
    /// earlier one that it goes on from.
    pub cached: Arc<AtomicUsize>,
    pub events: UnboundedSender<Event>,
}

/// The tokens a reply after a prompt of `prompt` tokens can take in a cache of `max_len`
/// positions: the prompt's positions, and one for each token fed back (the last is not).
pub fn room(prompt: usize, max_len: usize) -> usize {
    (max_len + 1).saturating_sub(prompt)
}

/// Why a request is refused before it waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum Unfit {
    #[error("an empty prompt")]
    Empty,
    #[error("max_tokens is 0")]
    NoReply,
    #[error("a prompt of {prompt} tokens: the model's context holds {max_len} positions")]
    TooLong { prompt: usize, max_len: usize },
}

/// How many tokens `job`'s reply may take in a cache of `max_len` positions.
pub(crate) fn budget(job: &Job, max_len: usize) -> Result<usize, Unfit> {
    let prompt = job.prompt.len();
    match (prompt, job.max_tokens, room(prompt, max_len)) {
        (0, ..) => Err(Unfit::Empty),
        (_, 0, _) => Err(Unfit::NoReply),
        (.., 0) => Err(Unfit::TooLong { prompt, max_len }),
        (_, asked, room) => Ok(asked.min(room)),
    }
}

#[cfg(test)]
mod tests;
