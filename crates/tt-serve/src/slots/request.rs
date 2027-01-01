//! A request from its arrival to its end: waiting, being read ([`Prefill`]), decoding ([`Live`]).

use std::collections::HashSet;
use std::ops::Range;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

use tokio::sync::mpsc::UnboundedSender;
use tt_models::generate::{
    choose_allowed, choose_on_host, likely, penalise, Draws, GenerateError, Likely, Sampler,
};

use super::{Pick, SlotDecoder};
use crate::engine::{budget, Event, Finish, Job, OfLogits};
use crate::grammar::Rules;
use crate::text::TextError;

/// A token the reply goes on with ([`Request::vet`]).
pub(super) struct Vetted {
    pub(super) token: i32,
    /// It is not the one its decoder chose, so what that chose after it means nothing.
    pub(super) another: bool,
    likely: Option<Likely>,
}

/// A request that was not refused.
pub(super) struct Request {
    pub(super) prompt: Vec<i32>,
    sampler: Sampler,
    draws: Draws,
    /// What its decoder draws by instead ([`Self::pick`]).
    copied: Draws,
    of_logits: OfLogits,
    /// The tokens the reply holds, of a request with a penalty.
    said: HashSet<u32>,
    stops: Vec<u32>,
    /// Where the reply is in what it may say.
    rules: Option<Rules>,
    /// Tokens the reply may still take; at least 1.
    left: usize,
    pub(super) cached: Arc<AtomicUsize>,
    pub(super) events: UnboundedSender<Event>,
    /// Its place in the order of arrival.
    pub(super) order: u64,
    /// Prompt tokens it may still let others read ahead of it; `None` until one first does.
    pub(super) patience: Option<usize>,
}

impl Request {
    /// `job`, or `None` where it was refused (and told so).
    pub(super) fn new(job: Job, max_len: usize) -> Option<Request> {
        let left = match budget(&job, max_len) {
            Ok(b) => b,
            Err(why) => {
                let _ = job.events.send(Event::Failed(why.to_string()));
                return None;
            }
        };
        let seed = match job.sampler {
            Sampler::Sample { seed, .. } => seed,
            Sampler::Greedy => 0,
        };
        Some(Request {
            prompt: job.prompt.iter().map(|&t| t as i32).collect(),
            sampler: job.sampler,
            draws: Draws::new(seed),
            copied: Draws::new(seed),
            of_logits: job.of_logits,
            said: HashSet::new(),
            stops: job.stops,
            rules: job.rules,
            left,
            cached: job.cached,
            events: job.events,
            order: 0,
            patience: None,
        })
    }

    /// What its decoder chooses by: of a request with a penalty a copy of its draws, for
    /// [`Self::vet`] chooses again by its own.
    pub(super) fn pick(&mut self) -> Pick<'_> {
        if !self.penalised() {
            return (&self.sampler, &mut self.draws);
        }
        self.copied.clone_from(&self.draws);
        (&self.sampler, &mut self.copied)
    }

    fn penalised(&self) -> bool {
        self.of_logits.presence_penalty != 0.0
    }

    /// The logits after the tokens fed to `slot` at `positions`, for [`Self::vet`]: none for a request that
    /// asks nothing of them.
    pub(super) fn logits_after<D: SlotDecoder + ?Sized>(
        &self,
        decoder: &D,
        slot: usize,
        positions: Range<usize>,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let n = positions.len();
        let asked = self.penalised() || self.of_logits.logprobs.is_some();
        // A pass still under way has given no tokens.
        if !asked || n == 0 {
            return Ok(Vec::new());
        }
        let rows = decoder.logits_after(slot, positions)?;
        match rows.len() == n {
            true => Ok(rows),
            false => Err(GenerateError::Refused(format!(
                "{} rows of logits for {n} tokens",
                rows.len()
            ))),
        }
    }

    /// What the reply goes on with after the token fed at `position` in `slot`, for which `decoder` chose
    /// `token`: another where the request's penalty makes it one (`row` has the logits it is then chosen
    /// from), or where the reply may not go on with it.
    pub(super) fn vet<D: SlotDecoder + ?Sized>(
        &mut self,
        decoder: &D,
        slot: usize,
        position: usize,
        token: i32,
        row: Option<&[f32]>,
    ) -> Result<Vetted, GenerateError> {
        let failed = |e: TextError| GenerateError::Refused(e.to_string());
        let mut chosen = token;
        let mut less = row.filter(|_| self.penalised()).map(<[f32]>::to_vec);
        if let Some(row) = &mut less {
            let penalty = self.of_logits.presence_penalty;
            penalise(row, self.said.iter().copied(), penalty);
            chosen = choose_on_host(&[row], &self.sampler, self.draws.uniform()) as i32;
        }
        if let Some(rules) = &mut self.rules {
            if !rules.take(chosen as u32).map_err(failed)? {
                let mask = rules.mask().map_err(failed)?;
                let allowed = |t: usize| mask.allows(t as u32);
                let (sampler, draws) = (&self.sampler, &mut self.draws);
                chosen = match &mut less {
                    Some(row) => choose_allowed(row, &allowed, sampler, draws)?,
                    None => decoder.choose_again(slot, position, &allowed, (sampler, draws))?,
                };
                if !rules.take(chosen as u32).map_err(failed)? {
                    return Err(GenerateError::Refused(format!(
                        "token {chosen} was chosen again and is not allowed"
                    )));
                }
            }
        }
        let told = row.zip(self.of_logits.logprobs);
        Ok(Vetted {
            token: chosen,
            another: chosen != token,
            likely: told.map(|(row, most)| likely(row, chosen as u32, most)),
        })
    }

    /// Send the token chosen for it, or its end. Whether the reply goes on.
    pub(super) fn take(&mut self, vetted: Vetted) -> bool {
        let id = vetted.token as u32;
        if self.stops.contains(&id) {
            let _ = self.events.send(Event::End(Finish::Stop));
            return false;
        }
        if self.penalised() {
            self.said.insert(id);
        }
        let likely = vetted.likely.map(Event::Likely);
        let mut events = likely.into_iter().chain([Event::Token(id)]);
        if events.any(|e| self.events.send(e).is_err()) {
            return false;
        }
        self.left -= 1;
        if self.left == 0 {
            let _ = self.events.send(Event::End(Finish::Length));
        }
        self.left > 0
    }

    pub(super) fn fail(self, what: &str, e: &GenerateError) {
        let _ = self.events.send(Event::Failed(format!("{what}: {e}")));
    }

    pub(super) fn gone(&self) -> bool {
        self.events.is_closed()
    }
}

/// A request whose prompt is part-way into a staging cache.
pub(super) struct Prefill {
    pub(super) request: Request,
    /// The slot kept for it.
    pub(super) slot: usize,
    /// Prompt tokens already in the staging cache: whole chunks.
    pub(super) at: usize,
}

impl Prefill {
    /// Prompt tokens left to read.
    pub(super) fn left(&self) -> usize {
        self.request.prompt.len() - self.at
    }
}

/// A request that is decoding.
pub(super) struct Live {
    pub(super) request: Request,
    /// Its latest token, not yet fed, and the position it goes to.
    pub(super) token: i32,
    pub(super) position: usize,
}
