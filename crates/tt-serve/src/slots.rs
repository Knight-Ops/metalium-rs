//! Continuous batching: several requests at once over a decoder with several slots
//! ([`SlotDecoder`]), each prefilled in chunks between the others' decode steps ([`run`]).
//!
//! A request waits in one queue until there is a free slot and a free staging cache, both of which
//! it takes at once. Its prompt goes into the staging cache a chunk at a time; the last chunk
//! chooses its first token, the staging cache is committed into its slot, and from then on every
//! step feeds it. Its slot is free again as soon as it ends, fails, or its client leaves (seen
//! between any two card calls).
//!
//! # Who gets the card ([`Policy`])
//!
//! One card call runs at a time, so while a prompt is prefilled the others wait. A **prefill turn**
//! is one chunk ([`SlotDecoder::turn_rows`]: more, for a decoder of one slot that asks for it), and
//! with a prompt's last chunk its commit too.
//! - **A stall is bounded:** while anyone is decoding, two prefill turns never run without a step
//!   between them. The longest gap between two of a reply's tokens is one prefill turn and one step.
//! - **Decoding gets its share:** a prefill turn that took `t` while someone was decoding is
//!   followed by steps for at least `t * share / (1 - share)`.
//! - **Prefill never starves:** those steps end at that time, give or take one step, and the next
//!   prefill turn follows. So prefill keeps at least about `1 - share` of the time, less a step a
//!   chunk; prompts in several staging caches divide it.
//! - **First come, first served:** a free slot goes to the first waiting request that has a staging
//!   cache to go to. With one staging cache that is arrival order. With several, a request can pass
//!   one ahead of it only if that one fits none of the free staging caches; the one passed is
//!   still first for the next slot once such a cache is free. Prompts in several staging caches take
//!   turns, a chunk each, so a short one is not behind the whole of a long one. A decoder that parks
//!   lets a short prompt ahead (below).
//!
//! # A short prompt goes ahead of the rest of a long one
//!
//! With one staging cache a short prompt would wait for the whole of a long one. A decoder that
//! [parks](SlotDecoder::parks) has the long one set aside, between two of its chunks, in the slot kept for
//! it, and later brought back to go on where it was. Whoever has the staging cache next is asked anew
//! before every turn, of those part-way and, where a slot is free, those waiting ([`Scheduler::choose`]):
//! - **Order of arrival is the rule.** A prompt goes ahead of an earlier one only with at most one
//!   [`SHORTER`]th as much left to read, and of several that may, the one with the least.
//! - **A long prompt is never starved:** it lets others ahead for no more tokens in all than it had to
//!   read itself when the first of them passed it.
//!
//! # What a failed card call means
//!
//! - A failed **chunk** or **commit** concerns its own request, which fails. Its slot was not live,
//!   and the next commit overwrites it whole.
//! - A failed **step** fails every live request: the step feeds them all, none got a token, and
//!   nothing says which slots' caches it wrote. Requests waiting or being prefilled go on, since a
//!   step does not touch a staging cache.
//! - Where the **device itself** is lost its error stays, and no later call can succeed: every request
//!   fails, those waiting too, and [`run`] returns the error, on which the server exits.
//!
//! # A prompt that goes on from the one before it
//!
//! A staging cache keeps what it held after its commit. The next prompt given to it starts at the last
//! chunk boundary the two prompts share, where the decoder says its caches still serve it
//! ([`SlotDecoder::resumes`]), not at 0: a conversation's next turn, or one long document asked about
//! again, reads only what is new. Every chunk before that boundary was a whole one of the same tokens
//! at the same positions, so the reply is the one the whole prompt gives. A request takes, of the staging
//! caches its size allows, one it can go on in.
//!
//! # A prompt that goes on from an earlier one
//!
//! A decoder may keep earlier prompts beside its caches ([`SlotDecoder::recalls`]), as many as it has
//! room for. A prompt that shares more with one of those than with any staging cache or slot has it put
//! back into its staging cache and goes on there, so conversations taking turns need not have a slot
//! each.
//!
//! # A prompt that goes on from a slot
//!
//! A decoder that [keeps its slots](SlotDecoder::keeps_slots) serves conversations that take turns the
//! same way. A slot's tokens, the prompt and the reply fed to it, are remembered past the reply's end. A
//! prompt that shares more with a slot than with any free staging cache has that slot copied back into
//! one ([`SlotDecoder::reload`]) and goes on there. It then takes the same slot, if that is free, so a
//! conversation keeps one; the slot of a request that goes on from none is the one unused longest. A
//! live slot can be gone on from as well: two readers of one document share its reading.
//!
//! # Prompts read into their slots
//!
//! A decoder may have no staging cache: each slot's prompts are read [in place](SlotDecoder::in_place), which
//! saves a context's memory and both copies. Each free slot then is a staging cache as above says of them, of
//! the slot of its own number: a prompt takes the one that leaves it least to read, else the one unused longest,
//! and prompts in several slots take turns.
//!
//! The reply's own positions were written by steps, not by a prompt's chunks. The two round alike but
//! not always the same, so such a reply can differ in a late token from the one the whole prompt gives.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::mpsc::UnboundedSender;
use tt_models::generate::{Draws, GenerateError, Sampler};
use tt_models::pipeline::Prompted;

use crate::engine::{budget, Event, Finish, Job};
use crate::grammar::Rules;
use crate::text::TextError;

/// How one sequence's next token is chosen: its request's sampler, and that request's own draws. A
/// decoder takes noise for a sequence from its `draws` and from nowhere else, and as much for each
/// token whatever the other slots hold. The logits it chooses from can differ in their last bits with
/// the company: a decoder may run every slot at the length the furthest one needs, whose sums are
/// grouped otherwise. So a seed gives the same reply beside the same lengths, and nearly always beside
/// any.
pub struct Pick<'a> {
    pub sampler: &'a Sampler,
    pub draws: &'a mut Draws,
}

/// A decoder of several sequences: prompts go through a staging cache into a slot, and a step feeds
/// a token to every slot at once.
pub trait SlotDecoder {
    /// Sequences a step decodes; at least 1.
    fn slots(&self) -> usize;
    /// Positions a slot holds: a prompt and its reply together fit in them.
    fn max_len(&self) -> usize;
    /// The most prompt tokens a chunk takes. Every chunk of a prompt but its last has exactly this
    /// many, so every chunk starts at a multiple of it. A decoder with smaller chunks too picks
    /// one for the tokens it is given. A last chunk must be taken wherever its *tokens* fit the
    /// staging cache, its padding included (so `max_len` is a multiple of this, or a smaller chunk
    /// fits the rest).
    fn chunk_rows(&self) -> usize;
    /// The most prompt tokens [`Self::chunk`] is given in one call, a multiple of
    /// [`Self::chunk_rows`]: one chunk, the default, lets the other requests and a client that left be
    /// seen between any two. A decoder whose chunks gain by being given together takes more, the more
    /// where no reply is `decoding` meanwhile; `usize::MAX` is the whole prompt.
    fn turn_rows(&self, decoding: bool) -> usize {
        let _ = decoding;
        self.chunk_rows()
    }
    /// Whether each slot's prompts are read into the slot's own cache: `staging` is then the slot itself
    /// wherever it is named, a slot is gone on from ([`Self::resumes_slot`]) without being copied, and
    /// [`Self::commit`] has nothing to do. A step must then write to no slot whose pick is `None`: a prompt may
    /// be part-way into it, or it holds one that a later prompt goes on from.
    fn in_place(&self) -> bool {
        false
    }
    /// Prompts that can be part-way through prefill at once; at least 1. One is enough. A second,
    /// which may be much shorter ([`Self::staging_len`]), lets a short prompt through while a long
    /// one is prefilled.
    fn stagings(&self) -> usize {
        1
    }
    /// Positions `staging` holds, for a prompt alone. At least one staging cache holds `max_len`.
    fn staging_len(&self, staging: usize) -> usize {
        let _ = staging;
        self.max_len()
    }
    /// Whether a prompt part-way into the one staging cache can be set aside in the slot kept for it
    /// ([`Self::park`]) while another is read, and brought back by [`Self::reload`]. Only of a decoder with
    /// one staging cache that [keeps its slots](Self::keeps_slots): steps pass the slot by meanwhile, as
    /// they do an idle one that holds a sequence.
    fn parks(&self) -> bool {
        false
    }
    /// The first `at` positions of `staging`, whole chunks of a prompt, into `slot`: a
    /// [commit](Self::commit) of a prompt that is not at its end.
    fn park(&self, staging: usize, slot: usize, at: usize) -> Result<(), GenerateError> {
        self.commit(staging, slot, at)
    }
    /// The position a prompt may start at in a staging cache that holds `held` tokens, the first
    /// `common` of them its own too: a multiple of [`Self::chunk_rows`], at most `common`. Every
    /// position a chunk there attends to must still be in the cache. 0, the default, is always right.
    fn resumes(&self, held: usize, common: usize) -> usize {
        let _ = (held, common);
        0
    }
    /// Whether a later prompt can go on from what a slot was left with. An idle slot that holds a
    /// sequence is then fed its dummy at the position after it, however far beyond the live ones that
    /// is; what it holds must survive that, and the step need not attend that far.
    fn keeps_slots(&self) -> bool {
        false
    }
    /// [`Self::resumes`] for a prompt that shares its first `common` tokens with the `held` of `slot`:
    /// its prompt's, then its reply's as far as steps fed it.
    fn resumes_slot(&self, slot: usize, held: usize, common: usize) -> usize {
        let _ = slot;
        self.resumes(held + 1, common)
    }
    /// Make `staging`, which has room for all of the `held` tokens of `slot`, what a prompt needs that
    /// starts at `at` ([`Self::resumes_slot`]): the reverse of [`Self::commit`]. Asked only of a decoder
    /// that [keeps its slots](Self::keeps_slots).
    fn reload(
        &self,
        slot: usize,
        held: usize,
        staging: usize,
        at: usize,
    ) -> Result<(), GenerateError> {
        Err(GenerateError::Refused(format!(
            "slot {slot}'s first {at} of {held} positions back into staging cache {staging}"
        )))
    }
    /// The furthest position, within its first `common` tokens, that `prompt` can start at by what the
    /// decoder keeps of earlier prompts beside its caches, once [`Self::recall`] has put that into a
    /// staging cache: a multiple of [`Self::chunk_rows`]. 0, the default, is nothing.
    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        let _ = (prompt, common);
        0
    }
    /// Put what is kept of `prompt` within its first `common` tokens into `staging`, in place of what
    /// that held: the position the prompt goes on from, that [`Self::recalls`] said.
    fn recall(
        &self,
        staging: usize,
        prompt: &[i32],
        common: usize,
    ) -> Result<usize, GenerateError> {
        let _ = (staging, prompt, common);
        Ok(0)
    }
    /// Write a prompt's `tokens` into `staging` from position `start` on; with `last`, they are the
    /// prompt's last, and the token after them is chosen and returned. A prompt's first chunk is at 0,
    /// whatever the staging cache held, or where [`Self::resumes`] said.
    fn chunk(
        &self,
        staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError>;
    /// [`Self::chunk`] as long as `go_on` says so, by a decoder that takes several chunks in a call
    /// ([`Self::turn_rows`]): asked between two, and once it does not, the rest are not read. What was is
    /// in the cache, as after a call of those tokens alone.
    fn chunk_while(
        &self,
        staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        let _ = go_on;
        self.chunk(staging, tokens, start, last).map(Prompted::All)
    }
    /// Copy the `len` positions prefilled into `staging` to `slot`. Nothing `slot` held before
    /// may be seen by a later step: idle slots have been written to ([`Self::step`]).
    ///
    /// With one slot, the staging cache may be the slot's own cache and this do nothing: a prompt
    /// holds its slot from its first chunk, so the slot is then never live during a chunk.
    fn commit(&self, staging: usize, slot: usize, len: usize) -> Result<(), GenerateError>;
    /// Feed `tokens[s]` at `positions[s]` to every slot `s`, and return the tokens that follow it in
    /// each, chosen by `picks[s]`, a draw a token. Where there are several (a decoder that drafts), the
    /// slot has been fed all of them but the last. Where there are none, the slot's pass is still under
    /// way (a pipeline, whose stages work on different slots at once): the next step is given the same
    /// token and position for it again, unless its request has ended. Every slot's come within
    /// [`Self::slots`] steps. A slot whose pick is `None` is idle: its
    /// cache may be written from the position given on, and what is returned for it is ignored. A step
    /// writes to no staging cache (but see [`Self::commit`] for one slot).
    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError>;
    /// Another token than the one chosen after the token `slot` was fed at `position`, by `pick` from
    /// those `allowed`: `position` is one of those of the slot's last step that gave tokens, or its
    /// prompt's last. What was chosen after it before is forgotten: the slot goes on with this one at
    /// `position + 1`. The default refuses.
    fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        let _ = (slot, position, allowed, pick);
        Err(no_second_choice())
    }
}

pub(crate) fn no_second_choice() -> GenerateError {
    GenerateError::Refused("this model's decoder cannot choose again among some tokens".into())
}

/// Where an idle slot's dummy token is written. An idle slot is retired, or reserved for a prompt
/// still in a staging cache; the commit that makes it live again overwrites it whole, so any
/// position is harmless, but where it [holds a sequence](SlotDecoder::keeps_slots) to go on from. The first is the cheapest: a decoder whose steps attend to a prefix
/// that holds the furthest position is not made to take a longer one.
const IDLE_POSITION: usize = 0;
const IDLE_TOKEN: i32 = 0;

/// How the card's time is shared between decode steps and prompt chunks while both are wanted (the
/// module's documentation says what follows from it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    decode_share: f64,
}

impl Policy {
    /// The largest share decoding may have: past it a long prompt would hardly move.
    pub const MAX_DECODE_SHARE: f64 = 0.9;

    /// Decoding's share of the time while a prompt is being prefilled, 0 to
    /// [`Self::MAX_DECODE_SHARE`]. At 0 a single step runs between two prefill turns.
    pub fn new(decode_share: f64) -> Result<Policy, String> {
        if (0.0..=Self::MAX_DECODE_SHARE).contains(&decode_share) {
            Ok(Policy { decode_share })
        } else {
            Err(format!(
                "a decode share of {decode_share}: 0 to {}",
                Self::MAX_DECODE_SHARE
            ))
        }
    }

    /// The time steps are owed after a prefill turn of `t`.
    fn owed(&self, t: Duration) -> Duration {
        t.mul_f64(self.decode_share / (1.0 - self.decode_share))
    }
}

impl Default for Policy {
    /// Half: a long prompt takes twice its time alone, and the others decode at half their speed.
    fn default() -> Self {
        Policy { decode_share: 0.5 }
    }
}

/// A request that was not refused.
struct Request {
    prompt: Vec<i32>,
    sampler: Sampler,
    draws: Draws,
    stops: Vec<u32>,
    /// Where the reply is in what it may say.
    rules: Option<Rules>,
    /// Tokens the reply may still take; at least 1.
    left: usize,
    cached: Arc<AtomicUsize>,
    events: UnboundedSender<Event>,
    /// Its place in the order of arrival.
    order: u64,
    /// Prompt tokens it may still let others read ahead of it; `None` until one first does.
    patience: Option<usize>,
}

impl Request {
    /// `job`, or `None` where it was refused (and told so).
    fn new(job: Job, max_len: usize) -> Option<Request> {
        let left = match budget(&job, max_len) {
            Ok(b) => b,
            Err(why) => {
                let _ = job.events.send(Event::Failed(why));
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
            stops: job.stops,
            rules: job.rules,
            left,
            cached: job.cached,
            events: job.events,
            order: 0,
            patience: None,
        })
    }

    fn pick(&mut self) -> Pick<'_> {
        Pick {
            sampler: &self.sampler,
            draws: &mut self.draws,
        }
    }

    /// The `token` chosen after the one fed at `position` in `slot`, or where the reply may not go on with
    /// it, another that `decoder` chooses, and that it is another.
    fn vet<D: SlotDecoder + ?Sized>(
        &mut self,
        decoder: &D,
        slot: usize,
        position: usize,
        token: i32,
    ) -> Result<(i32, bool), GenerateError> {
        let Some(rules) = &mut self.rules else {
            return Ok((token, false));
        };
        let failed = |e: TextError| GenerateError::Refused(e.to_string());
        if rules.take(token as u32).map_err(failed)? {
            return Ok((token, false));
        }
        let mask = rules.mask().map_err(failed)?;
        let pick = Pick {
            sampler: &self.sampler,
            draws: &mut self.draws,
        };
        let token = decoder.choose_again(slot, position, &|t| mask.allows(t as u32), pick)?;
        match rules.take(token as u32).map_err(failed)? {
            true => Ok((token, true)),
            false => Err(GenerateError::Refused(format!(
                "token {token} was chosen again and is not allowed"
            ))),
        }
    }

    /// Send the token chosen for it, or its end. Whether the reply goes on.
    fn take(&mut self, token: i32) -> bool {
        let id = token as u32;
        if self.stops.contains(&id) {
            let _ = self.events.send(Event::End(Finish::Stop));
            return false;
        }
        if self.events.send(Event::Token(id)).is_err() {
            return false;
        }
        self.left -= 1;
        if self.left == 0 {
            let _ = self.events.send(Event::End(Finish::Length));
        }
        self.left > 0
    }

    fn fail(self, what: &str, e: &GenerateError) {
        let _ = self.events.send(Event::Failed(format!("{what}: {e}")));
    }

    fn gone(&self) -> bool {
        self.events.is_closed()
    }
}

/// A request whose prompt is part-way into a staging cache.
struct Prefill {
    request: Request,
    /// The slot kept for it.
    slot: usize,
    /// Prompt tokens already in the staging cache: whole chunks.
    at: usize,
}

impl Prefill {
    /// Prompt tokens left to read.
    fn left(&self) -> usize {
        self.request.prompt.len() - self.at
    }
}

/// A prompt goes ahead of an earlier one with at most this part of what that one has left to read.
const SHORTER: usize = 4;

/// Who may have the staging cache next ([`Scheduler::choose`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Who {
    /// The prompt that has it.
    Reading,
    /// By place in [`Scheduler::parked`].
    Parked(usize),
    /// By place in [`Scheduler::waiting`].
    Waiting(usize),
}

/// A request that is decoding.
struct Live {
    request: Request,
    /// Its latest token, not yet fed, and the position it goes to.
    token: i32,
    position: usize,
}

/// The next card call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turn {
    Prefill { staging: usize },
    Step,
    Nothing,
}

/// Whether a card call's error means that no later one can succeed, and why.
pub type IsLost<'a> = &'a dyn Fn(&GenerateError) -> Option<String>;

struct Scheduler<'d, D: SlotDecoder + ?Sized> {
    /// What [`run`] takes.
    is_lost: IsLost<'d>,
    decoder: &'d D,
    policy: Policy,
    now: &'d dyn Fn() -> Duration,
    waiting: VecDeque<Request>,
    /// By staging cache.
    prefills: Vec<Option<Prefill>>,
    /// Prompts set aside part-way, in the slots kept for them.
    parked: Vec<Prefill>,
    /// Requests that have arrived.
    arrived: u64,
    /// The tokens each staging cache holds from position 0 on.
    held: Vec<Vec<i32>>,
    /// By slot.
    live: Vec<Option<Live>>,
    /// The tokens each slot holds from position 0 on, where the decoder keeps them.
    kept: Vec<Vec<i32>>,
    /// When each slot last took a token, in turns of the scheduler; 0 for never.
    used: Vec<u64>,
    turns: u64,
    /// The staging cache whose turn it is, or the first after it that is in use.
    next_staging: usize,
    /// Steps are owed this much time before the next prefill turn, and at least one step.
    owed: Duration,
    step_due: bool,
    /// Why no later card call can succeed.
    lost: Option<String>,
}

impl<'d, D: SlotDecoder + ?Sized> Scheduler<'d, D> {
    fn new(
        decoder: &'d D,
        policy: Policy,
        now: &'d dyn Fn() -> Duration,
        is_lost: IsLost<'d>,
    ) -> Self {
        let stagings = match decoder.in_place() {
            true => decoder.slots(),
            false => decoder.stagings(),
        };
        Scheduler {
            is_lost,
            decoder,
            policy,
            now,
            waiting: VecDeque::new(),
            prefills: (0..stagings).map(|_| None).collect(),
            parked: Vec::new(),
            arrived: 0,
            held: vec![Vec::new(); stagings],
            live: (0..decoder.slots()).map(|_| None).collect(),
            kept: vec![Vec::new(); decoder.slots()],
            used: vec![0; decoder.slots()],
            turns: 0,
            next_staging: 0,
            owed: Duration::ZERO,
            step_due: false,
            lost: None,
        }
    }

    /// A card call failed: is that the call's own failure, or the cards'?
    fn failed(&mut self, e: &GenerateError) {
        self.lost = self.lost.take().or_else(|| (self.is_lost)(e));
    }

    /// Fail every request that is left, and those in `jobs`, where the cards are lost.
    fn give_up(&mut self, why: &str, jobs: &Receiver<Job>) {
        let live = self.live.iter_mut().filter_map(Option::take);
        let prefills = self.prefills.iter_mut().filter_map(Option::take);
        let events = live
            .map(|l| l.request.events)
            .chain(prefills.map(|p| p.request.events))
            .chain(self.parked.drain(..).map(|p| p.request.events))
            .chain(self.waiting.drain(..).map(|r| r.events))
            .chain(jobs.try_iter().map(|j| j.events));
        for e in events {
            let _ = e.send(Event::Failed(format!("the cards are lost: {why}")));
        }
    }

    /// Queue `job`, or refuse it: before it takes a slot, whoever is ahead of it.
    fn arrive(&mut self, job: Job) {
        if let Some(mut request) = Request::new(job, self.decoder.max_len()) {
            request.order = self.arrived;
            self.arrived += 1;
            self.waiting.push_back(request);
        }
    }

    /// Let go of the requests whose clients have left.
    fn drop_gone(&mut self) {
        self.waiting.retain(|r| !r.gone());
        self.parked.retain(|p| !p.request.gone());
        for p in &mut self.prefills {
            p.take_if(|p| p.request.gone());
        }
        for l in &mut self.live {
            l.take_if(|l| l.request.gone());
        }
    }

    fn is_free(&self, slot: usize) -> bool {
        let mut prefills = self.prefills.iter().flatten().chain(&self.parked);
        self.live[slot].is_none() && prefills.all(|p| p.slot != slot)
    }

    /// The free slot unused longest.
    fn free_slot(&self) -> Option<usize> {
        let free = (0..self.live.len()).filter(|&s| self.is_free(s));
        free.min_by_key(|&s| self.used[s])
    }

    /// Where `prompt` may start in a cache that holds `held`, a staging cache or `slot`. At least its
    /// last token is left to read: the reply's first is chosen after it.
    fn start(&self, held: &[i32], slot: Option<usize>, prompt: &[i32]) -> usize {
        let common = prompt.iter().zip(held).take_while(|(a, b)| a == b).count();
        let common = common.min(prompt.len() - 1);
        let at = match slot {
            None => self.decoder.resumes(held.len(), common),
            Some(slot) => self.decoder.resumes_slot(slot, held.len(), common),
        };
        assert!(
            at <= common && at % self.decoder.chunk_rows() == 0,
            "a prompt sharing {common} tokens resumed at {at}"
        );
        at
    }

    /// Give waiting requests, in order, the free slots and staging caches: each the staging cache it
    /// has least left to read in, of those the smallest that holds its prompt; and what a slot holds
    /// copied there, where that leaves it less.
    fn admit(&mut self) {
        if self.decoder.in_place() {
            return self.admit_in_place();
        }
        if self.decoder.parks() {
            return self.admit_shorter_first();
        }
        let mut i = 0;
        while i < self.waiting.len() {
            let Some(slot) = self.free_slot() else {
                return;
            };
            let prompt = &self.waiting[i].prompt;
            let n = prompt.len();
            let free = (0..self.prefills.len()).filter(|&s| self.prefills[s].is_none());
            let Some((at, staging)) = free
                .filter(|&s| self.decoder.staging_len(s) >= n)
                .map(|s| (self.start(&self.held[s], None, prompt), s))
                .min_by_key(|&(at, s)| (n - at, self.decoder.staging_len(s)))
            else {
                i += 1;
                continue;
            };
            self.begin(i, staging, slot, at);
        }
    }

    /// The slot that leaves `prompt` least to read in `staging`, where that is less than from `at` on: where
    /// it starts there, whether the slot is free, and which.
    fn best_slot(&self, prompt: &[i32], staging: usize, at: usize) -> Option<(usize, bool, usize)> {
        let room = self.decoder.staging_len(staging);
        (0..self.kept.len())
            .filter(|&s| self.kept[s].len() <= room)
            .map(|s| {
                let there = self.start(&self.kept[s], Some(s), prompt);
                (there, self.is_free(s), s)
            })
            .max_by_key(|&(at, free, s)| (at, free, std::cmp::Reverse(s)))
            .filter(|&(there, ..)| there > at)
    }

    /// The `i`th waiting prompt given `staging`, where it can start at `at`, and `slot`, or the one it goes
    /// on from.
    fn begin(&mut self, i: usize, staging: usize, mut slot: usize, mut at: usize) {
        if let Some((there, free, from)) = self.best_slot(&self.waiting[i].prompt, staging, at) {
            at = if self.reload(from, staging, there) {
                there
            } else {
                0
            };
            if free {
                slot = from;
            }
        }
        let prompt = &self.waiting[i].prompt;
        if self.decoder.recalls(prompt, prompt.len() - 1) > at {
            at = self.recall(staging, i);
        }
        let request = self.waiting.remove(i).expect("i is in the queue");
        request.cached.store(at, Ordering::Relaxed);
        self.prefills[staging] = Some(Prefill { request, slot, at });
    }

    /// Who has the one staging cache next, those it goes ahead of charged for it. Everyone it could be,
    /// with what is left to read; a prompt being read goes on unless another may go ahead of it.
    fn choose(&mut self) -> Option<Who> {
        let mut all: Vec<(Who, u64, usize)> = Vec::new();
        let reading = self.prefills[0].as_ref();
        all.extend(reading.map(|p| (Who::Reading, p.request.order, p.left())));
        let parked = self.parked.iter().enumerate();
        all.extend(parked.map(|(i, p)| (Who::Parked(i), p.request.order, p.left())));
        if self.free_slot().is_some() {
            for (i, r) in self.waiting.iter().enumerate() {
                let at = self.start(&self.held[0], None, &r.prompt);
                let from = self.best_slot(&r.prompt, 0, at).map_or(at, |f| f.0);
                let at = from.max(self.decoder.recalls(&r.prompt, r.prompt.len() - 1));
                all.push((Who::Waiting(i), r.order, r.prompt.len() - at));
            }
        }
        // Whom each would go ahead of: the one being read, and those here before it.
        let passes = |c: &(Who, u64, usize), o: &(Who, u64, usize)| {
            c.0 != o.0 && (o.0 == Who::Reading || (c.0 != Who::Reading && o.1 < c.1))
        };
        let may = |s: &Self, c: &(Who, u64, usize)| {
            all.iter().filter(|o| passes(c, o)).all(|o| {
                let patience = s.request(o.0).patience.unwrap_or(o.2);
                c.2 * SHORTER <= o.2 && c.2 <= patience
            })
        };
        let next = all.iter().filter(|c| may(self, c));
        let next = *next.min_by_key(|c| (c.2, c.1))?;
        for o in all.iter().filter(|o| passes(&next, o)) {
            let patience = &mut self.request_mut(o.0).patience;
            *patience = Some(patience.unwrap_or(o.2) - next.2);
        }
        Some(next.0)
    }

    fn request(&self, who: Who) -> &Request {
        match who {
            Who::Reading => &self.prefills[0].as_ref().expect("one is read").request,
            Who::Parked(i) => &self.parked[i].request,
            Who::Waiting(i) => &self.waiting[i],
        }
    }

    fn request_mut(&mut self, who: Who) -> &mut Request {
        match who {
            Who::Reading => &mut self.prefills[0].as_mut().expect("one is read").request,
            Who::Parked(i) => &mut self.parked[i].request,
            Who::Waiting(i) => &mut self.waiting[i],
        }
    }

    /// [`Self::admit`] for a decoder that [parks](SlotDecoder::parks): the staging cache to whom
    /// [`Self::choose`] says, the prompt in it set aside first.
    fn admit_shorter_first(&mut self) {
        let next = match self.choose() {
            None | Some(Who::Reading) => return,
            Some(next) => next,
        };
        if let Some(p) = self.prefills[0].take() {
            self.park(p);
        }
        match next {
            Who::Reading => unreachable!("returned above"),
            Who::Parked(i) => {
                // Those parked since are behind it.
                let mut p = self.parked.remove(i);
                // A failed step says nothing of what its slot holds.
                let there = self.kept[p.slot].len() >= p.at;
                if p.at > 0 && !(there && self.reload(p.slot, 0, p.at)) {
                    p.at = 0;
                }
                self.prefills[0] = Some(p);
            }
            Who::Waiting(i) => {
                let slot = self.free_slot().expect("one is free");
                let at = self.start(&self.held[0], None, &self.waiting[i].prompt);
                self.begin(i, 0, slot, at);
            }
        }
    }

    /// The prompt taken out of the staging cache set aside in its slot.
    fn park(&mut self, p: Prefill) {
        let t0 = (self.now)();
        if p.at > 0 {
            self.kept[p.slot].clear();
            if let Err(e) = self.decoder.park(0, p.slot, p.at) {
                p.request.fail("setting the prompt aside", &e);
                return self.failed(&e);
            }
            self.kept[p.slot].extend(&p.request.prompt[..p.at]);
        }
        self.parked.push(p);
        if self.decoding() {
            self.owed += self.policy.owed((self.now)().saturating_sub(t0));
        }
    }

    /// [`Self::admit`] where a prompt is read into its slot: the free one that leaves it least to read, of
    /// those alike the one unused longest.
    fn admit_in_place(&mut self) {
        while let Some(request) = self.waiting.front() {
            let prompt = &request.prompt;
            let free = (0..self.live.len()).filter(|&s| self.is_free(s));
            let Some((mut at, mut slot)) = free
                .map(|s| (self.start(&self.held[s], Some(s), prompt), s))
                .max_by_key(|&(at, s)| (at, std::cmp::Reverse((self.used[s], s))))
            else {
                return;
            };
            if self.decoder.recalls(prompt, prompt.len() - 1) > at {
                slot = self.free_slot().expect("one is free");
                at = self.recall(slot, 0);
            }
            let request = self.waiting.pop_front().expect("one is waiting");
            request.cached.store(at, Ordering::Relaxed);
            self.prefills[slot] = Some(Prefill { request, slot, at });
        }
    }

    /// `slot`'s sequence copied into `staging` for a prompt that starts at `at`. False where that
    /// failed: the staging cache then holds nothing known.
    fn reload(&mut self, slot: usize, staging: usize, at: usize) -> bool {
        let t0 = (self.now)();
        // Past `at` nothing says that the staging cache holds what the slot does; the one token more
        // says that it was written past it.
        let kept = &self.kept[slot];
        let held = kept[..kept.len().min(at + 1)].to_vec();
        self.held[staging].clear();
        match self.decoder.reload(slot, kept.len(), staging, at) {
            Ok(()) => self.held[staging] = held,
            // The prompt can still be read whole.
            Err(e) => {
                tracing::warn!("slot {slot} not gone on from: {e}");
                self.failed(&e);
            }
        }
        if self.decoding() {
            self.owed += self.policy.owed((self.now)().saturating_sub(t0));
        }
        !self.held[staging].is_empty()
    }

    /// What the decoder keeps of the `i`th waiting prompt put into `staging`: where it starts, 0 where
    /// that failed, the staging cache then holding nothing known.
    fn recall(&mut self, staging: usize, i: usize) -> usize {
        let t0 = (self.now)();
        let prompt = &self.waiting[i].prompt;
        self.held[staging].clear();
        let at = match self.decoder.recall(staging, prompt, prompt.len() - 1) {
            Ok(at) => at,
            // The prompt can still be read whole.
            Err(e) => {
                tracing::warn!("an earlier prompt not gone on from: {e}");
                self.failed(&e);
                0
            }
        };
        self.held[staging].extend(&self.waiting[i].prompt[..at]);
        if self.decoding() {
            self.owed += self.policy.owed((self.now)().saturating_sub(t0));
        }
        at
    }

    fn decoding(&self) -> bool {
        self.live.iter().any(Option::is_some)
    }

    fn turn(&self) -> Turn {
        let n = self.prefills.len();
        let staging = (0..n)
            .map(|i| (self.next_staging + i) % n)
            .find(|&s| self.prefills[s].is_some());
        match staging {
            None if self.decoding() => Turn::Step,
            None => Turn::Nothing,
            Some(_) if self.decoding() && (self.step_due || !self.owed.is_zero()) => Turn::Step,
            Some(staging) => Turn::Prefill { staging },
        }
    }

    /// The next chunk of the prompt in `staging`, and at its end its first token and its commit.
    fn prefill(&mut self, staging: usize) {
        let waited = self.decoding();
        let t0 = (self.now)();
        self.next_staging = (staging + 1) % self.prefills.len();
        if let Some(p) = self.prefills[staging].take() {
            self.prefill_chunk(staging, p);
        }
        if waited {
            self.owed += self.policy.owed((self.now)().saturating_sub(t0));
        }
        self.step_due = true;
    }

    fn prefill_chunk(&mut self, staging: usize, mut p: Prefill) {
        let n = p.request.prompt.len();
        let end = n.min(p.at.saturating_add(self.decoder.turn_rows(self.decoding())));
        let tokens = p.request.prompt[p.at..end].to_vec();
        let client = p.request.events.clone();
        let last = (end == n).then(|| p.request.pick());
        let is_last = last.is_some();
        // What the cache holds past `p.at` is this prompt's from here on, once the chunk is written.
        self.held[staging].truncate(p.at);
        let go_on = || !client.is_closed();
        let read = self
            .decoder
            .chunk_while(staging, &tokens, p.at, last, &go_on);
        let first = match read {
            Ok(Prompted::All(t)) => t,
            // Nobody waits for the rest, but the next may go on from what was read.
            Ok(Prompted::Part(n)) => return self.held[staging].extend(&tokens[..n]),
            Err(e) => {
                // Nothing says what a failed chunk wrote.
                self.held[staging].clear();
                p.request.fail("prefilling the prompt", &e);
                return self.failed(&e);
            }
        };
        self.held[staging].extend(&tokens);
        if !is_last {
            p.at = end;
            self.prefills[staging] = Some(p);
            return;
        }
        let Some(token) = first else {
            let e = GenerateError::Refused("a prompt's last chunk chose no token".into());
            return p.request.fail("prefilling the prompt", &e);
        };
        let token = match p.request.vet(self.decoder, p.slot, n - 1, token) {
            Ok((token, _)) => token,
            Err(e) => {
                p.request.fail("choosing the reply's first token", &e);
                return self.failed(&e);
            }
        };
        // The first token goes out before the commit, which a reply of one token does not need.
        if !p.request.take(token) || p.request.gone() {
            return;
        }
        // Its prompt is the last read of those the slots hold.
        self.used[p.slot] = self.turns;
        self.kept[p.slot].clear();
        if let Err(e) = self.decoder.commit(staging, p.slot, n) {
            p.request.fail("moving the prompt into its slot", &e);
            return self.failed(&e);
        }
        if self.decoder.keeps_slots() && n < self.decoder.max_len() {
            self.kept[p.slot].clone_from(&p.request.prompt);
        }
        self.live[p.slot] = Some(Live {
            request: p.request,
            token,
            position: n,
        });
    }

    /// The reply of `l`, in `slot`, gone on with by the tokens `next` that a step chose. One that ends
    /// here leaves its slot, and what was chosen after its end.
    fn went(&mut self, slot: usize, mut l: Live, next: &[i32]) -> Option<Live> {
        for &token in next {
            let (token, another) = match l.request.vet(self.decoder, slot, l.position, token) {
                Ok(t) => t,
                Err(e) => {
                    l.request
                        .fail("choosing a token the reply may go on with", &e);
                    self.failed(&e);
                    return None;
                }
            };
            l.token = token;
            l.position += 1;
            if !l.request.take(token) {
                return None;
            }
            if another {
                // The rest was chosen after the token that this one is instead of.
                self.kept[slot].truncate(l.position);
                break;
            }
        }
        Some(l)
    }

    /// One step of every live request: a token, as many as the decoder drafted right, or none yet.
    fn step(&mut self) {
        let t0 = (self.now)();
        let n = self.live.len();
        let (mut tokens, mut positions) = (vec![IDLE_TOKEN; n], vec![IDLE_POSITION; n]);
        for (s, l) in self.live.iter().enumerate() {
            match l {
                Some(l) => (tokens[s], positions[s]) = (l.token, l.position),
                None if !self.kept[s].is_empty() => positions[s] = self.kept[s].len(),
                None => {}
            }
        }
        let mut picks: Vec<Option<Pick<'_>>> = self
            .live
            .iter_mut()
            .map(|l| l.as_mut().map(|l| l.request.pick()))
            .collect();
        let next = self.decoder.step(&tokens, &positions, &mut picks);
        drop(picks);
        let next = next.and_then(|v| match v.len() {
            got if got == n => Ok(v),
            got => Err(GenerateError::Refused(format!(
                "a step of {n} slots gave {got} slots' tokens"
            ))),
        });
        self.turns += 1;
        for s in (0..n).filter(|&s| self.live[s].is_some()) {
            self.used[s] = self.turns;
            match &next {
                Ok(next) if next[s].is_empty() => {}
                Ok(next) if self.decoder.keeps_slots() => {
                    self.kept[s].push(tokens[s]);
                    // Those after the reply's end too: they were fed.
                    self.kept[s].extend(&next[s][..next[s].len() - 1]);
                }
                Ok(_) => self.kept[s].clear(),
                // Nothing says what a failed step wrote.
                Err(_) => {
                    self.kept[s].clear();
                    if self.decoder.in_place() {
                        self.held[s].clear();
                    }
                }
            }
            // A full slot has no position after its sequence for a dummy, nor room to go on in.
            if self.kept[s].len() >= self.decoder.max_len() {
                self.kept[s].clear();
            }
        }
        match next {
            Ok(next) => {
                for (s, next) in next.into_iter().enumerate() {
                    if let Some(l) = self.live[s].take() {
                        self.live[s] = self.went(s, l, &next);
                    }
                }
            }
            Err(e) => {
                // It writes to idle slots too, but where prompts are read into them.
                if !self.decoder.in_place() {
                    self.kept.iter_mut().for_each(Vec::clear);
                }
                for l in self.live.iter_mut().filter_map(Option::take) {
                    l.request
                        .fail("a decode step failed for every reply in it", &e);
                }
                self.failed(&e);
            }
        }
        self.step_due = false;
        self.owed = self.owed.saturating_sub((self.now)().saturating_sub(t0));
    }
}

/// Serve `jobs` on `decoder`, up to [`SlotDecoder::slots`] at once, until every sender is gone and
/// every request has ended.
///
/// After a failed card call `is_lost` says whether, and why, no later one can succeed. Then every
/// request fails, those waiting too, and that is the error: only a new process can serve again.
pub fn run<D: SlotDecoder + ?Sized>(
    decoder: &D,
    jobs: Receiver<Job>,
    policy: Policy,
    is_lost: IsLost<'_>,
) -> Result<(), String> {
    let t0 = Instant::now();
    run_by(decoder, jobs, policy, &|| t0.elapsed(), is_lost)
}

/// [`run`] by the clock `now`.
fn run_by<D: SlotDecoder + ?Sized>(
    decoder: &D,
    jobs: Receiver<Job>,
    policy: Policy,
    now: &dyn Fn() -> Duration,
    is_lost: IsLost<'_>,
) -> Result<(), String> {
    let max_len = decoder.max_len();
    assert!(
        decoder.slots() > 0
            && decoder.chunk_rows() > 0
            && (decoder.in_place()
                || (0..decoder.stagings()).any(|s| decoder.staging_len(s) >= max_len)),
        "a decoder has a slot, a chunk size and a staging cache of its {max_len} positions"
    );
    assert!(
        !decoder.parks()
            || (decoder.keeps_slots() && decoder.stagings() == 1 && !decoder.in_place()),
        "a decoder that parks has one staging cache and keeps its slots"
    );
    let mut s = Scheduler::new(decoder, policy, now, is_lost);
    loop {
        // What has arrived, between any two card calls.
        let open = loop {
            match jobs.try_recv() {
                Ok(job) => s.arrive(job),
                Err(TryRecvError::Empty) => break true,
                Err(TryRecvError::Disconnected) => break false,
            }
        };
        s.drop_gone();
        if s.lost.is_none() {
            s.admit();
        }
        if let Some(why) = s.lost.take() {
            s.give_up(&why, &jobs);
            return Err(why);
        }
        if !s.decoding() {
            // Nobody is left to owe steps to.
            (s.owed, s.step_due) = (Duration::ZERO, false);
        }
        match s.turn() {
            Turn::Prefill { staging } => s.prefill(staging),
            Turn::Step => s.step(),
            // Nothing is running, so nothing can be waiting either: every slot and staging cache
            // is free, and a request that fits none of them was refused.
            Turn::Nothing if open => match jobs.recv() {
                Ok(job) => s.arrive(job),
                Err(_) => return Ok(()),
            },
            Turn::Nothing => return Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
