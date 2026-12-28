//! A layer pipeline over several cards (`docs/guide/multi-card.md`): which chunk of a prompt each
//! card works on, slot by slot ([`Schedule`], which knows nothing of the model), and a decoder in
//! stages run that way ([`TracedPipeline`]).
//!
//! A model is a list of **stages**, each a run of layers on one card, and a chunk goes through them
//! in order. A looped model names a stage once a pass. In a slot each card runs one stage of one
//! chunk; between slots a stage's results cross to the next stage where that is on another card.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_tt::mesh_group::{run_groups, run_slot, send_into, GroupSlot, Slot};
use burn_tt::snapshot::Point;
use burn_tt::GenericTraceRun;
use burn_tt::{InputPayload, OutputPayload, Tt, TtDevice, TtTensor};

use crate::generate::{
    cache_over, check_request, check_sampler, choose_among, choose_on_host, chunk_inputs,
    clear_unprotected_programs, float, float_input, greedy, host_rows, ids, index, input, keeps,
    logits, noted, padded, schedule_from, sequence, snapshot_point, token, try_read, CatchUp,
    Choices, Chunk, Draws, FixedShapeCache, FixedShapeDecoder, GenerateError, Generation, Kept,
    Key, SampledChoices, Sampler, Shapes, Tokens, TracedBackend,
};
use crate::parallel::{with_reuse_on, StateTraces};
use crate::saved::{self, PageShapes, Saved};
use crate::speculative::{accept, Rounds};

/// One stage of one chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Visit {
    pub chunk: usize,
    pub stage: usize,
}

/// What each card runs, slot by slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// The card of each stage; for stages in shards, the cards that hold them, as one.
    pub cards: Vec<usize>,
    /// By slot, then by card.
    pub slots: Vec<Vec<Option<Visit>>>,
}

/// Why a [`Schedule`] would compute something else ([`Schedule::check`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// A visit is on another card than its stage's layers.
    WrongCard(Visit),
    /// A visit is missing, or there twice.
    NotOnce(Visit),
    /// A visit runs no later than the stage before it of the same chunk.
    BeforeItsInput(Visit),
    /// A visit runs no later than the previous chunk's visit of the same stage, whose keys, values
    /// and recurrent states it reads.
    BeforeItsState(Visit),
    /// The results a visit reads were overwritten by the next chunk's before it ran.
    InputOverwritten(Visit),
}

impl Schedule {
    /// The shortest schedule of `chunks` chunks over stages on `cards` (numbered from 0) in which
    /// every chunk starts the same number of slots after the one before, as many as the busiest card
    /// has stages: after the first chunks that card never waits.
    pub fn new(cards: &[usize], chunks: usize) -> Schedule {
        assert!(!cards.is_empty(), "a schedule of no stages");
        let width = width(cards);
        let period = (0..width)
            .map(|c| cards.iter().filter(|&&x| x == c).count())
            .max()
            .unwrap_or(0);
        let mut offsets = Vec::with_capacity(cards.len());
        let last = (cards.len() - 1..)
            .find(|&last| place(cards, period, last, &mut offsets))
            .expect("a slot of each period is free for every stage");
        let mut slots = vec![vec![None; width]; (chunks.max(1) - 1) * period + last + 1];
        for chunk in 0..chunks {
            for (stage, (&at, &card)) in offsets.iter().zip(cards).enumerate() {
                slots[chunk * period + at][card] = Some(Visit { chunk, stage });
            }
        }
        Schedule {
            cards: cards.to_vec(),
            slots,
        }
    }

    /// The chunks begun before slot `slot`: where no more are begun, the last of them still goes through
    /// every stage, and all stages end after the same one.
    fn begun(&self, slot: usize) -> usize {
        let visits = self.slots[..slot].iter().flatten().flatten();
        visits.map(|v| v.chunk + 1).max().unwrap_or(0)
    }

    /// `chunks` chunks each through every stage before the next begins: nothing overlaps. What a gate
    /// holds [`Schedule::new`]'s results to; a prompt is never run so.
    #[doc(hidden)]
    pub fn one_at_a_time(cards: &[usize], chunks: usize) -> Schedule {
        let visits =
            (0..chunks).flat_map(|chunk| (0..cards.len()).map(move |stage| (chunk, stage)));
        let slots = visits.map(|(chunk, stage)| {
            let mut slot = vec![None; width(cards)];
            slot[cards[stage]] = Some(Visit { chunk, stage });
            slot
        });
        Schedule {
            cards: cards.to_vec(),
            slots: slots.collect(),
        }
    }

    /// The slot of each visit, by chunk then stage; `None` for one that is not there exactly once.
    fn at(&self, chunks: usize) -> Vec<Vec<Option<usize>>> {
        let mut at = vec![vec![None; self.cards.len()]; chunks];
        let mut twice = Vec::new();
        for (k, slot) in self.slots.iter().enumerate() {
            for v in slot.iter().flatten() {
                match &mut at[v.chunk][v.stage] {
                    Some(_) => twice.push(*v),
                    empty => *empty = Some(k),
                }
            }
        }
        for v in twice {
            at[v.chunk][v.stage] = None;
        }
        at
    }

    /// Whether running the slots in order computes what `chunks` chunks through every stage in turn
    /// compute. Each stage has one set of input buffers, written as soon as the stage before it is
    /// done.
    pub fn check(&self, chunks: usize) -> Result<(), Fault> {
        for slot in &self.slots {
            for (card, v) in slot.iter().enumerate() {
                if let Some(v) = v.filter(|v| self.cards[v.stage] != card) {
                    return Err(Fault::WrongCard(v));
                }
            }
        }
        let at = self.at(chunks);
        let slot = |chunk: usize, stage: usize| {
            at[chunk][stage].ok_or(Fault::NotOnce(Visit { chunk, stage }))
        };
        for chunk in 0..chunks {
            for stage in 0..self.cards.len() {
                let v = Visit { chunk, stage };
                let k = slot(chunk, stage)?;
                if stage > 0 && slot(chunk, stage - 1)? >= k {
                    return Err(Fault::BeforeItsInput(v));
                }
                if chunk > 0 && slot(chunk - 1, stage)? >= k {
                    return Err(Fault::BeforeItsState(v));
                }
                // The next chunk's stage before this one writes this one's inputs when it ends, so
                // it may share this visit's slot and not come before it.
                if stage > 0 && chunk + 1 < chunks && slot(chunk + 1, stage - 1)? < k {
                    return Err(Fault::InputOverwritten(v));
                }
            }
        }
        Ok(())
    }
}

/// How many cards stages on `cards` are on.
fn width(cards: &[usize]) -> usize {
    cards.iter().max().map_or(0, |c| c + 1)
}

/// Slots for the stages of one chunk, ascending from 0 to `last`, no two on one card in the same slot
/// of a `period`, and no stage more than a period after the one before (whose next results would
/// overwrite what it reads). The earliest such slots, into `offsets`; `false` if there are none.
fn place(cards: &[usize], period: usize, last: usize, offsets: &mut Vec<usize>) -> bool {
    let s = offsets.len();
    if s == cards.len() {
        return offsets.last() == Some(&last);
    }
    let (from, to) = match offsets.last() {
        None => (0, 0),
        Some(&before) => (before + 1, (before + period).min(last)),
    };
    for at in from..=to {
        let taken = offsets
            .iter()
            .zip(cards)
            .any(|(&o, &c)| c == cards[s] && o % period == at % period);
        if taken {
            continue;
        }
        offsets.push(at);
        if place(cards, period, last, offsets) {
            return true;
        }
        offsets.pop();
    }
    false
}

/// What a stage's pass starts from.
#[derive(Clone, Debug)]
pub enum Enter<B: Backend> {
    /// The tokens' ids `[1, t]`: the first stage.
    Tokens(Tensor<B, 2, Int>),
    /// What the stage before left, `[t, width]` F32 ([`StagedDecoder::width`]).
    Streams(Tensor<B, 2>),
}

/// A run of a decoder's layers, with the cache of those layers alone. Its passes are
/// [`FixedShapeDecoder`]'s, from [`Enter`] to the logits `[1, vocab]`, or before the last stage to
/// the streams `[t, width]` the next one enters with.
pub trait StagedDecoder<B: Backend>: FixedShapeDecoder<B> {
    /// Whether the model's first layers and its last are here.
    fn ends(&self) -> [bool; 2];

    /// The values a token carries from one stage to the next.
    fn width(&self) -> usize;

    /// [`FixedShapeDecoder::chunk_with`] of these layers.
    fn chunk_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// [`FixedShapeDecoder::step_with`] of these layers.
    fn step_from(
        &self,
        enter: Enter<B>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// How many tokens the last stage guesses ([`Self::guess`]) for a round of
    /// [`FixedShapeDecoder::held_rows`], one fewer; 0: it guesses none.
    fn guesses(&self) -> usize {
        0
    }

    /// [`Self::chunk_from`] of the last stage where it guesses, with the token after each row (`next`,
    /// `[1, t]`) and its start and last row together.
    fn chunk_before(
        &self,
        enter: Enter<B>,
        [start, last]: [Tensor<B, 1, Int>; 2],
        next: Tensor<B, 2, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let _ = (enter, start, last, next, rows, len, cache);
        unreachable!("{} guesses nothing", std::any::type_name::<Self>())
    }

    /// [`FixedShapeDecoder::round_with`] of these layers.
    fn round_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let _ = (enter, start, kept, rows, len, cache);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }

    /// [`Self::guesses`] tokens (`[1, 1]` each) after `chosen[last]`, and the new state. `chosen`
    /// (`[1, held_rows]`) are the tokens after each row of the last pass (a round's rows; a chunk's
    /// last token or a step's first), whose first row was at position `start`; those past `last` are
    /// anything.
    fn guess(
        &self,
        chosen: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 4>>) {
        let _ = (chosen, start, last, len, cache);
        unreachable!("{} guesses nothing", std::any::type_name::<Self>())
    }
}

/// What a pass takes on one shard of a stage.
#[derive(Clone, Debug)]
pub struct Fed<B: Backend> {
    pub enter: Enter<B>,
    /// The first row's position, `[1]`.
    pub start: Tensor<B, 1, Int>,
    /// `[1]`: a chunk's last row, or the tokens kept of the round before a round; no step's.
    pub last: Tensor<B, 1, Int>,
    /// `[1, t]`: the token after each row of a chunk, where the last stage guesses.
    pub next: Option<Tensor<B, 2, Int>>,
    /// The host's rows of the tokens ([`FixedShapeDecoder::host_rows`]).
    pub rows: Option<Tensor<B, 3>>,
}

/// What a pass leaves on one shard: the logits or the streams, and the shard's new state.
pub type Left<B> = (Tensor<B, 2>, Vec<Tensor<B, 4>>);

/// What [`ShardedDecoder::guess_on`] takes on one shard: [`StagedDecoder::guess`]'s `chosen`, and its
/// `start` and `last`.
pub type Chosen<B> = (Tensor<B, 2, Int>, [Tensor<B, 1, Int>; 2]);

/// What [`ShardedDecoder::guess_on`] leaves on one shard: the guesses, and the shard's new state.
pub type Guessed<B> = (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 4>>);

/// A stage in shards that run in lockstep, a card each: [`StagedDecoder`]'s passes, with what they take
/// and leave by shard, and a cache a shard (`caches[r]` shard `r`'s, holding its part of the state).
/// The shards reach each other inside a pass, by a [`crate::parallel::Link`].
///
/// Every shard leaves the whole streams, equal bit for bit, for shard `r` hands them to shard `r` of the
/// next stage; and every shard of the last stage the whole logits, of which the first shard's are read.
///
/// A [`StagedDecoder`] is a stage of one shard. The methods with a default are for a stage whose model
/// has the pass, as [`FixedShapeDecoder`]'s and [`StagedDecoder`]'s of the same name.
pub trait ShardedDecoder<B: Backend>: Sync {
    /// One shard's cache.
    type Cache: FixedShapeCache<B>;

    /// The shards of this stage.
    fn shards(&self) -> usize;
    /// Whether the model's first layers and its last are here.
    fn ends(&self) -> [bool; 2];
    /// The values a token carries from one stage to the next.
    fn width(&self) -> usize;
    /// An empty cache of `max_len` positions for shard `rank`, on its device.
    fn new_cache(&self, rank: usize, max_len: usize, device: &B::Device) -> Self::Cache;
    /// [`FixedShapeDecoder::snapshot_identity`].
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity>;

    /// [`StagedDecoder::chunk_from`], and `chunk_before` where the shards are fed the token after each
    /// row ([`Fed::next`]).
    fn chunk_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>>;
    /// [`StagedDecoder::step_from`].
    fn step_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>>;

    fn numerics(&self) -> Option<burn_tt::Numerics> {
        None
    }
    fn length_block(&self, len: usize) -> usize {
        let _ = len;
        1
    }
    fn has_fresh_state(&self) -> bool {
        false
    }
    fn host_rows(&self) -> usize {
        0
    }
    fn prefetch_host_rows(&self, tokens: &[i32]) {
        let _ = tokens;
    }
    /// The host's rows of `tokens`, which follow `history`, padded to `c` rows; `None` where the stage
    /// takes none.
    fn host_input(&self, history: &[i32], tokens: &[i32], c: usize) -> Option<Vec<f32>> {
        let _ = (history, tokens, c);
        None
    }
    fn catch_up_past(&self, max_len: usize) -> Option<usize> {
        let _ = max_len;
        None
    }
    /// [`FixedShapeDecoder::caught_up`]: each shard's state.
    fn caught_up_on(&self, caches: &[Self::Cache]) -> Vec<Vec<Tensor<B, 4>>> {
        let _ = caches;
        unreachable!(
            "{} leaves nothing to catch up",
            std::any::type_name::<Self>()
        )
    }
    fn held_rows(&self) -> usize {
        0
    }
    fn guesses(&self) -> usize {
        0
    }
    /// [`StagedDecoder::round_from`].
    fn round_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>> {
        let _ = (fed, len, caches);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }
    /// [`FixedShapeDecoder::settled`]: each shard's state.
    fn settled_on(
        &self,
        kept: Vec<Tensor<B, 1, Int>>,
        caches: &[Self::Cache],
    ) -> Vec<Vec<Tensor<B, 4>>> {
        let _ = (kept, caches);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }
    /// [`StagedDecoder::guess`]: `chosen[r]` on shard `r`.
    fn guess_on(
        &self,
        chosen: Vec<Chosen<B>>,
        len: usize,
        caches: &[Self::Cache],
    ) -> Vec<Guessed<B>> {
        let _ = (chosen, len, caches);
        unreachable!("{} guesses nothing", std::any::type_name::<Self>())
    }
}

/// The only one of a stage of one shard.
fn only<T>(mut of: Vec<T>) -> T {
    assert_eq!(of.len(), 1, "a stage of one shard");
    of.remove(0)
}

impl<B: Backend, M: StagedDecoder<B>> ShardedDecoder<B> for M {
    type Cache = <M as FixedShapeDecoder<B>>::Cache;

    fn shards(&self) -> usize {
        1
    }
    fn ends(&self) -> [bool; 2] {
        StagedDecoder::ends(self)
    }
    fn width(&self) -> usize {
        StagedDecoder::width(self)
    }
    fn new_cache(&self, _: usize, max_len: usize, device: &B::Device) -> Self::Cache {
        FixedShapeDecoder::new_cache(self, max_len, device)
    }
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        FixedShapeDecoder::snapshot_identity(self)
    }
    fn chunk_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>> {
        let (fed, cache) = (only(fed), &caches[0]);
        vec![match fed.next {
            Some(next) => {
                self.chunk_before(fed.enter, [fed.start, fed.last], next, fed.rows, len, cache)
            }
            None => self.chunk_from(fed.enter, fed.start, fed.last, fed.rows, len, cache),
        }]
    }
    fn step_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>> {
        let fed = only(fed);
        vec![self.step_from(fed.enter, fed.start, fed.rows, len, &caches[0])]
    }
    fn numerics(&self) -> Option<burn_tt::Numerics> {
        FixedShapeDecoder::numerics(self)
    }
    fn length_block(&self, len: usize) -> usize {
        FixedShapeDecoder::length_block(self, len)
    }
    fn has_fresh_state(&self) -> bool {
        FixedShapeDecoder::has_fresh_state(self)
    }
    fn host_rows(&self) -> usize {
        FixedShapeDecoder::host_rows(self)
    }
    fn prefetch_host_rows(&self, tokens: &[i32]) {
        FixedShapeDecoder::prefetch_host_rows(self, tokens);
    }
    fn host_input(&self, history: &[i32], tokens: &[i32], c: usize) -> Option<Vec<f32>> {
        host_rows(self, history, tokens, c)
    }
    fn catch_up_past(&self, max_len: usize) -> Option<usize> {
        FixedShapeDecoder::catch_up_past(self, max_len)
    }
    fn caught_up_on(&self, caches: &[Self::Cache]) -> Vec<Vec<Tensor<B, 4>>> {
        vec![self.caught_up(&caches[0])]
    }
    fn held_rows(&self) -> usize {
        FixedShapeDecoder::held_rows(self)
    }
    fn guesses(&self) -> usize {
        StagedDecoder::guesses(self)
    }
    fn round_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>> {
        let fed = only(fed);
        vec![self.round_from(fed.enter, fed.start, fed.last, fed.rows, len, &caches[0])]
    }
    fn settled_on(
        &self,
        kept: Vec<Tensor<B, 1, Int>>,
        caches: &[Self::Cache],
    ) -> Vec<Vec<Tensor<B, 4>>> {
        vec![self.settled(only(kept), &caches[0])]
    }
    fn guess_on(
        &self,
        chosen: Vec<Chosen<B>>,
        len: usize,
        caches: &[Self::Cache],
    ) -> Vec<Guessed<B>> {
        let (chosen, [start, last]) = only(chosen);
        vec![self.guess(chosen, start, last, len, &caches[0])]
    }
}

/// The host's times of one slot ([`TracedPipeline::slot_times`]). What is a card's is by stage.
#[derive(Clone, Debug, Default)]
pub struct SlotTime {
    /// The host's work for the slot that every card waited for: its inputs, where they were not
    /// ready.
    pub host: Duration,
    /// Each card's replay, from its start to its end; `None` for an idle card.
    pub replay: Vec<Option<Duration>>,
    /// Each card's inputs written before its replay, and its outputs read after it.
    pub write: Vec<Duration>,
    pub read: Vec<Duration>,
    /// Every card's inputs written, replays and outputs read.
    pub wall: Duration,
    /// The hops after it, every card idle; zero without one.
    pub hop: Duration,
    /// Each card's running state kept after it, for a later prompt to go on from, until its copies
    /// are handed over.
    pub kept: Vec<Duration>,
}

impl SlotTime {
    fn replays(&self) -> impl Iterator<Item = Duration> + '_ {
        self.replay.iter().map(|r| r.unwrap_or_default())
    }

    /// The least that replays can have run at the same time: what does not fit in the slot one after
    /// the other.
    pub fn overlap(&self) -> Duration {
        self.replays().sum::<Duration>().saturating_sub(self.wall)
    }

    /// How much longer the busiest card worked than the idlest, which waited.
    pub fn difference(&self) -> Duration {
        let most = self.replays().max().unwrap_or_default();
        most - self.replays().min().unwrap_or_default()
    }
}

/// A chunk's inputs at `stage`: its tokens, its position and the host's `rows` of it at the first;
/// at a later one its streams are there already. `follows`: with the token after each row, which the
/// last stage takes where it guesses.
fn chunk_payloads(
    prompt: &[i32],
    chunk: Chunk,
    stage: usize,
    rows: Option<Vec<f32>>,
    follows: bool,
) -> Vec<Option<InputPayload>> {
    let tokens = match stage {
        0 => padded(prompt, chunk).iter().map(|&t| t as u32).collect(),
        _ => Vec::new(),
    };
    let mut inputs: Vec<_> = chunk_inputs(tokens, chunk).into_iter().map(Some).collect();
    if stage > 0 {
        inputs[0] = None;
    }
    if follows {
        // The token after each row; after the prompt's last, not known yet, anything
        // ([`StagedDecoder::guess`] writes that row again).
        let after = prompt[chunk.start + 1..].iter().map(|&t| t as u32);
        let after = after.chain(std::iter::repeat(0)).take(chunk.c).collect();
        inputs.push(Some(InputPayload::Bits(after)));
    }
    inputs.extend(rows.map(|r| Some(InputPayload::F32(r))));
    inputs
}

/// One sequence's caches on a stage's cards, and the traces over them.
struct Lane<C> {
    /// A shard's each.
    caches: Vec<C>,
    set: StateTraces<Key>,
    catch_up: RefCell<CatchUp>,
    /// Where each shard's cache can be gone on from: the same positions on every one of every stage.
    kept: RefCell<Vec<Kept>>,
}

impl<C> Lane<C> {
    /// [`Kept::go_to`] on every card.
    fn go_to(&self, start: usize) -> Result<(), GenerateError> {
        let mut kept = self.kept.borrow_mut();
        let mut each = kept.iter_mut().enumerate();
        each.try_for_each(|(c, k)| k.go_to(self.set.card(c), start))
    }

    /// [`Kept::leave`] on every card.
    fn leave(&self) {
        self.kept.borrow_mut().iter_mut().for_each(Kept::leave);
    }

    /// [`Kept::arrived`] on every card.
    fn arrived(&self, position: usize, keep: bool) -> Result<(), GenerateError> {
        let mut kept = self.kept.borrow_mut();
        let mut each = kept.iter_mut().enumerate();
        each.try_for_each(|(c, k)| k.arrived(self.set.card(c), position, keep))
    }
}

/// One stage on its cards, one a shard: its caches and its traces over them.
struct Stage<'m, M: ShardedDecoder<B>, B: TracedBackend> {
    model: &'m M,
    /// By shard.
    devices: Vec<TtDevice>,
    /// A slot's each ([`TracedPipeline::with_slots`]); one for a pipeline of one sequence.
    lanes: Vec<Lane<M::Cache>>,
    /// The streams a hop writes for a stage after the first, by a chunk's rows (`None`: a step's one row):
    /// the input buffer of every trace of that many, by shard.
    taken: BTreeMap<Option<usize>, Vec<TtTensor>>,
    /// The tokens a round takes; 0: it runs none.
    held: usize,
}

/// A stage's pass: its lane, its trace, its inputs (`None`: what is there), and whether its outputs are
/// read.
type Pass = (usize, Key, Vec<Option<InputPayload>>, bool);

/// The name in a snapshot of slot `lane`'s trace of `key`.
fn snapshot_name(lane: usize, key: Key) -> String {
    format!("{lane} {key:?}")
}

/// The stages of a pipeline loaded at once, each on a thread of its own (in turn where two are on one
/// card): `load(s, device)` is stage `s`. What a card is sent and in which order is as if they were
/// loaded in turn. The first stage's error if several have one.
pub fn load_stages<M: Send, E: Send>(
    devices: &[TtDevice],
    load: impl Fn(usize, TtDevice) -> Result<M, E> + Sync,
) -> Result<Vec<M>, E> {
    each_stage(devices, "load", false, |s| load(s, devices[s]))
}

/// `f` of every stage, each on a thread of its own; `in_turn`, or where two are on one card, one after
/// another on this one, up to the first error.
fn each_stage<T: Send, E: Send>(
    devices: &[TtDevice],
    what: &str,
    in_turn: bool,
    f: impl Fn(usize) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    let shared = (1..devices.len()).any(|s| devices[..s].contains(&devices[s]));
    if in_turn || shared || devices.len() < 2 {
        return (0..devices.len()).map(f).collect();
    }
    let f = &f;
    let all: Vec<Result<T, E>> = std::thread::scope(|scope| {
        let threads = (0..devices.len()).map(|s| {
            std::thread::Builder::new()
                .name(format!("{what} stage {s}"))
                .spawn_scoped(scope, move || f(s))
                .expect("a thread a stage")
        });
        let threads: Vec<_> = threads.collect();
        // Every one joined before any panic goes on.
        let ended: Vec<_> = threads.into_iter().map(|t| t.join()).collect();
        let ended = ended.into_iter();
        ended
            .map(|t| t.unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    });
    all.into_iter().collect()
}

/// One index, as a trace's input.
fn one(x: usize) -> Option<InputPayload> {
    Some(InputPayload::Bits(vec![x as u32]))
}

/// `sampler`'s token from one row's logits read back: a model that guesses chooses every token so
/// ([`choose_on_host`]), since a round has up to a choice a row, each a pass of its own on the card
/// (~10 ms at 248,320 tokens), and one read brings them all.
fn on_host(
    out: Vec<OutputPayload>,
    sampler: &Sampler,
    draws: &mut Draws,
) -> Result<i32, GenerateError> {
    Ok(choose_on_host(&[&logits(out)?], sampler, draws.uniform()) as i32)
}

/// The rows a pass of `key` enters a stage with, `None` for a step's one; a round's are `held`.
fn rows_of(key: Key, held: usize) -> Option<usize> {
    match key {
        Key::Chunk { c, .. } => Some(c),
        Key::Round(_) => Some(held),
        _ => None,
    }
}

/// What the host knows of the sequence in a pipeline's caches.
#[derive(Default)]
struct Sequence {
    /// Its tokens, as far as they were fed: what a pass's host rows are computed after.
    history: Mutex<Vec<i32>>,
    /// The first position of a round whose tokens are not settled yet.
    pending: Cell<Option<usize>>,
    /// The first position of the last pass's rows a guess can be made after, and how many there are.
    seen: Cell<Option<(usize, usize)>>,
    /// The last pass, whose logits of those rows the last stage's card still has.
    chose: Cell<Option<Key>>,
    /// The tokens the last round chose that the caller has not asked for: a position, and the tokens
    /// from there on.
    ahead: RefCell<Option<(usize, Vec<i32>)>>,
}

impl Sequence {
    /// The token after `fed` at `position`, where the last round chose both.
    fn already_chosen(&self, fed: i32, position: usize) -> Option<i32> {
        let ahead = self.ahead.borrow();
        let (from, tokens) = ahead.as_ref()?;
        let i = position.checked_sub(*from)?;
        (tokens.get(i) == Some(&fed)).then(|| tokens.get(i + 1).copied())?
    }

    /// How many of the pending round's tokens come before `position`, the ones kept, of a round of
    /// `rows`; 0 without one.
    fn kept_before(&self, position: usize, rows: usize) -> Result<usize, GenerateError> {
        let Some(start) = self.pending.get() else {
            return Ok(0);
        };
        let kept = position.checked_sub(start);
        kept.filter(|&k| k <= rows).ok_or_else(|| {
            GenerateError::Refused(format!("position {position} after a round from {start}"))
        })
    }

    /// A pass or a prompt replaces what is in the caches: nothing said of them before holds.
    fn leave(&self) {
        self.pending.set(None);
        self.seen.set(None);
        self.chose.set(None);
        *self.ahead.borrow_mut() = None;
    }
}

/// What became of a prompt's tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prompted<T> {
    /// All were read, and this came of them.
    All(T),
    /// The first so many were, whole chunks; nobody waits for the rest.
    Part(usize),
}

/// A pass between two stages: what the stages after the first are run with. A round's tokens, or a
/// step's one.
struct Entered {
    lane: usize,
    tokens: Vec<i32>,
    position: usize,
    /// How many of the round before it are kept; `None` for a step.
    kept: Option<usize>,
}

/// A decoder in stages, each on a card of one mesh and a neighbour of the one before, or in shards on as
/// many cards ([`ShardedDecoder`]), each shard's a neighbour of the same shard's of the stage before
/// (`burn_tt::LayoutSpec::stage_cards`, `burn_tt::mesh_group`), its traces captured once and replayed for any prompt. A prompt's chunks
/// overlap: while a card runs a chunk's later layers, the one before runs the next chunk's earlier
/// ones ([`Schedule`]). A decode step is the stages in turn. One stage is the whole model on one card.
/// The other way to use several cards, every layer on all of them, is
/// (`burn_tt::Topology::TensorParallel`) [`crate::generate::TracedGenerator`]'s; this one is chosen by
/// loading the model as stages.
///
/// The last stage chooses the token on its card: greedily in its own trace, or by a request's
/// sampler from the logits that trace leaves ([`Self::prefill_token_with`]).
pub struct TracedPipeline<'m, M: ShardedDecoder<B>, B: TracedBackend = Tt> {
    stages: Vec<Stage<'m, M, B>>,
    /// The shards of every stage.
    shards: usize,
    shapes: Shapes,
    /// By lane.
    sequences: Vec<Sequence>,
    /// The pass that the next call runs through each stage after the first, and the slot that entered
    /// last ([`Self::step_slots`]).
    under_way: RefCell<Vec<Option<Entered>>>,
    entered: Cell<usize>,
    times: RefCell<Vec<SlotTime>>,
    /// The sampled choices captured after the last stage's traces, on its card.
    choices: SampledChoices,
    /// Earlier sequences ([`Self::keep_sequences`]).
    saved: RefCell<Saved>,
    /// The rounds run and the tokens they chose.
    rounds: Cell<Rounds>,
}

impl<'m, B: TracedBackend, M: ShardedDecoder<B>> TracedPipeline<'m, M, B> {
    /// Capture each of `models`' steps and chunks on its card, `devices[0]` the first stage's; of stages in
    /// shards on their cards, the first stage's shards' first.
    pub fn new(
        models: impl AsRef<[&'m M]>,
        shapes: &Shapes,
        devices: impl AsRef<[TtDevice]>,
    ) -> Result<Self, GenerateError>
    where
        M::Cache: Send,
    {
        Self::with_slots(models, shapes, devices, 1)
    }

    /// [`Self::new`] for `slots` sequences at once, each with its own caches and its own traces over them:
    /// its prompts are read there ([`Self::prefill_slot`]) and decoded there, as many slots overlapped as
    /// there are stages, one in each ([`Self::step_slots`]). Each step is captured for every slot in turn, and all before any
    /// slot's chunks: their programs then lie where the first slot's do, and going from one to another puts
    /// back no more than one slot's own steps do. The
    /// calls that name no slot are of slot 0.
    pub fn with_slots(
        models: impl AsRef<[&'m M]>,
        shapes: &Shapes,
        devices: impl AsRef<[TtDevice]>,
        slots: usize,
    ) -> Result<Self, GenerateError>
    where
        M::Cache: Send,
    {
        let lanes = slots.max(1);
        let (models, devices) = (models.as_ref(), devices.as_ref());
        let n = models.len();
        let ends = models.iter().map(|m| m.ends());
        let whole = ends
            .clone()
            .enumerate()
            .all(|(s, e)| e == [s == 0, s + 1 == n]);
        let shards = models.first().map_or(1, |m| m.shards());
        if models.iter().any(|m| m.shards() != shards) {
            return Err(GenerateError::Refused(
                "a pipeline of stages in different numbers of shards".into(),
            ));
        }
        if n == 0 || shards == 0 || devices.len() != n * shards || !whole {
            return Err(GenerateError::Refused(format!(
                "a pipeline of {n} stages of {shards} shards on {} cards takes a model's first layers, then the next, \
                 then its last: {:?}",
                devices.len(),
                ends.collect::<Vec<_>>()
            )));
        }
        if models.iter().any(|m| m.width() != models[0].width()) {
            return Err(GenerateError::Refused(
                "a pipeline of stages of several widths".into(),
            ));
        }
        if models.iter().any(|m| m.has_fresh_state()) {
            return Err(GenerateError::Refused(
                "a pipeline of a decoder that starts a prompt apart from its first chunk".into(),
            ));
        }
        if models[1..].iter().any(|m| m.host_rows() > 0) {
            return Err(GenerateError::Refused(
                "a pipeline whose stages after the first take the host's rows".into(),
            ));
        }
        let guesses = models[n - 1].guesses();
        let rows: Vec<usize> = models.iter().map(|m| m.held_rows()).collect();
        if guesses > 0 && rows.iter().any(|&r| r != guesses + 1) {
            return Err(GenerateError::Refused(format!(
                "{guesses} guesses a round, in stages whose rounds take {rows:?} tokens"
            )));
        }
        let shapes = shapes.rounded(|l| models[0].length_block(l)).checked()?;
        // Propagate each model's contract (or any caller-scoped `with_numerics` when the model
        // leaves it to the device) into the thread that builds its stage: `with_numerics` is
        // thread-local.
        let numerics = models.iter().zip(devices.iter().step_by(shards));
        let numerics = numerics.map(|(m, d)| m.numerics().or_else(|| burn_tt::numerics(*d).ok()));
        let numerics: Vec<_> = numerics.collect();
        let stage = |s: usize| {
            let on = &devices[s * shards..][..shards];
            let build = || Stage::kept(models[s], s, &shapes, guesses, lanes, on);
            match numerics[s] {
                Some(n) => burn_tt::with_numerics(n, build),
                None => build(),
            }
        };
        // `burn_tt::profile::section` (`TT_SECTIONS=1`) uses a process-wide current section name.
        // One capture at a time is a mesh's, if it is of several cards.
        let in_turn = burn_tt::profile::sections_on() || shards > 1;
        let first: Vec<TtDevice> = devices.iter().copied().step_by(shards).collect();
        let stages = each_stage(&first, "pipeline", in_turn, stage)?;
        Ok(Self {
            stages,
            shards,
            shapes,
            sequences: (0..lanes).map(|_| Sequence::default()).collect(),
            under_way: RefCell::new((1..n).map(|_| None).collect()),
            entered: Cell::new(0),
            times: RefCell::new(Vec::new()),
            choices: SampledChoices::new(),
            saved: RefCell::default(),
            rounds: Cell::default(),
        })
    }

    fn last(&self) -> &Stage<'m, M, B> {
        self.stages.last().expect("a stage")
    }

    /// How many tokens [`Self::decode_token_with`] guesses at a time; 0: it runs a step a token.
    pub fn guesses(&self) -> usize {
        self.last().model.guesses()
    }

    /// The rounds run so far and the tokens they chose, those the caller did not ask for included.
    pub fn rounds(&self) -> Rounds {
        self.rounds.get()
    }

    /// The cache's positions.
    pub fn max_len(&self) -> usize {
        self.shapes.max_len
    }

    /// As [`crate::generate::TracedGenerator::set_sampler_capture`]. Dev-facing.
    #[doc(hidden)]
    pub fn set_sampler_capture(&self, on: bool) {
        self.choices.set_capture(on);
    }

    /// As [`crate::generate::TracedGenerator::sampler_traces`].
    pub fn sampler_traces(&self) -> (usize, usize) {
        self.choices.counts()
    }

    pub fn shapes(&self) -> &Shapes {
        &self.shapes
    }

    /// Each card's traces' room ([`burn_tt::SetFootprint`]).
    pub fn footprint(&self) -> Result<Vec<burn_tt::SetFootprint<String>>, GenerateError> {
        self.stages.iter().map(Stage::footprint).collect()
    }

    /// A line a trace: its card, its fullest unit's program-cache bytes, its stream's GDDR and the
    /// programs a replay writes back into the cache.
    pub fn fit_report(&self) -> Result<String, GenerateError> {
        let mut out = String::new();
        for (card, set) in self.footprint()?.iter().enumerate() {
            for (name, units) in &set.traces {
                let units = || units.iter().flatten();
                let held = units().map(|f| f.cache_held_bytes).max().unwrap_or(0);
                let cache = units().map(|f| f.cache_bytes).max().unwrap_or(0);
                let gddr: u64 = units().map(|f| f.gddr_bytes).sum();
                let restores: u64 = units().map(|f| f.stream_restores as u64).sum();
                out += &format!(
                    "FIT card {card}, {name}: {held} of {cache} program bytes on the fullest unit, \
                     {:.2} GB of trace, {restores} program restores a replay\n",
                    gddr as f64 / 1e9
                );
            }
        }
        Ok(out)
    }

    /// The slots since the last prompt began, in order: the prompt's, then each step's, one a stage, or
    /// a round's (its guesses on the last card, then the stages).
    pub fn slot_times(&self) -> Vec<SlotTime> {
        self.times.borrow().clone()
    }

    /// Feed `prompt` from position 0: the logits after its last token.
    pub fn prefill(&self, prompt: &[i32]) -> Result<Vec<f32>, GenerateError> {
        logits(self.prompt(0, prompt, 0, &[0], None)?)
    }

    /// As [`crate::generate::TracedGenerator::resumes`].
    pub fn resumes(&self, common: usize) -> usize {
        self.resumes_slot(0, common)
    }

    /// [`Self::resumes`] for a prompt read into `slot`, whose last one began with the same `common` tokens.
    pub fn resumes_slot(&self, slot: usize, common: usize) -> usize {
        let largest = self.shapes.largest_chunk();
        let of = |s: &Stage<'m, M, B>| {
            let kept = s.lanes[slot].kept.borrow();
            let each = kept.iter().map(|k| k.resumes(common, largest));
            each.collect::<Vec<_>>()
        };
        let each: Vec<usize> = self.stages.iter().flat_map(of).collect();
        // They differ where a prompt failed between two.
        match each.iter().all(|&at| at == each[0]) {
            true => each[0],
            false => 0,
        }
    }

    /// Each card's cache's pages, a stage's shards after another's.
    fn page_shapes(&self) -> Vec<Option<PageShapes>> {
        let chunk = self.shapes.largest_chunk();
        let caches = self.stages.iter().flat_map(|s| &s.lanes[0].caches);
        caches.map(|c| PageShapes::of::<B, _>(c, chunk)).collect()
    }

    /// As [`crate::generate::TracedGenerator::keep_sequences`], in `bytes` of each card.
    pub fn keep_sequences(&self, bytes: u64) -> Result<usize, GenerateError> {
        let chunk = self.shapes.largest_chunk();
        let shapes = self.page_shapes();
        self.saved.borrow_mut().leave_card();
        let Some(room) = saved::room(&shapes, bytes, self.shapes.max_len / chunk) else {
            return Ok(0);
        };
        let devices = self.stages.iter().flat_map(|s| &s.devices);
        let caches = shapes.into_iter().flatten().zip(devices);
        let caches = caches
            .map(|(s, d)| s.make::<B>(room, d))
            .collect::<Result<_, _>>()?;
        self.saved.borrow_mut().keep_on_card(chunk, caches);
        Ok(room[0] * chunk)
    }

    /// As [`crate::generate::TracedGenerator::keep_on_host`], every card's in `bytes`.
    pub fn keep_on_host(&self, bytes: u64) -> Result<usize, GenerateError> {
        let chunk = self.shapes.largest_chunk();
        let shapes = self.page_shapes();
        let lanes = self.stages.iter().map(|s| &s.lanes[0]);
        let of = lanes.flat_map(|l| (0..self.shards).map(|c| l.set.card(c)));
        let of: Vec<_> = of.collect();
        let least = self.shapes.max_len / chunk;
        let mut saved = self.saved.borrow_mut();
        Ok(saved.keep_on_host(chunk, shapes, bytes, least, &of)? * chunk)
    }

    /// Keep the prompt just read into `lane` ([`Self::keep_sequences`]).
    fn save(&self, lane: usize) {
        let lanes = || self.stages.iter().map(|s| &s.lanes[lane]);
        let mut kept: Vec<_> = lanes().map(|l| l.kept.borrow_mut()).collect();
        let of = lanes().zip(&mut kept).flat_map(|(l, k)| {
            let each = k.iter_mut().enumerate();
            each.map(|(c, k)| (l.set.card(c), k))
        });
        let mut of: Vec<_> = of.collect();
        let history = self.sequences[lane].history.lock().unwrap();
        self.saved.borrow_mut().save(&history, &mut of);
    }

    /// As [`crate::generate::TracedGenerator::recalls`].
    pub fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.saved.borrow().furthest(prompt, common)
    }

    /// As [`crate::generate::TracedGenerator::recall`].
    pub fn recall(&self, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        self.recall_slot(0, prompt, common)
    }

    /// [`Self::recall`] into `slot`.
    pub fn recall_slot(
        &self,
        slot: usize,
        prompt: &[i32],
        common: usize,
    ) -> Result<usize, GenerateError> {
        let mut saved = self.saved.borrow_mut();
        if saved.is_empty() {
            return Ok(0);
        }
        let mut history = self.sequences[slot].history.lock().unwrap();
        let live = std::mem::take(&mut *history);
        let live = live.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let lanes = || self.stages.iter().map(|s| &s.lanes[slot]);
        let mut kept: Vec<_> = lanes().map(|l| l.kept.borrow_mut()).collect();
        let loaded = {
            let of = lanes().zip(&mut kept).flat_map(|(l, k)| {
                let each = k.iter_mut().enumerate();
                each.map(|(c, k)| (l.set.card(c), k))
            });
            saved.load(prompt, common, live, &mut of.collect::<Vec<_>>())
        };
        match loaded {
            Ok(at) => *history = prompt[..at].to_vec(),
            Err(_) => (kept.iter_mut().flat_map(|k| k.iter_mut())).for_each(|k| k.forget()),
        }
        loaded
    }

    /// As [`crate::generate::TracedGenerator::prefill_on`], the chunks of `tokens` overlapped as a
    /// prompt's: the fewer the calls a prompt is fed in, the more of them overlap.
    pub fn prefill_on(
        &self,
        tokens: &[i32],
        start: usize,
        pick: Option<(&Sampler, &mut Draws)>,
    ) -> Result<Option<i32>, GenerateError> {
        self.prefill_slot(0, tokens, start, pick)
    }

    /// [`Self::prefill_on`] into `slot`. A pass of the sequence it held that is between two stages is
    /// dropped: nobody waits for it.
    pub fn prefill_slot(
        &self,
        slot: usize,
        tokens: &[i32],
        start: usize,
        pick: Option<(&Sampler, &mut Draws)>,
    ) -> Result<Option<i32>, GenerateError> {
        match self.prefill_while(slot, tokens, start, pick, &|| true)? {
            Prompted::All(next) => Ok(next),
            Prompted::Part(n) => unreachable!("{n} tokens read, and none refused"),
        }
    }

    /// [`Self::prefill_slot`] as long as `go_on` says so, which is asked before each chunk enters the first
    /// stage. Once it does not, those begun go through them all, and what was read is kept as a prompt of so
    /// many tokens is: a later one goes on from it.
    pub fn prefill_while(
        &self,
        slot: usize,
        tokens: &[i32],
        start: usize,
        pick: Option<(&Sampler, &mut Draws)>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        if let Some((sampler, _)) = &pick {
            check_sampler(sampler)?;
        }
        let which: &[usize] = match &pick {
            Some((sampler, _)) if !sampler.draws() => &[1],
            Some(_) if self.guesses() > 0 => &[0],
            _ => &[],
        };
        let out = match self.prompt_while(slot, tokens, start, which, None, go_on)? {
            Prompted::All(out) => out,
            Prompted::Part(n) => {
                self.save(slot);
                return Ok(Prompted::Part(n));
            }
        };
        let Some((sampler, draws)) = pick else {
            return Ok(Prompted::All(None));
        };
        if !sampler.draws() {
            let picked = token(out)?;
            self.save(slot);
            return Ok(Prompted::All(Some(picked)));
        }
        self.save(slot);
        if self.guesses() > 0 {
            return on_host(out, sampler, draws).map(|t| Prompted::All(Some(t)));
        }
        let chunks = schedule_from(start, tokens.len(), &self.shapes.chunks);
        let last = *chunks.last().expect("a prompt has a chunk");
        let len = self.shapes.chunk_len(last);
        self.choose(slot, Key::Chunk { c: last.c, len }, sampler, draws)
            .map(|t| Prompted::All(Some(t)))
    }

    /// Feed `prompt` from position 0: the greedy token after its last, chosen on the card.
    pub fn prefill_token(&self, prompt: &[i32]) -> Result<i32, GenerateError> {
        token(self.prompt(0, prompt, 0, &[1], None)?)
    }

    /// [`Self::prefill`] in the slots of `plan`, whatever it would compute ([`Schedule::check`] is the
    /// caller's): a gate's other schedules, the wrong ones it must tell from the right one included.
    #[doc(hidden)]
    pub fn probe_prefill_on(
        &self,
        prompt: &[i32],
        plan: Schedule,
    ) -> Result<Vec<f32>, GenerateError> {
        logits(self.prompt(0, prompt, 0, &[0], Some(plan))?)
    }

    /// One token at `position`, every earlier one already fed: the logits after it.
    pub fn decode(&self, token: i32, position: usize) -> Result<Vec<f32>, GenerateError> {
        logits(self.step(token, position, &[0])?)
    }

    /// [`Self::decode`]'s greedy token, chosen on the card.
    pub fn decode_token(&self, fed: i32, position: usize) -> Result<i32, GenerateError> {
        token(self.step(fed, position, &[1])?)
    }

    /// [`Self::prefill_token`] choosing by `sampler`, a sampler's noise read from `draws`: a request's
    /// sampling, on the last stage's card from the logits where its trace left them, the choice
    /// captured after that trace at its first sampled pick, only the token read back; for a model that
    /// guesses, on the host ([`on_host`]).
    pub fn prefill_token_with(
        &self,
        prompt: &[i32],
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        let picked = self.prefill_on(prompt, 0, Some((sampler, draws)))?;
        Ok(picked.expect("a prompt has a chunk"))
    }

    /// [`Self::decode_token`] choosing by `sampler` ([`Self::prefill_token_with`]). A model that
    /// guesses ([`StagedDecoder::guesses`]) runs a round instead of a step where the cache has room for
    /// one, and the tokens it chose beyond this one are the next calls': the same tokens from the same
    /// draws as a step each, up to what a pass of several rows rounds otherwise than one of one.
    pub fn decode_token_with(
        &self,
        fed: i32,
        position: usize,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        check_sampler(sampler)?;
        if self.guesses() > 0 {
            if let Some(next) = self.sequences[0].already_chosen(fed, position) {
                return Ok(next);
            }
            if let Some(chosen) = self.round(fed, position, sampler, draws)? {
                let next = chosen[0];
                *self.sequences[0].ahead.borrow_mut() = Some((position + 1, chosen));
                return Ok(next);
            }
        }
        if !sampler.draws() {
            return self.decode_token(fed, position);
        }
        if self.guesses() > 0 {
            return on_host(self.step(fed, position, &[0])?, sampler, draws);
        }
        self.step(fed, position, &[])?;
        self.choose(0, Key::Step(self.shapes.step_len(position)), sampler, draws)
    }

    /// A round: the guesses after `fed`, the token at `position`, then `fed` and they through the
    /// stages at once, and `sampler`'s token after each up to the first that is not the guess: at least
    /// one, the last of them not fed yet. `None` where the cache has no room for one, or the last pass
    /// left nothing to guess from.
    fn round(
        &self,
        fed: i32,
        position: usize,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<Option<Vec<i32>>, GenerateError> {
        let Some(tokens) = self.guess(0, fed, position)? else {
            return Ok(None);
        };
        let out = self.pass(&tokens, position, usize::from(!sampler.draws()))?;
        self.chosen(0, &tokens, out, sampler, draws).map(Some)
    }

    /// `fed`, the token at `position` in `lane`, and the guesses after it, made from the rows the last
    /// pass left and the token after each. `None` as [`Self::round`]'s.
    fn guess(
        &self,
        lane: usize,
        fed: i32,
        position: usize,
    ) -> Result<Option<Vec<i32>>, GenerateError> {
        let t = self.guesses() + 1;
        let sequence = &self.sequences[lane];
        let Some((start, rows)) = sequence.seen.get().filter(|_| t > 1) else {
            return Ok(None);
        };
        let last = match position.checked_sub(start + 1) {
            Some(last) if last < rows && position + t <= self.shapes.max_len => last,
            _ => return Ok(None),
        };
        let t0 = Instant::now();
        let mut chosen: Vec<u32> = {
            let mut history = sequence.history.lock().unwrap();
            if history.len() < position {
                return Err(GenerateError::Refused(format!(
                    "a round at position {position} after {} tokens",
                    history.len()
                )));
            }
            history.truncate(position);
            history[start + 1..].iter().map(|&x| x as u32).collect()
        };
        chosen.push(fed as u32);
        chosen.resize(t, 0);
        let inputs = vec![Some(InputPayload::Bits(chosen)), one(start), one(last)];
        let which: Vec<usize> = (0..t - 1).collect();
        let key = Key::Guess(self.shapes.step_len(position + t - 1));
        let mut passes = self.idle();
        passes[self.stages.len() - 1] = Some((lane, key, inputs, true));
        let out = self.slot(passes, &which, t0)?;
        let mut tokens = vec![fed];
        for guess in out.expect("the guesses") {
            tokens.push(token(vec![guess])?);
        }
        Ok(Some(tokens))
    }

    /// The choices of a round of `tokens` in `lane` from what its last stage gave (every row's logits
    /// where `sampler` draws, else its greedy tokens), a draw each as a step's, until one is not the
    /// guess.
    fn chosen(
        &self,
        lane: usize,
        tokens: &[i32],
        out: Vec<OutputPayload>,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<Vec<i32>, GenerateError> {
        let t = tokens.len();
        let (greedy, logits) = match sampler.draws() {
            true => (Vec::new(), vec![logits(out)?]),
            false => match out.into_iter().next() {
                Some(OutputPayload::Bits(v)) if v.len() == t => {
                    (v.into_iter().map(|x| x as i32).collect(), Vec::new())
                }
                _ => return Err(GenerateError::Refused(format!("not a round's {t} choices"))),
            },
        };
        let of = Choices {
            greedy,
            logits,
            rows: t,
            ..Default::default()
        };
        let next = accept(&tokens[1..], |row| {
            let token = of.choose(row, sampler, draws);
            token.expect("a round that draws reads its logits")
        });
        let mut history = self.sequences[lane].history.lock().unwrap();
        history.extend(&tokens[..next.len()]);
        if t > 1 {
            self.rounds.set(self.rounds.get().and(next.len()));
        }
        Ok(next)
    }

    /// The logits after each of `tokens` (one more than [`Self::guesses`]) from `position` in one pass,
    /// a row each: a round of tokens given, not guessed. The caller keeps as many as the next call's
    /// position says. Dev-facing: what a gate holds a round to.
    #[doc(hidden)]
    pub fn round_logits(
        &self,
        tokens: &[i32],
        position: usize,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let t = self.guesses() + 1;
        let history = self.sequences[0].history.lock().unwrap().len();
        if t == 1 || tokens.len() != t || position == 0 || position > history {
            return Err(GenerateError::Refused(format!(
                "a round of {} tokens at position {position} of {history}: this model's take {t}",
                tokens.len()
            )));
        }
        if position + t > self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + t,
                max_len: self.shapes.max_len,
            });
        }
        self.sequences[0].history.lock().unwrap().truncate(position);
        let all = logits(self.pass(tokens, position, 0)?)?;
        self.sequences[0].history.lock().unwrap().extend(tokens);
        let vocab = all.len() / t;
        Ok(all.chunks(vocab).map(<[f32]>::to_vec).collect())
    }

    /// `tokens` from `position` through the stages at once, the tokens of the round before it that are
    /// kept settled first; the last stage's output `which`: 0 its logits, 1 its greedy tokens.
    fn pass(
        &self,
        tokens: &[i32],
        position: usize,
        which: usize,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        let t0 = Instant::now();
        let (entered, first) = self.enter(0, tokens.to_vec(), position)?;
        self.through(&entered, first, &[which], t0)
    }

    /// The pass that `entered` through every stage in turn, the first running `first`: the last one's
    /// outputs `which`.
    fn through(
        &self,
        entered: &Entered,
        first: Pass,
        which: &[usize],
        mut began: Instant,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        let mut first = Some(first);
        let mut out = None;
        for s in 0..self.stages.len() {
            let mut passes = self.idle();
            passes[s] = Some(first.take().unwrap_or_else(|| self.later(entered, s)));
            out = self.slot(passes, which, began)?;
            began = Instant::now();
        }
        self.arrive(entered);
        out.ok_or_else(|| GenerateError::Refused("a pass without the last stage's output".into()))
    }

    /// No stage's pass.
    fn idle(&self) -> Vec<Option<Pass>> {
        self.stages.iter().map(|_| None).collect()
    }

    /// What the first stage runs of a round of `tokens` in `lane` from `position` ([`Self::pass`]), or
    /// of a step of one. Until the last stage has run ([`Self::arrive`]) nothing is known of the
    /// caches; an error leaves it so.
    fn enter(
        &self,
        lane: usize,
        tokens: Vec<i32>,
        position: usize,
    ) -> Result<(Entered, Pass), GenerateError> {
        let sequence = &self.sequences[lane];
        let kept = match tokens.len() {
            1 => {
                self.settle(lane, position)?;
                None
            }
            _ => Some(sequence.kept_before(position, self.guesses() + 1)?),
        };
        for stage in &self.stages {
            stage.lanes[lane].leave();
        }
        let ids = tokens.iter().map(|&x| x as u32).collect();
        let mut first = vec![Some(InputPayload::Bits(ids)), one(position)];
        first.extend(kept.map(one));
        let model = self.stages[0].model;
        if model.host_rows() > 0 {
            let mut history = sequence.history.lock().unwrap();
            if history.len() < position {
                return Err(GenerateError::Refused(format!(
                    "a pass at position {position} after {} tokens: the host's rows need every \
                     earlier token",
                    history.len()
                )));
            }
            history.truncate(position);
            let rows = model.host_input(&history, &tokens, tokens.len());
            first.extend(rows.map(|r| Some(InputPayload::F32(r))));
        }
        sequence.leave();
        let entered = Entered {
            lane,
            tokens,
            position,
            kept,
        };
        let key = self.key_of(&entered);
        Ok((entered, (lane, key, first, self.stages.len() == 1)))
    }

    /// What stage `s`, not the first, runs of the pass that `entered`.
    fn later(&self, entered: &Entered, s: usize) -> Pass {
        let mut inputs = vec![None, one(entered.position)];
        inputs.extend(entered.kept.map(one));
        let last = s + 1 == self.stages.len();
        (entered.lane, self.key_of(entered), inputs, last)
    }

    /// Every stage has run the pass that `entered`.
    fn arrive(&self, entered: &Entered) {
        let (sequence, at) = (&self.sequences[entered.lane], entered.position);
        sequence.pending.set(entered.kept.map(|_| at));
        sequence.seen.set(Some((at, entered.tokens.len())));
        sequence.chose.set(Some(self.key_of(entered)));
    }

    fn key_of(&self, entered: &Entered) -> Key {
        let len = |rows: usize| self.shapes.step_len(entered.position + rows - 1);
        match entered.kept {
            Some(_) => Key::Round(len(entered.tokens.len())),
            None => Key::Step(len(1)),
        }
    }

    /// Before a step at `position` in `lane`: the pending round's tokens before it settled on every card.
    fn settle(&self, lane: usize, position: usize) -> Result<(), GenerateError> {
        let sequence = &self.sequences[lane];
        let kept = sequence.kept_before(position, self.guesses() + 1)?;
        if sequence.pending.take().is_some() {
            for stage in &self.stages {
                let kept = vec![InputPayload::Bits(vec![kept as u32])];
                stage.lanes[lane].set.replay(Key::Settle, kept, &[])?;
            }
        }
        Ok(())
    }

    /// Sequences decoded at once ([`Self::with_slots`]).
    pub fn slots(&self) -> usize {
        self.sequences.len()
    }

    /// Whether `slot`'s pass is between two stages.
    pub fn is_under_way(&self, slot: usize) -> bool {
        let under_way = self.under_way.borrow();
        let found = under_way.iter().flatten().any(|e| e.lane == slot);
        found
    }

    /// Each pass under way through its next stage, and beside them another slot's through the first.
    /// `fed[s]`
    /// is slot `s`'s token and its position, `None` for a slot that is idle; `picks[s]` chooses for it.
    /// The tokens after it, for the slot whose pass ended: at least one, all but the last of them fed.
    /// None for the others, which are fed the same again until theirs has.
    pub fn step_slots(
        &self,
        fed: &[Option<(i32, usize)>],
        picks: &mut [Option<(&Sampler, &mut Draws)>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let slots = self.slots();
        if fed.len() != slots || picks.len() != slots {
            return Err(GenerateError::Refused(format!(
                "{} tokens and {} samplers for {slots} slots",
                fed.len(),
                picks.len()
            )));
        }
        for (sampler, _) in picks.iter().flatten() {
            check_sampler(sampler)?;
        }
        // A pass whose request has left ends here; its slot is written again before it is used.
        let same = |e: &Entered| fed[e.lane] == Some((e.tokens[0], e.position));
        let mut under_way = std::mem::take(&mut *self.under_way.borrow_mut());
        // An error leaves nothing under way.
        *self.under_way.borrow_mut() = under_way.iter().map(|_| None).collect();
        under_way
            .iter_mut()
            .for_each(|e| *e = e.take().filter(same));
        let from = self.entered.get() + 1;
        let next = (from..from + slots).map(|s| s % slots);
        let next = next.filter(|&s| !under_way.iter().flatten().any(|e| e.lane == s));
        let begins = next.filter_map(|s| fed[s].map(|f| (s, f))).next();
        let mut first = None;
        let mut entered = None;
        if let Some((slot, (token, position))) = begins {
            if position >= self.shapes.max_len {
                return Err(GenerateError::Capacity {
                    needed: position + 1,
                    max_len: self.shapes.max_len,
                });
            }
            let guessed = self.guess(slot, token, position)?;
            let tokens = guessed.unwrap_or_else(|| vec![token]);
            let (e, pass) = self.enter(slot, tokens, position)?;
            (entered, first) = (Some(e), Some(pass));
            self.entered.set(slot);
        }
        // By the stage each runs now; the last one's ends.
        let mut running = vec![entered];
        running.append(&mut under_way);
        let last = running.len() - 1;
        let mut pick = running[last].as_ref().and_then(|e| picks[e.lane].take());
        let which = usize::from(!pick.as_ref().is_some_and(|(sampler, _)| sampler.draws()));
        let mut passes = vec![first];
        for (s, e) in running.iter().enumerate().skip(1) {
            passes.push(e.as_ref().map(|e| self.later(e, s)));
        }
        let mut out = vec![Vec::new(); slots];
        if passes.iter().all(Option::is_none) {
            return Ok(out);
        }
        let read = self.slot(passes, &[which], Instant::now())?;
        let ended = running.pop().expect("a stage");
        if let (Some(e), Some(read), Some((sampler, draws))) = (&ended, read, pick.as_mut()) {
            self.arrive(e);
            out[e.lane] = self.chosen(e.lane, &e.tokens, read, sampler, draws)?;
        }
        *self.under_way.borrow_mut() = running;
        Ok(out)
    }

    /// `sampler`'s token from the logits the last stage's trace of `key` left on its card.
    fn choose(
        &self,
        lane: usize,
        key: Key,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        let left = self.last().lanes[lane].set.left(key, 0)?;
        self.choices.choose(left, sampler, draws)
    }

    /// Choose again after the token `slot` was fed at `position`, one of its last pass's, only from those
    /// `allowed` ([`choose_among`]). What was chosen after it before is the caller's to drop: the next
    /// pass is given this token at `position + 1`. Between two calls no other slot's pass has written over
    /// the logits, for each has traces of its own.
    pub fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        check_sampler(sampler)?;
        let sequence = &self.sequences[slot];
        let of = sequence.seen.get().zip(sequence.chose.get());
        let of = of.and_then(|((first, rows), key)| {
            let row = position.checked_sub(first).filter(|&r| r < rows)?;
            let (_, logits) = self.last().lanes[slot].set.left(key, 0).ok()?;
            Some((logits, [row, rows]))
        });
        let (logits, row) = of.ok_or_else(|| {
            GenerateError::Refused(format!(
                "another choice after position {position} of slot {slot}"
            ))
        })?;
        choose_among(logits, row, allowed, sampler, draws)
    }

    /// `steps` greedy tokens after `prompt` with every prediction's logits, as
    /// [`crate::generate::TracedGenerator::generate`].
    pub fn generate(&self, prompt: &[i32], steps: usize) -> Result<Generation, GenerateError> {
        check_request(prompt, steps, self.shapes.max_len)?;
        let mut out = Generation::new(steps);
        out.step_with(|| self.prefill(prompt))?;
        out.decode(steps, |token, step| self.decode(token, prompt.len() + step))?;
        Ok(out)
    }

    /// `steps` greedy tokens after `prompt`, only the tokens read back.
    pub fn generate_tokens(&self, prompt: &[i32], steps: usize) -> Result<Tokens, GenerateError> {
        check_request(prompt, steps, self.shapes.max_len)?;
        let mut out = Tokens {
            times: Vec::with_capacity(steps),
            readback: Vec::with_capacity(steps),
            tokens: Vec::with_capacity(steps),
        };
        let mut next = 0;
        for step in 0..steps {
            let (t0, r0) = (Instant::now(), burn_tt::profile::readback_took());
            next = match step {
                0 => self.prefill_token(prompt)?,
                _ => self.decode_token(next, prompt.len() + step - 1)?,
            };
            out.times.push(t0.elapsed());
            out.readback.push(burn_tt::profile::readback_took() - r0);
            out.tokens.push(next);
        }
        Ok(out)
    }

    /// `tokens` from position `start` on ([`Self::prefill_on`]) through the stages, as [`Schedule`]
    /// orders their chunks: outputs `which` of the last chunk's last stage. `plan`: a gate's schedule
    /// instead.
    fn prompt(
        &self,
        lane: usize,
        tokens: &[i32],
        start: usize,
        which: &[usize],
        plan: Option<Schedule>,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        match self.prompt_while(lane, tokens, start, which, plan, &|| true)? {
            Prompted::All(out) => Ok(out),
            Prompted::Part(n) => unreachable!("{n} tokens read, and none refused"),
        }
    }

    /// [`Self::prompt`] as long as `go_on` says so ([`Self::prefill_while`]).
    fn prompt_while(
        &self,
        lane: usize,
        tokens: &[i32],
        start: usize,
        which: &[usize],
        plan: Option<Schedule>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Vec<OutputPayload>>, GenerateError> {
        // Until every token is fed, the sequence is the one before `start`.
        let mut whole = {
            let mut history = self.sequences[lane].history.lock().unwrap();
            let whole = sequence(&history, tokens, start, &self.shapes)?;
            history.truncate(start);
            whole
        };
        let prompt = &whole[..];
        for e in self.under_way.borrow_mut().iter_mut() {
            e.take_if(|e| e.lane == lane);
        }
        // The running state is put back where it was at `start`: nothing is pending there.
        self.sequences[lane].leave();
        let (guesses, end) = (self.guesses() > 0, self.stages.len() - 1);
        self.stages[0].model.prefetch_host_rows(prompt);
        for stage in &self.stages {
            stage.lanes[lane].go_to(start)?;
            stage.lanes[lane].leave();
        }
        let largest = self.shapes.largest_chunk();
        let chunks = schedule_from(start, tokens.len(), &self.shapes.chunks);
        let cards: Vec<usize> = (0..self.stages.len()).collect();
        let plan = plan.unwrap_or_else(|| Schedule::new(&cards, chunks.len()));
        self.times.borrow_mut().clear();
        let model = self.stages[0].model;
        // The chunk that enters the first stage in slot `i`, and the host's rows of it.
        let enters = |i: usize| plan.slots.get(i)?.iter().flatten().find(|v| v.stage == 0);
        let rows = |v: &Visit| {
            let chunk = chunks[v.chunk];
            let fed = &prompt[chunk.start..chunk.start + chunk.n];
            model.host_input(&prompt[..chunk.start], fed, chunk.c)
        };
        // The chunks that are read: all, or those begun when nobody wanted the rest.
        let mut read = chunks.len();
        let out = std::thread::scope(|scope| {
            let mut out = None;
            // Each chunk's rows are made while the slot before it runs: made between slots, every
            // card waits for them.
            let mut ahead = enters(0).map(|v| scope.spawn(move || rows(v)));
            for (i, slot) in plan.slots.iter().enumerate() {
                if read == chunks.len() && plan.begun(i) < read && !go_on() {
                    read = plan.begun(i);
                    // The first stage is there already, and can be gone on from there.
                    if let Some(last) = read.checked_sub(1) {
                        let (of, end) = (&self.stages[0].lanes[lane], chunks[last]);
                        let end = end.start + end.n;
                        of.arrived(end, true)?;
                    }
                }
                let slot = slot.iter().map(|v| v.filter(|v| v.chunk < read));
                let slot: Vec<Option<Visit>> = slot.collect();
                if slot.iter().flatten().next().is_none() {
                    break;
                }
                let t0 = Instant::now();
                let mut made = ahead
                    .take()
                    .and_then(|made| made.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
                ahead = enters(i + 1).map(|v| scope.spawn(move || rows(v)));
                let passes = slot.iter().map(|v| {
                    v.map(|v| {
                        let chunk = chunks[v.chunk];
                        let key = Key::Chunk {
                            c: chunk.c,
                            len: self.shapes.chunk_len(chunk),
                        };
                        let reads = v.chunk + 1 == chunks.len() && v.stage == end;
                        let rows = if v.stage == 0 { made.take() } else { None };
                        (
                            lane,
                            key,
                            chunk_payloads(prompt, chunk, v.stage, rows, guesses && v.stage == end),
                            reads,
                        )
                    })
                });
                out = self.slot(passes.collect(), which, t0)?.or(out);
                // Between two slots: the next runs each stage's next chunk over the state.
                for v in slot.iter().flatten() {
                    let (of, chunk) = (&self.stages[v.stage].lanes[lane], chunks[v.chunk]);
                    let t0 = Instant::now();
                    of.arrived(
                        chunk.start + chunk.n,
                        keeps(&chunks[..read], v.chunk, largest),
                    )?;
                    if let Some(time) = self.times.borrow_mut().last_mut() {
                        time.kept[v.stage] = t0.elapsed();
                    }
                }
            }
            Ok::<_, GenerateError>(out)
        })?;
        if read < chunks.len() {
            let n = chunks[..read].iter().map(|c| c.n).sum();
            whole.truncate(start + n);
            *self.sequences[lane].history.lock().unwrap() = whole;
            return Ok(Prompted::Part(n));
        }
        self.sequences[lane].seen.set(Some((whole.len() - 1, 1)));
        let last = *chunks.last().expect("a prompt has a chunk");
        let (c, len) = (last.c, self.shapes.chunk_len(last));
        self.sequences[lane].chose.set(Some(Key::Chunk { c, len }));
        *self.sequences[lane].history.lock().unwrap() = whole;
        Ok(Prompted::All(out.expect("a prompt has a chunk")))
    }

    /// One token through the stages in turn: outputs `which` of the last.
    fn step(
        &self,
        token: i32,
        position: usize,
        which: &[usize],
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        if position >= self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + 1,
                max_len: self.shapes.max_len,
            });
        }
        let t0 = Instant::now();
        let (entered, first) = self.enter(0, vec![token], position)?;
        let out = self.through(&entered, first, which, t0)?;
        if self.stages[0].model.host_rows() > 0 {
            self.sequences[0].history.lock().unwrap().push(token);
        }
        Ok(out)
    }

    /// One slot: each card's pass, if it has one, at once, then each stage's streams sent to the
    /// next one's card, all in one exchange. The outputs `which` of the pass that reads them. The host began on its inputs at
    /// `began`.
    fn slot(
        &self,
        passes: Vec<Option<Pass>>,
        which: &[usize],
        began: Instant,
    ) -> Result<Option<Vec<OutputPayload>>, GenerateError> {
        let last = self.stages.len() - 1;
        let mut hops = Vec::new();
        let mut reads = false;
        for (s, pass) in passes.iter().enumerate() {
            let Some((lane, key, _, read)) = pass else {
                continue;
            };
            self.stages[s].catch_up(*lane, *key)?;
            // A trace that is no pass sends nothing on: a round's guesses are the last stage's.
            if s < last {
                hops.push((s, *lane, *key));
            }
            reads |= read;
        }
        let t0 = Instant::now();
        let mut runs = match self.shards {
            1 => self.run_cards(passes, which)?,
            _ => self.run_shards(passes, which)?,
        };
        // A stage's shards end together: its times are its slowest card's.
        let slowest = |s: &[GenericTraceRun], f: fn(&GenericTraceRun) -> Duration| {
            s.iter().map(f).max().unwrap_or_default()
        };
        let of = |f: fn(&GenericTraceRun) -> Duration| {
            runs.iter().map(|s| slowest(s, f)).collect::<Vec<_>>()
        };
        let mut time = SlotTime {
            host: t0 - began,
            replay: runs
                .iter()
                .map(|s| s.iter().map(|r| r.replay).max())
                .collect(),
            write: of(|r| r.write),
            read: of(|r| r.read),
            wall: t0.elapsed(),
            hop: Duration::ZERO,
            kept: vec![Duration::ZERO; self.stages.len()],
        };
        if !hops.is_empty() {
            let t0 = Instant::now();
            let mut ends = Vec::with_capacity(hops.len() * self.shards);
            for (s, lane, key) in hops {
                let into = &self.stages[s + 1].taken[&self.stages[s].rows_of(key)];
                let left = self.stages[s].lanes[lane].set.output_tensors(key, 0)?;
                ends.extend(left.into_iter().zip(into).map(|(a, b)| ([a], [b.clone()])));
            }
            let sends: Vec<_> = ends.iter().map(|(a, b)| (&a[..], &b[..])).collect();
            send_into(&sends)?;
            time.hop = t0.elapsed();
        }
        self.times.borrow_mut().push(time);
        let out = runs.pop().and_then(|last| last.into_iter().next());
        Ok(out.filter(|_| reads).map(|r| r.outputs))
    }

    /// Each stage's pass at once, a card each: its run, none for an idle stage.
    fn run_cards(
        &self,
        passes: Vec<Option<Pass>>,
        which: &[usize],
    ) -> Result<Vec<Vec<GenericTraceRun>>, GenerateError> {
        let mut slots = Vec::with_capacity(passes.len());
        for (stage, pass) in self.stages.iter().zip(passes) {
            let Some((lane, key, inputs, read)) = pass else {
                slots.push(None);
                continue;
            };
            let StateTraces::One(set) = &stage.lanes[lane].set else {
                unreachable!("a stage of one shard");
            };
            slots.push(Some(Slot {
                trace: set.get(key).ok_or_else(|| StateTraces::missing(key))?,
                inputs,
                outputs: if read { which } else { &[] },
            }));
        }
        let devices: Vec<TtDevice> = self.stages.iter().map(|s| s.devices[0]).collect();
        let runs = run_slot(&devices, slots)?;
        Ok(runs.into_iter().map(|r| r.into_iter().collect()).collect())
    }

    /// Each stage's pass at once, a card a shard: its shards' runs, none for an idle stage. Every shard is
    /// given the same inputs; the first one's outputs are read.
    fn run_shards(
        &self,
        passes: Vec<Option<Pass>>,
        which: &[usize],
    ) -> Result<Vec<Vec<GenericTraceRun>>, GenerateError> {
        let mut out: Vec<Vec<GenericTraceRun>> = passes.iter().map(|_| Vec::new()).collect();
        let (mut slots, mut of) = (Vec::new(), Vec::new());
        for (s, pass) in passes.into_iter().enumerate() {
            let Some((lane, key, inputs, read)) = pass else {
                continue;
            };
            let StateTraces::Group(set) = &self.stages[s].lanes[lane].set else {
                unreachable!("a stage of several shards");
            };
            let mut outputs: Vec<&[usize]> = vec![&[]; self.shards];
            if read {
                outputs[0] = which;
            }
            slots.push(GroupSlot {
                trace: set.get(key).ok_or_else(|| StateTraces::missing(key))?,
                inputs: vec![inputs; self.shards],
                outputs,
            });
            of.push(s);
        }
        for (s, run) in of.into_iter().zip(run_groups(slots)?) {
            out[s] = run.runs;
        }
        Ok(out)
    }
}

impl<'m, B: TracedBackend, M: ShardedDecoder<B>> Stage<'m, M, B> {
    /// [`Stage::build`], kept for the next process ([`burn_tt::snapshot`]) once what it made in passing
    /// is gone from the card.
    fn kept(
        model: &'m M,
        s: usize,
        shapes: &Shapes,
        guesses: usize,
        lanes: usize,
        devices: &[TtDevice],
    ) -> Result<Self, GenerateError> {
        let (stage, point) = Self::build(model, s, shapes, guesses, lanes, devices)?;
        if let Some(point) = point {
            for device in devices {
                B::sync(device)
                    .map_err(|e| GenerateError::Refused(format!("stage {s}, its build: {e:?}")))?;
            }
            stage.keep(point);
        }
        Ok(stage)
    }

    /// Stage `s`, captured on `devices`, a shard each, and where its build began if it is to be kept
    /// ([`Stage::keep`]): as `TracedGenerator`'s build, every shape run eagerly
    /// first, so what the model keeps between calls is made before the captures.
    fn build(
        model: &'m M,
        s: usize,
        shapes: &Shapes,
        guesses: usize,
        lanes: usize,
        devices: &[TtDevice],
    ) -> Result<(Self, Option<Point>), GenerateError> {
        use burn_tt::startup::{span, Stage as Time};
        let _build = span(Time::Build);
        let past = model.catch_up_past(shapes.max_len);
        // Rounds only where the last stage guesses for them.
        let held = if guesses > 0 { guesses + 1 } else { 0 };
        let last_stage = model.ends()[1];
        let rounds = shapes.steps.iter().filter(|_| held > 0);
        let keys: Vec<Key> = (shapes.steps.iter().map(|&len| Key::Step(len)))
            .chain(rounds.clone().map(|&len| Key::Round(len)))
            .chain(
                shapes
                    .chunk_keys()
                    .into_iter()
                    .map(|(c, len)| Key::Chunk { c, len }),
            )
            .collect();
        // Whether this stage's chunks take the token after each row.
        let follows = last_stage && held > 0;
        // Where a build that is the last one's begins, that one's traces are put back in its place.
        let build = format!("stage {s}, {lanes} slots of {shapes:?}, {guesses} guesses");
        let point = snapshot_point::<B>(model.snapshot_identity(), &build, devices)?;
        let every: Vec<Key> = (keys.iter().copied())
            .chain((rounds.clone().filter(|_| follows)).map(|&len| Key::Guess(len)))
            .chain((held > 0).then_some(Key::Settle))
            .chain(past.is_some().then_some(Key::CatchUp))
            .collect();
        let sizes: std::collections::BTreeSet<Option<usize>> = (keys.iter().filter(|_| s > 0))
            .map(|&key| rows_of(key, held))
            .collect();
        if let Some(point) = &point {
            let named = |i: usize| every.iter().map(move |key| snapshot_name(i, *key));
            let named: Vec<String> = (0..lanes).flat_map(named).collect();
            if let Some(kept) = point.restore(&[named]) {
                let stage = Self::put_back(model, kept, &every, &sizes, shapes, lanes, devices);
                if let Some(stage) = stage? {
                    return Ok((Self { held, ..stage }, None));
                }
            }
        }
        let new_caches = || -> Vec<M::Cache> {
            let each = devices.iter().enumerate();
            each.map(|(r, d)| model.new_cache(r, shapes.max_len, d))
                .collect()
        };
        let mut caches = new_caches();
        let set_states = |caches: &mut [M::Cache], states: Vec<Vec<Tensor<B, 4>>>| {
            assert_eq!(states.len(), caches.len(), "a state a shard");
            let each = caches.iter_mut().zip(states);
            each.for_each(|(cache, state)| cache.set_state(state));
        };
        let rows_of = |key: Key| rows_of(key, held);
        let mut entered: BTreeMap<Option<usize>, Vec<Tensor<B, 2>>> = BTreeMap::new();
        if s > 0 {
            for &key in &keys {
                let rows = rows_of(key);
                entered.entry(rows).or_insert_with(|| {
                    let of = [rows.unwrap_or(1), model.width()];
                    let zeros = |d| Tensor::zeros(of, (d, DType::F32));
                    devices.iter().map(zeros).collect()
                });
            }
        }
        let taken: BTreeMap<Option<usize>, Vec<TtTensor>> = (entered.iter())
            .map(|(&rows, x)| (rows, x.iter().map(float_input).collect()))
            .collect();
        // What each shard is fed of a pass of `key`.
        let feed = |key: Key| -> Vec<Fed<B>> {
            let rows = rows_of(key).unwrap_or(1);
            let on = |(r, d): (usize, &TtDevice)| Fed {
                enter: match entered.get(&rows_of(key)) {
                    Some(x) => Enter::Streams(x[r].clone()),
                    None => Enter::Tokens(ids(&vec![0; rows], d)),
                },
                start: index(0, d),
                last: index(0, d),
                next: (follows && matches!(key, Key::Chunk { .. })).then(|| ids(&vec![0; rows], d)),
                rows: model.host_input(&[], &[0], rows).map(|v| {
                    let of = [1, rows, model.host_rows()];
                    Tensor::from_data(TensorData::new(v, of), d)
                }),
            };
            devices.iter().enumerate().map(on).collect()
        };
        let pass = |key: Key, fed: Vec<Fed<B>>, caches: &[M::Cache]| match key {
            Key::Chunk { len, .. } => model.chunk_on(fed, len, caches),
            Key::Round(len) => model.round_on(fed, len, caches),
            Key::Step(len) => model.step_on(fed, len, caches),
            Key::Fresh
            | Key::CatchUp
            | Key::Guess(_)
            | Key::Settle
            | Key::Check { .. }
            | Key::DraftRound { .. } => unreachable!("not a pass of a pipeline"),
        };
        for &key in &keys {
            burn_tt::may_build()?;
            let _warm = span(Time::WarmUp);
            noted(format!("stage {s}, warm-up {key:?}"), || {
                let (out, states): (Vec<_>, _) = pass(key, feed(key), &caches).into_iter().unzip();
                set_states(&mut caches, states);
                for y in out {
                    try_read(y)
                        .map_err(|e| GenerateError::Refused(format!("stage {s}, {key:?}: {e}")))?;
                }
                Ok::<_, GenerateError>(())
            })?;
        }
        if past.is_some() {
            burn_tt::may_build()?;
            let _warm = span(Time::WarmUp);
            let states = model.caught_up_on(&caches);
            set_states(&mut caches, states);
        }
        let zeros = || -> Vec<Tensor<B, 1, Int>> { devices.iter().map(|d| index(0, d)).collect() };
        // The tokens after each row, and the first row's position and the last row.
        let after = || -> Vec<Chosen<B>> {
            let on = |d| (ids(&vec![0; held], d), [index(0, d), index(0, d)]);
            devices.iter().map(on).collect()
        };
        if follows {
            for &len in rounds.clone() {
                burn_tt::may_build()?;
                let _warm = span(Time::WarmUp);
                let (out, states): (Vec<_>, _) =
                    model.guess_on(after(), len, &caches).into_iter().unzip();
                set_states(&mut caches, states);
                for guess in out.into_iter().flatten() {
                    guess.try_into_data().map_err(|e| {
                        GenerateError::Refused(format!("stage {s}, the guesses for {len}: {e}"))
                    })?;
                }
            }
        }
        if held > 0 {
            burn_tt::may_build()?;
            let _warm = span(Time::WarmUp);
            let states = model.settled_on(zeros(), &caches);
            set_states(&mut caches, states);
        }
        // Every slot's cache is made before any capture, as the first's.
        let others: Vec<_> = (1..lanes).map(|_| new_caches()).collect();
        let native =
            |state: Vec<Tensor<B, 4>>| -> Vec<TtTensor> { state.into_iter().map(float).collect() };
        let mut lanes = Vec::new();
        for caches in std::iter::once(caches).chain(others) {
            let state: Vec<_> = caches.iter().map(|c| native(c.state())).collect();
            let mut set = StateTraces::new(devices, state)?;
            set.set_plan_scope({
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (std::any::type_name::<M>(), model as *const M as usize, s).hash(&mut h);
                h.finish()
            });
            set.set_plan_name(format!("{}, stage {s}", std::any::type_name::<M>()));
            let kept = caches.iter().zip(devices);
            let kept = kept.map(|(cache, d)| Kept::new::<B, _>(cache, d));
            lanes.push(Lane {
                kept: RefCell::new(kept.collect()),
                catch_up: RefCell::new(CatchUp::new(past)),
                caches,
                set,
            });
        }
        let states = |states: Vec<Vec<Tensor<B, 4>>>| -> Vec<Vec<TtTensor>> {
            states.into_iter().map(native).collect()
        };
        let nothing = || -> Vec<Vec<TtTensor>> { devices.iter().map(|_| Vec::new()).collect() };
        let capture = |lane: &mut Lane<M::Cache>, key: Key| {
            let Lane { caches, set, .. } = lane;
            let fed = feed(key);
            let held = |(r, fed): (usize, &Fed<B>)| {
                let mut held = vec![match (&fed.enter, taken.get(&rows_of(key))) {
                    (Enter::Tokens(t), _) => input(t),
                    (Enter::Streams(_), Some(x)) => x[r].clone(),
                    (Enter::Streams(_), None) => unreachable!("the streams a stage enters with"),
                }];
                held.push(input(&fed.start));
                if matches!(key, Key::Chunk { .. } | Key::Round(_)) {
                    held.push(input(&fed.last));
                }
                held.extend(fed.next.as_ref().map(input));
                held.extend(fed.rows.as_ref().map(float_input));
                held
            };
            let inputs: Vec<Vec<TtTensor>> = fed.iter().enumerate().map(held).collect();
            if matches!(key, Key::Chunk { .. }) {
                devices.iter().try_for_each(clear_unprotected_programs)?;
            }
            noted(format!("stage {s}, capture {key:?}"), || {
                set.capture(key, &inputs, || {
                    let left = pass(key, fed.clone(), caches).into_iter();
                    let on = |(y, state): Left<B>| {
                        let mut out = vec![float(y.clone())];
                        if last_stage {
                            out.push(B::int_native(greedy(y).into_primitive()));
                        }
                        (out, native(state))
                    };
                    left.map(on).unzip()
                })
            })
            .map_err(GenerateError::from)
        };
        let is_chunk = |key: &&Key| matches!(key, Key::Chunk { .. });
        // The steps first: a plan pass keeps the L1 region of the planned capture before it
        // (`Session::begin_trace_plan_pass`), and a small trace's lies at `DATA`'s top, where the
        // step's products would be narrowed to stay below it.
        //
        // Every slot's trace of a key before the next key's: a slot's then finds the programs where the slot
        // before left them, though that capture cleared the caches to pack its own
        // (`TtError::ProgramsScattered`). A slot after a slot, they lay elsewhere, and two slots decoded in
        // turn put 10-13 MB of them back a round on the second card, against 0.06 MB for one.
        for &key in keys.iter().filter(|k| !is_chunk(k)) {
            lanes.iter_mut().try_for_each(|lane| capture(lane, key))?;
        }
        for &len in rounds.clone().filter(|_| follows) {
            for lane in &mut lanes {
                let chosen = after();
                let of = chosen.iter();
                let inputs = of.map(|(t, [start, last])| vec![input(t), input(start), input(last)]);
                let inputs: Vec<_> = inputs.collect();
                noted(format!("stage {s}, capture {:?}", Key::Guess(len)), || {
                    lane.set.capture(Key::Guess(len), &inputs, || {
                        let left = model.guess_on(chosen.clone(), len, &lane.caches);
                        let on = |(out, state): Guessed<B>| {
                            let out = out.into_iter().map(|t| B::int_native(t.into_primitive()));
                            (out.collect(), native(state))
                        };
                        left.into_iter().map(on).unzip()
                    })
                })?;
            }
        }
        for lane in lanes.iter_mut().filter(|_| held > 0) {
            let kept = zeros();
            let inputs: Vec<_> = kept.iter().map(|k| vec![input(k)]).collect();
            noted(format!("stage {s}, capture {:?}", Key::Settle), || {
                lane.set.capture(Key::Settle, &inputs, || {
                    let state = model.settled_on(kept.clone(), &lane.caches);
                    (nothing(), states(state))
                })
            })?;
        }
        with_reuse_on(devices, &mut || {
            lanes.iter_mut().try_for_each(|lane| {
                let mut chunks = keys.iter().filter(is_chunk);
                chunks.try_for_each(|&key| capture(lane, key))
            })
        })?;
        for lane in lanes.iter_mut().filter(|_| past.is_some()) {
            let start: Vec<_> = zeros().iter().map(|k| vec![input(k)]).collect();
            noted(format!("stage {s}, capture {:?}", Key::CatchUp), || {
                lane.set.capture(Key::CatchUp, &start, || {
                    (nothing(), states(model.caught_up_on(&lane.caches)))
                })
            })?;
        }
        let stage = Self {
            model,
            devices: devices.to_vec(),
            lanes,
            taken,
            held,
        };
        Ok((stage, point))
    }

    /// Keep the stage just built for the next process ([`Stage::put_back`]).
    fn keep(&self, point: Point) {
        let mut tensors = Vec::new();
        for lane in &self.lanes {
            for (state, kept) in lane.set.state().into_iter().zip(&*lane.kept.borrow()) {
                tensors.extend_from_slice(state);
                tensors.extend(kept.tensors().cloned());
            }
        }
        tensors.extend(self.taken.values().flatten().cloned());
        let lanes = self.lanes.iter().enumerate();
        let traces = lanes.flat_map(|(i, lane)| {
            let traces = lane.set.traces().into_iter();
            traces.map(move |(key, trace)| (snapshot_name(i, key), trace))
        });
        point.save(&tensors, &traces.collect::<Vec<_>>());
    }

    /// The stage [`Stage::keep`] kept, of the traces `every` a slot and the entered rows `sizes`: its caches
    /// over the state its traces read. `None` where what was kept is not this stage's: nothing of it is left on
    /// the card then.
    fn put_back(
        model: &'m M,
        mut kept: burn_tt::snapshot::Restored,
        every: &[Key],
        sizes: &std::collections::BTreeSet<Option<usize>>,
        shapes: &Shapes,
        lanes: usize,
        devices: &[TtDevice],
    ) -> Result<Option<Self>, GenerateError> {
        let past = model.catch_up_past(shapes.max_len);
        let mut tensors = std::mem::take(&mut kept.tensors).into_iter();
        let mut built = Vec::with_capacity(lanes);
        for i in 0..lanes {
            let (mut caches, mut states, mut own) = (Vec::new(), Vec::new(), Vec::new());
            for (r, device) in devices.iter().enumerate() {
                // For what a cache is besides its state; the state it made is dropped.
                let cache = model.new_cache(r, shapes.max_len, device);
                let Some((cache, state, kept)) = cache_over::<B, _>(cache, &mut tensors) else {
                    return Ok(None);
                };
                caches.push(cache);
                states.push(state);
                own.push(kept);
            }
            let named = every.iter().map(|&key| (key, snapshot_name(i, key)));
            let set = StateTraces::new(devices, states)?.with_traces(named, &mut kept)?;
            if set.traces().len() != every.len() {
                return Ok(None);
            }
            built.push(Lane {
                kept: RefCell::new(own),
                catch_up: RefCell::new(CatchUp::new(past)),
                caches,
                set,
            });
        }
        let mut taken = BTreeMap::new();
        for &rows in sizes {
            let each: Vec<TtTensor> = tensors.by_ref().take(devices.len()).collect();
            if each.len() != devices.len() {
                return Ok(None);
            }
            taken.insert(rows, each);
        }
        if tensors.next().is_some() {
            return Ok(None);
        }
        Ok(Some(Self {
            model,
            devices: devices.to_vec(),
            lanes: built,
            taken,
            held: 0,
        }))
    }

    fn rows_of(&self, key: Key) -> Option<usize> {
        rows_of(key, self.held)
    }

    /// Before a replay of `key` over `lane`: the caches caught up for it
    /// ([`FixedShapeDecoder::catch_up_past`]).
    fn catch_up(&self, lane: usize, key: Key) -> Result<(), GenerateError> {
        let lane = &self.lanes[lane];
        let (Key::Step(len) | Key::Chunk { len, .. } | Key::Round(len) | Key::Guess(len)) = key
        else {
            return Ok(());
        };
        if lane.catch_up.borrow_mut().before(len) {
            let start = vec![InputPayload::Bits(vec![0])];
            if let Err(e) = lane.set.replay(Key::CatchUp, start, &[]) {
                lane.catch_up.borrow_mut().forget();
                return Err(e.into());
            }
        }
        Ok(())
    }

    fn footprint(&self) -> Result<burn_tt::SetFootprint<String>, GenerateError> {
        let mut traces = Vec::new();
        for (i, lane) in self.lanes.iter().enumerate() {
            let of = match self.lanes.len() {
                1 => String::new(),
                _ => format!("slot {i}, "),
            };
            let StateTraces::One(set) = &lane.set else {
                return Err(GenerateError::Refused(
                    "the footprint of the traces of a stage in shards".into(),
                ));
            };
            let f = set.footprint()?;
            traces.extend((f.traces.into_iter()).map(|(k, u)| (format!("{of}{k:?}"), u)));
        }
        Ok(burn_tt::SetFootprint {
            traces: traces.into_iter().collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4: layers 0-19, then 20-39.
    const QWEN4: &[usize] = &[0, 1];
    /// Inkling 2 Mini, whose middle layers run three times (`docs/guide/multi-card.md`).
    const LOOPED: &[usize] = &[0, 0, 1, 0, 1, 0, 1, 1];

    fn visit(chunk: usize, stage: usize) -> Option<Visit> {
        Some(Visit { chunk, stage })
    }

    #[test]
    fn two_stages_overlap_by_one_chunk() {
        let s = Schedule::new(QWEN4, 3);
        assert_eq!(
            s.slots,
            [
                vec![visit(0, 0), None],
                vec![visit(1, 0), visit(0, 1)],
                vec![visit(2, 0), visit(1, 1)],
                vec![None, visit(2, 1)],
            ]
        );
        assert_eq!(Schedule::new(QWEN4, 16).slots.len(), 17);
    }

    #[test]
    fn a_looped_model_takes_the_designs_slots() {
        let s = Schedule::new(LOOPED, 16);
        assert_eq!(s.slots.len(), 69);
        let first: Vec<usize> = s.at(16)[0].iter().map(|k| k.unwrap()).collect();
        assert_eq!(first, [0, 1, 2, 3, 5, 6, 7, 8]);
    }

    /// Four stages on four cards: a chunk is a slot behind the one before it on every card, and each
    /// card but the first starts as many slots late as there are stages before it.
    #[test]
    fn four_stages_overlap_by_three_chunks() {
        let s = Schedule::new(&[0, 1, 2, 3], 5);
        assert_eq!(s.slots.len(), 5 + 3);
        for (k, slot) in s.slots.iter().enumerate() {
            for (stage, v) in slot.iter().enumerate() {
                let chunk = k.checked_sub(stage).filter(|&c| c < 5);
                assert_eq!(*v, chunk.and_then(|c| visit(c, stage)), "slot {k}");
            }
        }
        assert_eq!(Schedule::new(&[0], 5).slots.len(), 5);
    }

    /// Every list of up to five stages on up to four cards, looped ones and cards of no stage
    /// included.
    #[test]
    fn every_schedule_over_more_cards_is_sound() {
        for n in 1..=5u32 {
            for code in 0..4usize.pow(n) {
                let cards: Vec<usize> = (0..n).map(|i| code / 4usize.pow(i) % 4).collect();
                for chunks in [1, 2, 7] {
                    let s = Schedule::new(&cards, chunks);
                    assert_eq!(s.check(chunks), Ok(()), "{cards:?}, {chunks} chunks");
                }
            }
        }
    }

    /// Every list of up to seven stages on two cards, for a few chunk counts, passes the check.
    #[test]
    fn every_schedule_made_is_sound() {
        for n in 1..=7u32 {
            for bits in 0..1usize << n {
                let cards: Vec<usize> = (0..n).map(|i| bits >> i & 1).collect();
                for chunks in [1, 2, 3, 9] {
                    let s = Schedule::new(&cards, chunks);
                    assert_eq!(s.check(chunks), Ok(()), "{cards:?}, {chunks} chunks");
                }
            }
        }
        assert_eq!(Schedule::new(LOOPED, 16).check(16), Ok(()));
    }

    #[test]
    fn one_chunk_at_a_time_is_sound_and_overlaps_nothing() {
        for cards in [QWEN4, LOOPED] {
            let s = Schedule::one_at_a_time(cards, 5);
            assert_eq!(s.check(5), Ok(()));
            assert_eq!(s.slots.len(), 5 * cards.len());
            assert!(s.slots.iter().all(|s| s.iter().flatten().count() == 1));
        }
    }

    /// The control: any visit moved to the slot before or after, where its card is free or by
    /// changing places with what is there, is refused.
    #[test]
    fn a_visit_moved_by_one_slot_is_refused() {
        for cards in [QWEN4, LOOPED, &[0, 1, 2], &[0, 1, 2, 3]] {
            let chunks = 5;
            let good = Schedule::new(cards, chunks);
            let (mut moved, mut kept) = (0, Vec::new());
            for k in 0..good.slots.len() - 1 {
                for card in 0..good.slots[k].len() {
                    if good.slots[k][card] == good.slots[k + 1][card] {
                        continue;
                    }
                    let mut bad = good.clone();
                    let v = bad.slots[k][card];
                    bad.slots[k][card] = bad.slots[k + 1][card];
                    bad.slots[k + 1][card] = v;
                    match bad.check(chunks) {
                        Err(_) => moved += 1,
                        Ok(()) => kept.push((k, card)),
                    }
                }
            }
            // A stage a card leaves no slack at all. The looped model has idle slots a visit can move
            // into and still follow its input and its state.
            assert!(moved > 0);
            if cards != LOOPED {
                assert!(kept.is_empty(), "{kept:?}");
            }
        }
        // Each rule by name.
        let faults = |f: &dyn Fn(&mut Schedule)| {
            let mut s = Schedule::new(QWEN4, 3);
            f(&mut s);
            s.check(3)
        };
        assert_eq!(
            faults(&|s| s.slots.swap(0, 1)),
            Err(Fault::BeforeItsInput(Visit { chunk: 0, stage: 1 }))
        );
        assert_eq!(
            faults(&|s| s.slots[3][1] = None),
            Err(Fault::NotOnce(Visit { chunk: 2, stage: 1 }))
        );
        assert_eq!(
            faults(&|s| s.slots[0].swap(0, 1)),
            Err(Fault::WrongCard(Visit { chunk: 0, stage: 0 }))
        );
        // Chunk 0's second stage held back while chunk 1's first overwrites its input.
        assert_eq!(
            faults(&|s| {
                s.slots.insert(2, vec![None, visit(0, 1)]);
                s.slots[1][1] = None;
            }),
            Err(Fault::InputOverwritten(Visit { chunk: 0, stage: 1 }))
        );
        // The second stage of chunks 0 and 1 in the wrong order.
        assert_eq!(
            faults(&|s| {
                s.slots[2][1] = visit(1, 1);
                s.slots[1][1] = None;
                s.slots[3][1] = visit(0, 1);
                s.slots.push(vec![None, visit(2, 1)]);
            }),
            Err(Fault::InputOverwritten(Visit { chunk: 0, stage: 1 }))
        );
    }

    mod parallel_build {
        use super::*;
        use crate::generate::TracedGenerator;
        use burn_tt::{attach, AttachGuard, BufferId, Elem, Engine, Numerics, TtBackend, TtError};
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicU16, Ordering};
        use std::sync::{Arc, Condvar};

        static NEXT_CHIP: AtomicU16 = AtomicU16::new(200);

        fn fresh_device() -> TtDevice {
            TtDevice::new(NEXT_CHIP.fetch_add(1, Ordering::Relaxed))
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        enum MockEvent {
            Clear,
            ClearUnsupported,
            BeginTrace { cleared: bool },
        }

        #[derive(Clone)]
        enum ClearMode {
            Ok,
            Unsupported,
            Fail(&'static str),
        }

        struct MockEngine {
            next_buf: BufferId,
            bufs: HashMap<BufferId, (Vec<u32>, usize, usize)>,
            next_trace: u64,
            cleared: bool,
            reuse: bool,
            clear_mode: ClearMode,
            fail_begin_trace: Option<&'static str>,
            events: Arc<Mutex<Vec<MockEvent>>>,
        }

        impl MockEngine {
            fn insert(&mut self, bits: Vec<u32>, r: usize, c: usize) -> BufferId {
                self.next_buf += 1;
                self.bufs.insert(self.next_buf, (bits, r, c));
                self.next_buf
            }

            fn get(&self, id: BufferId) -> Result<&(Vec<u32>, usize, usize), TtError> {
                self.bufs
                    .get(&id)
                    .ok_or_else(|| TtError::Device(format!("missing mock buffer {id}")))
            }
        }

        impl Engine for MockEngine {
            fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
                Err(TtError::Device("unused".into()))
            }
            fn supports_dram(&self) -> bool {
                true
            }
            fn upload(&mut self, v: &[f32], r: usize, c: usize) -> Result<BufferId, TtError> {
                Ok(self.insert(v.iter().map(|x| x.to_bits()).collect(), r, c))
            }
            fn upload_bits(
                &mut self,
                bits: &[u32],
                r: usize,
                c: usize,
                _: Elem,
            ) -> Result<BufferId, TtError> {
                Ok(self.insert(bits.to_vec(), r, c))
            }
            fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
                Ok(self.get(id)?.0.iter().map(|&b| f32::from_bits(b)).collect())
            }
            fn download_bits(&mut self, id: BufferId) -> Result<Vec<u32>, TtError> {
                Ok(self.get(id)?.0.clone())
            }
            fn free(&mut self, id: BufferId) {
                self.bufs.remove(&id);
            }
            fn copy_into(&mut self, src: BufferId, dst: BufferId) -> Result<(), TtError> {
                let data = self.get(src)?.clone();
                self.bufs.insert(dst, data);
                Ok(())
            }
            fn eltwise(
                &mut self,
                _: u32,
                _: f32,
                a: BufferId,
                _: Option<BufferId>,
            ) -> Result<(BufferId, [usize; 2]), TtError> {
                let (bits, r, c) = self.get(a)?.clone();
                Ok((self.insert(bits, r, c), [r, c]))
            }
            fn argmax_row(&mut self, _: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
                Ok((self.insert(vec![0], 1, 1), [1, 1]))
            }
            fn begin_trace(&mut self) -> Result<(), TtError> {
                self.events.lock().unwrap().push(MockEvent::BeginTrace {
                    cleared: self.cleared,
                });
                if let Some(msg) = self.fail_begin_trace {
                    return Err(TtError::Device(msg.into()));
                }
                Ok(())
            }
            fn end_trace(&mut self) -> Result<u64, TtError> {
                self.cleared = false;
                self.next_trace += 1;
                Ok(self.next_trace)
            }
            fn set_capture_reuse(&mut self, on: bool) -> Result<bool, TtError> {
                Ok(std::mem::replace(&mut self.reuse, on))
            }
            fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
                match self.clear_mode {
                    ClearMode::Ok => {
                        self.events.lock().unwrap().push(MockEvent::Clear);
                        self.cleared = true;
                        Ok(())
                    }
                    ClearMode::Unsupported => {
                        self.events
                            .lock()
                            .unwrap()
                            .push(MockEvent::ClearUnsupported);
                        Err(TtError::unsupported("mock engine has no program cache"))
                    }
                    ClearMode::Fail(msg) => Err(TtError::Device(msg.into())),
                }
            }
        }

        fn attach_mock(
            device: TtDevice,
            clear_mode: ClearMode,
            fail_begin_trace: Option<&'static str>,
        ) -> (AttachGuard, Arc<Mutex<Vec<MockEvent>>>) {
            let events = Arc::new(Mutex::new(Vec::new()));
            let log = Arc::clone(&events);
            let guard = attach(device, move |serve| {
                serve.serve(&mut MockEngine {
                    next_buf: 0,
                    bufs: HashMap::new(),
                    next_trace: 0,
                    cleared: false,
                    reuse: false,
                    clear_mode,
                    fail_begin_trace,
                    events: log,
                });
                Ok(())
            })
            .unwrap();
            (guard, events)
        }

        struct MockCache {
            max_len: usize,
            state: Vec<Tensor<TtBackend, 4>>,
        }

        impl FixedShapeCache<TtBackend> for MockCache {
            fn max_len(&self) -> usize {
                self.max_len
            }
            fn state(&self) -> Vec<Tensor<TtBackend, 4>> {
                self.state.clone()
            }
            fn set_state(&mut self, state: Vec<Tensor<TtBackend, 4>>) {
                self.state = state;
            }
            fn running(&self) -> Vec<usize> {
                Vec::new()
            }
        }

        struct Rendezvous {
            arrived: Mutex<usize>,
            cv: Condvar,
        }

        impl Rendezvous {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    arrived: Mutex::new(0),
                    cv: Condvar::new(),
                })
            }

            fn meet(&self) -> bool {
                let mut n = self.arrived.lock().unwrap();
                *n += 1;
                self.cv.notify_all();
                let (n, _) = self
                    .cv
                    .wait_timeout_while(n, Duration::from_secs(2), |n| *n < 2)
                    .unwrap();
                *n >= 2
            }
        }

        struct MockStage {
            ends: [bool; 2],
            numerics: Option<Numerics>,
            rendezvous: Option<Arc<Rendezvous>>,
            met_concurrently: Mutex<Option<bool>>,
            seen_numerics: Mutex<Vec<Numerics>>,
        }

        impl MockStage {
            fn new(
                ends: [bool; 2],
                numerics: Option<Numerics>,
                rendezvous: Option<Arc<Rendezvous>>,
            ) -> Self {
                Self {
                    ends,
                    numerics,
                    rendezvous,
                    met_concurrently: Mutex::new(None),
                    seen_numerics: Mutex::new(Vec::new()),
                }
            }

            fn produce(
                &self,
                rows: usize,
                cache: &MockCache,
            ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
                let device = cache.state[0].device();
                self.seen_numerics
                    .lock()
                    .unwrap()
                    .push(burn_tt::numerics(device).unwrap());
                // A device op on the cache produces a resident output tensor on `device`.
                let out_rows = if self.ends[1] { 1 } else { rows };
                let y = Tensor::<TtBackend, 2>::zeros([out_rows, 4], &device)
                    .to_device(&device)
                    .mul_scalar(1.0);
                let state = cache
                    .state
                    .iter()
                    .map(|s| s.clone().mul_scalar(1.0))
                    .collect();
                (y, state)
            }
        }

        impl FixedShapeDecoder<TtBackend> for MockStage {
            type Cache = MockCache;

            fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
                None
            }

            fn numerics(&self) -> Option<Numerics> {
                self.numerics
            }

            fn new_cache(&self, max_len: usize, device: &TtDevice) -> MockCache {
                if let Some(rv) = &self.rendezvous {
                    *self.met_concurrently.lock().unwrap() = Some(rv.meet());
                }
                let t = Tensor::<TtBackend, 4>::zeros([1, 1, 1, 4], device)
                    .to_device(device)
                    .mul_scalar(1.0);
                MockCache {
                    max_len,
                    state: vec![t],
                }
            }

            fn chunk(
                &self,
                tokens: Tensor<TtBackend, 2, Int>,
                _: Tensor<TtBackend, 1, Int>,
                _: Tensor<TtBackend, 1, Int>,
                _: usize,
                cache: &MockCache,
            ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
                self.produce(tokens.dims()[1], cache)
            }

            fn step(
                &self,
                _: Tensor<TtBackend, 2, Int>,
                _: Tensor<TtBackend, 1, Int>,
                _: usize,
                cache: &MockCache,
            ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
                self.produce(1, cache)
            }
        }

        impl StagedDecoder<TtBackend> for MockStage {
            fn ends(&self) -> [bool; 2] {
                self.ends
            }
            fn width(&self) -> usize {
                4
            }
            fn chunk_from(
                &self,
                enter: Enter<TtBackend>,
                _: Tensor<TtBackend, 1, Int>,
                _: Tensor<TtBackend, 1, Int>,
                _: Option<Tensor<TtBackend, 3>>,
                _: usize,
                cache: &MockCache,
            ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
                let rows = match enter {
                    Enter::Tokens(t) => t.dims()[1],
                    Enter::Streams(s) => s.dims()[0],
                };
                self.produce(rows, cache)
            }
            fn step_from(
                &self,
                _: Enter<TtBackend>,
                _: Tensor<TtBackend, 1, Int>,
                _: Option<Tensor<TtBackend, 3>>,
                _: usize,
                cache: &MockCache,
            ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
                self.produce(1, cache)
            }
        }

        #[test]
        fn stages_build_concurrently_with_per_thread_numerics_and_preclear() {
            let d = [fresh_device(), fresh_device()];
            let (_g0, e0) = attach_mock(d[0], ClearMode::Ok, None);
            let (_g1, e1) = attach_mock(d[1], ClearMode::Ok, None);
            let rv = Rendezvous::new();
            let s0 = MockStage::new([true, false], Some(Numerics::Performance), Some(rv.clone()));
            let s1 = MockStage::new([false, true], Some(Numerics::Reference), Some(rv));
            let shapes = Shapes::new(16, &[4, 8]).with_prefixes(&[]);

            let pipe = TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d).unwrap();
            assert_eq!(*s0.met_concurrently.lock().unwrap(), Some(true));
            assert_eq!(*s1.met_concurrently.lock().unwrap(), Some(true));
            assert_eq!(StagedDecoder::ends(pipe.stages[0].model), [true, false]);
            assert_eq!(StagedDecoder::ends(pipe.stages[1].model), [false, true]);
            assert!(s0
                .seen_numerics
                .lock()
                .unwrap()
                .iter()
                .all(|&n| n == Numerics::Performance));
            assert!(s1
                .seen_numerics
                .lock()
                .unwrap()
                .iter()
                .all(|&n| n == Numerics::Reference));

            // Step(16) captures without clearing; both Chunk(4) and Chunk(8) pre-clear first.
            let expected = vec![
                MockEvent::BeginTrace { cleared: false },
                MockEvent::Clear,
                MockEvent::BeginTrace { cleared: true },
                MockEvent::Clear,
                MockEvent::BeginTrace { cleared: true },
            ];
            assert_eq!(*e0.lock().unwrap(), expected);
            assert_eq!(*e1.lock().unwrap(), expected);

            // Single-card TracedGenerator also pre-clears before every chunk capture.
            let d_gen = fresh_device();
            let (_g, ev) = attach_mock(d_gen, ClearMode::Ok, None);
            let single = MockStage::new([true, true], Some(Numerics::Reference), None);
            let _gen = TracedGenerator::<_, TtBackend>::new(&single, &shapes, &d_gen).unwrap();
            assert_eq!(*ev.lock().unwrap(), expected);
        }

        #[test]
        fn parent_with_numerics_reaches_both_stage_threads() {
            let d = [fresh_device(), fresh_device()];
            let (_g0, _) = attach_mock(d[0], ClearMode::Ok, None);
            let (_g1, _) = attach_mock(d[1], ClearMode::Ok, None);
            let s0 = MockStage::new([true, false], None, None);
            let s1 = MockStage::new([false, true], None, None);
            let shapes = Shapes::new(8, &[4]).with_prefixes(&[]);

            burn_tt::with_numerics(Numerics::Performance, || {
                TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d).unwrap()
            });
            for (i, s) in [&s0, &s1].iter().enumerate() {
                let seen = s.seen_numerics.lock().unwrap();
                assert!(!seen.is_empty());
                assert!(
                    seen.iter().all(|&n| n == Numerics::Performance),
                    "stage {i}: {seen:?}"
                );
            }
        }

        #[test]
        fn errors_propagate_from_either_stage_in_stage_order() {
            let shapes = Shapes::new(8, &[4]).with_prefixes(&[]);
            for (f0, f1, want) in [
                (Some("stage 0 failed"), None, "stage 0 failed"),
                (None, Some("stage 1 failed"), "stage 1 failed"),
                (
                    Some("stage 0 failed"),
                    Some("stage 1 failed"),
                    "stage 0 failed",
                ),
            ] {
                let d = [fresh_device(), fresh_device()];
                let (_g0, _) = attach_mock(d[0], ClearMode::Ok, f0);
                let (_g1, _) = attach_mock(d[1], ClearMode::Ok, f1);
                let s0 = MockStage::new([true, false], Some(Numerics::Reference), None);
                let s1 = MockStage::new([false, true], Some(Numerics::Reference), None);
                let err = match TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d) {
                    Ok(_) => panic!("expected build failure ({want})"),
                    Err(e) => e.to_string(),
                };
                assert!(err.contains(want), "got {err:?}, wanted {want:?}");
            }
        }

        #[test]
        fn preclear_ignores_unsupported_and_propagates_device_errors() {
            let shapes = Shapes::new(8, &[4]).with_prefixes(&[]);

            // Unsupported clear is skipped gracefully for both TracedPipeline and TracedGenerator.
            let d = [fresh_device(), fresh_device()];
            let (_g0, e0) = attach_mock(d[0], ClearMode::Unsupported, None);
            let (_g1, e1) = attach_mock(d[1], ClearMode::Unsupported, None);
            let s0 = MockStage::new([true, false], Some(Numerics::Reference), None);
            let s1 = MockStage::new([false, true], Some(Numerics::Reference), None);
            TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d).unwrap();
            assert!(e0.lock().unwrap().contains(&MockEvent::ClearUnsupported));
            assert!(e1.lock().unwrap().contains(&MockEvent::ClearUnsupported));

            let d_gen = fresh_device();
            let (_g, ev) = attach_mock(d_gen, ClearMode::Unsupported, None);
            let single = MockStage::new([true, true], Some(Numerics::Reference), None);
            TracedGenerator::<_, TtBackend>::new(&single, &shapes, &d_gen).unwrap();
            assert!(ev.lock().unwrap().contains(&MockEvent::ClearUnsupported));

            // Real device errors from clear_unprotected_programs propagate immediately.
            let d_fail = [fresh_device(), fresh_device()];
            let (_g0, _) = attach_mock(d_fail[0], ClearMode::Ok, None);
            let (_g1, _) = attach_mock(d_fail[1], ClearMode::Fail("cache clear boom"), None);
            let s0 = MockStage::new([true, false], Some(Numerics::Reference), None);
            let s1 = MockStage::new([false, true], Some(Numerics::Reference), None);
            let err = match TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d_fail) {
                Ok(_) => panic!("expected clear error"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("cache clear boom"), "{err}");

            let d_gen_fail = fresh_device();
            let (_g, _) = attach_mock(d_gen_fail, ClearMode::Fail("gen clear boom"), None);
            let single = MockStage::new([true, true], Some(Numerics::Reference), None);
            let err = match TracedGenerator::<_, TtBackend>::new(&single, &shapes, &d_gen_fail) {
                Ok(_) => panic!("expected clear error"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("gen clear boom"), "{err}");
        }
    }
}
