//! One stage on its cards: its caches, a slot's each, and the traces captured over them.

mod build;

use std::cell::RefCell;
use std::collections::BTreeMap;

use burn_tt::{InputPayload, TtDevice, TtTensor};

use super::decoder::ShardedDecoder;
#[cfg(doc)]
use super::TracedPipeline;
#[cfg(doc)]
use crate::generate::FixedShapeDecoder;
use crate::generate::{
    chunk_inputs, padded, CatchUp, Chunk, GenerateError, Kept, Key, TracedBackend,
};
use crate::parallel::StateTraces;

/// A chunk's inputs at `stage`: its tokens, its position and the host's `rows` of it at the first;
/// at a later one its streams are there already. `follows`: with the token after each row, which the
/// last stage takes where it guesses.
pub(super) fn chunk_payloads(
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
pub(super) struct Lane<C> {
    /// A shard's each.
    pub(super) caches: Vec<C>,
    pub(super) set: StateTraces<Key>,
    catch_up: RefCell<CatchUp>,
    /// Where each shard's cache can be gone on from: the same positions on every one of every stage.
    pub(super) kept: RefCell<Vec<Kept>>,
}

impl<C> Lane<C> {
    /// [`Kept::go_to`] on every card.
    pub(super) fn go_to(&self, start: usize) -> Result<(), GenerateError> {
        let mut kept = self.kept.borrow_mut();
        let mut each = kept.iter_mut().enumerate();
        each.try_for_each(|(c, k)| k.go_to(self.set.card(c), start))
    }

    /// [`Kept::leave`] on every card.
    pub(super) fn leave(&self) {
        self.kept.borrow_mut().iter_mut().for_each(Kept::leave);
    }

    /// [`Kept::arrived`] on every card.
    pub(super) fn arrived(&self, position: usize, keep: bool) -> Result<(), GenerateError> {
        let mut kept = self.kept.borrow_mut();
        let mut each = kept.iter_mut().enumerate();
        each.try_for_each(|(c, k)| k.arrived(self.set.card(c), position, keep))
    }
}

/// One stage on its cards, one a shard: its caches and its traces over them.
pub(super) struct Stage<'m, M: ShardedDecoder<B>, B: TracedBackend> {
    pub(super) model: &'m M,
    /// By shard.
    pub(super) devices: Vec<TtDevice>,
    /// A slot's each ([`TracedPipeline::with_slots`]); one for a pipeline of one sequence.
    pub(super) lanes: Vec<Lane<M::Cache>>,
    /// The streams a hop writes for a stage after the first, by a chunk's rows (`None`: a step's one row):
    /// the input buffer of every trace of that many, by shard.
    pub(super) taken: BTreeMap<Option<usize>, Vec<TtTensor>>,
    /// The tokens a round takes; 0: it runs none.
    held: usize,
}

/// A stage's pass: its lane, its trace, its inputs (`None`: what is there), and whether its outputs are
/// read.
pub(super) type Pass = (usize, Key, Vec<Option<InputPayload>>, bool);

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
pub(super) fn each_stage<T: Send, E: Send>(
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
        let ended: Vec<_> = threads
            .into_iter()
            .map(std::thread::ScopedJoinHandle::join)
            .collect();
        let ended = ended.into_iter();
        ended
            .map(|t| t.unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    });
    all.into_iter().collect()
}

/// One index, as a trace's input.
pub(super) fn one(x: usize) -> Option<InputPayload> {
    Some(InputPayload::Bits(vec![x as u32]))
}

/// The rows a pass of `key` enters a stage with, `None` for a step's one; a round's are `held`.
fn rows_of(key: Key, held: usize) -> Option<usize> {
    match key {
        Key::Chunk { c, .. } => Some(c),
        Key::Round(_) => Some(held),
        _ => None,
    }
}

impl<'m, B: TracedBackend, M: ShardedDecoder<B>> Stage<'m, M, B> {
    pub(super) fn rows_of(&self, key: Key) -> Option<usize> {
        rows_of(key, self.held)
    }

    /// Before a replay of `key` over `lane`: the caches caught up for it
    /// ([`FixedShapeDecoder::catch_up_past`]).
    pub(super) fn catch_up(&self, lane: usize, key: Key) -> Result<(), GenerateError> {
        let lane = &self.lanes[lane];
        let (Key::Step(len) | Key::Chunk { len, .. } | Key::Round(len) | Key::Guess(len)) = key
        else {
            return Ok(());
        };
        lane.catch_up.borrow_mut().ready(len, || {
            let start = vec![InputPayload::Bits(vec![0])];
            lane.set.replay(Key::CatchUp, start, &[])?;
            Ok(())
        })
    }

    pub(super) fn footprint(&self) -> Result<burn_tt::SetFootprint<String>, GenerateError> {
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
