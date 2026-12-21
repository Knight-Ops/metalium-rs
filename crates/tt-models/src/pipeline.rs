//! A layer pipeline over two cards (`docs/plans/layer-pipeline.md`): which chunk of a prompt each
//! card works on, slot by slot ([`Schedule`], which knows nothing of the model), and a decoder in
//! two stages run that way ([`TracedPipeline`]).
//!
//! A model is a list of **stages**, each a run of layers on one card, and a chunk goes through them
//! in order. A looped model names a stage once a pass. In a slot each card runs one stage of one
//! chunk; between slots a stage's results cross to the next stage where that is on the other card.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};
use burn_tt::mesh_pair::{run_slot, send_into, Slot};
use burn_tt::{InputPayload, OutputPayload, SharedStateTraces, Tt, TtDevice, TtTensor};

use crate::generate::{
    check_request, chunk_inputs, float, float_input, greedy, host_rows, host_tensor, ids, index,
    input, logits, noted, padded, schedule, token, try_read, with_chunk_reuse, CatchUp, Chunk,
    FixedShapeCache, FixedShapeDecoder, GenerateError, Generation, Key, Shapes, Tokens,
    TracedBackend,
};

/// One stage of one chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Visit {
    pub chunk: usize,
    pub stage: usize,
}

/// What each card runs, slot by slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// The card of each stage.
    pub cards: Vec<usize>,
    pub slots: Vec<[Option<Visit>; 2]>,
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
    /// The shortest schedule of `chunks` chunks over stages on `cards` (0 or 1 each) in which every
    /// chunk starts the same number of slots after the one before, as many as the busier card has
    /// stages: after the first chunks that card never waits.
    pub fn new(cards: &[usize], chunks: usize) -> Schedule {
        assert!(
            !cards.is_empty() && cards.iter().all(|&c| c < 2),
            "stages on two cards: {cards:?}"
        );
        let period = (0..2)
            .map(|c| cards.iter().filter(|&&x| x == c).count())
            .max()
            .unwrap_or(0);
        let mut offsets = Vec::with_capacity(cards.len());
        let last = (cards.len() - 1..)
            .find(|&last| place(cards, period, last, &mut offsets))
            .expect("a slot of each period is free for every stage");
        let mut slots = vec![[None, None]; (chunks.max(1) - 1) * period + last + 1];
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

    /// `chunks` chunks each through every stage before the next begins: nothing overlaps. What a gate
    /// holds [`Schedule::new`]'s results to; a prompt is never run so.
    #[doc(hidden)]
    pub fn one_at_a_time(cards: &[usize], chunks: usize) -> Schedule {
        let visits =
            (0..chunks).flat_map(|chunk| (0..cards.len()).map(move |stage| (chunk, stage)));
        let slots = visits.map(|(chunk, stage)| {
            let mut slot = [None, None];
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
}

/// The host's times of one slot ([`TracedPipeline::slot_times`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct SlotTime {
    /// The host's work for the slot that both cards waited for: its inputs, where they were not ready.
    pub host: Duration,
    /// Each card's replay, from its start to its end; `None` for an idle card.
    pub replay: [Option<Duration>; 2],
    /// Each card's inputs written before its replay, and its outputs read after it.
    pub write: [Duration; 2],
    pub read: [Duration; 2],
    /// Both cards' inputs written, replays and outputs read.
    pub wall: Duration,
    /// The hop after it, both cards idle; zero without one.
    pub hop: Duration,
}

impl SlotTime {
    /// The least the two replays can have run at the same time: what does not fit in the slot one
    /// after the other.
    pub fn overlap(&self) -> Duration {
        let [a, b] = self.replay.map(Option::unwrap_or_default);
        (a + b).saturating_sub(self.wall)
    }

    /// How much longer one card worked than the other, which waited.
    pub fn difference(&self) -> Duration {
        let [a, b] = self.replay.map(Option::unwrap_or_default);
        a.abs_diff(b)
    }
}

/// A chunk's inputs at `stage`: its tokens, its position and the host's `rows` of it at the first,
/// whose streams are already at the second.
fn chunk_payloads(
    prompt: &[i32],
    chunk: Chunk,
    stage: usize,
    rows: Option<Vec<f32>>,
) -> Vec<Option<InputPayload>> {
    let tokens = match stage {
        0 => padded(prompt, chunk).iter().map(|&t| t as u32).collect(),
        _ => Vec::new(),
    };
    let mut inputs: Vec<_> = chunk_inputs(tokens, chunk).into_iter().map(Some).collect();
    if stage > 0 {
        inputs[0] = None;
    }
    inputs.extend(rows.map(|r| Some(InputPayload::F32(r))));
    inputs
}

/// One stage on its card: its cache and its traces over it.
struct Stage<'m, M: FixedShapeDecoder<B>, B: TracedBackend> {
    model: &'m M,
    _cache: M::Cache,
    set: SharedStateTraces<Key>,
    catch_up: RefCell<CatchUp>,
    /// The second stage's streams a hop writes, by a chunk's rows (`None`: a step's one row):
    /// the input buffer of every trace of that many.
    taken: BTreeMap<Option<usize>, TtTensor>,
}

/// A decoder in two stages, each on a card of one mesh pair (`burn_tt::mesh_pair`), its traces
/// captured once and replayed for any prompt. A prompt's chunks overlap: while the second card runs
/// a chunk's later layers, the first runs the next chunk's earlier ones ([`Schedule`]). A decode step
/// is the two stages in turn. The other way to use two cards, every layer on both
/// (`burn_tt::Topology::TensorParallel`), is [`crate::generate::TracedGenerator`]'s; this one is
/// chosen by loading the model as stages.
///
/// Greedy only: the last stage chooses the token on its card.
pub struct TracedPipeline<'m, M: FixedShapeDecoder<B>, B: TracedBackend = Tt> {
    stages: [Stage<'m, M, B>; 2],
    devices: [TtDevice; 2],
    shapes: Shapes,
    /// As [`crate::generate::TracedGenerator`]'s: what a step's host rows are computed after.
    history: Mutex<Vec<i32>>,
    times: RefCell<Vec<SlotTime>>,
}

impl<'m, B: TracedBackend, M: StagedDecoder<B> + Sync> TracedPipeline<'m, M, B> {
    /// Capture each of `models`' steps and chunks on its card, `devices[0]` the first stage's.
    pub fn new(
        models: [&'m M; 2],
        shapes: &Shapes,
        devices: [TtDevice; 2],
    ) -> Result<Self, GenerateError> {
        let ends = models.map(|m| m.ends());
        if ends != [[true, false], [false, true]] || models[0].width() != models[1].width() {
            return Err(GenerateError::Refused(format!(
                "a pipeline of two stages takes a model's first layers, then its last: {ends:?}"
            )));
        }
        if models.iter().any(|m| m.has_fresh_state()) {
            return Err(GenerateError::Refused(
                "a pipeline of a decoder that starts a prompt apart from its first chunk".into(),
            ));
        }
        if models[1].host_rows() > 0 {
            return Err(GenerateError::Refused(
                "a pipeline whose second stage takes the host's rows".into(),
            ));
        }
        let shapes = shapes.rounded(|l| models[0].length_block(l)).checked()?;
        let stage = |s: usize| {
            let build = || Stage::build(models[s], s, &shapes, &devices[s]);
            match models[s].numerics() {
                Some(numerics) => burn_tt::with_numerics(numerics, build),
                None => build(),
            }
        };
        Ok(Self {
            stages: [stage(0)?, stage(1)?],
            devices,
            shapes,
            history: Mutex::new(Vec::new()),
            times: RefCell::new(Vec::new()),
        })
    }

    pub fn shapes(&self) -> &Shapes {
        &self.shapes
    }

    /// Each card's traces' room ([`burn_tt::SetFootprint`]).
    pub fn footprint(&self) -> Result<[burn_tt::SetFootprint<String>; 2], GenerateError> {
        let [a, b] = &self.stages;
        Ok([a.footprint()?, b.footprint()?])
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

    /// The slots since the last prompt began, in order: the prompt's, then each step's two.
    pub fn slot_times(&self) -> Vec<SlotTime> {
        self.times.borrow().clone()
    }

    /// Feed `prompt` from position 0: the logits after its last token.
    pub fn prefill(&self, prompt: &[i32]) -> Result<Vec<f32>, GenerateError> {
        logits(self.prompt(prompt, 0, None)?)
    }

    /// Feed `prompt` from position 0: the greedy token after its last, chosen on the card.
    pub fn prefill_token(&self, prompt: &[i32]) -> Result<i32, GenerateError> {
        token(self.prompt(prompt, 1, None)?)
    }

    /// [`Self::prefill`] in the slots of `plan`, whatever it would compute ([`Schedule::check`] is the
    /// caller's): a gate's other schedules, the wrong ones it must tell from the right one included.
    #[doc(hidden)]
    pub fn probe_prefill_on(
        &self,
        prompt: &[i32],
        plan: Schedule,
    ) -> Result<Vec<f32>, GenerateError> {
        logits(self.prompt(prompt, 0, Some(plan))?)
    }

    /// One token at `position`, every earlier one already fed: the logits after it.
    pub fn decode(&self, token: i32, position: usize) -> Result<Vec<f32>, GenerateError> {
        logits(self.step(token, position, 0)?)
    }

    /// [`Self::decode`]'s greedy token, chosen on the card.
    pub fn decode_token(&self, fed: i32, position: usize) -> Result<i32, GenerateError> {
        token(self.step(fed, position, 1)?)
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
            tokens: Vec::with_capacity(steps),
        };
        let mut next = 0;
        for step in 0..steps {
            let t0 = Instant::now();
            next = match step {
                0 => self.prefill_token(prompt)?,
                _ => self.decode_token(next, prompt.len() + step - 1)?,
            };
            out.times.push(t0.elapsed());
            out.tokens.push(next);
        }
        Ok(out)
    }

    /// A prompt through both stages, as [`Schedule`] orders its chunks: output `which` of the last
    /// chunk's last stage. `plan`: a gate's schedule instead.
    fn prompt(
        &self,
        prompt: &[i32],
        which: usize,
        plan: Option<Schedule>,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        check_request(prompt, 1, self.shapes.max_len)?;
        let chunks = schedule(prompt.len(), &self.shapes.chunks);
        let plan = plan.unwrap_or_else(|| Schedule::new(&[0, 1], chunks.len()));
        self.times.borrow_mut().clear();
        let model = self.stages[0].model;
        // The chunk that enters the first stage in slot `i`, and the host's rows of it.
        let enters = |i: usize| plan.slots.get(i)?.iter().flatten().find(|v| v.stage == 0);
        let rows = |v: &Visit| {
            let chunk = chunks[v.chunk];
            let fed = &prompt[chunk.start..chunk.start + chunk.n];
            host_rows(model, &prompt[..chunk.start], fed, chunk.c)
        };
        let out = std::thread::scope(|scope| {
            let mut out = None;
            // Each chunk's rows are made while the slot before it runs: made between slots, both
            // cards wait for them.
            let mut ahead = enters(0).map(|v| scope.spawn(move || rows(v)));
            for (i, slot) in plan.slots.iter().enumerate() {
                let t0 = Instant::now();
                let mut made = ahead
                    .take()
                    .and_then(|made| made.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
                // The rest of the prompt's rows once the first chunk's are made, so that its reads
                // do not queue behind theirs (`FixedShapeDecoder::prefetch_host_rows`).
                if let Some(first) = enters(0).filter(|_| i == 0) {
                    let first = chunks[first.chunk];
                    model.prefetch_host_rows(prompt, first.start + first.n);
                }
                ahead = enters(i + 1).map(|v| scope.spawn(move || rows(v)));
                let passes = slot.map(|v| {
                    v.map(|v| {
                        let chunk = chunks[v.chunk];
                        let key = Key::Chunk {
                            c: chunk.c,
                            len: self.shapes.chunk_len(chunk),
                        };
                        let reads = v.chunk + 1 == chunks.len() && v.stage == 1;
                        let rows = if v.stage == 0 { made.take() } else { None };
                        (key, chunk_payloads(prompt, chunk, v.stage, rows), reads)
                    })
                });
                out = self.slot(passes, &[which], t0)?.or(out);
            }
            Ok::<_, GenerateError>(out)
        })?;
        *self.history.lock().unwrap() = prompt.to_vec();
        Ok(out.expect("a prompt has a chunk"))
    }

    /// One token through both stages in turn.
    fn step(
        &self,
        token: i32,
        position: usize,
        which: usize,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        if position >= self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + 1,
                max_len: self.shapes.max_len,
            });
        }
        let t0 = Instant::now();
        let key = Key::Step(self.shapes.step_len(position));
        let at = || Some(InputPayload::Bits(vec![position as u32]));
        let mut first = vec![Some(InputPayload::Bits(vec![token as u32])), at()];
        let model = self.stages[0].model;
        if model.host_rows() > 0 {
            let mut history = self.history.lock().unwrap();
            if history.len() < position {
                return Err(GenerateError::Refused(format!(
                    "a step at position {position} after {} tokens: the host's rows need every \
                     earlier token",
                    history.len()
                )));
            }
            history.truncate(position);
            let rows = host_rows(model, &history, &[token], 1);
            first.extend(rows.map(|r| Some(InputPayload::F32(r))));
            history.push(token);
        }
        self.slot([Some((key, first, false)), None], &[], t0)?;
        let t0 = Instant::now();
        let out = self.slot([None, Some((key, vec![None, at()], true))], &[which], t0)?;
        Ok(out.expect("the last stage's output"))
    }

    /// One slot: each card's pass, if it has one, at once, then the first stage's streams sent to the
    /// second's card. The outputs `which` of the pass that reads them. The host began on its inputs at
    /// `began`.
    #[allow(clippy::type_complexity)]
    fn slot(
        &self,
        passes: [Option<(Key, Vec<Option<InputPayload>>, bool)>; 2],
        which: &[usize],
        began: Instant,
    ) -> Result<Option<Vec<OutputPayload>>, GenerateError> {
        let mut slots = [None, None];
        let mut sent = None;
        let mut reads = false;
        for (s, pass) in passes.into_iter().enumerate() {
            let Some((key, inputs, read)) = pass else {
                continue;
            };
            let trace = self.stages[s].trace(key)?;
            if s == 0 {
                sent = Some((key, trace));
            }
            reads |= read;
            slots[s] = Some(Slot {
                trace,
                inputs,
                outputs: if read { which } else { &[] },
            });
        }
        let t0 = Instant::now();
        let runs = run_slot(self.devices, slots)?;
        let mut time = SlotTime {
            host: t0 - began,
            replay: [0, 1].map(|c| runs[c].as_ref().map(|r| r.replay)),
            write: [0, 1].map(|c| runs[c].as_ref().map_or(Duration::ZERO, |r| r.write)),
            read: [0, 1].map(|c| runs[c].as_ref().map_or(Duration::ZERO, |r| r.read)),
            wall: t0.elapsed(),
            hop: Duration::ZERO,
        };
        if let Some((key, trace)) = sent {
            let t0 = Instant::now();
            let rows = match key {
                Key::Chunk { c, .. } => Some(c),
                _ => None,
            };
            let into = self.stages[1].taken[&rows].clone();
            send_into(&[trace.output_tensor(0)?], &[into])?;
            time.hop = t0.elapsed();
        }
        self.times.borrow_mut().push(time);
        let [_, last] = runs;
        Ok(last.filter(|_| reads).map(|r| r.outputs))
    }
}

impl<'m, B: TracedBackend, M: StagedDecoder<B>> Stage<'m, M, B> {
    /// Stage `s` of two, captured on `device`: as `TracedGenerator`'s build, every shape run eagerly
    /// first, so what the model keeps between calls is made before the captures.
    fn build(
        model: &'m M,
        s: usize,
        shapes: &Shapes,
        device: &TtDevice,
    ) -> Result<Self, GenerateError> {
        use burn_tt::startup::{span, Stage as Time};
        let _build = span(Time::Build);
        let mut cache = model.new_cache(shapes.max_len, device);
        let past = model.catch_up_past(shapes.max_len);
        let keys: Vec<Key> = (shapes.steps.iter().map(|&len| Key::Step(len)))
            .chain(
                shapes
                    .chunk_keys()
                    .into_iter()
                    .map(|(c, len)| Key::Chunk { c, len }),
            )
            .collect();
        // A pass's inputs: what it enters with, its position, a chunk's last row, the host's rows.
        let rows_of = |key: Key| match key {
            Key::Chunk { c, .. } => Some(c),
            _ => None,
        };
        let mut entered: BTreeMap<Option<usize>, Tensor<B, 2>> = BTreeMap::new();
        if s > 0 {
            for &key in &keys {
                let rows = rows_of(key);
                entered.entry(rows).or_insert_with(|| {
                    Tensor::zeros([rows.unwrap_or(1), model.width()], (device, DType::F32))
                });
            }
        }
        let tokens = |key: Key| ids::<B>(&vec![0; rows_of(key).unwrap_or(1)], device);
        let pass = |key: Key,
                    tokens: &Tensor<B, 2, Int>,
                    at: &[Tensor<B, 1, Int>; 2],
                    rows: &Option<Tensor<B, 3>>,
                    cache: &M::Cache| {
            let enter = match entered.get(&rows_of(key)) {
                Some(x) => Enter::Streams(x.clone()),
                None => Enter::Tokens(tokens.clone()),
            };
            let [start, last] = at.clone();
            match key {
                Key::Chunk { len, .. } => {
                    model.chunk_from(enter, start, last, rows.clone(), len, cache)
                }
                Key::Step(len) => model.step_from(enter, start, rows.clone(), len, cache),
                Key::Fresh | Key::CatchUp => unreachable!("not a pass"),
            }
        };
        for &key in &keys {
            let _warm = span(Time::WarmUp);
            noted(format!("stage {s}, warm-up {key:?}"), || {
                let rows = host_tensor(model, &[], &[0], rows_of(key).unwrap_or(1), device);
                let at = [index(0, device), index(0, device)];
                let (y, state) = pass(key, &tokens(key), &at, &rows, &cache);
                cache.set_state(state);
                try_read(y).map_err(|e| GenerateError::Refused(format!("stage {s}, {key:?}: {e}")))
            })?;
        }
        if past.is_some() {
            let _warm = span(Time::WarmUp);
            cache.set_state(model.caught_up(&cache));
        }
        let mut set = SharedStateTraces::new(cache.state().into_iter().map(float).collect())?;
        set.set_plan_scope({
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (std::any::type_name::<M>(), model as *const M as usize, s).hash(&mut h);
            h.finish()
        });
        let taken: BTreeMap<_, _> = entered.iter().map(|(&c, x)| (c, float_input(x))).collect();
        let capture = |set: &mut SharedStateTraces<Key>, key: Key| {
            let fed = tokens(key);
            let at = [index::<B>(0, device), index::<B>(0, device)];
            let rows = host_tensor(model, &[], &[0], rows_of(key).unwrap_or(1), device);
            let mut held = vec![match taken.get(&rows_of(key)) {
                Some(x) => x.clone(),
                None => input(&fed),
            }];
            held.push(input(&at[0]));
            if matches!(key, Key::Chunk { .. }) {
                held.push(input(&at[1]));
            }
            held.extend(rows.as_ref().map(float_input));
            let inputs: Vec<&TtTensor> = held.iter().collect();
            noted(format!("stage {s}, capture {key:?}"), || {
                set.capture(key, &inputs, || {
                    let (y, state) = pass(key, &fed, &at, &rows, &cache);
                    let mut out = vec![float(y.clone())];
                    if model.ends()[1] {
                        out.push(B::int_native(greedy(y).into_primitive()));
                    }
                    (out, state.into_iter().map(float).collect())
                })
            })
            .map(|_| ())
            .map_err(GenerateError::from)
        };
        let is_chunk = |key: &&Key| matches!(key, Key::Chunk { .. });
        for &key in keys.iter().filter(|k| !is_chunk(k)) {
            capture(&mut set, key)?;
        }
        with_chunk_reuse(device, || {
            keys.iter()
                .filter(is_chunk)
                .try_for_each(|&key| capture(&mut set, key))
        })?;
        if past.is_some() {
            let start = input(&index::<B>(0, device));
            noted(format!("stage {s}, capture {:?}", Key::CatchUp), || {
                set.capture(Key::CatchUp, &[&start], || {
                    let state = model.caught_up(&cache);
                    (Vec::new(), state.into_iter().map(float).collect())
                })
            })?;
        }
        Ok(Self {
            model,
            _cache: cache,
            set,
            catch_up: RefCell::new(CatchUp::new(past)),
            taken,
        })
    }

    /// The trace of `key`, the cache caught up for it ([`FixedShapeDecoder::catch_up_past`]).
    fn trace(&self, key: Key) -> Result<&burn_tt::TracedInference, GenerateError> {
        let get = |key: Key| {
            let trace = self.set.get(key);
            trace.ok_or_else(|| GenerateError::Refused(format!("no trace of {key:?}")))
        };
        let trace = get(key)?;
        let (Key::Step(len) | Key::Chunk { len, .. }) = key else {
            return Ok(trace);
        };
        if self.catch_up.borrow_mut().before(len) {
            let start = vec![InputPayload::Bits(vec![0])];
            if let Err(e) = get(Key::CatchUp)?.run_outputs(start, &[]) {
                self.catch_up.borrow_mut().forget();
                return Err(e.into());
            }
        }
        Ok(trace)
    }

    fn footprint(&self) -> Result<burn_tt::SetFootprint<String>, GenerateError> {
        let f = self.set.footprint()?;
        Ok(burn_tt::SetFootprint {
            traces: (f.traces.into_iter())
                .map(|(k, u)| (format!("{k:?}"), u))
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4: layers 0-19, then 20-39.
    const QWEN4: &[usize] = &[0, 1];
    /// Inkling 2 Mini, whose middle layers run three times (`docs/plans/layer-pipeline.md`).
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
                [visit(0, 0), None],
                [visit(1, 0), visit(0, 1)],
                [visit(2, 0), visit(1, 1)],
                [None, visit(2, 1)],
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

    /// Every list of up to seven stages, for a few chunk counts, passes the check.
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
        for cards in [QWEN4, LOOPED] {
            let chunks = 5;
            let good = Schedule::new(cards, chunks);
            let (mut moved, mut kept) = (0, Vec::new());
            for k in 0..good.slots.len() - 1 {
                for card in 0..2 {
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
            // Two stages leave no slack at all. The looped model has idle slots a visit can move
            // into and still follow its input and its state.
            assert!(moved > 0);
            if cards == QWEN4 {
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
                s.slots.insert(2, [None, visit(0, 1)]);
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
                s.slots.push([None, visit(2, 1)]);
            }),
            Err(Fault::InputOverwritten(Visit { chunk: 0, stage: 1 }))
        );
    }
}
