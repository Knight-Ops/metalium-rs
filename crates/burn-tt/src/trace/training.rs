//! [`TracedTrainingStep`]: a training step replayed on the card, its numbers and its state carried from step
//! to step.
//!
//! The step is a closure that takes the state (a model and its optimizer, say) one step on. It runs on the
//! host for every step. For the first steps its ops run on the card one by one. Then it is captured, and from
//! there on it is only noted ([`crate::server::note`]): the note gives the numbers that this step computes with,
//! which are written to the card, and shows that the step is still the captured one, which is then replayed.
//!
//! **Numbers.** An optimizer's formulas hold numbers that change from step to step: the learning rate, Adam's
//! bias corrections, a loss scale. Numbers that were the same in every step noted so far are built into the
//! capture. Each of the others is a slot in one small tensor that the ops read; numbers that changed alike share
//! one. On `Tt` a fused op has its numbers built in; one of those that moved is taken out of the fused op, in the
//! notes after it ([`note::apart`]), so it has a slot as the rest do.
//!
//! **State.** A replay leaves the new state in the buffers of the old one. The state that the noted step made is
//! then given these buffers, so [`TracedTrainingStep::state`] is the real state: its tensors are the card's, and
//! what an optimizer counts on the host is right.
//!
//! **What a replay cannot do is refused.** Before each replay the note is compared with the capture's: the ops,
//! their shapes and parameters, where every operand comes from, and every number that has no slot.
//!
//! **The state is not checked and copied as the other captures' is** (`trace/capture.rs`: `replacing`,
//! `write_back`). Those look at tensors a step has made; here the new state is that of a noted step, which has no
//! buffers, and it is checked before anything runs: that it would lie as the old one does, that no two of its
//! tensors part or join, and that nobody outside keeps a view of one. Its copies are one op, into buffers that the
//! capture names for itself, because the names in the state are other ones after every step.

mod state;
mod step_capture;

pub(crate) use state::listed;
pub use state::{tensors_read_by, StepState};

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use burn_backend::TensorMetadata;
use step_capture::{Before, StepCapture};

use super::capture::own_buffer;
use super::Capturing;

use crate::error::TtError;
use crate::server::note::{self, Answers, Noted, Token};
use crate::server::{
    self, BufferId, BufferName, Engine, EngineTrace, GenericTraceRun, InputPayload, OutputKind,
};
use crate::tensor::{Buffer, DramRef, TtTensor};
use crate::TtDevice;

/// A replay's inputs to write and outputs to read, as the engine numbers them.
type Inputs = [(BufferId, InputPayload)];
type Outputs = [(BufferId, OutputKind)];

/// The reply of a replay: its step's loss and times, and what more it was run for.
type Replaying<R> = server::Reply<Result<(StepTiming, R), TtError>>;

/// Steps run op by op before the step has to be one that can be captured.
const EAGER_STEPS: usize = 5;

/// How a step ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepKind {
    /// Its ops one by one.
    #[default]
    Eager,
    /// As the capture's first run.
    Captured,
    /// From the capture.
    Replayed,
}

/// A step's loss, and where its time went.
#[derive(Clone, Debug, Default)]
pub struct StepTiming {
    pub loss: f32,
    pub kind: StepKind,
    /// Running the closure for its numbers and comparing it with the capture, on the host.
    pub note: Duration,
    pub write_inputs: Duration,
    pub replay: Duration,
    pub read_loss: Duration,
}

/// A training step on its way ([`TracedTrainingStep::start`]).
#[must_use = "a step that failed says so here"]
pub struct StartedStep {
    done: server::Reply<Result<(StepTiming, ()), TtError>>,
    kind: StepKind,
    note: Duration,
}

impl StartedStep {
    /// Wait for the step: its loss, or why it failed.
    pub fn wait(self) -> Result<StepTiming, TtError> {
        let (timing, ()) = self.done.wait()??;
        Ok(StepTiming {
            kind: self.kind,
            note: self.note,
            ..timing
        })
    }
}

/// A training step that is captured once and replayed. See the module's documentation.
///
/// ```ignore
/// let mut run = TracedTrainingStep::new(&inputs, Trained { model, optim }, |s, inputs, step| {
///     let loss = loss_of(&s.model, inputs);
///     let grads = GradientsParams::from_grads(loss.backward(), &s.model);
///     s.model = s.optim.step(schedule(step), s.model.clone(), grads);
///     primitive_float(loss)
/// })?;
/// for batch in batches {
///     let loss = run.step(batch)?.loss;
/// }
/// let trained = run.state();
/// ```
pub struct TracedTrainingStep<S, F> {
    device: TtDevice,
    /// Over the caller's buffers, with no copy on the host: each step writes them.
    inputs: Vec<TtTensor>,
    state: S,
    step: F,
    /// Steps taken.
    taken: usize,
    /// Steps taken op by op since there was last a capture.
    eager: usize,
    answers: Answers,
    /// The step last noted.
    last: Option<Arc<Noted>>,
    /// The numbers of the noted steps that were `last` but for them, each with the count of steps before it.
    seen: Vec<(usize, Vec<u32>)>,
    /// Which of these numbers moved before the first of `seen`.
    moved: Vec<bool>,
    /// Which of the numbers offered to fused ops ([`Noted::fused`]) have moved from one step to another.
    apart: Arc<[bool]>,
    capture: Option<Captured>,
    /// What the profile mode calls its captures ([`TracedTrainingStep::set_name`]).
    name: Option<String>,
}

/// A captured step.
struct Captured {
    device: TtDevice,
    /// The contract it was captured under.
    numerics: crate::Numerics,
    trace: EngineTrace,
    noted: Arc<Noted>,
    loss: TtTensor,
    /// Which of the numbers offered to fused ops are not built in ([`TracedTrainingStep::apart`], as it was).
    apart: Arc<[bool]>,
    /// The slot of each of the step's numbers; `None` for one that is built in.
    slots: Vec<Option<usize>>,
    /// The tensor that holds the slots, if there are any.
    numbers: Option<Arc<Buffer>>,
    /// The state's tensors that the step changes, by index, each with the capture's own name for its buffer.
    changed: Vec<(usize, Arc<Buffer>)>,
}

impl Captured {
    /// The value of each slot in a step with `numbers`; an error if a number that is built in has moved, or two
    /// that share a slot have parted.
    fn slot_values(&self, now: &Noted) -> Result<Vec<f32>, String> {
        let count = self.slots.iter().flatten().max().map_or(0, |m| m + 1);
        let mut values = vec![None; count];
        for (i, (slot, n)) in self.slots.iter().zip(&now.numbers).enumerate() {
            let built_in = self.noted.numbers[i].bits;
            let expected = match slot {
                Some(s) => *values[*s].get_or_insert(n.bits),
                None => built_in,
            };
            if expected != n.bits {
                let what = match slot {
                    Some(_) => "shared its number with other ops, whose number is now",
                    None => "has its number built into the capture,",
                };
                return Err(format!(
                    "{} {what} {:?}, and computes with {:?}",
                    now.name(n.op),
                    f32::from_bits(expected),
                    f32::from_bits(n.bits)
                ));
            }
        }
        let bits = values.into_iter().map(Option::unwrap_or_default);
        Ok(bits.map(f32::from_bits).collect())
    }

    /// Why `now` is not the captured step, if it is for a number that a fused op has built in.
    fn moved_in_a_fused_op(&self, now: &Noted) -> Option<String> {
        let (then, now) = (&self.noted.fused, &now.fused);
        if then.len() != now.len() {
            return None;
        }
        let built_in = |i: &usize| !self.apart.get(*i).copied().unwrap_or(false);
        let i = (0..then.len()).find(|i| built_in(i) && then[*i] != now[*i])?;
        Some(format!(
            "number {i} of the step's fused ops is built into the capture, {:?}, and it computes with {:?}",
            f32::from_bits(then[i]),
            f32::from_bits(now[i])
        ))
    }
}

impl Captured {
    fn set_name(&self, name: &str) {
        let (id, name) = (self.trace, name.to_string());
        let _ = server::run(self.device, move |e, _| {
            e.set_trace_name(id, name);
            Ok::<_, TtError>(())
        });
    }
}

impl Drop for Captured {
    fn drop(&mut self) {
        let id = self.trace;
        // A drop never opens a card, and never panics: a detached device has nothing left to release.
        server::run_if_attached(self.device, move |e, _| e.release_trace(id));
    }
}

/// For every number of a step, its slot: numbers that were the same in all of `seen`, and have not `moved` before,
/// have none, and those that changed alike share one.
fn slots_of(seen: &[(usize, Vec<u32>)], moved: &[bool]) -> Vec<Option<usize>> {
    let Some((_, last)) = seen.last() else {
        return Vec::new();
    };
    let mut slots: HashMap<Vec<u32>, usize> = HashMap::new();
    let slot = |i: usize| {
        let values: Vec<u32> = seen.iter().map(|(_, step)| step[i]).collect();
        let changed = moved[i] || values.iter().any(|v| *v != values[0]);
        changed.then(|| {
            let next = slots.len();
            *slots.entry(values).or_insert(next)
        })
    };
    (0..last.len()).map(slot).collect()
}

/// A number's bits without its sign: an op may run as another of the negated number.
fn magnitude(bits: u32) -> u32 {
    bits & 0x7fff_ffff
}

/// A step noted: what it did, and the state it leaves, whose changed tensors have no buffer yet.
struct NotedStep<S> {
    noted: Arc<Noted>,
    state: S,
    before: Vec<TtTensor>,
    after: Vec<TtTensor>,
}

/// The buffer of a tensor that has one.
fn buffer_of(t: &TtTensor) -> Option<BufferName> {
    t.on_card().map(|d| d.buffer.id)
}

/// A tensor of `noted.left`: the loss, then the state's.
const LOSS: usize = 0;

impl<S> NotedStep<S> {
    /// Where the state's tensor `i` comes from.
    fn token(&self, i: usize) -> Token {
        self.noted.left[LOSS + 1 + i]
    }

    /// The state's tensors that the step changes, by index, each buffer once; or why no replay could leave them
    /// in the buffers they had.
    fn changed(&self) -> Result<Vec<usize>, String> {
        if self.before.len() != self.after.len() {
            return Err(format!(
                "the state has {} tensors after it and {} before",
                self.after.len(),
                self.before.len()
            ));
        }
        let mut into: HashMap<Token, BufferName> = HashMap::new();
        let mut from: HashMap<BufferName, usize> = HashMap::new();
        let mut kept = Vec::new();
        let mut changed = Vec::new();
        for i in 0..self.before.len() {
            let old = self.before[i].on_card();
            let token = self.token(i);
            if self.before[i].is_same_as(&self.after[i]) {
                kept.extend(old.map(|d| (i, d.buffer.root().id)));
                continue;
            }
            let Some(old) = old else {
                return Err(format!("tensor {i} of the state was not on the card"));
            };
            if !matches!(token, Token::Result(_)) {
                return Err(format!("tensor {i} of the state becomes {token}"));
            }
            let id = old.buffer.id;
            let first = !into.contains_key(&token) && !from.contains_key(&id);
            if !first && into.get(&token) != Some(&id) {
                return Err(format!(
                    "tensor {i} of the state is one with another, and not before or after"
                ));
            }
            into.insert(token, id);
            from.insert(id, i);
            self.fits(i)?;
            if first {
                changed.push(i);
            }
        }
        match kept.iter().find(|(_, root)| from.contains_key(root)) {
            Some((i, root)) => Err(format!(
                "tensor {i} of the state stays, and is in the buffer of tensor {}, which does not",
                from[root]
            )),
            None => Ok(changed),
        }
    }

    /// Whether the new values of the state's tensor `i` can lie where the old ones do.
    fn fits(&self, i: usize) -> Result<(), String> {
        let (Some(old), Some(new)) = (self.before[i].on_card(), self.after[i].on_card()) else {
            return Err(format!("tensor {i} of the state is not on the card"));
        };
        let laid = |d: &DramRef| (d.transposed, d.buffer.rows, d.buffer.cols, d.buffer.storage);
        if laid(old) != laid(new) || !self.before[i].is_like(&self.after[i]) {
            return Err(format!(
                "tensor {i} of the state changes its shape or its layout"
            ));
        }
        if old.buffer.parent.is_some() {
            return Err(format!("tensor {i} of the state is a view of another"));
        }
        self.before[i].forget_derived();
        match Arc::strong_count(&old.buffer) {
            1 => Ok(()),
            _ => Err(format!(
                "a view of tensor {i} of the state is kept outside the step, which would see the next step's values"
            )),
        }
    }

    /// The new names of the tensors `changed`, each with the capture's for the buffer it is given.
    fn names(&self, changed: &[(usize, Arc<Buffer>)]) -> Vec<(BufferName, BufferName)> {
        let id = |i: &usize| buffer_of(&self.after[*i]);
        let named = changed
            .iter()
            .filter_map(|(i, held)| Some((id(i)?, held.id)));
        named.collect()
    }
}

/// `t` as an input of a traced step: over its own buffer, with no copy on the host, which the first step's data
/// would leave behind.
fn on_card_alone(t: &TtTensor, device: TtDevice) -> Result<TtTensor, TtError> {
    if t.device != device {
        return Err(TtError::Device(
            "all trace inputs must belong to the same device".into(),
        ));
    }
    if !t.is_storable() || t.storage_format() != crate::storage::StorageFormat::F32 {
        return Err(TtError::Device(
            "a trace input must be a storable tensor".into(),
        ));
    }
    server::written_in_place(own_buffer(t, "a trace input")?);
    let dram = t.to_dram().clone();
    Ok(TtTensor::on_device(dram, t.shape(), t.dtype(), device))
}

impl<S, F> TracedTrainingStep<S, F>
where
    S: StepState,
    F: FnMut(&mut S, &[TtTensor], usize) -> TtTensor,
{
    /// A training step that has not run yet: `step` takes `state` one step on, from `inputs` and the count of the
    /// steps before it, and returns the loss.
    ///
    /// `inputs` are resident tensors that own their buffers, of the shapes that [`TracedTrainingStep::step`] is
    /// given data for; each step writes its data over them.
    ///
    /// `step` depends on nothing but its arguments and what the caller sets between steps (a rate that follows
    /// the last loss). It runs once for a replayed step and several times for one that is captured, so what it counts
    /// itself belongs in the state. What it makes on the host is the same in every step (a mask), it reads nothing back
    /// there, and it draws no random numbers.
    pub fn new(inputs: &[&TtTensor], state: S, step: F) -> Result<Self, TtError> {
        let Some(first) = inputs.first() else {
            return Err(TtError::Device(
                "a training trace needs at least one input tensor".into(),
            ));
        };
        let device = first.device;
        if server::cards(device) != 1 || server::on_a_mesh(device) {
            return Err(TtError::unsupported(
                "a traced training step on a device of more than one card",
            ));
        }
        let inputs = inputs.iter().map(|t| on_card_alone(t, device));
        Ok(TracedTrainingStep {
            device,
            inputs: inputs.collect::<Result<_, _>>()?,
            state,
            step,
            taken: 0,
            eager: 0,
            answers: server::run(device, |e, _| Answers::of(e)),
            last: None,
            seen: Vec::new(),
            moved: Vec::new(),
            apart: [].into(),
            capture: None,
            name: None,
        })
    }

    /// The state after the steps taken so far. Its tensors are the card's own, which the next step writes over. A
    /// tensor of it that is kept past that is refused where it is next read: read what is to last to the host (a
    /// record does), or compute a copy.
    pub fn state(&self) -> &S {
        &self.state
    }

    /// Give the capture back, so that the next step is a new one: after a step that
    /// [`TracedTrainingStep::step`] refused with [`TtError::StepChanged`]. The numbers that had moved have slots
    /// in it.
    pub fn capture_again(&mut self) {
        self.capture = None;
        self.eager = 0;
    }

    /// The capture that the next step is replayed from.
    fn captured_step(&self) -> Result<&Captured, TtError> {
        let none = || TtError::Device("no step of this training trace is captured yet".into());
        self.capture.as_ref().ok_or_else(none)
    }

    /// The ops that a replay runs, in order ([`crate::TracedInference::ops`]). An error before a step is captured.
    pub fn ops(&self) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let id = self.captured_step()?.trace;
        server::run(self.device, move |e, _| e.trace_ops(id))
    }

    /// What the capture costs each unit ([`crate::TracedInference::footprint`]). An error before a step is captured.
    pub fn footprint(&self) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let id = self.captured_step()?.trace;
        server::run(self.device, move |e, _| e.trace_footprint(id))
    }

    /// The numeric contract the step was captured under, which every replay computes by, whatever is in force then.
    /// `None` before a step is captured.
    pub fn numerics(&self) -> Option<crate::Numerics> {
        self.capture.as_ref().map(|c| c.numerics)
    }

    /// Name the step in the profile mode's report ([`crate::TracedInference::set_name`]), its later captures too.
    pub fn set_name(&mut self, name: impl Into<String>) {
        let name = name.into();
        if let Some(capture) = &self.capture {
            capture.set_name(&name);
        }
        self.name = Some(name);
    }

    /// Take one step as a replay whose every entry the data movers stamp
    /// ([`crate::TracedInference::run_profiled`], whose limits it has). It is a step like any other: the state is one
    /// on. An error, and no step, before a step is captured. Silicon only; dev-facing.
    #[doc(hidden)]
    pub fn run_profiled(
        &mut self,
        inputs: Vec<InputPayload>,
    ) -> Result<(StepTiming, tt_kernels::profile::DeviceProfile), TtError> {
        self.captured_step()?;
        let inputs = self.written(inputs)?;
        let (done, note) = self.replay(inputs, |e, trace, inputs, out| {
            e.profile_generic_trace(trace, inputs, out)
        })?;
        let (timing, profile) = done.wait()??;
        let kind = StepKind::Replayed;
        Ok((
            StepTiming {
                kind,
                note,
                ..timing
            },
            profile,
        ))
    }

    /// Take one step with `inputs`, one for each input, and wait for it.
    ///
    /// A step that is refused ([`TtError::StepChanged`], or one that cannot be traced) has not run, and the state
    /// is as it was.
    pub fn step(&mut self, inputs: Vec<InputPayload>) -> Result<StepTiming, TtError> {
        self.start(inputs)?.wait()
    }

    /// [`TracedTrainingStep::step`] without the wait: a replay goes on while the host prepares the next step, and
    /// notes it.
    pub fn start(&mut self, inputs: Vec<InputPayload>) -> Result<StartedStep, TtError> {
        let inputs = self.written(inputs)?;
        if self.capture.is_none() {
            return self.first_steps(inputs);
        }
        let (done, note) = self.replay(inputs, |e, trace, inputs, out| {
            Ok((e.run_generic_trace(trace, inputs, out)?, ()))
        })?;
        Ok(StartedStep {
            done,
            kind: StepKind::Replayed,
            note,
        })
    }

    /// `inputs`, one for each of the step's in order, with the buffers they are written to.
    fn written(
        &self,
        inputs: Vec<InputPayload>,
    ) -> Result<Vec<(BufferName, InputPayload)>, TtError> {
        if inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let ids = self.inputs.iter().filter_map(buffer_of);
        Ok(ids.zip(inputs).collect())
    }

    /// Run the step on a copy of the state, on the host alone.
    fn note(&mut self) -> Result<NotedStep<S>, TtError> {
        let before = self.state.tensors();
        // Of two that are one, the first names it.
        let state = before.iter().enumerate().rev();
        let known = state
            .filter_map(|(i, t)| Some((buffer_of(t)?, Token::State(i))))
            .chain(
                self.inputs
                    .iter()
                    .enumerate()
                    .filter_map(|(i, t)| Some((buffer_of(t)?, Token::Input(i)))),
            );
        let apart = self.capture.as_ref().map_or(&self.apart, |c| &c.apart);
        let open = note::note(self.device, known, self.answers, apart.clone())?;
        let _training = Capturing::noting(self.device);
        let mut state = self.state.clone();
        let loss = (self.step)(&mut state, &self.inputs, self.taken);
        let after = state.tensors();
        let left = left_by(&loss, &before, &after);
        open.left(left);
        let noted = open.noted()?;
        if !matches!(noted.left[LOSS], Token::Result(_)) || OutputKind::of(&loss) != OutputKind::F32
        {
            return Err(TtError::Device(
                "a training step's loss must be a float tensor that the step computes".into(),
            ));
        }
        Ok(NotedStep {
            noted: Arc::new(noted),
            state,
            before,
            after,
        })
    }

    /// Keep what `now` computes with. The same step noted twice counts once. Whether a number of a fused op was
    /// found to have moved that was not known to: the next note is another.
    fn saw(&mut self, now: &Arc<Noted>) -> bool {
        let last = self.last.replace(now.clone());
        let last = last.as_deref();
        if last.is_none_or(|last| last.differs(now).is_some()) {
            // This step, noted with other numbers kept apart, is other ops with the same numbers.
            let again = self
                .seen
                .last()
                .is_some_and(|(step, _)| *step == self.taken);
            let moved = last.filter(|_| again);
            let moved = moved.map_or_else(Vec::new, |last| self.moved_numbers(last));
            let has_moved = |bits| moved.contains(&magnitude(bits));
            self.moved = now.numbers.iter().map(|n| has_moved(n.bits)).collect();
            self.seen.clear();
        }
        self.seen.retain(|(step, _)| *step != self.taken);
        let bits = now.numbers.iter().map(|n| n.bits).collect();
        self.seen.push((self.taken, bits));
        let Some(last) = last.filter(|last| last.fused.len() == now.fused.len()) else {
            return false;
        };
        let known = |i| self.apart.get(i).copied().unwrap_or(false);
        let moved = last.fused.iter().zip(&now.fused).enumerate();
        let moved: Arc<[bool]> = moved.map(|(i, (a, b))| known(i) || a != b).collect();
        let more = (0..moved.len()).any(|i| moved[i] && !known(i));
        self.apart = moved;
        more
    }

    /// The magnitudes, in the step `last` noted, of its numbers that have moved: those of ops of their own, and
    /// those that fused ops were offered.
    fn moved_numbers(&self, last: &Noted) -> Vec<u32> {
        let own = slots_of(&self.seen, &self.moved);
        let own = own.iter().zip(&last.numbers);
        let own = own.filter_map(|(slot, n)| slot.map(|_| n.bits));
        let fused = self.apart.iter().zip(&last.fused);
        let fused = fused.filter_map(|(&apart, &bits)| apart.then_some(bits));
        own.chain(fused).map(magnitude).collect()
    }

    /// A step without a capture to replay: op by op, or as the capture once two steps were the same but for their
    /// numbers.
    fn first_steps(
        &mut self,
        inputs: Vec<(BufferName, InputPayload)>,
    ) -> Result<StartedStep, TtError> {
        let t0 = Instant::now();
        // Not the first of all: it often is another than the rest (an optimizer has no moments yet), and it brings
        // onto the card what the step keeps there.
        let noted = match self.taken {
            0 => None,
            _ => {
                let mut now = self.note()?;
                let mut other = self.last.as_ref().and_then(|last| last.differs(&now.noted));
                // Noted as the steps after it will be, for the next to be compared with.
                if self.saw(&now.noted) {
                    now = self.note()?;
                    other = self.last.as_ref().and_then(|last| last.differs(&now.noted));
                    self.saw(&now.noted);
                }
                Some((now, other))
            }
        };
        let note = t0.elapsed();
        let mut unsettled = "it was never noted".to_string();
        let mut ready = None;
        if let Some((now, other)) = noted {
            match (other, now.changed()) {
                (Some(how), _) | (None, Err(how)) => unsettled = how,
                (None, Ok(changed)) if self.seen.len() > 1 => ready = Some((now, changed)),
                (None, Ok(_)) => {}
            }
        }
        if ready.is_none() && self.eager >= EAGER_STEPS {
            return Err(TtError::Device(format!(
                "a training step that is another each time cannot be traced: {unsettled}"
            )));
        }
        let t1 = Instant::now();
        server::try_run(self.device, move |e, ids| {
            ids.healthy()?;
            e.write_inputs(&ids.paired(inputs)?)
        })??;
        let write_inputs = t1.elapsed();
        let t2 = Instant::now();
        let (loss, kind) = match ready {
            Some((noted, changed)) => (self.captured(noted, changed)?, StepKind::Captured),
            None => {
                let mut state = self.state.clone();
                let loss = (self.step)(&mut state, &self.inputs, self.taken);
                self.state = state;
                self.eager += 1;
                self.taken += 1;
                (loss, StepKind::Eager)
            }
        };
        let id = loss.to_dram().buffer.id;
        let done = server::ask(self.device, move |e, ids| {
            ids.healthy()?;
            let read = e.download(ids.get(id)?)?;
            let timing = StepTiming {
                loss: read.first().copied().unwrap_or(f32::NAN),
                write_inputs,
                replay: t2.elapsed(),
                ..StepTiming::default()
            };
            Ok((timing, ()))
        })?;
        Ok(StartedStep { done, kind, note })
    }

    /// Take the step `noted` and keep its ops as the capture, `changed` the state's tensors that it changes: the
    /// loss.
    fn captured(&mut self, noted: NotedStep<S>, changed: Vec<usize>) -> Result<TtTensor, TtError> {
        let device = self.device;
        let slots = slots_of(&self.seen, &self.moved);
        let mut values = vec![0.0; slots.iter().flatten().max().map_or(0, |m| m + 1)];
        for (slot, n) in slots.iter().zip(&noted.noted.numbers) {
            if let Some(s) = slot {
                values[*s] = f32::from_bits(n.bits);
            }
        }
        let numbers = (!values.is_empty()).then(|| server::numbers(device, values));
        let old = |i: usize| noted.before[i].on_card().map(|d| d.buffer.clone());
        let held = changed.iter().filter_map(|&i| Some((i, old(i)?)));
        let held = held.map(|(i, b)| Ok((i, server::named_again(&b)?)));
        let changed = held.collect::<Result<Vec<(usize, Arc<Buffer>)>, TtError>>()?;

        let numerics = crate::numerics(device)?;
        let mut step = StepCapture {
            device,
            numerics,
            noted: &noted.noted,
            apart: &self.apart,
            slots: &slots,
            numbers: numbers.as_ref().map(|n| n.id),
            changed: &changed,
            before: Before::of(&noted.before, &changed)?,
            written: false,
            run: || {
                let mut state = self.state.clone();
                let loss = (self.step)(&mut state, &self.inputs, self.taken);
                let after = state.tensors();
                left_by(&loss, &noted.before, &after);
                (loss, after)
            },
        };
        let taken = step.captured(noted.noted.key());
        if !step.ran() {
            return Err(taken.map_or_else(|e| e, |_| unreachable!("a capture is a run")));
        }

        // The capture's own run has written the state, whether there is a trace of it or not.
        let names = noted.names(&changed);
        let old = changed
            .iter()
            .filter_map(|(i, _)| buffer_of(&noted.before[*i]));
        let old: Vec<BufferName> = old.collect();
        server::run(device, move |_, ids| ids.renamed(&names, &old))?;
        self.state = noted.state;
        self.taken += 1;
        let (trace, loss) = taken?;
        let capture = Captured {
            device,
            numerics,
            trace,
            noted: noted.noted,
            loss: loss.clone(),
            apart: self.apart.clone(),
            slots,
            numbers,
            changed,
        };
        if let Some(name) = &self.name {
            capture.set_name(name);
        }
        self.capture = Some(capture);
        Ok(loss)
    }

    /// Replay the capture for the next step as `run` does, if that is still what the step does: the reply, and how
    /// long the note took.
    fn replay<R: Send + 'static>(
        &mut self,
        inputs: Vec<(BufferName, InputPayload)>,
        run: impl FnOnce(
                &mut dyn Engine,
                EngineTrace,
                &Inputs,
                &Outputs,
            ) -> Result<(GenericTraceRun, R), TtError>
            + Send
            + 'static,
    ) -> Result<(Replaying<R>, Duration), TtError> {
        let t0 = Instant::now();
        let now = self.note()?;
        let Some(capture) = &self.capture else {
            unreachable!("`start` replays only with a capture");
        };
        let changed = capture.changed.iter().map(|(i, _)| *i);
        let moved = capture.moved_in_a_fused_op(&now.noted);
        let values = match moved.or_else(|| capture.noted.differs(&now.noted)) {
            Some(how) => Err(how),
            None => changed
                .clone()
                .try_for_each(|i| now.fits(i))
                .and_then(|()| capture.slot_values(&now.noted)),
        };
        let values = match values {
            Ok(values) => values,
            Err(how) => {
                self.saw(&now.noted);
                return Err(TtError::StepChanged { how });
            }
        };
        let note = t0.elapsed();
        let names = now.names(&capture.changed);
        let old: Vec<BufferName> = changed.filter_map(|i| buffer_of(&now.before[i])).collect();
        let numbers = capture.numbers.as_ref().map(|n| n.id);
        let (trace, loss) = (capture.trace, capture.loss.to_dram().buffer.id);
        let done = server::ask(self.device, move |e, ids| {
            ids.healthy()?;
            ids.renamed(&names, &old)?;
            let inputs = ids.paired(inputs)?;
            let out = [(ids.get(loss)?, OutputKind::F32)];
            let run = || {
                if let Some(n) = numbers {
                    e.write_numbers(ids.get(n)?, &values)?;
                }
                run(e, trace, &inputs, &out)
            };
            let (run, more) = run().map_err(|cause| ids.state_lost(cause))?;
            let loss = run
                .outputs
                .first()
                .and_then(|p| p.as_f32()?.first().copied());
            let timing = StepTiming {
                loss: loss.unwrap_or(f32::NAN),
                write_inputs: run.write,
                replay: run.replay,
                read_loss: run.read,
                ..StepTiming::default()
            };
            Ok((timing, more))
        })?;
        self.state = now.state;
        self.taken += 1;
        Ok((done, note))
    }
}

/// The buffers of what a step leaves, `loss` first, then its state. Those of views are made here, as ops of the
/// step.
fn left_by(loss: &TtTensor, before: &[TtTensor], after: &[TtTensor]) -> Vec<BufferName> {
    let of = |(i, t): (usize, &TtTensor)| match before.get(i) {
        // Never on the card, if it has no buffer: a tensor that the step does not use.
        Some(b) if b.is_same_as(t) => buffer_of(t).unwrap_or(BufferName::NONE),
        _ => t.to_dram().buffer.id,
    };
    let loss = loss.to_dram().buffer.id;
    std::iter::once(loss)
        .chain(after.iter().enumerate().map(of))
        .collect()
}
