//! [`TracedInference`]: a step of many inputs and outputs, captured in one or more passes and replayed.

use burn_backend::TensorMetadata;

use tt_kernels::mesh::Begin;

use super::capture::{first_outputs, forgetting_failures, own_buffer, write_back, Step, Updates};
use super::passes::{capture_planned, Captures};
use super::{may_build, Capturing, Donation};
use crate::error::TtError;
use crate::mesh_group::SlotJob;
use crate::server::{
    self, BufferName, EngineTrace, GenericTraceRun, InputPayload, OutputKind, OutputPayload,
};
use crate::storage::StorageFormat;
use crate::tensor::TtTensor;
use crate::TtDevice;

/// A generalized multi-tensor captured inference trace.
///
/// Supports arbitrary numbers of inputs and outputs of any storable dtype
/// (F32, BF16, I32, Bool). On replay, new inputs are written to the card and
/// the trace is executed via a single `CALL` per tile without any host op
/// building or graph evaluation.
#[derive(Debug)]
pub struct TracedInference {
    pub(super) device: TtDevice,
    id: EngineTrace,
    /// The numeric contract in force while it was captured ([`Self::numerics`]).
    numerics: crate::Numerics,
    inputs: Vec<BufferName>,
    outputs: Vec<(BufferName, OutputKind, [usize; 2])>,
    _held: Vec<TtTensor>,
    /// Of a trace put back from a snapshot: every buffer its build made (`crate::snapshot`).
    _made: Option<std::sync::Arc<Vec<std::sync::Arc<crate::tensor::Buffer>>>>,
}

impl TracedInference {
    /// Capture inference over arbitrary inputs and outputs.
    pub fn capture(
        inputs: &[&TtTensor],
        f: impl FnOnce() -> Vec<TtTensor>,
    ) -> Result<(Self, Vec<OutputPayload>), TtError> {
        Self::capture_with_state(inputs, || (f(), Vec::new()))
    }

    /// [`TracedInference::capture`] of a step that carries state from one run
    /// to the next -- a decoder's key/value cache. `f` returns the outputs and
    /// `(new, state)` pairs: an on-device `copy_into` of each `new` over its
    /// `state` is recorded before the capture ends, so every replay leaves the
    /// state as the step computed it, read by the next replay, with no host
    /// copy. Each `state` must be a tensor the step reads (not one it makes):
    /// it is kept alive by the trace.
    pub fn capture_with_state(
        inputs: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Updates),
    ) -> Result<(Self, Vec<OutputPayload>), TtError> {
        let taken = Self::capture_once(inputs, &[], Begin::Plain, Step::Inference, f)?;
        Ok(taken.expect("a plain capture always begins"))
    }

    /// [`TracedInference::capture_with_state`] of part of a training step whose replays write
    /// the parameters in place, here or in another trace (a data-parallel step's backward pass
    /// and, after the all-reduce, its update): captured as [`TracedTrainingStep`](super::TracedTrainingStep) captures,
    /// so no copy derived from a parameter (a kept transpose, a convolution's relaid weights) is kept
    /// and read stale by a later replay.
    pub fn capture_training(
        inputs: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Updates),
    ) -> Result<(Self, Vec<OutputPayload>), TtError> {
        let taken = Self::capture_once(inputs, &[], Begin::Plain, Step::Training, f)?;
        Ok(taken.expect("a plain capture always begins"))
    }

    /// [`TracedInference::capture_with_state`] of a step whose state is named before it runs, in the captures a
    /// residency plan takes ([`capture_planned`]), `key` its graph's name: `f` runs up to three times.
    ///
    /// `state`, each tensor owning its buffer, is the capture's to write in place
    /// (`docs/guide/attention.md`). A row scatter into one (`scatter_nd` with
    /// `Assign`, a cache write) then writes the state's own buffer instead of a copy of it,
    /// and a `(new, state)` pair over one buffer needs no write-back. A read of a state tensor
    /// after its write, or of a view of it taken before, is refused by name: the step must
    /// read what the write returned. The donation ends with the step, also on an error.
    pub(crate) fn capture_donating_planned(
        inputs: &[&TtTensor],
        state: &[TtTensor],
        key: u64,
        f: impl FnMut() -> (Vec<TtTensor>, Updates),
    ) -> Result<(Self, Vec<OutputPayload>), TtError> {
        let device = device_of(inputs)?;
        let mut step = OneCard {
            device,
            inputs,
            state,
            f,
        };
        capture_planned(&mut step, key)
    }

    /// One capture of `f`, opened as `begin` says. `None` where `begin` has no plan to apply.
    fn capture_once(
        inputs: &[&TtTensor],
        state: &[TtTensor],
        begin: Begin,
        step: Step,
        f: impl FnOnce() -> (Vec<TtTensor>, Updates),
    ) -> Result<Option<(Self, Vec<OutputPayload>)>, TtError> {
        may_build()?;
        let device = device_of(inputs)?;
        forgetting_failures(&[device], || {
            Self::capture_on(device, inputs, state, begin, step, f)
        })
    }

    fn capture_on(
        device: TtDevice,
        inputs: &[&TtTensor],
        state: &[TtTensor],
        begin: Begin,
        step: Step,
        f: impl FnOnce() -> (Vec<TtTensor>, Updates),
    ) -> Result<Option<(Self, Vec<OutputPayload>)>, TtError> {
        let _span = crate::startup::span(crate::startup::Stage::Capture);
        // The contract the graph is built under, frozen into the trace: one for the whole graph.
        let numerics = crate::numerics(device)?;
        let unpacked = |t: &TtTensor| t.is_storable() && t.storage_format() == StorageFormat::F32;
        let mut in_ids = Vec::with_capacity(inputs.len());
        for &input in inputs {
            if input.device != device {
                return Err(TtError::Device(
                    "all trace inputs must belong to the same device".into(),
                ));
            }
            if !unpacked(input) {
                return Err(TtError::Device(
                    "a trace input must be a storable tensor".into(),
                ));
            }
            let id = own_buffer(input, "a trace input")?;
            // Each replay writes it.
            server::written_in_place(id);
            in_ids.push(id);
        }
        for t in state {
            if t.device != device {
                return Err(TtError::Device(
                    "state tensors must belong to the trace device".into(),
                ));
            }
            if !unpacked(t) {
                return Err(TtError::Device(
                    "state written in place must be storable, unpacked tensors".into(),
                ));
            }
            own_buffer(t, "state written in place")?;
        }
        let donation = Donation::of(state);

        let opened = server::run(device, move |e, _| match begin {
            Begin::Plain => e.begin_trace().map(|()| true),
            Begin::Planning => e.begin_trace_planning().map(|()| true),
            Begin::Planned(key) => e.begin_trace_planned(key),
            Begin::Cached(key) => e.begin_trace_cached(key),
        })?;
        if !opened {
            return Ok(None);
        }
        let mut guard = Capturing::new(device, step == Step::Training);
        // A graph is captured under one contract (ADR 0006): `f` may not switch to another.
        let contract = crate::numerics::Capture::open(device, numerics);
        let (outs, updates) = f();
        drop(contract);
        // From here nothing reads the state as the step's: the write-back below reads it as
        // the buffer the next replay finds.
        drop(donation);

        let mut out_info = Vec::with_capacity(outs.len());
        for out in &outs {
            if out.device != device {
                return Err(TtError::Device(
                    "all trace outputs must belong to the trace device".into(),
                ));
            }
            let d = out.dram().ok_or_else(|| {
                TtError::Device("a trace output must be computed on the device".into())
            })?;
            if d.transposed {
                return Err(TtError::Device(
                    "a trace output cannot be a transposed view".into(),
                ));
            }
            let kind = OutputKind::of(out);
            out_info.push((d.buffer.id, kind, [d.buffer.rows, d.buffer.cols]));
        }
        let held_state = write_back(updates, &[device])?;
        guard.open = false;
        let id = server::run(device, |e, _| e.end_trace())?;
        let wanted = out_info.iter().map(|&(id, kind, _)| (id, kind)).collect();
        let first = first_outputs(device, wanted)?;

        let mut held: Vec<TtTensor> = inputs.iter().map(|&t| t.clone()).collect();
        held.extend(outs);
        held.extend(held_state);
        let trace = TracedInference {
            device,
            id,
            numerics,
            inputs: in_ids,
            outputs: out_info,
            _held: held,
            _made: None,
        };
        Ok(Some((trace, first)))
    }

    /// Its parts, for a snapshot (`crate::snapshot`): its inputs' tensors, and its outputs' with
    /// how each is read.
    pub(crate) fn parts(&self) -> (&[TtTensor], Vec<(OutputKind, &TtTensor)>) {
        let (inputs, rest) = self._held.split_at(self.inputs.len());
        let kinds = self.outputs.iter().map(|o| o.1);
        (inputs, kinds.zip(rest).collect())
    }

    /// The trace [`Self::parts`] was of, put back on `device` as number `id`. `None` where a tensor has
    /// no buffer.
    pub(crate) fn from_parts(
        device: TtDevice,
        id: EngineTrace,
        numerics: crate::Numerics,
        inputs: Vec<TtTensor>,
        outputs: Vec<(OutputKind, TtTensor)>,
        made: std::sync::Arc<Vec<std::sync::Arc<crate::tensor::Buffer>>>,
    ) -> Option<Self> {
        let of = |t: &TtTensor| {
            t.dram()
                .map(|d| (d.buffer.id, [d.buffer.rows, d.buffer.cols]))
        };
        let ids = inputs.iter().map(|t| Some(of(t)?.0));
        let ids = ids.collect::<Option<Vec<_>>>()?;
        let outs = outputs.iter().map(|(kind, t)| {
            let (id, dims) = of(t)?;
            Some((id, *kind, dims))
        });
        let outs = outs.collect::<Option<Vec<_>>>()?;
        let outputs = outputs.into_iter().map(|o| o.1);
        Some(TracedInference {
            device,
            id,
            numerics,
            inputs: ids,
            outputs: outs,
            _held: inputs.into_iter().chain(outputs).collect(),
            _made: Some(made),
        })
    }

    /// The trace's number on its device (`burn-tt`'s, not its session's).
    pub fn id(&self) -> EngineTrace {
        self.id
    }

    /// The trace's number in its session's startup records: the `trace` of its
    /// `tt_kernels::startup::TraceRecord`s. On a device of one session (one card); an error on
    /// others.
    pub fn record_id(&self) -> Result<u64, TtError> {
        let id = self.id;
        server::run(self.device, move |e, _| e.trace_record_id(id))
    }

    /// The numeric contract the trace was captured under ([`crate::Numerics`]): every replay
    /// computes what a run under it computes, whatever is in force when it replays.
    pub fn numerics(&self) -> crate::Numerics {
        self.numerics
    }

    /// Name the trace in the profile mode's report (`crate::profile`); it is otherwise reported by
    /// number.
    pub fn set_name(&self, name: impl Into<String>) {
        let (id, name) = (self.id, name.into());
        let _ = server::run(self.device, move |e, _| {
            e.set_trace_name(id, name);
            Ok::<_, TtError>(())
        });
    }

    /// The number and shapes of output tensors, `[rows, cols]`.
    pub fn output_shapes(&self) -> Vec<[usize; 2]> {
        self.outputs.iter().map(|&(_, _, dims)| dims).collect()
    }

    /// The ops the capture recorded, in order: each one's Burn op (or part) as
    /// `label`, and its range of every unit's stream. What a replay runs, op by
    /// op; for profiling a replay (`docs/guide/traced-execution.md`).
    pub fn ops(&self) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let id = self.id;
        server::run(self.device, move |e, _| e.trace_ops(id))
    }

    /// What the trace costs each unit (`None` for a unit it does not use): its stream's GDDR
    /// bytes and the program-cache bytes it holds, beside what every trace on the unit holds
    /// and the cache's size (`Session::trace_footprint`). The program cache is what bounds how
    /// many traces live together.
    pub fn footprint(&self) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let id = self.id;
        server::run(self.device, move |e, _| e.trace_footprint(id))
    }

    /// Replay the trace with new input values.
    pub fn run(&self, inputs: Vec<InputPayload>) -> Result<Vec<OutputPayload>, TtError> {
        self.run_timed(inputs).map(|r| r.outputs)
    }

    /// Replay the trace with timing breakdown across PCIe write, card replay, and output readback.
    pub fn run_timed(&self, inputs: Vec<InputPayload>) -> Result<GenericTraceRun, TtError> {
        let inputs = self.written(inputs)?;
        server::run_generic_trace(self.device, self.id, inputs, self.every_output())
    }

    /// `inputs`, one for each of the trace's in order, with the buffers they are written to.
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
        Ok(self.inputs.iter().copied().zip(inputs).collect())
    }

    fn every_output(&self) -> Vec<(BufferName, OutputKind)> {
        let outputs = self.outputs.iter();
        outputs.map(|&(id, kind, _)| (id, kind)).collect()
    }

    /// The outputs `which` names, in its order.
    fn read(&self, which: &[usize]) -> Result<Vec<(BufferName, OutputKind)>, TtError> {
        let named = which.iter().map(|&i| match self.outputs.get(i) {
            Some(&(id, kind, _)) => Ok((id, kind)),
            None => Err(TtError::Device(format!(
                "output {i} of {}",
                self.outputs.len()
            ))),
        });
        named.collect()
    }

    /// Output `i` as a device tensor of the buffer the trace writes, holding what the last replay
    /// wrote there: a new tensor each call (with no host copy), so an op run on it reads the
    /// card's current data. Kept alive by the trace; an op that writes it in place would change
    /// what the next reader sees, so treat it as read-only. A decode step's logits sampled from on
    /// the card, where the trace left them.
    pub fn output_tensor(&self, i: usize) -> Result<TtTensor, TtError> {
        let held = self
            ._held
            .get(self.inputs.len() + i)
            .filter(|_| i < self.outputs.len())
            .ok_or_else(|| TtError::Device(format!("output {i} of {}", self.outputs.len())))?;
        let dram = held
            .dram()
            .ok_or_else(|| TtError::Device("a trace output must be on the device".into()))?
            .clone();
        Ok(TtTensor::on_device(
            dram,
            held.shape(),
            held.dtype(),
            self.device,
        ))
    }

    /// [`TracedInference::run_timed`] reading back only the outputs `which` names (indices into
    /// the capture's outputs, in the order wanted): a decode step's chosen token without its
    /// logits.
    pub fn run_outputs(
        &self,
        inputs: Vec<InputPayload>,
        which: &[usize],
    ) -> Result<GenericTraceRun, TtError> {
        let (inputs, outputs) = (self.written(inputs)?, self.read(which)?);
        server::run_generic_trace(self.device, self.id, inputs, outputs)
    }

    /// Its replay on `device` in a slot of several cards (`crate::mesh_group::run_slot`): the inputs given
    /// (`None` leaves what the buffer holds) and the outputs `which` names, by the caller's buffers.
    pub(crate) fn job(
        &self,
        device: TtDevice,
        inputs: Vec<Option<InputPayload>>,
        which: &[usize],
    ) -> Result<SlotJob<BufferName>, TtError> {
        if self.device != device || inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "{} inputs on {device} for a trace of {} on {}",
                inputs.len(),
                self.inputs.len(),
                self.device
            )));
        }
        let given = self.inputs.iter().zip(inputs);
        Ok(SlotJob {
            trace: self.id,
            inputs: given.filter_map(|(&b, p)| Some((b, p?))).collect(),
            outputs: self.read(which)?,
        })
    }

    /// [`TracedInference::run_timed`] with every unit's data mover stamping the replay's
    /// entries (`tt_kernels::profile`): where a replay's device time goes, op by op when
    /// read beside [`TracedInference::ops`]. Each unit's buffer holds 1,024 events, so
    /// only a small trace fits (a model of one layer). Silicon only; dev-facing.
    #[doc(hidden)]
    pub fn run_profiled(
        &self,
        inputs: Vec<InputPayload>,
    ) -> Result<(GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
        let inputs = self.written(inputs)?;
        let outputs = self.every_output();
        server::profile_generic_trace(self.device, self.id, inputs, outputs)
    }
}

impl Drop for TracedInference {
    fn drop(&mut self) {
        let id = self.id;
        // A drop never opens a card, and never panics: a detached device has
        // nothing left to release.
        server::run_if_attached(self.device, move |e, _| e.release_trace(id));
    }
}

/// The device of a trace's `inputs`.
fn device_of(inputs: &[&TtTensor]) -> Result<TtDevice, TtError> {
    let first = inputs.first().map(|t| t.device);
    first.ok_or_else(|| TtError::Device("a trace needs at least one input tensor".into()))
}

/// An inference step to capture on one device ([`TracedInference::capture_donating_planned`]).
struct OneCard<'a, F> {
    device: TtDevice,
    inputs: &'a [&'a TtTensor],
    state: &'a [TtTensor],
    f: F,
}

impl<F: FnMut() -> (Vec<TtTensor>, Updates)> Captures for OneCard<'_, F> {
    type Taken = (TracedInference, Vec<OutputPayload>);

    fn device(&self) -> TtDevice {
        self.device
    }
    fn take(&mut self, begin: Begin) -> Result<Option<Self::Taken>, TtError> {
        let (inputs, state) = (self.inputs, self.state);
        TracedInference::capture_once(inputs, state, begin, Step::Inference, &mut self.f)
    }
    fn has_pending_plan(&self) -> Result<bool, TtError> {
        server::try_run(self.device, |e, _| e.has_pending_plan())?
    }
    fn share_scratch(&self, on: bool) -> Result<(), TtError> {
        server::try_run(self.device, move |e, _| e.set_scratch_sharing(on))
    }
    fn spread(&self, on: bool) -> Result<(), TtError> {
        server::try_run(self.device, move |e, _| e.set_spread_capture(on))?
    }
    fn clear_scattered_programs(&self) -> Result<bool, TtError> {
        server::try_run(self.device, |e, _| e.clear_scattered_programs())?
    }
    fn clear_programs(&self) -> Result<(), TtError> {
        server::try_run(self.device, |e, _| e.clear_unprotected_programs())?
    }
}
