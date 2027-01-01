//! [`GroupTrace`]: one step captured over several cards, and replays of several at once.

use std::sync::Arc;

use burn_backend::TensorMetadata;

use super::{Begin, GroupJob, GroupRun, Members};
use crate::error::TtError;
use crate::server::{
    self, BufferId, BufferName, EngineTrace, InputPayload, OutputKind, OutputPayload,
};
use crate::trace::capture::{
    first_outputs, forgetting_failures, own_buffer, write_back, Copies, Step, Updates,
};
use crate::trace::{Capturing, Donation};
use crate::{TtDevice, TtTensor};

/// A trace of every card's work and the exchanges between them, replayed together: one trace a
/// card, no host step between the cards' parts.
pub struct GroupTrace {
    pub(super) on: Members,
    id: EngineTrace,
    numerics: crate::Numerics,
    /// By card, as its engine numbers them.
    inputs: Vec<Vec<BufferId>>,
    outputs: Vec<Vec<(BufferId, OutputKind)>>,
    in_tensors: Vec<Vec<TtTensor>>,
    out_tensors: Vec<Vec<TtTensor>>,
    _held: Vec<TtTensor>,
    /// Of a trace put back from a snapshot: every buffer its build made (`crate::snapshot`).
    _made: Option<Made>,
}

/// A trace, and each card's outputs of its capture's run.
pub(super) type Taken = (GroupTrace, Vec<Vec<OutputPayload>>);

/// Every buffer a build made.
pub(crate) type Made = Arc<Vec<Arc<crate::tensor::Buffer>>>;

/// A card's part of a [`GroupTrace`]: its inputs, and its outputs with how each is read.
pub(crate) type GroupPart<T> = (Vec<T>, Vec<(OutputKind, T)>);

/// Each tensor's engine buffer number on its own card, in order.
pub(super) fn engine_ids(device: TtDevice, ts: &[TtTensor]) -> Result<Vec<BufferId>, TtError> {
    let callers: Vec<BufferName> = ts.iter().map(|t| t.to_dram().buffer.id).collect();
    server::try_run(device, move |_, ids| ids.all(&callers))?
}

/// A group's open capture. Unless [`OpenCapture::end`] is reached, it is ended on every card and
/// what it captured released: a card left capturing refuses every later read.
struct OpenCapture<'a>(Option<&'a Members>);

impl OpenCapture<'_> {
    fn end(mut self) -> Result<EngineTrace, TtError> {
        let on = self.0.take().expect("a capture is ended once");
        on.run(|g, _| g.end_trace())
    }
}

impl Drop for OpenCapture<'_> {
    fn drop(&mut self) {
        let Some(on) = self.0 else { return };
        // The other cards' queues drained first, as `Members::run` does, whatever state they are in.
        for d in &on.mesh {
            let _ = server::try_run(*d, |_, _| ());
        }
        let _ = server::try_run(on.mesh[0], |e, _| {
            if let Some(g) = e.mesh_group() {
                if let Ok(t) = g.end_trace() {
                    g.release(t);
                }
            }
        });
    }
}

/// The buffers of the outputs `outs[c]` of each card `devices[c]`, and how each is read.
fn outputs_of(
    devices: &[TtDevice],
    outs: &[Vec<TtTensor>],
) -> Result<Vec<Vec<(BufferName, OutputKind)>>, TtError> {
    if outs.len() != devices.len() {
        return Err(TtError::Device(format!(
            "outputs of {} cards from a trace of {}",
            outs.len(),
            devices.len()
        )));
    }
    let of = |(&device, outs): (&TtDevice, &Vec<TtTensor>)| {
        let each = outs.iter().map(|o| {
            let d = o.dram().ok_or_else(|| {
                TtError::Device("a trace output must be computed on the device".into())
            })?;
            if o.device != device || d.transposed {
                return Err(TtError::Device(
                    "a group's trace's outputs are plain tensors on their own card".into(),
                ));
            }
            Ok((d.buffer.id, OutputKind::of(o)))
        });
        each.collect()
    };
    devices.iter().zip(outs).map(of).collect()
}

impl GroupTrace {
    /// Capture `f` on `devices`, cards of one mesh, all of them or some: `inputs[c]` are card `c`'s trace
    /// inputs (each owning its buffer: every replay writes it), and `f` returns each card's
    /// outputs and `(new, state)` pairs to write in place (a training step's parameters, any
    /// card's), as `crate::TracedInference::capture_training`. The capture runs `f` once: each
    /// card's outputs are returned, read back.
    pub fn capture<I: AsRef<[TtTensor]>, O: Into<Vec<Vec<TtTensor>>>>(
        devices: impl AsRef<[TtDevice]>,
        inputs: impl IntoIterator<Item = I>,
        f: impl FnOnce() -> (O, Updates),
    ) -> Result<(Self, Vec<Vec<OutputPayload>>), TtError> {
        let inputs: Vec<I> = inputs.into_iter().collect();
        let inputs: Vec<&[TtTensor]> = inputs.iter().map(I::as_ref).collect();
        let f = || {
            let (outs, updates) = f();
            (outs.into(), updates)
        };
        let (devices, step) = (devices.as_ref(), Step::Training);
        let taken = Self::capture_once(devices, &inputs, &[], Begin::Plain, step, f)?;
        Ok(taken.expect("a plain capture always opens"))
    }

    /// One capture opened as `begin` says, of a step that owns `donated`, the state it writes in
    /// place while it runs ([`super::GroupStateTraces`]). `None` where `begin` has no plan to apply.
    pub(super) fn capture_once(
        devices: &[TtDevice],
        inputs: &[&[TtTensor]],
        donated: &[TtTensor],
        begin: Begin,
        step: Step,
        f: impl FnOnce() -> (Vec<Vec<TtTensor>>, Updates),
    ) -> Result<Option<Taken>, TtError> {
        crate::trace::may_build()?;
        let on = Members::of(devices, "a group's trace")?;
        forgetting_failures(devices, || {
            Self::capture_on(on, inputs, donated, begin, step, f)
        })
    }

    fn capture_on(
        on: Members,
        inputs: &[&[TtTensor]],
        donated: &[TtTensor],
        begin: Begin,
        step: Step,
        f: impl FnOnce() -> (Vec<Vec<TtTensor>>, Updates),
    ) -> Result<Option<Taken>, TtError> {
        let _span = crate::startup::span(crate::startup::Stage::Capture);
        let devices = &on.devices[..];
        if inputs.len() != devices.len() {
            return Err(TtError::Device(format!(
                "inputs of {} cards for a trace of {}",
                inputs.len(),
                devices.len()
            )));
        }
        for (&device, inputs) in devices.iter().zip(inputs) {
            for t in *inputs {
                if t.device != device || !t.is_storable() {
                    return Err(TtError::Device(
                        "a group's trace's inputs are storable tensors on their own card".into(),
                    ));
                }
                server::written_in_place(own_buffer(t, "a trace input")?);
            }
        }
        let in_ids = devices.iter().zip(inputs);
        let in_ids = in_ids.map(|(&d, ins)| engine_ids(d, ins));
        let in_ids = in_ids.collect::<Result<Vec<_>, _>>()?;
        // One contract for the whole graph, on every card (ADR 0006).
        let numerics = devices.iter().map(|&d| crate::numerics(d));
        let numerics = numerics.collect::<Result<Vec<_>, _>>()?;
        if numerics.iter().any(|n| *n != numerics[0]) {
            return Err(TtError::Device(format!(
                "a group's trace under one numeric contract, not {numerics:?}"
            )));
        }
        let donation = Donation::of(donated);
        // The other cards' queues drained, then the capture opened on every card.
        let opened = on.run(move |g, cards| g.begin_trace(cards, begin))?;
        if !opened {
            return Ok(None);
        }
        // The group's capture is one for all the cards, ended by `capture`: a card has none of its own.
        let guards = devices.iter().map(|&d| {
            let mut guard = Capturing::new(d, step == Step::Training);
            guard.open = false;
            guard
        });
        let guards: Vec<_> = guards.collect();
        let capture = OpenCapture(Some(&on));
        let open = |(&d, &n): (&TtDevice, _)| crate::numerics::Capture::open(d, n);
        let mut contracts: Vec<_> = devices.iter().zip(&numerics).map(open).collect();
        let (outs, updates) = f();
        // In the reverse order: each restores the thread's contract the one before it left.
        while contracts.pop().is_some() {}
        drop(donation);
        let held = write_back(updates, devices, Copies::Apart)?;
        let out_info = outputs_of(devices, &outs)?;
        let id = capture.end()?;
        drop(guards);
        let (mut out_ids, mut first) = (Vec::new(), Vec::new());
        for ((&device, outs), wanted) in devices.iter().zip(&outs).zip(out_info) {
            let kinds = wanted.iter().map(|&(_, kind)| kind);
            out_ids.push(engine_ids(device, outs)?.into_iter().zip(kinds).collect());
            first.push(first_outputs(device, wanted)?);
        }
        let trace = GroupTrace {
            on,
            id,
            numerics: numerics[0],
            inputs: in_ids,
            outputs: out_ids,
            in_tensors: inputs.iter().map(|i| i.to_vec()).collect(),
            out_tensors: outs,
            _held: held,
            _made: None,
        };
        Ok(Some((trace, first)))
    }

    pub(crate) fn id(&self) -> EngineTrace {
        self.id
    }

    /// The numeric contract every card's part was captured under ([`crate::TracedInference::numerics`]).
    pub fn numerics(&self) -> crate::Numerics {
        self.numerics
    }

    /// Name the trace in the profile of every one of its cards ([`crate::TracedInference::set_name`]).
    pub fn set_name(&self, name: impl Into<String>) {
        let (id, name) = (self.id, name.into());
        let _ = self.on.run(move |g, _| g.set_trace_name(id, &name));
    }

    /// Each card's ops, in order ([`crate::TracedInference::ops`]); an exchange is one on each of its cards.
    pub fn ops(&self) -> Result<Vec<Vec<tt_kernels::trace::OpRecord>>, TtError> {
        Ok(self.parts_recorded()?.into_iter().map(|p| p.ops).collect())
    }

    /// What the trace costs each unit of each card ([`crate::TracedInference::footprint`]).
    pub fn footprint(&self) -> Result<Vec<Vec<Option<tt_kernels::trace::UnitFootprint>>>, TtError> {
        let parts = self.parts_recorded()?.into_iter();
        Ok(parts.map(|p| p.footprint).collect())
    }

    fn parts_recorded(&self) -> Result<Vec<super::PartRecord>, TtError> {
        let id = self.id;
        self.on.run(move |g, _| g.trace_parts(id))
    }

    /// [`Self::run`] with every card's data movers stamping the replay's entries
    /// ([`crate::TracedInference::run_profiled`], whose limits it has): a profile a card. Silicon only; dev-facing.
    #[doc(hidden)]
    pub fn run_profiled(
        &self,
        inputs: impl IntoIterator<Item = Vec<InputPayload>>,
    ) -> Result<(GroupRun, Vec<tt_kernels::profile::DeviceProfile>), TtError> {
        let inputs = inputs.into_iter();
        let inputs = inputs.map(|of| of.into_iter().map(Some).collect());
        let all: Vec<Vec<usize>> = self
            .outputs
            .iter()
            .map(|o| (0..o.len()).collect())
            .collect();
        let all: Vec<&[usize]> = all.iter().map(Vec::as_slice).collect();
        let job = self.job(inputs.collect(), &all)?;
        self.on.run(move |g, _| g.replay_profiled(&job))
    }

    /// The cards it is of, in the order its capture named them.
    pub(crate) fn devices(&self) -> &[TtDevice] {
        &self.on.devices
    }

    /// Its parts, for a snapshot (`crate::snapshot`).
    pub(crate) fn parts(&self) -> Vec<GroupPart<&TtTensor>> {
        let of = |c: usize| {
            let kinds = self.outputs[c].iter().map(|o| o.1);
            let outputs = kinds.zip(&self.out_tensors[c]).collect();
            (self.in_tensors[c].iter().collect(), outputs)
        };
        (0..self.outputs.len()).map(of).collect()
    }

    /// The trace [`Self::parts`] was of, put back on `devices` as number `id`.
    pub(crate) fn from_parts(
        devices: Vec<TtDevice>,
        id: EngineTrace,
        numerics: crate::Numerics,
        parts: Vec<GroupPart<TtTensor>>,
        made: Made,
    ) -> Result<Self, TtError> {
        let mut trace = GroupTrace {
            on: Members::of(&devices, "a group's trace put back")?,
            id,
            numerics,
            inputs: Vec::new(),
            outputs: Vec::new(),
            in_tensors: Vec::new(),
            out_tensors: Vec::new(),
            _held: Vec::new(),
            _made: Some(made),
        };
        for (c, (inputs, outputs)) in parts.into_iter().enumerate() {
            let device = devices[c];
            let (kinds, outputs): (Vec<_>, Vec<_>) = outputs.into_iter().unzip();
            trace.inputs.push(engine_ids(device, &inputs)?);
            let ids = engine_ids(device, &outputs)?;
            trace.outputs.push(ids.into_iter().zip(kinds).collect());
            trace.in_tensors.push(inputs);
            trace.out_tensors.push(outputs);
        }
        Ok(trace)
    }

    /// Output `i` of card `c` as the buffer the trace writes, holding what the last replay left
    /// there (`crate::TracedInference::output_tensor`): read-only.
    pub fn output_tensor(&self, c: usize, i: usize) -> Result<TtTensor, TtError> {
        let held = &self.out_tensors[c];
        let t = held
            .get(i)
            .ok_or_else(|| TtError::Device(format!("output {i} of {}", held.len())))?;
        let dram = t
            .dram()
            .ok_or_else(|| TtError::Device("a trace output must be on the device".into()))?
            .clone();
        Ok(TtTensor::on_device(dram, t.shape(), t.dtype(), t.device))
    }

    /// Replay with card `c`'s inputs written from `inputs[c]` (one payload a trace input, in
    /// order): each card's outputs, and where its time went.
    pub fn run(
        &self,
        inputs: impl IntoIterator<Item = Vec<InputPayload>>,
    ) -> Result<GroupRun, TtError> {
        let all = self.outputs.iter().map(|o| (0..o.len()).collect());
        let all: Vec<Vec<usize>> = all.collect();
        self.run_outputs(inputs, all)
    }

    /// [`Self::run`] reading back only the outputs `which[c]` names of card `c`'s, in that order.
    pub fn run_outputs<W: AsRef<[usize]>>(
        &self,
        inputs: impl IntoIterator<Item = Vec<InputPayload>>,
        which: impl IntoIterator<Item = W>,
    ) -> Result<GroupRun, TtError> {
        let inputs = inputs.into_iter();
        let inputs = inputs.map(|of| of.into_iter().map(Some).collect());
        let which: Vec<W> = which.into_iter().collect();
        let which: Vec<&[usize]> = which.iter().map(W::as_ref).collect();
        let job = self.job(inputs.collect(), &which)?;
        let mut runs = self.on.run(move |g, _| g.replay(&[job]))?;
        Ok(runs.pop().expect("a run a trace"))
    }

    /// A replay's inputs, `None` for one that holds what it is to read already, and the outputs to
    /// read, as the engines number them.
    fn job(
        &self,
        inputs: Vec<Vec<Option<InputPayload>>>,
        which: &[&[usize]],
    ) -> Result<GroupJob, TtError> {
        let cards = self.on.devices.len();
        if inputs.len() != cards || which.len() != cards {
            return Err(TtError::Device(format!(
                "inputs of {} cards and outputs of {} for a trace of {cards}",
                inputs.len(),
                which.len()
            )));
        }
        let mut ins = Vec::with_capacity(cards);
        for (c, (given, wanted)) in inputs.into_iter().zip(&self.inputs).enumerate() {
            if given.len() != wanted.len() {
                return Err(TtError::Device(format!(
                    "card {c}: {} inputs for a trace of {}",
                    given.len(),
                    wanted.len()
                )));
            }
            let given = wanted.iter().copied().zip(given);
            ins.push(given.filter_map(|(id, x)| Some((id, x?))).collect());
        }
        let mut outs = Vec::with_capacity(cards);
        for (known, which) in self.outputs.iter().zip(which) {
            let named = which.iter().map(|&i| {
                let known = known.get(i).copied();
                known.ok_or_else(|| TtError::Device(format!("output {i} of a card's outputs")))
            });
            outs.push(named.collect::<Result<Vec<_>, _>>()?);
        }
        Ok(GroupJob {
            trace: self.id,
            inputs: ins,
            outputs: outs,
        })
    }
}

/// What a stage of several cards does in a slot ([`run_groups`]).
pub struct GroupSlot<'a> {
    pub trace: &'a GroupTrace,
    /// By card, a payload an input; `None`: what is there.
    pub inputs: Vec<Vec<Option<InputPayload>>>,
    /// By card: the outputs to read.
    pub outputs: Vec<&'a [usize]>,
}

/// [`run_slot`](super::run_slot) of traces of several cards of one mesh, no two of the same card: all replayed at
/// once, each with its own exchanges.
pub fn run_groups(slots: Vec<GroupSlot<'_>>) -> Result<Vec<GroupRun>, TtError> {
    let Some(first) = slots.first() else {
        return Ok(Vec::new());
    };
    let on = &first.trace.on;
    let all = slots.iter().flat_map(|s| &s.trace.on.devices).copied();
    let all = Members::of(&all.collect::<Vec<_>>(), "a slot")?;
    let jobs = slots.into_iter().map(|s| s.trace.job(s.inputs, &s.outputs));
    let jobs = jobs.collect::<Result<Vec<_>, _>>()?;
    debug_assert_eq!(on.mesh, all.mesh);
    all.run(move |g, _| g.replay(&jobs))
}

impl Drop for GroupTrace {
    fn drop(&mut self) {
        let id = self.id;
        server::run_if_attached(self.on.mesh[0], move |e, _| {
            if let Some(g) = e.mesh_group() {
                g.release(id);
            }
        });
    }
}
