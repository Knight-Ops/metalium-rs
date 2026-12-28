//! Traces through Burn (`tt_kernels::trace`, X4d): a forward pass captured
//! once, then run again on new inputs without the host building any of its
//! ops.
//!
//! ```ignore
//! let (trace, first_logits) = burn_tt::Trace::capture(&x, || model_forward(&x))?;
//! for batch in batches {
//!     let logits: Vec<f32> = trace.run(batch)?;
//! }
//! ```
//!
//! What `capture` and `run` give back is the output's values on the host, not
//! a tensor: the output's buffer is rewritten by every run, so a tensor of it
//! would change under whoever held one -- the aliasing a trace must not let
//! in.
//! The input and output are the capture's, kept alive by the trace; dropping
//! the trace releases it on the device.

use burn_backend::TensorMetadata;

use crate::error::TtError;
use crate::server::{self, BufferId};
use crate::tensor::TtTensor;
use crate::TtDevice;

/// A captured trace: see the module documentation.
#[derive(Debug)]
pub struct Trace {
    device: TtDevice,
    id: u64,
    input: BufferId,
    output: BufferId,
    /// The output as stored, `[rows, cols]`.
    output_dims: [usize; 2],
    /// The capture's input and output, holding their buffers.
    _held: [TtTensor; 2],
}

/// Ends a capture that did not end normally (an op's panic in `f`), so the
/// session is not left capturing.
pub(crate) struct Capturing {
    device: TtDevice,
    pub(crate) open: bool,
    /// A training step's capture ([`TracedTrainingStep`]), counted in
    /// [`TRAINING`].
    training: bool,
}

/// The devices capturing a training step now, in this process (a device once
/// for each open training [`Capturing`]).
static TRAINING: std::sync::Mutex<Vec<TtDevice>> = std::sync::Mutex::new(Vec::new());

/// Is `device` capturing a training step? Its replays write the parameters in
/// place (`copy_into`), so a tensor derived from one and kept (a convolution's
/// relaid weights, `TtTensor::derived`) is neither read nor filled then: the
/// capture recomputes it, and so does each replay. An inference trace's
/// capture uses what is kept: its replays read the parameters as they were,
/// and a later in-place write drops what was derived from them.
pub(crate) fn capturing_training(device: TtDevice) -> bool {
    TRAINING
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&device)
}

impl Capturing {
    pub(crate) fn new(device: TtDevice, training: bool) -> Self {
        if training {
            TRAINING
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(device);
        }
        Capturing {
            device,
            open: true,
            training,
        }
    }
}

impl Drop for Capturing {
    fn drop(&mut self) {
        if self.training {
            let mut c = TRAINING.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(i) = c.iter().position(|&d| d == self.device) {
                c.swap_remove(i);
            }
        }
        if self.open {
            // Whatever it captured, it is no trace: ended, and released.
            if let Some(Ok(id)) = server::run_if_attached(self.device, |e, _| e.end_trace()) {
                server::run_if_attached(self.device, move |e, _| e.release_trace(id));
            }
        }
    }
}

impl Trace {
    /// Capture what `f` computes from `input`, whose device copy the replays
    /// write: `f`'s ops run as usual (the capture is the first run) and its
    /// result, which must be computed on the device, is the trace's output:
    /// its values from the capture's run are returned alongside it, row-major
    /// as stored ([`Trace::output_dims`]).
    ///
    /// Only an F32 tensor the device holds as its own buffer is an input (not
    /// a transposed or row view: a view's slots are another tensor's). An op
    /// in `f` that falls back to the host would need a download, which a
    /// capture refuses: it panics, as a device error in an op does.
    pub fn capture(
        input: &TtTensor,
        f: impl FnOnce() -> TtTensor,
    ) -> Result<(Trace, Vec<f32>), TtError> {
        let device = input.device;
        if !input.is_stored_f32() || input.storage_format() != crate::storage::StorageFormat::F32 {
            return Err(TtError::Device("a trace's input is an F32 tensor".into()));
        }
        let d = input.to_dram();
        if d.transposed || d.buffer.parent.is_some() {
            return Err(TtError::Device(
                "a trace's input must own its buffer: not a transposed or row view".into(),
            ));
        }
        let input_id = d.buffer.id;
        // Each replay writes it.
        server::written_in_place(input_id);
        server::run(device, |e, _| e.begin_trace())?;
        let mut guard = Capturing::new(device, false);
        let out = f();
        let output = match out.dram() {
            Some(d) if !d.transposed && out.device == device && out.is_stored_f32() => {
                Ok((d.buffer.id, [d.buffer.rows, d.buffer.cols]))
            }
            _ => Err(TtError::Device(
                "a trace's output must be F32, computed on its device, untransposed".into(),
            )),
        };
        guard.open = false;
        let ended = server::run(device, |e, _| e.end_trace());
        let ((output, output_dims), id) = (output?, ended?);
        let trace = Trace {
            device,
            id,
            input: input_id,
            output,
            output_dims,
            _held: [input.clone(), out],
        };
        let [r, c] = output_dims;
        let first = server::run(device, move |e, ids| {
            ids.get(output).and_then(|o| e.download(o))
        });
        debug_assert!(first.as_ref().is_ok_and(|v| v.len() == r * c));
        Ok((trace, first?))
    }

    /// The output as stored on the device, `[rows, cols]`: what [`Trace::run`]
    /// returns, row-major.
    pub fn output_dims(&self) -> [usize; 2] {
        self.output_dims
    }

    /// Write `values` (the input's, row-major as stored) into the input,
    /// replay, and read the output back, row-major as stored: one round trip
    /// to the device.
    pub fn run(&self, values: Vec<f32>) -> Result<Vec<f32>, TtError> {
        self.run_timed(values).map(|r| r.output)
    }

    /// [`Trace::run`], with the time the input's write, the replay and the
    /// output's read each took on the device's side.
    pub fn run_timed(&self, values: Vec<f32>) -> Result<server::TraceRun, TtError> {
        let (id, input, output) = (self.id, self.input, self.output);
        server::run(self.device, move |e, ids| {
            ids.healthy()?;
            e.run_trace(id, ids.get(input)?, &values, ids.get(output)?)
        })
    }
}

/// Whether models are to stop being built ([`stop_builds`]).
static BUILDS_STOPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Stop building models in this process, or, with `false`, build them again. A model takes minutes to
/// load and trace, and a process that is told to end meanwhile has to close its cards first: from
/// here every capture is refused by name before it touches its device, so a build ends with an error
/// once the one under way is done. What is built already runs as before.
pub fn stop_builds(stop: bool) {
    BUILDS_STOPPED.store(stop, std::sync::atomic::Ordering::SeqCst);
}

/// An error once [`stop_builds`] was asked for: for a build to call between its slow steps.
pub fn may_build() -> Result<(), TtError> {
    match BUILDS_STOPPED.load(std::sync::atomic::Ordering::SeqCst) {
        true => Err(TtError::Device("building models was stopped".into())),
        false => Ok(()),
    }
}

/// Whether a capture with state named up front writes it in place
/// ([`set_state_in_place`]); on unless a gate turns it off.
static STATE_IN_PLACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Turn off (or back on) writing a capture's state in place, process-wide: off, a
/// [`SharedStateTraces`] capture copies its cache and writes it back after the step, as
/// [`TracedInference::capture_with_state`] does. For gates' negative controls. Dev-facing.
#[doc(hidden)]
pub fn set_state_in_place(on: bool) {
    STATE_IN_PLACE.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// The buffers a capture owns as its state while its step runs ([`server::donate`]), given
/// back when it is dropped, so an error or a panic inside the step cannot leave one donated.
#[derive(Default)]
pub(crate) struct Donation(Vec<server::BufferId>);

impl Donation {
    /// `state`'s own buffers, where a capture writes its state in place ([`set_state_in_place`]).
    pub(crate) fn of(state: &[TtTensor]) -> Self {
        let mut donation = Donation::default();
        if STATE_IN_PLACE.load(std::sync::atomic::Ordering::SeqCst) {
            for t in state {
                donation.give(t.to_dram().buffer.id);
            }
        }
        donation
    }

    fn give(&mut self, id: server::BufferId) {
        server::donate(id);
        self.0.push(id);
    }
}

impl Drop for Donation {
    fn drop(&mut self) {
        for &id in &self.0 {
            server::undonate(id);
        }
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        let id = self.id;
        // A drop never opens a card, and never panics: a detached device has
        // nothing left to release.
        server::run_if_attached(self.device, move |e, _| e.release_trace(id));
    }
}

/// A generalized multi-tensor captured inference trace.
///
/// Supports arbitrary numbers of inputs and outputs of any storable dtype
/// (F32, BF16, I32, Bool). On replay, new inputs are written to the card and
/// the trace is executed via a single `CALL` per tile without any host op
/// building or graph evaluation.
#[derive(Debug)]
pub struct TracedInference {
    device: TtDevice,
    id: u64,
    /// The numeric contract in force while it was captured ([`Self::numerics`]).
    numerics: crate::Numerics,
    inputs: Vec<BufferId>,
    outputs: Vec<(BufferId, server::OutputKind, [usize; 2])>,
    _held: Vec<TtTensor>,
    /// Of a trace put back from a snapshot: every buffer its build made (`crate::snapshot`).
    _made: Option<std::sync::Arc<Vec<std::sync::Arc<crate::tensor::Buffer>>>>,
}

/// The keys of graphs ([`TracedInference::capture_donating_planned`]) whose capture was refused
/// with [`TtError::ProgramsCrowded`]: captured spread since, from their first pass.
fn crowded_graphs() -> std::sync::MutexGuard<'static, std::collections::HashSet<u64>> {
    static CROWDED: std::sync::LazyLock<std::sync::Mutex<std::collections::HashSet<u64>>> =
        std::sync::LazyLock::new(Default::default);
    CROWDED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The name later processes find the residency plan of `name`'s step `key` under
/// ([`SharedStateTraces::set_plan_name`]): with it the contract, and the shape and dtype of each of
/// `tensors`, the step's inputs and state.
pub(crate) fn kept_plan_name<'a>(
    name: &str,
    key: &impl std::fmt::Debug,
    numerics: crate::Numerics,
    tensors: impl Iterator<Item = &'a TtTensor>,
) -> String {
    let named = tt_kernels::cache::Fingerprint::new("graph", 1)
        .with_str(name)
        .with_str(&format!("{key:?} {numerics:?}"));
    tensors
        .fold(named, |n, t| {
            n.with_str(&format!("{:?} {:?}", t.shape(), t.dtype()))
        })
        .hex()
}

/// Which capture [`TracedInference::capture_pass`] begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    /// A plain capture (`Session::begin_trace`).
    Plain,
    /// A plain capture of a training step's part ([`TracedInference::capture_training`]):
    /// nothing derived from a buffer is kept, since the replays write the parameters.
    Training,
    /// A plain capture that plans the next, kept only if it plans nothing
    /// (`Session::begin_trace_planning`).
    Planning,
    /// One that applies that plan, kept under the key if it holds
    /// (`Session::begin_trace_planned_as`).
    Planned(u64),
    /// One that applies the plan kept under the key, with no plan pass
    /// (`Session::begin_trace_cached`).
    Cached(u64),
}

/// Whether a device's traces share their scratch where they reuse it (`Session::set_scratch_sharing`):
/// yes, unless `TT_SCRATCH_SHARING=0`.
pub(crate) fn shares_scratch() -> bool {
    std::env::var("TT_SCRATCH_SHARING").map_or(true, |v| v != "0")
}

impl TracedInference {
    /// Capture inference over arbitrary inputs and outputs.
    pub fn capture(
        inputs: &[&TtTensor],
        f: impl FnOnce() -> Vec<TtTensor>,
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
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
        f: impl FnOnce() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        Self::capture_donating(inputs, &[], f)
    }

    /// [`TracedInference::capture_with_state`] of part of a training step whose replays write
    /// the parameters in place, here or in another trace (a data-parallel step's backward pass
    /// and, after the all-reduce, its update): captured as [`TracedTrainingStep`] captures, so no
    /// copy derived from a parameter (a kept transpose, a convolution's relaid weights) is kept
    /// and read stale by a later replay.
    pub fn capture_training(
        inputs: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        Self::capture_pass(inputs, &[], f, Pass::Training)
            .map(|c| c.expect("a training capture always begins"))
    }

    /// [`TracedInference::capture_with_state`] of a step whose state is named before it runs:
    /// `state`, each tensor owning its buffer, is the capture's to write in place
    /// (`docs/guide/attention.md`). A row scatter into one (`scatter_nd` with
    /// `Assign`, a cache write) then writes the state's own buffer instead of a copy of it,
    /// and a `(new, state)` pair over one buffer needs no write-back. A read of a state tensor
    /// after its write, or of a view of it taken before, is refused by name: the step must
    /// read what the write returned. The donation ends with the step, also on an error.
    pub(crate) fn capture_donating(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        Self::capture_pass(inputs, state, f, Pass::Plain)
            .map(|c| c.expect("a plain capture always begins"))
    }

    /// [`TracedInference::capture_donating`], twice where the device plans captures for L1
    /// residency (`crate::set_residency`, `docs/guide/l1-residency.md`): the plain
    /// capture plans, and a second run of `f` is captured applying the plan, its trace kept in
    /// the plain one's place. The step runs twice, so it must be one whose second run leaves what
    /// its first did: it writes its state, as a decoder's cache row, and does not accumulate
    /// into it. A planned capture that is not its plan's is refused by the session, its reason
    /// printed, and `f` is captured plainly once more: its trace is kept, and the state is what a
    /// plain run leaves.
    ///
    /// `key` names the graph `f` captures (`docs/guide/l1-residency.md`): a plan kept
    /// under it from an earlier capture is applied in one capture, with no plan pass; if the
    /// session refuses it (the graph is not the plan's), it is forgotten and `f` captured twice as
    /// without one.
    pub(crate) fn capture_donating_planned(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        key: u64,
        mut f: impl FnMut() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        let device = inputs
            .first()
            .ok_or_else(|| TtError::Device("a trace needs at least one input tensor".into()))?
            .device;
        // A graph once refused for crowded programs is captured spread from its first pass (its
        // cached plan was made so); the session is left unspread for whatever is captured next.
        if crowded_graphs().contains(&key) {
            server::run(device, |e, _| e.set_spread_capture(true))?;
            crate::startup::note(
                "capture spread",
                std::time::Duration::ZERO,
                "a graph once refused as crowded, captured spread from its first pass",
            );
        }
        let taken = Self::capture_planned_passes(inputs, state, key, &mut f);
        let unspread = server::run(device, |e, _| match e.set_spread_capture(false) {
            Err(TtError::Unsupported { .. }) => Ok(()),
            other => other,
        });
        let taken = taken?;
        unspread?;
        Ok(taken)
    }

    /// The passes of [`TracedInference::capture_donating_planned`].
    fn capture_planned_passes(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        key: u64,
        mut f: impl FnMut() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        match Self::capture_pass_packed(inputs, state, &mut f, Pass::Cached(key), key) {
            Ok(Some(cached)) => return Ok(cached),
            Ok(None) => {}
            Err(e) => {
                eprintln!("burn-tt: the cached residency plan was refused; planning again: {e}");
                crate::startup::note(
                    "capture refused: cached plan",
                    std::time::Duration::ZERO,
                    e.to_string(),
                );
            }
        }
        let (plain, first) = Self::capture_pass_packed(inputs, state, &mut f, Pass::Planning, key)?
            .expect("a plan pass always begins");
        if !server::run(plain.device, |e, _| e.has_pending_plan())? {
            return Ok((plain, first));
        }
        // The plain trace is released before the planned capture: its programs name addresses
        // planned in the whole arena, the planned capture's in a smaller one, and both held at
        // once filled the program cache of a model on 12 tiles. A refused planned capture is
        // captured plainly again (`f` runs a third time, as it may run twice).
        drop(plain);
        match Self::capture_pass_packed(inputs, state, &mut f, Pass::Planned(key), key) {
            Ok(Some(planned)) => Ok(planned),
            refused => {
                if let Err(e) = refused {
                    eprintln!(
                        "burn-tt: the residency-planned capture was refused; capturing plainly: {e}"
                    );
                    crate::startup::note(
                        "capture refused: planned",
                        std::time::Duration::ZERO,
                        e.to_string(),
                    );
                }
                Ok(
                    Self::capture_pass_packed(inputs, state, &mut f, Pass::Plain, key)?
                        .expect("a plain capture always begins"),
                )
            }
        }
    }

    /// [`Self::capture_pass`], taken again if refused for room in a unit's program cache:
    /// - its programs lay scattered there ([`TtError::ProgramsScattered`]): the refusing unit's cache
    ///   cleared first, so its programs pack from the base; the traces kept put theirs back when
    ///   replayed. That unit alone, so that the others' programs stay where those traces hold them;
    ///   every unit's once [`SCATTERED_ALONE`] such captures were refused too. Seen building the 1.7B's batch-32 traces: a chunk's capture beside four steps'
    ///   refused a 13 KB list with 95 KB free in runs of at most 11 KB (runs `1795456764`,
    ///   `1795474286`).
    /// - its own programs fill the unit ([`TtError::ProgramsCrowded`]): with the session's spread
    ///   capture on (`Session::set_spread_capture`), the ops between products dealt from other
    ///   units than the first, which held a part of every op; kept on for the graph's later passes
    ///   and captures ([`crowded_graphs`]). Seen on Qwen4's traced selection past 2,051 tokens:
    ///   refused at 245,504 of unit 0's 245,760 bytes, it fits spread (`docs/guide/traced-execution.md`,
    ///   Programs). Captures that fit stay unspread: spread, Qwen4's decode step is 0.58% slower.
    /// - tensors that outlive it lay in the scratch it shared with the device's other traces
    ///   ([`TtError::Outlived`]): the next capture keeps them out of it.
    fn capture_pass_packed(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        f: &mut impl FnMut() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
        pass: Pass,
        key: u64,
    ) -> Result<Option<(Self, Vec<server::OutputPayload>)>, TtError> {
        let device = inputs
            .first()
            .ok_or_else(|| TtError::Device("a trace needs at least one input tensor".into()))?
            .device;
        server::run(device, |e, _| e.set_scratch_sharing(shares_scratch()));
        let taken = Self::capture_pass_again(device, inputs, state, f, pass, key);
        server::run_if_attached(device, |e, _| e.set_scratch_sharing(false));
        taken
    }

    fn capture_pass_again(
        device: TtDevice,
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        f: &mut impl FnMut() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
        mut pass: Pass,
        key: u64,
    ) -> Result<Option<(Self, Vec<server::OutputPayload>)>, TtError> {
        // The refused capture's own failures (the op refused, and any after it) are forgotten
        // with it (`capture_pass`): the retry takes the whole graph again.
        let (mut cleared, mut spread, mut outlived) = (0, false, 0);
        loop {
            let before = server::run(device, |_, ids| ids.first_failure());
            match Self::capture_pass(inputs, state, &mut *f, pass) {
                // Typed at the capture's end, or under a later op that read the failure.
                Err(e)
                    if cleared <= SCATTERED_ALONE
                        && matches!(e.root(), TtError::ProgramsScattered { .. }) =>
                {
                    cleared += 1;
                    let alone = cleared <= SCATTERED_ALONE;
                    let detail = e.to_string();
                    eprintln!("burn-tt: {detail}; its program cache cleared, capturing again");
                    crate::startup::note(
                        "capture refused: scattered",
                        std::time::Duration::ZERO,
                        detail.clone(),
                    );
                    let alone = server::run(device, move |e, ids| {
                        ids.forget_failures_since(before);
                        if alone && e.clear_scattered_programs()? {
                            return Ok(true);
                        }
                        e.clear_unprotected_programs().map(|()| false)
                    })?;
                    if !alone {
                        cleared = SCATTERED_ALONE + 1;
                    }
                }
                Err(e) if !spread && matches!(e.root(), TtError::ProgramsCrowded { .. }) => {
                    spread = true;
                    let detail = e.to_string();
                    match server::run(device, move |e, ids| {
                        e.set_spread_capture(true)?;
                        ids.forget_failures_since(before);
                        e.clear_unprotected_programs()
                    }) {
                        Ok(()) => {}
                        Err(TtError::Unsupported { .. }) => return Err(e),
                        Err(other) => return Err(other),
                    }
                    eprintln!("burn-tt: {detail}; capturing again with small ops spread");
                    crate::startup::note(
                        "capture refused: crowded, spread",
                        std::time::Duration::ZERO,
                        detail,
                    );
                    crowded_graphs().insert(key);
                }
                Err(e) if outlived < 4 && matches!(e.root(), TtError::Outlived { .. }) => {
                    outlived += 1;
                    crate::startup::note(
                        "capture refused: outlived",
                        std::time::Duration::ZERO,
                        e.to_string(),
                    );
                    // Its plan held, and is kept under its key.
                    if let Pass::Planned(key) = pass {
                        pass = Pass::Cached(key);
                    }
                    server::run(device, move |_, ids| ids.forget_failures_since(before));
                }
                // Refused for good: by name, with what can be done, whoever unwraps it.
                Err(cause)
                    if matches!(
                        cause.root(),
                        TtError::ProgramsScattered { .. } | TtError::ProgramsCrowded { .. }
                    ) =>
                {
                    return Err(TtError::Op {
                        what: "a trace capture refused again for room in a unit's program cache \
                               (the op named below; capture a smaller chunk or fewer layers, or \
                               pin its products' blocks: TT_MATMUL_BLOCK=auto)"
                            .into(),
                        device,
                        cause: std::sync::Arc::new(cause),
                    });
                }
                other => return other,
            }
        }
    }

    /// One capture of `f`, as `pass` says. `None` if planned and there is no plan to apply.
    ///
    /// A refused capture kept nothing, so the failures recorded while it ran (the op refused, and
    /// any after it) go with it: the caller has the error and the attachment stays usable (a
    /// retry, or a generator's smaller chunks, after an exchange past its sender's descriptors).
    fn capture_pass(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
        pass: Pass,
    ) -> Result<Option<(Self, Vec<server::OutputPayload>)>, TtError> {
        may_build()?;
        let Some(device) = inputs.first().map(|t| t.device) else {
            return Err(TtError::Device(
                "a trace needs at least one input tensor".into(),
            ));
        };
        let before = server::run(device, |_, ids| ids.first_failure());
        let got = Self::capture_pass_once(inputs, state, f, pass);
        if got.is_err() {
            server::run(device, move |_, ids| ids.forget_failures_since(before));
        }
        got
    }

    fn capture_pass_once(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
        pass: Pass,
    ) -> Result<Option<(Self, Vec<server::OutputPayload>)>, TtError> {
        let _span = crate::startup::span(crate::startup::Stage::Capture);
        let Some(first_in) = inputs.first() else {
            return Err(TtError::Device(
                "a trace needs at least one input tensor".into(),
            ));
        };
        let device = first_in.device;
        // The contract the graph is built under, frozen into the trace: one for the whole graph.
        let numerics = crate::numerics(device)?;
        let mut in_ids = Vec::with_capacity(inputs.len());
        for &inp in inputs {
            if inp.device != device {
                return Err(TtError::Device(
                    "all trace inputs must belong to the same device".into(),
                ));
            }
            if !inp.is_storable() || inp.storage_format() != crate::storage::StorageFormat::F32 {
                return Err(TtError::Device(
                    "a trace input must be a storable tensor".into(),
                ));
            }
            let d = inp.to_dram();
            if d.transposed || d.buffer.parent.is_some() {
                return Err(TtError::Device(
                    "a trace input must own its buffer: not a transposed or row view".into(),
                ));
            }
            in_ids.push(d.buffer.id);
            // Each replay writes it.
            server::written_in_place(d.buffer.id);
        }

        let mut donation = Donation::default();
        for t in state {
            if t.device != device {
                return Err(TtError::Device(
                    "state tensors must belong to the trace device".into(),
                ));
            }
            if !t.is_storable() || t.storage_format() != crate::storage::StorageFormat::F32 {
                return Err(TtError::Device(
                    "state written in place must be storable, unpacked tensors".into(),
                ));
            }
            let d = t.to_dram();
            if d.transposed || d.buffer.parent.is_some() {
                return Err(TtError::Device(
                    "state written in place must own its buffer: not a transposed or row view"
                        .into(),
                ));
            }
            if STATE_IN_PLACE.load(std::sync::atomic::Ordering::SeqCst) {
                donation.give(d.buffer.id);
            }
        }

        match pass {
            Pass::Planned(key) => {
                if !server::run(device, move |e, _| e.begin_trace_planned(key))? {
                    return Ok(None);
                }
            }
            Pass::Cached(key) => {
                if !server::run(device, move |e, _| e.begin_trace_cached(key))? {
                    return Ok(None);
                }
            }
            Pass::Planning => server::run(device, |e, _| e.begin_trace_planning())?,
            Pass::Plain | Pass::Training => server::run(device, |e, _| e.begin_trace())?,
        }
        let mut guard = Capturing::new(device, pass == Pass::Training);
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
            // A BF16 output is read widened to F32, exactly (each value one it was): its buffer is
            // a BF16 one, which the raw-bits download does not read.
            let kind = if out.is_stored_f32() || out.dtype() == burn_backend::DType::BF16 {
                server::OutputKind::F32
            } else {
                server::OutputKind::Bits
            };
            out_info.push((d.buffer.id, kind, [d.buffer.rows, d.buffer.cols]));
        }
        // The state written back in place, last, as `TracedTrainingStep` writes its parameters.
        let mut held_state = Vec::with_capacity(updates.len() * 2);
        for (new, state) in updates {
            if new.device != device || state.device != device {
                return Err(TtError::Device(
                    "state tensors must belong to the trace device".into(),
                ));
            }
            let (new_d, state_d) = (new.to_dram(), state.to_dram());
            if new_d.transposed || state_d.transposed || state_d.buffer.parent.is_some() {
                return Err(TtError::Device(
                    "state must own its buffer, and neither side be a transposed view".into(),
                ));
            }
            if new_d.buffer.id == state_d.buffer.id {
                // The step wrote the state's own buffer in place: nothing to write back. The
                // buffer is still one whose contents change after it is made.
                server::written_in_place(state_d.buffer.id);
            } else {
                server::copy_into(device, new_d.buffer.id, state_d.buffer.id)?;
            }
            held_state.push(new);
            held_state.push(state);
        }
        guard.open = false;
        let id = server::run(device, |e, _| e.end_trace())?;

        // Download first run's outputs
        let mut first_outputs = Vec::with_capacity(out_info.len());
        for &(out_buf, kind, _) in &out_info {
            let p = server::run(device, move |e, ids| {
                let e_buf = ids.get(out_buf)?;
                match kind {
                    server::OutputKind::F32 => e.download(e_buf).map(server::OutputPayload::F32),
                    server::OutputKind::Bits => {
                        e.download_bits(e_buf).map(server::OutputPayload::Bits)
                    }
                }
            })?;
            first_outputs.push(p);
        }

        let mut held = Vec::with_capacity(inputs.len() + outs.len());
        for inp in inputs {
            held.push((*inp).clone());
        }
        held.extend(outs);
        held.extend(held_state);

        Ok(Some((
            TracedInference {
                device,
                id,
                numerics,
                inputs: in_ids,
                outputs: out_info,
                _held: held,
                _made: None,
            },
            first_outputs,
        )))
    }

    /// Its parts, for a snapshot (`crate::snapshot`): its inputs' tensors, and its outputs' with
    /// how each is read.
    pub(crate) fn parts(&self) -> (&[TtTensor], Vec<(server::OutputKind, &TtTensor)>) {
        let (inputs, rest) = self._held.split_at(self.inputs.len());
        let kinds = self.outputs.iter().map(|o| o.1);
        (inputs, kinds.zip(rest).collect())
    }

    /// The trace [`Self::parts`] was of, put back on `device` as number `id`. `None` where a tensor has
    /// no buffer.
    pub(crate) fn from_parts(
        device: TtDevice,
        id: u64,
        numerics: crate::Numerics,
        inputs: Vec<TtTensor>,
        outputs: Vec<(server::OutputKind, TtTensor)>,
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
    pub fn id(&self) -> u64 {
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
    pub fn run(
        &self,
        inputs: Vec<server::InputPayload>,
    ) -> Result<Vec<server::OutputPayload>, TtError> {
        self.run_timed(inputs).map(|r| r.outputs)
    }

    /// Replay the trace with timing breakdown across PCIe write, card replay, and output readback.
    pub fn run_timed(
        &self,
        inputs: Vec<server::InputPayload>,
    ) -> Result<server::GenericTraceRun, TtError> {
        if inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let in_pairs: Vec<(BufferId, server::InputPayload)> =
            self.inputs.iter().copied().zip(inputs).collect();
        let out_pairs: Vec<(BufferId, server::OutputKind)> = self
            .outputs
            .iter()
            .map(|&(id, kind, _)| (id, kind))
            .collect();
        server::run_generic_trace(self.device, self.id, in_pairs, out_pairs)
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
            held.shape().clone(),
            held.dtype(),
            self.device,
        ))
    }

    /// [`TracedInference::run_timed`] reading back only the outputs `which` names (indices into
    /// the capture's outputs, in the order wanted): a decode step's chosen token without its
    /// logits.
    pub fn run_outputs(
        &self,
        inputs: Vec<server::InputPayload>,
        which: &[usize],
    ) -> Result<server::GenericTraceRun, TtError> {
        if inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let in_pairs: Vec<(BufferId, server::InputPayload)> =
            self.inputs.iter().copied().zip(inputs).collect();
        let out_pairs = which
            .iter()
            .map(|&i| {
                self.outputs
                    .get(i)
                    .map(|&(id, kind, _)| (id, kind))
                    .ok_or_else(|| TtError::Device(format!("output {i} of {}", self.outputs.len())))
            })
            .collect::<Result<Vec<_>, _>>()?;
        server::run_generic_trace(self.device, self.id, in_pairs, out_pairs)
    }

    /// What a replay on `device` is asked for (`crate::mesh_group::run_slot`): the trace's number, the
    /// inputs given, by buffer, and the outputs `which` names.
    #[allow(clippy::type_complexity)]
    pub(crate) fn on(
        &self,
        device: TtDevice,
        inputs: Vec<Option<server::InputPayload>>,
        which: &[usize],
    ) -> Result<
        (
            u64,
            Vec<(BufferId, server::InputPayload)>,
            Vec<(BufferId, server::OutputKind)>,
        ),
        TtError,
    > {
        if self.device != device || inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "{} inputs on {device} for a trace of {} on {}",
                inputs.len(),
                self.inputs.len(),
                self.device
            )));
        }
        let inputs = self.inputs.iter().zip(inputs);
        let inputs = inputs.filter_map(|(&b, p)| p.map(|p| (b, p))).collect();
        let outputs = which
            .iter()
            .map(|&i| {
                self.outputs
                    .get(i)
                    .map(|&(id, kind, _)| (id, kind))
                    .ok_or_else(|| TtError::Device(format!("output {i} of {}", self.outputs.len())))
            })
            .collect::<Result<_, _>>()?;
        Ok((self.id, inputs, outputs))
    }

    /// [`TracedInference::run_timed`] with every unit's data mover stamping the replay's
    /// entries (`tt_kernels::profile`): where a replay's device time goes, op by op when
    /// read beside [`TracedInference::ops`]. Each unit's buffer holds 1,024 events, so
    /// only a small trace fits (a model of one layer). Silicon only; dev-facing.
    #[doc(hidden)]
    pub fn run_profiled(
        &self,
        inputs: Vec<server::InputPayload>,
    ) -> Result<(server::GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
        if inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let in_pairs = self.inputs.iter().copied().zip(inputs).collect();
        let out_pairs = self
            .outputs
            .iter()
            .map(|&(id, kind, _)| (id, kind))
            .collect();
        server::profile_generic_trace(self.device, self.id, in_pairs, out_pairs)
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

/// Overwrite `held`'s buffer with `with`'s, bit for bit, on the card: every trace that reads `held`, a
/// weight say, reads the new values from its next replay on. Both on one card, of one shape, dtype and
/// storage, each its own buffer.
pub fn overwrite(held: &TtTensor, with: &TtTensor) -> Result<(), TtError> {
    let alike = with.device == held.device
        && with.shape() == held.shape()
        && with.dtype() == held.dtype()
        && with.storage_format() == held.storage_format();
    if !alike {
        return Err(TtError::Device(format!(
            "{:?} {:?} {:?} on {} over {:?} {:?} {:?} on {}",
            with.shape(),
            with.dtype(),
            with.storage_format(),
            with.device,
            held.shape(),
            held.dtype(),
            held.storage_format(),
            held.device
        )));
    }
    with.ensure_resident();
    let (to, from) = (held.to_dram(), with.to_dram());
    if [to, from]
        .iter()
        .any(|d| d.transposed || d.buffer.parent.is_some())
    {
        return Err(TtError::Device(
            "an overwritten tensor and its new values own their buffers: no view of another".into(),
        ));
    }
    server::copy_into(held.device, from.buffer.id, to.buffer.id)
}

/// Traces of one step at several shapes that carry the same state: a decoder's
/// prefill chunks of several sizes and its one-token step, all reading and writing
/// one key/value cache. Each trace has a key (a chunk length, say) of the caller's
/// type `K`.
///
/// Every capture is handed the same state tensors and returns the state it computed
/// from them, which its replays copy back over them on the card
/// ([`TracedInference::capture_with_state`]): so whichever trace runs, the next one
/// reads what it left, and the order in which they were captured does not matter. A
/// step must read the state it is given and nothing another capture made (a
/// tensor that held one capture's result is that trace's scratch, rewritten by its
/// replays and by no other trace's).
///
/// Two things to know:
/// - A capture runs its step once, so it writes the state. A model whose state is a
///   cache must not rely on what the cache held before a capture.
/// - Each trace's programs must fit a unit's program cache (240 KiB of L1) alone; the set need
///   not fit together, since a replay puts back what another trace's programs took the room of
///   (`tt_kernels::program_cache`, paged at a switch between traces). A capture that does not
///   fit alone fails the attachment for good (its error is sticky). Measure the set with
///   [`SharedStateTraces::footprint`].
#[derive(Debug)]
pub struct SharedStateTraces<K: Ord + Copy + std::fmt::Debug = usize> {
    device: TtDevice,
    state: Vec<TtTensor>,
    traces: std::collections::BTreeMap<K, TracedInference>,
    /// [`SharedStateTraces::set_plan_scope`].
    plan_scope: u64,
    /// [`SharedStateTraces::set_plan_name`].
    plan_name: Option<String>,
}

impl<K: Ord + Copy + std::fmt::Debug> SharedStateTraces<K> {
    /// A set over `state`: tensors on one device, each holding its own buffer (not a
    /// view), resident there.
    pub fn new(state: Vec<TtTensor>) -> Result<Self, TtError> {
        let Some(first) = state.first() else {
            return Err(TtError::Device(
                "shared-state traces need at least one state tensor".into(),
            ));
        };
        let device = first.device;
        for t in &state {
            if t.device != device {
                return Err(TtError::Device(
                    "shared state must belong to one device".into(),
                ));
            }
            if !t.is_storable() || t.storage_format() != crate::storage::StorageFormat::F32 {
                return Err(TtError::Device(
                    "shared state must be storable, unpacked tensors".into(),
                ));
            }
            t.ensure_resident();
            let d = t.to_dram();
            if d.transposed || d.buffer.parent.is_some() {
                return Err(TtError::Device(
                    "shared state must own its buffers: not a transposed or row view".into(),
                ));
            }
        }
        Ok(Self {
            device,
            state,
            traces: Default::default(),
            plan_scope: 0,
            plan_name: None,
        })
    }

    /// The steps `traces`, put back from a snapshot (`crate::snapshot`) with the state they were
    /// captured over.
    pub fn with_traces(
        mut self,
        traces: impl IntoIterator<Item = (K, TracedInference)>,
    ) -> Result<Self, TtError> {
        for (key, trace) in traces {
            if trace.device != self.device {
                return Err(TtError::Device(format!(
                    "the trace of {key:?} is on another device than its state"
                )));
            }
            self.traces.insert(key, trace);
        }
        Ok(self)
    }

    /// Every step captured and its trace, in the order of their keys.
    pub fn traces(&self) -> impl Iterator<Item = (&K, &TracedInference)> {
        self.traces.iter()
    }

    /// Name what the steps belong to (a model), for the residency plans the device keeps for them:
    /// a plan is reused only by a step of the same key, scope and input and state shapes
    /// (`docs/guide/l1-residency.md`). Two sets of steps that could share a key and
    /// shapes, two models on one device, keep apart by scope. A plan reused by another graph is
    /// refused by the device before any op the graph differs at, and planned again; giving the
    /// scope spares that.
    pub fn set_plan_scope(&mut self, scope: u64) {
        self.plan_scope = scope;
    }

    /// Keep these steps' residency plans for later processes, and capture under an earlier one's
    /// where there is one: a restart then runs each step's capture once, not twice
    /// (`tt_kernels::plan_store`). `name` says whose steps they are, the same in every process: the
    /// model's code and which part of it. With it go the step's key, the contract and every input's
    /// and state's shape and dtype. Two graphs of one name cost each other a refused capture, never
    /// a result.
    pub fn set_plan_name(&mut self, name: impl Into<String>) {
        self.plan_name = Some(name.into());
    }

    /// The state every trace reads and writes back, in the order given to [`Self::new`].
    pub fn state(&self) -> &[TtTensor] {
        &self.state
    }

    /// Overwrite the state with `values`, one for each state tensor in its order, of its shape and
    /// dtype, copied on the card into the state's own buffers (what every later replay reads): a
    /// batch of sequences' caches, each prefilled on its own, put in place before the batch's steps
    /// (`tt_models::batched`). Each value owns its buffer (not a view or a transposed one).
    pub fn write_state(&self, values: &[TtTensor]) -> Result<(), TtError> {
        if values.len() != self.state.len() {
            return Err(TtError::Device(format!(
                "{} values for {} state tensors",
                values.len(),
                self.state.len()
            )));
        }
        let pairs = values.iter().zip(&self.state).enumerate();
        let pairs = pairs.map(|(i, (value, state))| {
            let [from, to] = self.owned_alike(i, value, state)?;
            Ok((from, to))
        });
        server::copy_all_into(self.device, pairs.collect::<Result<_, TtError>>()?)
    }

    /// Copy the state tensors `which` (indices in the state's order) into `copies`, one of each one's
    /// shape and dtype, on the card: what [`Self::restore_state`] puts back.
    pub fn save_state(&self, which: &[usize], copies: &[TtTensor]) -> Result<(), TtError> {
        let pairs = self.chosen(which, copies)?.map(|(i, copy, state)| {
            let [copy, state] = self.owned_alike(i, copy, state)?;
            Ok((state, copy))
        });
        server::copy_all_into(self.device, pairs.collect::<Result<_, TtError>>()?)
    }

    /// Overwrite the state tensors `which` with the `copies` [`Self::save_state`] made of them, in
    /// place: every later replay reads them.
    pub fn restore_state(&self, which: &[usize], copies: &[TtTensor]) -> Result<(), TtError> {
        let pairs = self.chosen(which, copies)?.map(|(i, copy, state)| {
            let [copy, state] = self.owned_alike(i, copy, state)?;
            Ok((copy, state))
        });
        server::copy_all_into(self.device, pairs.collect::<Result<_, TtError>>()?)
    }

    /// Each of the state tensors `which`, with its index and its copy.
    fn chosen<'a>(
        &'a self,
        which: &'a [usize],
        copies: &'a [TtTensor],
    ) -> Result<impl Iterator<Item = (usize, &'a TtTensor, &'a TtTensor)>, TtError> {
        if which.len() != copies.len() || which.iter().any(|&i| i >= self.state.len()) {
            return Err(TtError::Device(format!(
                "{} copies for the state tensors {which:?} of {}",
                copies.len(),
                self.state.len()
            )));
        }
        let each = which.iter().zip(copies);
        Ok(each.map(|(&i, copy)| (i, copy, &self.state[i])))
    }

    /// The buffers of `value` and of `state`, state tensor `i`: alike, on this set's device, and
    /// `value` owning its own.
    fn owned_alike(
        &self,
        i: usize,
        value: &TtTensor,
        state: &TtTensor,
    ) -> Result<[server::BufferId; 2], TtError> {
        if value.device != self.device
            || value.shape() != state.shape()
            || value.dtype() != state.dtype()
            || !value.is_storable()
            || value.storage_format() != state.storage_format()
        {
            return Err(TtError::Device(format!(
                "state value {i}: {:?} {:?} on {:?} for a state of {:?} {:?}",
                value.shape(),
                value.dtype(),
                value.device,
                state.shape(),
                state.dtype()
            )));
        }
        value.ensure_resident();
        let d = value.to_dram();
        if d.transposed || d.buffer.parent.is_some() {
            return Err(TtError::Device(format!(
                "state value {i} must own its buffer: not a transposed or row view"
            )));
        }
        Ok([d.buffer.id, state.to_dram().buffer.id])
    }

    /// `rows` rows of state tensor `i`'s matrix (its dimensions but the last, in order), from row `at`
    /// on, copied on the card to or from `page` at row `page_at`: whole tile rows, of its columns,
    /// dtype and storage. `out`: from the state. Every other row of both is left as it is.
    pub fn copy_state_rows(
        &self,
        i: usize,
        at: usize,
        page: &TtTensor,
        page_at: usize,
        rows: usize,
        out: bool,
    ) -> Result<(), TtError> {
        let state = self
            .state
            .get(i)
            .ok_or_else(|| TtError::Device(format!("no state tensor {i}")))?;
        page.ensure_resident();
        let (p, s) = (page.to_dram(), state.to_dram());
        if page.device != self.device
            || page.dtype() != state.dtype()
            || !page.is_storable()
            || page.storage_format() != state.storage_format()
            || p.transposed
            || s.transposed
            || p.buffer.cols != s.buffer.cols
            || [at, page_at, rows].iter().any(|r| r % 32 != 0)
            || rows == 0
            || at + rows > s.buffer.rows
            || page_at + rows > p.buffer.rows
        {
            return Err(TtError::Device(format!(
                "{rows} rows of state {i} from {at} ({:?} {:?}) and of a page from {page_at} ({:?} {:?})",
                state.shape(),
                state.dtype(),
                page.shape(),
                page.dtype()
            )));
        }
        let (state_rows, _) = server::slice_rows(self.device, s.buffer.id, at, rows);
        let (page_rows, _) = server::slice_rows(self.device, p.buffer.id, page_at, rows);
        let copied = match out {
            true => server::copy_into(self.device, state_rows, page_rows),
            false => server::copy_into(self.device, page_rows, state_rows),
        };
        server::free(self.device, state_rows);
        server::free(self.device, page_rows);
        // What is kept on the host from what was written is stale.
        server::written_in_place(if out { p.buffer.id } else { s.buffer.id });
        copied
    }

    /// `rows` rows of state tensor `i`'s matrix from row `at` on, as [`Self::copy_state_rows`] names them,
    /// for [`crate::rows_to_host`] and back.
    pub fn state_rows(&self, i: usize, at: usize, rows: usize) -> Result<crate::TileRows, TtError> {
        let state = self
            .state
            .get(i)
            .ok_or_else(|| TtError::Device(format!("no state tensor {i}")))?;
        crate::TileRows::of(state, at, rows)
    }

    /// Overwrite block `index` of each state tensor along its first dimension with `values`, one
    /// for each state tensor in its order: of its shape with a first dimension of 1, its dtype and
    /// its storage. Each value is copied on the card into a row view of the state's own buffer,
    /// and every other block is left as it is.
    ///
    /// A batch's sequence put in its slot of the batch's cache after its prefill
    /// (`tt_models::batched`): the copy moves only the sequence's block. A block of whole tile
    /// rows of the state's matrix is a tile copy into a row view of it; any other (a cache of
    /// fewer positions than a tile row) is the in-place row scatter of a decode step's cache
    /// write (`Session::scatter_rows_into`), its rows' indices uploaded. Each value must own its
    /// buffer (not a view or a transposed one).
    pub fn write_state_block(&self, index: usize, values: &[TtTensor]) -> Result<(), TtError> {
        self.move_state_block(index, values, true)
    }

    /// [`Self::write_state_block`]'s reverse: `values` overwritten with block `index` of the state,
    /// which is left as it is. Only of a block of whole tile rows.
    pub fn read_state_block(&self, index: usize, values: &[TtTensor]) -> Result<(), TtError> {
        self.move_state_block(index, values, false)
    }

    fn move_state_block(
        &self,
        index: usize,
        values: &[TtTensor],
        write: bool,
    ) -> Result<(), TtError> {
        if values.len() != self.state.len() {
            return Err(TtError::Device(format!(
                "{} values for {} state tensors",
                values.len(),
                self.state.len()
            )));
        }
        // One op for all of them: by itself each costs the host a list a unit.
        let (mut pairs, mut views) = (Vec::new(), Vec::new());
        let asked = self.block_pairs(index, values, write, &mut pairs, &mut views);
        let copied = asked.and_then(|()| server::copy_all_into(self.device, pairs));
        for view in views {
            server::free(self.device, view);
        }
        copied
    }

    /// The copies of [`Self::move_state_block`] and the views of the state they name; a block that is not
    /// whole tile rows is written here.
    fn block_pairs(
        &self,
        index: usize,
        values: &[TtTensor],
        write: bool,
        pairs: &mut Vec<(BufferId, BufferId)>,
        views: &mut Vec<BufferId>,
    ) -> Result<(), TtError> {
        for (i, (value, state)) in values.iter().zip(&self.state).enumerate() {
            let (vs, ss) = (value.shape().to_vec(), state.shape().to_vec());
            let blocks = ss.first().copied().unwrap_or(0);
            if value.device != self.device
                || vs.len() != ss.len()
                || vs.first() != Some(&1)
                || vs[1..] != ss[1..]
                || index >= blocks
                || value.dtype() != state.dtype()
                || !value.is_storable()
                || value.storage_format() != state.storage_format()
            {
                return Err(TtError::Device(format!(
                    "state value {i}: {vs:?} {:?} on {:?} for block {index} of a state of {ss:?} {:?}",
                    value.dtype(),
                    value.device,
                    state.dtype()
                )));
            }
            value.ensure_resident();
            let (d, s) = (value.to_dram(), state.to_dram());
            if d.transposed || d.buffer.parent.is_some() {
                return Err(TtError::Device(format!(
                    "state value {i} must own its buffer: not a transposed or row view"
                )));
            }
            let (rows, cols) = (d.buffer.rows, d.buffer.cols);
            if s.transposed || s.buffer.rows != blocks * rows || s.buffer.cols != cols {
                return Err(TtError::Device(format!(
                    "state {i}: a block of {rows} x {cols} for a matrix of {} x {} in {blocks} blocks",
                    s.buffer.rows, s.buffer.cols
                )));
            }
            if rows % 32 == 0 {
                let (view, _) = server::slice_rows(self.device, s.buffer.id, index * rows, rows);
                views.push(view);
                pairs.push(match write {
                    true => (d.buffer.id, view),
                    false => (view, d.buffer.id),
                });
                if write {
                    // What is kept on the host from the state (a plain transpose, derived tensors)
                    // is stale: the view's write is its parent's.
                    server::written_in_place(s.buffer.id);
                }
            } else if !write {
                return Err(TtError::Device(format!(
                    "state {i}: a block of {rows} rows read back, not whole tile rows"
                )));
            } else {
                let at: Vec<i32> = (index * rows..(index + 1) * rows)
                    .map(|r| r as i32)
                    .collect();
                let indices = crate::ops::int::int_from_data(
                    burn_backend::TensorData::new(at, [rows, 1]),
                    &self.device,
                );
                let indices = crate::ops::plain_dram(&indices);
                let values = server::BlockArg {
                    id: d.buffer.id,
                    at: [0, 0],
                    dims: [rows, cols],
                };
                server::write_state_rows(self.device, s.buffer.id, indices.buffer.id, values)?;
            }
        }
        Ok(())
    }

    /// Capture the step keyed `key` over `inputs`: `f` reads [`Self::state`] and returns
    /// the outputs and the new state, one tensor for each state tensor in its order and of
    /// its shape and dtype. Returns the capture's own outputs (its first run).
    ///
    /// Where the device plans captures for L1 residency (`crate::set_residency`), `f` runs twice
    /// ([`TracedInference::capture_donating_planned`]): a step that writes its state, not one
    /// that accumulates into it. Once a capture of the same key over inputs and state of the same
    /// shapes has been planned on the device, `f` runs once, under that plan.
    pub fn capture(
        &mut self,
        key: K,
        inputs: &[&TtTensor],
        mut f: impl FnMut() -> (Vec<TtTensor>, Vec<TtTensor>),
    ) -> Result<Vec<server::OutputPayload>, TtError> {
        if self.traces.contains_key(&key) {
            return Err(TtError::Device(format!(
                "a trace keyed {key:?} is already in the set"
            )));
        }
        let state = self.state.clone();
        let mut mismatch = None;
        let donated: Vec<&TtTensor> = self.state.iter().collect();
        // The graph's name for its residency plan: the step's key and what it reads.
        let plan_key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            // The contract too: a plan made under one is never applied to a graph built under
            // the other, whose ops may differ.
            let numerics = crate::numerics(self.device)?;
            (self.plan_scope, format!("{key:?}"), numerics).hash(&mut h);
            for t in inputs.iter().copied().chain(&self.state) {
                (t.shape(), format!("{:?}", t.dtype())).hash(&mut h);
            }
            h.finish()
        };
        if let Some(name) = &self.plan_name {
            let tensors = inputs.iter().copied().chain(&self.state);
            let named = kept_plan_name(name, &key, crate::numerics(self.device)?, tensors);
            server::run(self.device, move |e, _| e.keep_plan_as(plan_key, &named))?;
        }
        let held: Vec<K> = self.traces.keys().copied().collect();
        let (trace, first) =
            TracedInference::capture_donating_planned(inputs, &donated, plan_key, || {
                let (outs, new) = f();
                if new.len() != state.len() {
                    mismatch = Some(format!(
                        "the step returned {} state tensors for {}",
                        new.len(),
                        state.len()
                    ));
                } else if let Some(i) = (0..new.len()).find(|&i| {
                    new[i].shape() != state[i].shape() || new[i].dtype() != state[i].dtype()
                }) {
                    mismatch = Some(format!(
                        "new state {i} is {:?} {:?}, the state {:?} {:?}",
                        new[i].shape(),
                        new[i].dtype(),
                        state[i].shape(),
                        state[i].dtype()
                    ));
                }
                if mismatch.is_some() {
                    // Nothing written back: the trace is dropped below.
                    return (outs, Vec::new());
                }
                (outs, new.into_iter().zip(state.iter().cloned()).collect())
            })
            // Which trace failed, and which hold the program cache beside it.
            .map_err(|cause| TtError::Op {
                what: format!("the capture of {key:?} beside the traces {held:?}"),
                device: self.device,
                cause: std::sync::Arc::new(cause),
            })?;
        if let Some(why) = mismatch {
            drop(trace);
            return Err(TtError::Device(why));
        }
        trace.set_name(format!("{key:?}"));
        self.traces.insert(key, trace);
        Ok(first)
    }

    /// Take the trace keyed `key` out of the set (dropped, it is released).
    pub fn remove(&mut self, key: K) -> Option<TracedInference> {
        self.traces.remove(&key)
    }

    /// The trace keyed `key`.
    pub fn get(&self, key: K) -> Option<&TracedInference> {
        self.traces.get(&key)
    }

    /// The keys captured, ascending.
    pub fn keys(&self) -> Vec<K> {
        self.traces.keys().copied().collect()
    }

    /// What the set costs each unit ([`TracedInference::footprint`], per trace).
    pub fn footprint(&self) -> Result<SetFootprint<K>, TtError> {
        let mut traces = Vec::with_capacity(self.traces.len());
        for (&key, t) in &self.traces {
            traces.push((key, t.footprint()?));
        }
        Ok(SetFootprint { traces })
    }

    /// The device the set runs on.
    pub fn device(&self) -> TtDevice {
        self.device
    }
}

/// What a [`SharedStateTraces`] costs: each trace's per-unit footprint, by key.
#[derive(Clone, Debug)]
pub struct SetFootprint<K = usize> {
    pub traces: Vec<(K, Vec<Option<tt_kernels::trace::UnitFootprint>>)>,
}

impl<K> SetFootprint<K> {
    /// The most program-cache bytes every live trace holds on any one unit, and that
    /// cache's size: the bound on how many traces fit together.
    pub fn cache_held_bytes(&self) -> (u64, u64) {
        self.units()
            .map(|u| (u.cache_held_bytes, u.cache_bytes))
            .max()
            .unwrap_or_default()
    }

    /// The GDDR bytes of every trace's streams and sections, on every unit.
    pub fn gddr_bytes(&self) -> u64 {
        self.units().map(|u| u.gddr_bytes).sum()
    }

    fn units(&self) -> impl Iterator<Item = &tt_kernels::trace::UnitFootprint> {
        self.traces.iter().flat_map(|(_, u)| u.iter().flatten())
    }
}

/// GDDR bytes free on `device`, on its fullest channel and in all, once what is queued has run.
/// Dev-facing: what a run leaves (`docs/guide/attention.md`).
#[doc(hidden)]
pub fn gddr_free_bytes(device: TtDevice) -> Result<(u64, u64), TtError> {
    server::run(device, move |e, _| e.gddr_free_bytes())
}

/// `device`'s session host stages so far (`Session::host_times`): each stage's name, its time in
/// ms, its count and its write calls. Dev-facing: snapshots around a run tell which stage a
/// slowdown is in.
#[doc(hidden)]
pub fn host_stage_times(device: TtDevice) -> Result<Vec<(String, f64, u64, u64)>, TtError> {
    server::run(device, move |e, _| e.host_stage_times())
}

/// Give `device`'s timestamper `bytes` of L1 per tile, taken from the top of the program
/// cache (`Session::set_profile_buffer`; `None` restores the fixed 1,024-event buffer), so
/// [`TracedInference::run_profiled`] can stamp a larger replay. Call it before the capture:
/// it empties the program cache, and it is refused while a trace lives. Dev-facing.
#[doc(hidden)]
pub fn set_profile_buffer(device: TtDevice, bytes: Option<u64>) -> Result<(), TtError> {
    server::run(device, move |e, _| e.set_profile_buffer(bytes))
}

/// Count what each op of every trace captured on `device` from here on moves through GDDR, as the
/// profile mode does, without it (`Session::set_count_trace_bytes`): read back as each op's
/// `bytes` from [`TracedInference::ops`]. Host work only, so the simulator runs it. Dev-facing.
#[doc(hidden)]
pub fn set_count_trace_bytes(device: TtDevice, on: bool) -> Result<(), TtError> {
    server::run(device, move |e, _| e.set_count_trace_bytes(on))
}

/// Let the traces captured on `device` from here on reuse their own tensors' GDDR
/// (`Session::set_capture_reuse`, `docs/guide/l1-residency.md`): an intermediate freed during
/// a capture gives its slots to the capture's later ops, so a trace holds about what one layer's
/// intermediates take, not every layer's. Such a capture is planned for L1 residency too.
/// Returns the previous setting. Dev-facing.
#[doc(hidden)]
pub fn set_capture_reuse(device: TtDevice, on: bool) -> Result<bool, TtError> {
    server::run(device, move |e, _| e.set_capture_reuse(on))
}

/// Evict every unit's unprotected programs on `device`, including those live traces hold
/// (`Session::clear_unprotected_programs`; replays restore their own): lets the next capture pack
/// its programs from the cache base and begin a program segment without first hitting
/// [`TtError::ProgramsScattered`]. Dev-facing.
#[doc(hidden)]
pub fn clear_unprotected_programs(device: TtDevice) -> Result<(), TtError> {
    server::run(device, |e, _| e.clear_unprotected_programs())
}

/// Keep `bytes` at the top of each unit's L1 arena for a persistent region in every trace captured
/// on `device` from here on (`Session::set_l1_region`; 0 keeps none): the captured ops plan below
/// it, and a capture with an op that does not is refused by name.
/// `docs/guide/l1-residency.md`. Dev-facing.
#[doc(hidden)]
pub fn set_l1_region(device: TtDevice, bytes: u64) -> Result<(), TtError> {
    server::run(device, move |e, _| e.set_l1_region(bytes))
}

/// Plan captures on `device` from here on for L1 residency, in a region of at most `bytes` a unit
/// (0 turns it off; on when the device attaches, unless `TT_RESIDENCY=0`;
/// `Session::set_residency`, `docs/guide/l1-residency.md`). A capture that can run its
/// step twice ([`SharedStateTraces::capture`]) then keeps the planned trace, whose tensors move
/// between units' L1 where the plan says, and its plan, so a later capture of the same step runs
/// it once. Dev-facing.
#[doc(hidden)]
pub fn set_residency(device: TtDevice, bytes: u64) -> Result<(), TtError> {
    server::run(device, move |e, _| e.set_residency(bytes))
}

/// How many captures `device`'s session has begun, refused ones included
/// (`Session::probe_captures`): a gate counting what a build captured. Dev-facing.
#[doc(hidden)]
pub fn probe_captures(device: TtDevice) -> Result<u64, TtError> {
    server::run(device, |e, _| e.probe_captures())
}

/// How often a capture refused as scattered is taken again with only the units that refused it
/// cleared (`Session::clear_scattered_programs`), one more a time, before every unit is.
const SCATTERED_ALONE: u32 = 3;

/// Program bytes `device`'s trace replays have put back in the units' program caches since the
/// session opened: what paging the traces' programs costs a replay when they do not fit the cache
/// together. The host's writes (`Session::restored_bytes`, the card idle meanwhile), then the B
/// movers' copies from GDDR (`Session::mover_restored_bytes`). Dev-facing.
#[doc(hidden)]
pub fn probe_restored_bytes(device: TtDevice) -> Result<(u64, u64), TtError> {
    server::run(device, |e, _| e.probe_restored_bytes())
}

/// What every unit's program cache on `device` recorded since the last call, in unit order, and
/// logging on or off from here (`tt_kernels::program_cache::Event`): what a failed build's
/// program caches did. Dev-facing.
#[doc(hidden)]
pub fn probe_program_log(
    device: TtDevice,
    on: bool,
) -> Result<Vec<Vec<tt_kernels::program_cache::Event>>, TtError> {
    server::run(device, move |e, _| e.probe_program_log(on))
}

/// Every unit's NC waits since they were last taken, in tile cycles, zeroed: what B's waits for
/// its writer core are made of (`tt_kernels::session::Session::probe_nc_waits`; counted only by
/// firmware built with the profile feature). Dev-facing.
#[doc(hidden)]
pub fn probe_nc_waits(device: TtDevice) -> Result<Vec<[u32; 8]>, TtError> {
    server::run(device, |e, _| e.probe_nc_waits())
}

/// Detailed timing breakdown of a traced training step.
#[derive(Clone, Debug, Default)]
pub struct StepTiming {
    pub loss: f32,
    pub write_inputs: std::time::Duration,
    pub replay: std::time::Duration,
    pub read_loss: std::time::Duration,
}

/// A captured training step trace with automated in-place parameter writeback.
///
/// Packages forward pass, loss calculation, backward pass, optimizer parameter
/// updates, and parameter buffer writebacks into a single hardware command
/// stream. On replay, the host only streams new batch inputs and calls `Session::replay`.
#[derive(Debug)]
pub struct TracedTrainingStep {
    device: TtDevice,
    id: u64,
    inputs: Vec<BufferId>,
    loss: BufferId,
    _held: Vec<TtTensor>,
}

impl TracedTrainingStep {
    /// Capture a training step.
    ///
    /// `inputs`: batch input tensors resident on the device.
    /// `f`: training step closure returning `(loss, updates)`, where `updates`
    /// contains `(new_param, orig_param)` pairs. An on-device `copy_into`
    /// is recorded for every pair before ending capture, ensuring hardware
    /// replays update the original parameter buffers in-place.
    pub fn capture(
        inputs: &[&TtTensor],
        f: impl FnOnce() -> (TtTensor, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, f32), TtError> {
        let Some(first_in) = inputs.first() else {
            return Err(TtError::Device(
                "a training trace needs at least one input tensor".into(),
            ));
        };
        let device = first_in.device;
        let mut in_ids = Vec::with_capacity(inputs.len());
        for &inp in inputs {
            if inp.device != device {
                return Err(TtError::Device(
                    "all trace inputs must belong to the same device".into(),
                ));
            }
            if !inp.is_storable() || inp.storage_format() != crate::storage::StorageFormat::F32 {
                return Err(TtError::Device(
                    "a trace input must be a storable tensor".into(),
                ));
            }
            let d = inp.to_dram();
            if d.transposed || d.buffer.parent.is_some() {
                return Err(TtError::Device(
                    "a trace input must own its buffer: not a transposed or row view".into(),
                ));
            }
            in_ids.push(d.buffer.id);
            // Each replay writes it.
            server::written_in_place(d.buffer.id);
        }

        server::run(device, |e, _| e.begin_trace())?;
        let mut guard = Capturing::new(device, true);

        let (loss, updates) = f();

        if loss.device != device {
            return Err(TtError::Device(
                "the loss tensor must belong to the trace device".into(),
            ));
        }
        let loss_dram = loss.dram().ok_or_else(|| {
            TtError::Device("the loss tensor must be computed on the device".into())
        })?;
        if loss_dram.transposed {
            return Err(TtError::Device(
                "the loss tensor cannot be transposed".into(),
            ));
        }
        let loss_id = loss_dram.buffer.id;

        // Perform in-place copy_into for every parameter update before ending trace!
        let mut held_params = Vec::with_capacity(updates.len() * 2);
        for (new_param, orig_param) in updates {
            if new_param.device != device || orig_param.device != device {
                return Err(TtError::Device(
                    "parameter update tensors must belong to the trace device".into(),
                ));
            }
            let new_d = new_param.to_dram();
            let orig_d = orig_param.to_dram();
            if new_d.transposed || orig_d.transposed {
                return Err(TtError::Device(
                    "parameter tensors cannot be transposed views for copy_into".into(),
                ));
            }
            let (new_id, orig_id) = (new_d.buffer.id, orig_d.buffer.id);
            server::copy_into(device, new_id, orig_id)?;
            held_params.push(new_param);
            held_params.push(orig_param);
        }

        guard.open = false;
        let id = server::run(device, |e, _| e.end_trace())?;

        // Download step 0 loss scalar
        let first_loss_data = server::run(device, move |e, ids| e.download(ids.get(loss_id)?))?;
        let first_loss = *first_loss_data.first().unwrap_or(&f32::NAN);

        let mut held = Vec::with_capacity(inputs.len() + 1 + held_params.len());
        for inp in inputs {
            held.push((*inp).clone());
        }
        held.push(loss);
        held.extend(held_params);

        Ok((
            TracedTrainingStep {
                device,
                id,
                inputs: in_ids,
                loss: loss_id,
                _held: held,
            },
            first_loss,
        ))
    }

    /// Replay the entire training step with new batch inputs.
    pub fn step(&self, inputs: Vec<server::InputPayload>) -> Result<StepTiming, TtError> {
        if inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let in_pairs: Vec<(BufferId, server::InputPayload)> =
            self.inputs.iter().copied().zip(inputs).collect();
        let out_pairs = vec![(self.loss, server::OutputKind::F32)];
        let run = server::run_generic_trace(self.device, self.id, in_pairs, out_pairs)?;
        let loss = run
            .outputs
            .first()
            .and_then(|p| p.as_f32())
            .and_then(|v| v.first().copied())
            .unwrap_or(f32::NAN);
        Ok(StepTiming {
            loss,
            write_inputs: run.write,
            replay: run.replay,
            read_loss: run.read,
        })
    }
}

impl Drop for TracedTrainingStep {
    fn drop(&mut self) {
        let id = self.id;
        // A drop never opens a card, and never panics: a detached device has
        // nothing left to release.
        server::run_if_attached(self.device, move |e, _| e.release_trace(id));
    }
}
