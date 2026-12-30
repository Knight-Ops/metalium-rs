//! What every capture does, of one card's step or of a group's: whose buffers it takes, the state it writes
//! back, its first run's outputs, and what a refused one leaves.

use std::fmt::Display;

use burn_backend::TensorMetadata;

use crate::error::TtError;
use crate::server::{self, BufferName, OutputKind, OutputPayload};
use crate::tensor::TtTensor;
use crate::TtDevice;

/// The state a step made, each tensor with the one whose buffer it is copied into: `(new, state)`.
pub type Updates = Vec<(TtTensor, TtTensor)>;

/// Whether the replays of a captured step write what other steps derive tensors from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Inference,
    /// They write the parameters in place: nothing derived from one is kept ([`super::capturing_training`]).
    Training,
}

/// The buffer of `t`, its own: not another tensor's seen transposed or by its rows. `what` names it where it is
/// refused.
pub(crate) fn own_buffer(t: &TtTensor, what: impl Display) -> Result<BufferName, TtError> {
    let d = t.to_dram();
    match d.transposed || d.buffer.parent.is_some() {
        true => Err(TtError::Device(format!(
            "{what} must own its buffer: not a transposed or row view"
        ))),
        false => Ok(d.buffer.id),
    }
}

/// `new` as what replaces `state`, tensor by tensor; or why it does not: another count, shape or dtype.
pub(crate) fn replacing(new: Vec<TtTensor>, state: &[TtTensor]) -> Result<Updates, String> {
    if new.len() != state.len() {
        return Err(format!(
            "the step returned {} state tensors for {}",
            new.len(),
            state.len()
        ));
    }
    let like = |a: &TtTensor, b: &TtTensor| a.shape() == b.shape() && a.dtype() == b.dtype();
    match new.iter().zip(state).position(|(n, s)| !like(n, s)) {
        Some(i) => Err(format!(
            "new state {i} is {:?} {:?}, the state {:?} {:?}",
            new[i].shape(),
            new[i].dtype(),
            state[i].shape(),
            state[i].dtype()
        )),
        None => Ok(new.into_iter().zip(state.iter().cloned()).collect()),
    }
}

/// Record the copies of `updates` in the open capture of `devices`, its last ops: every replay then leaves the
/// state as its step computed it. The tensors a trace holds for them.
pub(crate) fn write_back(updates: Updates, devices: &[TtDevice]) -> Result<Vec<TtTensor>, TtError> {
    let mut held = Vec::with_capacity(2 * updates.len());
    for (new, state) in updates {
        if new.device != state.device || !devices.contains(&state.device) {
            return Err(TtError::Device(format!(
                "a state tensor on {} updated from {}, in a trace of {devices:?}",
                state.device, new.device
            )));
        }
        let (n, s) = (new.to_dram(), state.to_dram());
        if n.transposed || s.transposed || s.buffer.parent.is_some() {
            return Err(TtError::Device(
                "state must own its buffer, and neither side be a transposed view".into(),
            ));
        }
        if n.buffer.id == s.buffer.id {
            // The step wrote the state's own buffer: nothing to copy. The buffer is still one whose contents
            // change after it is made.
            server::written_in_place(s.buffer.id);
        } else {
            server::copy_into(state.device, n.buffer.id, s.buffer.id)?;
        }
        held.extend([new, state]);
    }
    Ok(held)
}

/// What the capture's own run left in `outputs`, buffers of `device`.
pub(crate) fn first_outputs(
    device: TtDevice,
    outputs: Vec<(BufferName, OutputKind)>,
) -> Result<Vec<OutputPayload>, TtError> {
    server::try_run(device, move |e, ids| {
        let read = |(id, kind)| {
            let id = ids.get(id)?;
            match kind {
                OutputKind::F32 => e.download(id).map(OutputPayload::F32),
                OutputKind::Bits => e.download_bits(id).map(OutputPayload::Bits),
            }
        };
        outputs.into_iter().map(read).collect()
    })?
}

/// `capture` on `devices`. A refused one kept nothing, so the failures recorded while it ran (the op refused, and
/// any after it) go with it: its caller has the error, and the devices stay usable (another capture, or a
/// generator's smaller chunks after an exchange past its sender's descriptors).
pub(crate) fn forgetting_failures<R>(
    devices: &[TtDevice],
    capture: impl FnOnce() -> Result<R, TtError>,
) -> Result<R, TtError> {
    let before = devices
        .iter()
        .map(|&d| server::try_run(d, |_, ids| ids.first_failure()));
    let before = before.collect::<Result<Vec<_>, _>>()?;
    let taken = capture();
    if taken.is_err() {
        for (&d, before) in devices.iter().zip(before) {
            server::try_run(d, move |_, ids| ids.forget_failures_since(before))?;
        }
    }
    taken
}
