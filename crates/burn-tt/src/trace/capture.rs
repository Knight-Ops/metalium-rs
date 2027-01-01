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
    match new.iter().zip(state).position(|(n, s)| !n.is_like(s)) {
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
pub(crate) fn write_back(
    updates: Updates,
    devices: &[TtDevice],
    copies_as: Copies,
) -> Result<Vec<TtTensor>, TtError> {
    let mut held = Vec::with_capacity(2 * updates.len());
    let mut copies: Vec<(TtDevice, Vec<WriteBack>)> =
        devices.iter().map(|&d| (d, Vec::new())).collect();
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
            let from = (n.buffer.id, n.buffer.root().id);
            let of_card = copies.iter_mut().find(|(d, _)| *d == state.device);
            let (_, of_card) = of_card.expect("a card of `devices`, as checked above");
            of_card.push(WriteBack {
                from,
                to: s.buffer.id,
            });
        }
        held.extend([new, state]);
    }
    for (device, copies) in copies {
        match copies_as {
            Copies::Together => {
                for together in in_one_op(copies) {
                    server::copy_all_into(device, together)?;
                }
            }
            Copies::Apart => {
                for copy in copies {
                    server::copy_into(device, copy.from.0, copy.to)?;
                }
            }
        }
    }
    Ok(held)
}

/// How [`write_back`] records a card's copies. Which is faster is measured (`docs/learnings/performance-log.md`,
/// "A trace's state written back in one op").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Copies {
    /// In as few ops as they can be: a decode step's caches.
    Together,
    /// An op a tensor, which joins the op that computed it: the parameters of a training step, each the last of the
    /// optimizer's sums.
    Apart,
}

/// A state tensor's new value, its buffer and the one that buffer is a view of, and the state's buffer.
#[derive(Clone, Copy)]
struct WriteBack {
    from: (BufferName, BufferName),
    to: BufferName,
}

/// `copies` in order, in as few ops as they can be: an op reads nothing that it writes, and writes nothing twice
/// ([`server::copy_all_into`]), as the copies of a state that swaps two of its tensors would.
fn in_one_op(copies: Vec<WriteBack>) -> Vec<Vec<(BufferName, BufferName)>> {
    let mut ops: Vec<Vec<WriteBack>> = Vec::new();
    for copy in copies {
        let meets = |c: &WriteBack| c.to == copy.to || c.to == copy.from.1 || c.from.1 == copy.to;
        match ops.last_mut() {
            Some(op) if !op.iter().any(meets) => op.push(copy),
            _ => ops.push(vec![copy]),
        }
    }
    let pairs = |op: Vec<WriteBack>| op.into_iter().map(|c| (c.from.0, c.to)).collect();
    ops.into_iter().map(pairs).collect()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_share_an_op_unless_one_reads_or_writes_what_another_writes() {
        let b = BufferName::of_number;
        let copy = |from: u64, to: u64| WriteBack {
            from: (b(from), b(from)),
            to: b(to),
        };
        let ops = |copies: &[WriteBack]| -> Vec<usize> {
            in_one_op(copies.to_vec()).iter().map(Vec::len).collect()
        };
        assert_eq!(ops(&[]), [0; 0]);
        assert_eq!(ops(&[copy(10, 1), copy(11, 2), copy(10, 3)]), [3]);
        // A swap, a shift either way, and a second value of one tensor.
        assert_eq!(ops(&[copy(2, 1), copy(1, 2)]), [1, 1]);
        assert_eq!(ops(&[copy(2, 1), copy(3, 2), copy(11, 4)]), [1, 2]);
        assert_eq!(ops(&[copy(10, 1), copy(1, 2)]), [1, 1]);
        assert_eq!(ops(&[copy(10, 1), copy(11, 1)]), [1, 1]);
        // A view of a tensor that the op writes.
        let view = WriteBack {
            from: (b(20), b(1)),
            to: b(2),
        };
        assert_eq!(ops(&[copy(10, 1), view]), [1, 1]);
    }
}
