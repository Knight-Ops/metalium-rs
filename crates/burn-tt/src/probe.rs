//! The free-op probe: a fusion family's bound, measured end to end
//! (`docs/guide/kernel-fusion.md`).
//!
//! With `probe_free` naming Burn op labels (the profile mode's: `float_add`, `tt_silu_mul`, ...),
//! an element-wise op charged to one of them is not run. Its result is one of its own operands of
//! the result's shape and dtype (the last that fits: `x + y` gives `y`, `silu(g) * u` gives `u`, as
//! F6.0's model hook did), or else a stand-in of that shape and dtype made once a process and reused.
//! Only an op Burn called is left out, never one composed inside another op (`rope`'s own adds,
//! where its one-op form does not apply): a fusion family is a set of the graph's ops, and an inner
//! op's result can be laid out as its caller's consumer reads it.
//! The rest of the graph is whole, so captures, residency plans and prefetches see a consistent
//! model, and the step runs as if those ops were fused away for nothing: an upper bound on what any
//! fusion of them can save. **Timing only: every value downstream is wrong.**
//!
//! `norm_tail` is the one label inside an op: an RMSNorm of more than one row (prefill's three ops)
//! runs its statistic, and its division and scale are left out (`tt_kernels::session::probe_norm_tail`).
//!
//! Ops that make or feed indices are refused by name: a garbage index addresses out of bounds.
//! Process-wide; dev-facing; never set by a shipped path.

use std::sync::Mutex;

use burn_backend::{DType, TensorMetadata};
use tt_kernels::probe::{Meter, Probe};

use crate::{TtDevice, TtTensor};

static FREE: Probe<Vec<&'static str>> = Probe::unset();
static FREED: Meter = Meter::zero();
/// Stand-ins made once a process, by device, shape and dtype; held so they are never written
/// in place (a consumer sees a shared handle).
type StandIns = Vec<(TtDevice, burn_backend::Shape, DType, TtTensor)>;
static STAND_INS: Mutex<StandIns> = Mutex::new(Vec::new());

/// Not a Burn op's label: an RMSNorm of more than one row keeps its statistic and leaves out the
/// division and the scale's product, inside the norm's op (`tt_kernels::session::probe_norm_tail`).
#[cfg(any(test, feature = "test-probes"))]
const NORM_TAIL: &str = "norm_tail";

/// Labels a free op may never carry: their results are, or become, indices.
#[cfg(any(test, feature = "test-probes"))]
const REFUSED: [&str; 8] = [
    "argmax",
    "argmin",
    "gather",
    "scatter",
    "select",
    "top_k",
    "topk",
    "embedding",
];

/// Leave out every element-wise op charged to one of `labels` (see the module documentation);
/// an empty list turns the probe off. Panics on a label that names an index op.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_free(labels: &[&'static str]) {
    if let Some(bad) = labels
        .iter()
        .find(|l| REFUSED.iter().any(|r| l.contains(r)))
    {
        panic!(
            "probe_free: `{bad}` makes or feeds indices; a garbage index addresses out of bounds"
        );
    }
    FREE.set((!labels.is_empty()).then(|| labels.to_vec()));
    FREED.reset();
    tt_kernels::session::probe_norm_tail(labels.contains(&NORM_TAIL));
}

/// How many ops the probe has left out since it was last set (a norm's tail counts as one).
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_free_count() -> u64 {
    FREED.count() + tt_kernels::session::probe_norm_tail_count()
}

/// Captures of a training step still to be refused ([`probe_refuse_captures`]).
#[cfg(any(test, feature = "test-probes"))]
static REFUSE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Refuse the next `n` captures of a training step at their end, when their run has written the state, as if
/// their programs lay scattered: what a gate has to see mended with the state stepped once.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_refuse_captures(n: u32) {
    REFUSE.store(n, std::sync::atomic::Ordering::SeqCst);
}

/// The refusal that [`probe_refuse_captures`] asked for, if the capture that ends here is to have one.
pub(crate) fn refused_capture() -> Result<(), crate::TtError> {
    #[cfg(any(test, feature = "test-probes"))]
    {
        use std::sync::atomic::Ordering::SeqCst;
        // A gate captures one step at a time.
        let left = REFUSE.load(SeqCst);
        if left > 0 {
            REFUSE.store(left - 1, SeqCst);
            return Err(crate::TtError::ProgramsScattered {
                detail: "refused by a probe".into(),
            });
        }
    }
    Ok(())
}

/// Whether `probe_free` names any op.
pub(crate) fn any_free() -> bool {
    FREE.is_set()
}

/// What a left-out op returns in place of its result of `shape` and `dtype`, or `None` where the
/// current op is not one `probe_free` names (the op then runs).
pub(crate) fn freed(
    operands: &[&TtTensor],
    shape: &burn_backend::Shape,
    dtype: DType,
    device: TtDevice,
) -> Option<TtTensor> {
    let free = FREE.get()?;
    let op = crate::report::outermost()?;
    if !free.contains(&op) {
        return None;
    }
    let fits = |t: &&&TtTensor| t.shape() == *shape && t.dtype() == dtype && t.device == device;
    let out = match operands.iter().rev().find(fits) {
        Some(t) => (*t).clone(),
        None => stand_in(shape, dtype, device)?,
    };
    FREED.add(1);
    Some(out)
}

fn stand_in(shape: &burn_backend::Shape, dtype: DType, device: TtDevice) -> Option<TtTensor> {
    let mut held = STAND_INS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((.., t)) = held
        .iter()
        .find(|(d, s, e, _)| *d == device && s == shape && *e == dtype)
    {
        return Some(t.clone());
    }
    let t = crate::ops::stand_in(shape.clone(), &device, dtype)?;
    held.push((device, shape.clone(), dtype, t.clone()));
    Some(t)
}
