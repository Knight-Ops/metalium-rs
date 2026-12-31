//! The free-op probe: a fusion family's bound, measured end to end
//! (`docs/guide/kernel-fusion.md`).
//!
//! With [`probe_free`] naming Burn op labels (the profile mode's: `float_add`, `tt_silu_mul`, ...),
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

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use burn_backend::{DType, TensorMetadata};

use crate::{TtDevice, TtTensor};

static ON: AtomicBool = AtomicBool::new(false);
static FREE: RwLock<Vec<&'static str>> = RwLock::new(Vec::new());
static FREED: AtomicU64 = AtomicU64::new(0);
/// Stand-ins made once a process, by device, shape and dtype; held so they are never written
/// in place (a consumer sees a shared handle).
type StandIns = Vec<(TtDevice, burn_backend::Shape, DType, TtTensor)>;
static STAND_INS: Mutex<StandIns> = Mutex::new(Vec::new());

/// Not a Burn op's label: an RMSNorm of more than one row keeps its statistic and leaves out the
/// division and the scale's product, inside the norm's op (`tt_kernels::session::probe_norm_tail`).
const NORM_TAIL: &str = "norm_tail";

/// Labels a free op may never carry: their results are, or become, indices.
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
pub fn probe_free(labels: &[&'static str]) {
    if let Some(bad) = labels
        .iter()
        .find(|l| REFUSED.iter().any(|r| l.contains(r)))
    {
        panic!(
            "probe_free: `{bad}` makes or feeds indices; a garbage index addresses out of bounds"
        );
    }
    *FREE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = labels.to_vec();
    ON.store(!labels.is_empty(), Ordering::SeqCst);
    FREED.store(0, Ordering::SeqCst);
    tt_kernels::session::probe_norm_tail(labels.contains(&NORM_TAIL));
}

/// How many ops the probe has left out since it was last set (a norm's tail counts as one).
#[doc(hidden)]
pub fn probe_free_count() -> u64 {
    FREED.load(Ordering::Relaxed) + tt_kernels::session::probe_norm_tail_count()
}

/// What a left-out op returns in place of its result of `shape` and `dtype`, or `None` where the
/// current op is not one [`probe_free`] names (the op then runs).
pub(crate) fn freed(
    operands: &[&TtTensor],
    shape: &burn_backend::Shape,
    dtype: DType,
    device: TtDevice,
) -> Option<TtTensor> {
    if !ON.load(Ordering::Relaxed) {
        return None;
    }
    let op = crate::report::outermost()?;
    if !FREE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&op)
    {
        return None;
    }
    let fits = |t: &&&TtTensor| t.shape() == *shape && t.dtype() == dtype && t.device == device;
    let out = match operands.iter().rev().find(fits) {
        Some(t) => (*t).clone(),
        None => stand_in(shape, dtype, device)?,
    };
    FREED.fetch_add(1, Ordering::Relaxed);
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
