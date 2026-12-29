//! How a matmul accumulates: the Matrix Unit's fast path, or exact F32.
//!
//! The default, [`MatmulMode::Fast`], is the tile matmul on the FPU (`MVMUL`). It is the fastest
//! path and not an F32 accumulation: each group of eight products is aligned once and rounded to a
//! quantum of `2^(largest operand-exponent sum - 10)`, and the operands are TF32. Its error against
//! the exact value is bounded by the measured rule of `step158_matmul_accumulation`
//! (`docs/learnings/silicon-operating-notes.md`, "Matmul accumulation: the Matrix Unit's group
//! adder"), at most half a quantum per rounded term plus an ulp of `Dst` per add.
//!
//! [`MatmulMode::Exact`] computes every product as an F32 SFPU multiply (to nearest, subnormals
//! flushed) and sums the products in increasing `k` order, sequentially, in F32, from `+0.0`. It uses
//! neither the FPU nor TF32. It is composed from resident SFPU ops (`ops/exact_matmul.rs`), so it is
//! far slower; it is for validation and for work that needs CPU-order accuracy, not for training.
//!
//! [`MatmulMode::Accurate`] stays on the Matrix Unit and removes its rounding by arithmetic instead of
//! by a different reduction: each operand is cut into integer slices that share one exponent per row
//! (left operand) or column (right operand), so every product and every sum of eight is an integer the
//! unit's group adder keeps whole (`ops/accurate_matmul.rs`). It runs at `Fidelity::Lo`, one phase of
//! four, over about a dozen slice pairs, and costs a small multiple of the fast matmul where the exact
//! one costs thousands.
//!
//! The mode is chosen in two ways. [`TtConfig::matmul`](crate::TtConfig::matmul) (or
//! `TT_EXACT_MATMUL=1`) fixes it for a device's attachment.
//! [`with_matmul_mode`](crate::with_matmul_mode) overrides it for the ops a closure builds, on
//! `TtBackend` and `Tt` alike (`crate::scope`). A trace freezes the mode in effect while it was
//! captured.

use std::cell::Cell;

use crate::TtDevice;

/// How a matmul accumulates. See the [module](self) docs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MatmulMode {
    /// The tile matmul on the Matrix Unit: fastest, with the documented rounding.
    #[default]
    Fast,
    /// F32 products summed in order on the SFPU: slow, exact to F32 rounding.
    Exact,
    /// Integer slices with shared exponents on the Matrix Unit at `Fidelity::Lo`: within a derived
    /// bound of the exact value, at a small multiple of [`MatmulMode::Fast`]'s cost.
    Accurate,
}

thread_local! {
    static SCOPED: Cell<Option<MatmulMode>> = const { Cell::new(None) };
    static FIDELITY: Cell<Option<crate::Fidelity>> = const { Cell::new(None) };
}

/// Run `f` with the Matrix Unit matmuls submitted on this thread at `fidelity`, in place of the
/// engine's own, then restore what was in force (also if `f` panics). `MatmulMode::Accurate`'s
/// integer slices are exact at `Fidelity::Lo`, which runs one phase of four.
pub(crate) fn with_fidelity<R>(fidelity: crate::Fidelity, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<crate::Fidelity>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FIDELITY.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(FIDELITY.with(|c| c.replace(Some(fidelity))));
    f()
}

/// The fidelity [`with_fidelity`] forces on this thread, if any.
pub(crate) fn fidelity_override() -> Option<crate::Fidelity> {
    FIDELITY.with(Cell::get)
}

/// [`crate::with_matmul_mode`] for the ops that run on this thread alone: what an op of burn-tt
/// sets for those it is made of.
pub(crate) fn with_matmul_mode<R>(mode: MatmulMode, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<MatmulMode>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(SCOPED.with(|s| s.replace(Some(mode))));
    f()
}

/// The mode a matmul on `device` runs in now: the caller's
/// [`with_matmul_mode`](crate::with_matmul_mode), else the device's.
pub(crate) fn effective(device: TtDevice) -> MatmulMode {
    let scoped = SCOPED.with(Cell::get);
    #[cfg(feature = "fusion")]
    let scoped = scoped.or_else(|| crate::scope::stream::current().matmul);
    scoped.unwrap_or_else(|| crate::server::matmul_mode(device))
}

/// Was the mode forced by [`with_matmul_mode`] on this thread?
#[cfg(test)]
pub(crate) fn scoped() -> Option<MatmulMode> {
    SCOPED.with(Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_fast() {
        assert_eq!(MatmulMode::default(), MatmulMode::Fast);
    }
}
