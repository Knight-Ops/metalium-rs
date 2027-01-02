//! Fused L1-resident hyper-connection residual boundary ops (Slice 2 of the prefill co-design
//! plan):
//!
//! 1. [`hyper_write_norm`]: fuses `x_next = x + w_s * y` (`hyper::write`) and `xn = norm(x_next) *
//!    scale` (`rms_norm_grouped`) per `(tile_row, stream)`. Keeps `x_next[0..ht]` wholly in L1
//!    across Phase 0 -> Phase 1 (zero GDDR read-back of `x_next`), accumulating `sum_sq` in `Dst`
//!    (`ACC_ROW = 320`) in exact tile order so `rms` matches `rms_norm_grouped` bit for bit.
//! 2. [`hyper_read_mix`]: fuses `mixed = mean_s(sigmoid(m_low @ W_up_s) * xn_s)`. Holds the
//!    unit's column block of `W_up` for ALL `S` streams in L1 across all tile rows in the unit's
//!    row group, keeping `m_low`, `logits`, and the running sum wholly in L1 across `s = 0..S`
//!    (zero GDDR writes or read-backs of `m` or `gated`).
//!
//! [`hyper_write_norm`] and [`grouped_norm`] (a grouped RMSNorm alone) share [`stream_norm`]: strips
//! double-buffered, and where the jobs do not divide evenly over the units, the uneven jobs' Phase 1
//! strips dealt over all of them as a second op ([`tail_strips`]).
//!
//! Zero `tt-isa` or `tt-firmware` changes.
//!
//! [`tail_strips`]: stream_norm::tail_strips

use tt_isa::backend::Gpr;
use tt_isa::l1::SLOT_DATA;

use tt_isa::format::TileFormat;

use crate::graph::OpDesc;
use crate::job::{slot, write_part};
use crate::probe::Probe;
use crate::tensor::{DramTensor, Job};

mod boundary;
mod norm_kernels;
mod read_mix;
mod stream_norm;
#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "test-probes"))]
pub use boundary::probe_boundary_drop_part;
pub use boundary::BoundaryShape;
pub(crate) use boundary::{boundary, Boundary, BoundaryWork};
pub(crate) use read_mix::hyper_read_mix;
use read_mix::{mix_bytes, mix_widest};
use stream_norm::strip_width;
pub(crate) use stream_norm::{
    grouped_norm, grouped_norm_takes, hyper_write_norm, Residual, ScaleRow,
};
pub use stream_norm::{norm_tails, NormTail, NormWork};
#[cfg(any(test, feature = "test-probes"))]
pub use stream_norm::{probe_grouped_streamed, probe_norm_tail, probe_norm_tail_wrong_statistic};

/// `Dst` row region holding the running sum-of-squares tile in Phase 0 of [`hyper_write_norm`].
/// Disjoint from `A_ROW` (0..64), `B_ROW` (64..128), `OUT_ROW` (128..192), `C_ROW` (192..256),
/// and `SPILL_ROW` (256..320); well inside 32-bit `Dst`'s 512 rows.
const ACC_ROW: u32 = 320;

/// GPRs for fused hyper-connection SFPU roles (disjoint from `datapath::SCRATCH_GPR` and matmul).
const A_GPR: Gpr = Gpr::R32;
const B_GPR: Gpr = Gpr::R33;
const B_FACE1_GPR: Gpr = Gpr::R34;
const C_GPR: Gpr = Gpr::R35;
const UNPACK_STRIDE_GPR: Gpr = Gpr::R36;
const SCALE_STRIDE_GPR: Gpr = Gpr::R39;

/// The streams a boundary writes a block's output to: `x` (`[t, count h]`), the output `y` (`[t, h]`) and
/// its weights `w` (`[t, count]`).
#[derive(Clone, Copy)]
pub struct Streams<'a> {
    pub x: &'a DramTensor,
    pub y: &'a DramTensor,
    pub w: &'a DramTensor,
    pub count: usize,
}

/// What the next block reads the streams with: the norm's scale (`[1, count h]`) and epsilon, and the
/// three products' weights (`[count h, r]`, `[r, count h]`, `[count h, count]`).
#[derive(Clone, Copy)]
pub struct ReadWeights<'a> {
    pub scale: &'a DramTensor,
    pub eps: f32,
    pub down: &'a DramTensor,
    pub up: &'a DramTensor,
    pub inject: &'a DramTensor,
}

/// What a gate leaves out of [`hyper_write_norm`], which must show in its **results**
/// (`probe_hyper_write_norm`).
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WriteNormFault {
    /// The product of `y` with its stream's weight.
    SkipWeight,
    /// The product with the scale.
    SkipScale,
}

/// What a gate leaves out of [`hyper_read_mix`], which must show in its **results**
/// (`probe_hyper_read_mix`).
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ReadMixFault {
    /// The sigmoid of the logits.
    SkipSigmoid,
    /// The last stream's part of the mean.
    DropLastStream,
}

static WRITE_NORM_FAULT: Probe<WriteNormFault> = Probe::unset();
static READ_MIX_FAULT: Probe<ReadMixFault> = Probe::unset();

/// [`hyper_write_norm`] with `fault` in it, or as it is (`None`, the default): a gate's negative controls.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_hyper_write_norm(fault: Option<WriteNormFault>) {
    WRITE_NORM_FAULT.set(fault);
}

/// [`hyper_read_mix`] with `fault` in it, or as it is (`None`, the default): a gate's negative controls.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_hyper_read_mix(fault: Option<ReadMixFault>) {
    READ_MIX_FAULT.set(fault);
}

fn write_norm_fault() -> Option<WriteNormFault> {
    WRITE_NORM_FAULT.get()
}

fn read_mix_fault() -> Option<ReadMixFault> {
    READ_MIX_FAULT.get()
}

/// Single-output work returned by [`hyper_read_mix`].
pub struct ReadMixWork {
    pub out: DramTensor,
    pub jobs: Vec<Job>,
    pub desc: OpDesc,
}

/// Pick the largest power-of-2 strip width in `1..=max_bw` fitting `budget`.
fn pick_pow2_bw(max_bw: usize, fixed: u64, per_tile: u64, budget: u64) -> Option<usize> {
    let mut bw = 1usize << max_bw.max(1).ilog2();
    loop {
        if fixed + bw as u64 * per_tile <= budget {
            return Some(bw);
        }
        if bw == 1 {
            return None;
        }
        bw /= 2;
    }
}

/// Whether [`hyper_write_norm`] fits the current L1 arena.
pub fn write_norm_fits(h_cols: usize, streams: usize) -> bool {
    if streams == 0 || streams > 32 || h_cols == 0 || h_cols % 32 != 0 {
        return false;
    }
    let ht = h_cols / 32;
    let arena_len = crate::l1::arena().len();
    strip_width(ht, arena_len).is_some()
}

/// Whether [`hyper_read_mix`] fits the current L1 arena.
pub fn read_mix_fits(h_cols: usize, r_cols: usize, streams: usize, w_fmt: TileFormat) -> bool {
    if streams == 0 || h_cols == 0 || h_cols % 32 != 0 || r_cols == 0 || r_cols % 32 != 0 {
        return false;
    }
    let [fixed, per_col] = mix_bytes(r_cols / 32, streams, w_fmt.l1_slot());
    let widest = mix_widest(h_cols / 32);
    pick_pow2_bw(widest, fixed, per_col, crate::l1::arena().len()).is_some()
}

/// Build a `READ_RUN` record reading `count` consecutive tiles from tile `first` of `t` into `at`.
fn read_run(t: &DramTensor, first: usize, count: usize, at: u32) -> Vec<[u32; 8]> {
    crate::job::read_run(&t.tensor_ref(), first..first + count, t.grid()[1], at).to_vec()
}

/// Build `op::WRITE` entries writing `count` consecutive tiles from `at` into `t` starting at `(tr, col0)`.
fn write_tiles(t: &DramTensor, tr: usize, col0: usize, count: usize, at: u32) -> Vec<[u32; 8]> {
    let datums = SLOT_DATA..SLOT_DATA + 4096;
    (0..count)
        .map(|k| write_part(slot(at, k), t.tile(tr, col0 + k), datums.clone(), k))
        .collect()
}
