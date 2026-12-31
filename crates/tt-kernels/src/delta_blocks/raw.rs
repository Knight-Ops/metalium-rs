//! Fused L1-resident raw WY block stage (`delta_blocks_raw`, Slice 3B)
//!
//! Starts directly from token-major `(s, q, k, v, g, beta)`, computes all per-block WY wide
//! tensors wholly inside L1 (zero GDDR round-trips for `wy_wide` or `kdt`, zero `COPY_WORDS`,
//! zero `tt-isa`/`tt-firmware` edits), runs the exact 7 recurrence kernels of `delta_blocks`,
//! and writes `out` directly in token-major layout `[T, vh * vd_full]`.

use std::ops::Range;

use tt_isa::dm::TILE_SLOT;
use tt_isa::tile::L1Format;

use super::raw_kernels::raw_kernels;
use super::{fits, plan_slots, shape_error, slices, tiles_needed, write_rows, Slots, BLOCK};
use crate::job::{push_block, read_tiles, slot, write_tiles, Entry, ListNames};
use crate::matmul::{self, Arithmetic, SrcRoute, Staging};
use crate::tensor::{DramAlloc, DramTensor, Elem, Result, Work};

static RAW_PROBE_SKIP_DECAY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Gate-only negative control for [`delta_blocks_raw`]: skips multiplying `A`/`P` by their
/// decay masks (`strict`/`lower`) and leaves `grow`/`tail` as raw `exp` bypass.
#[doc(hidden)]
pub fn probe_delta_wy_raw(skip_decay: bool) {
    RAW_PROBE_SKIP_DECAY.store(skip_decay, std::sync::atomic::Ordering::Relaxed);
}

#[doc(hidden)]
pub fn probing_raw() -> bool {
    RAW_PROBE_SKIP_DECAY.load(std::sync::atomic::Ordering::Relaxed)
}

#[derive(Copy, Clone, Debug)]
pub(super) struct RawSlots {
    pub(super) inner: Slots,
    pub(super) q_raw: u32,
    pub(super) k_raw: u32,
    pub(super) v_raw: u32,
    pub(super) g_tile: u32,
    pub(super) beta_tile: u32,
    pub(super) beta_col: u32,
    pub(super) g_scan: u32,
    pub(super) grow: u32,
    pub(super) tail: u32,
    pub(super) strict: u32,
    pub(super) lower: u32,
    pub(super) kbeta: u32,
    pub(super) kd_tmp: u32,
    pub(super) a_raw: u32,
    pub(super) p_raw: u32,
}

pub(super) fn raw_tiles_needed([kt, vt]: [usize; 2]) -> usize {
    tiles_needed([kt, vt]) + 4 * kt + vt + 10
}

pub(super) fn plan_raw_slots([kt, vt]: [usize; 2]) -> Option<RawSlots> {
    let arena = crate::l1::arena();
    if kt == 0 || vt == 0 || raw_tiles_needed([kt, vt]) as u64 * TILE_SLOT > arena.len() {
        return None;
    }
    let inner = plan_slots([kt, vt])?;
    let mut at = slot(crate::l1::address(arena.base), tiles_needed([kt, vt]));
    let mut take = |n: usize| {
        let here = at;
        at = slot(at, n);
        here
    };
    Some(RawSlots {
        inner,
        q_raw: take(kt),
        k_raw: take(kt),
        v_raw: take(vt),
        g_tile: take(1),
        beta_tile: take(1),
        beta_col: take(1),
        g_scan: take(1),
        grow: take(1),
        tail: take(1),
        strict: take(1),
        lower: take(1),
        kbeta: take(kt),
        kd_tmp: take(kt),
        a_raw: take(1),
        p_raw: take(1),
    })
}

/// Whether [`delta_blocks_raw`] fits a `[kd, vd]`-tile job in L1 and program cache.
pub fn fits_raw([kd, vd]: [usize; 2]) -> bool {
    let [kt, vt] = [kd / 32, vd / 32];
    fits([kd, vd])
        && plan_raw_slots([kt, vt]).is_some()
        && matmul::plan_layout_in([2, kt, 1], L1Format::Fp32, Staging::Slots).is_ok()
}

const LISTS: ListNames = ListNames {
    reads: "delta rule raw gather",
    writes: "delta rule raw scatter",
};

/// What [`delta_blocks_raw`] refuses of its operands.
fn check_raw(
    [s, q, k, v, g, beta]: [&DramTensor; 6],
    s_out: Option<&DramTensor>,
    [kh, vh, kd, vd_full]: [usize; 4],
    route: SrcRoute,
) -> Result<()> {
    for (t, what) in [
        (s, "state"),
        (q, "Q"),
        (k, "K"),
        (v, "V"),
        (g, "g"),
        (beta, "beta"),
    ] {
        t.expect(&format!("the raw delta rule's {what}"), Elem::F32)?;
    }
    if route != SrcRoute::Tf32FromFp32 {
        return Err(shape_error(format!("route {route:?}")));
    }
    let t_rows = q.rows;
    if t_rows == 0
        || t_rows % BLOCK != 0
        || kh == 0
        || vh == 0
        || vh % kh != 0
        || kd == 0
        || vd_full == 0
        || kd % 32 != 0
        || vd_full % 32 != 0
        || q.cols != kh * kd
        || k.rows != t_rows
        || k.cols != kh * kd
        || v.rows != t_rows
        || v.cols != vh * vd_full
        || g.rows != t_rows
        || g.cols != vh
        || beta.rows != t_rows
        || beta.cols != vh
        || s.rows != vh * kd
        || s.cols != vd_full
    {
        return Err(shape_error(format!(
            "raw shape mismatch: T={t_rows} kh={kh} vh={vh} kd={kd} vd={vd_full} q=[{},{}] k=[{},{}] v=[{},{}] g=[{},{}] beta=[{},{}] s=[{},{}]",
            q.rows, q.cols, k.rows, k.cols, v.rows, v.cols, g.rows, g.cols, beta.rows, beta.cols, s.rows, s.cols
        )));
    }
    if let Some(t) = s_out {
        t.expect("the raw delta rule's state written", Elem::F32)?;
        if [t.rows, t.cols] != [s.rows, s.cols] {
            return Err(shape_error(format!(
                "a [{}, {}] state written to [{}, {}]",
                s.rows, s.cols, t.rows, t.cols
            )));
        }
    }
    Ok(())
}

/// The raw rule's operands and widths, as [`check_raw`] passed them.
pub(super) struct RawRule<'a> {
    pub(super) s: &'a DramTensor,
    q: &'a DramTensor,
    k: &'a DramTensor,
    v: &'a DramTensor,
    g: &'a DramTensor,
    beta: &'a DramTensor,
    /// The value heads, how many of them share a head of `q` and `k`, and the blocks.
    pub(super) heads: usize,
    shared_by: usize,
    pub(super) blocks: usize,
    pub(super) kd: usize,
    pub(super) vd: usize,
}

impl<'a> RawRule<'a> {
    pub(super) fn checked(
        operands: [&'a DramTensor; 6],
        s_out: Option<&DramTensor>,
        dims: [usize; 4],
        route: SrcRoute,
    ) -> Result<Self> {
        check_raw(operands, s_out, dims, route)?;
        let ([s, q, k, v, g, beta], [kh, vh, kd, vd]) = (operands, dims);
        Ok(RawRule {
            s,
            q,
            k,
            v,
            g,
            beta,
            heads: vh,
            shared_by: vh / kh,
            blocks: q.rows / BLOCK,
            kd,
            vd,
        })
    }

    /// Value head `h`'s state in its columns `cols`, read to `to`.
    pub(super) fn read_state(&self, h: usize, cols: &Range<usize>, to: u32) -> Result<[Entry; 3]> {
        let (from, extent) = ([h * self.kd, cols.start], [self.kd, cols.len()]);
        read_tiles(self.s, from, extent, to, "a head's state")
    }

    /// What value head `h` reads of block `b` for its columns `cols`: the block's rows of `Q`, `K`, `V`,
    /// and the tile of `g` and `beta` that holds the head's column.
    pub(super) fn read_block(
        &self,
        at: &RawSlots,
        [h, b]: [usize; 2],
        cols: &Range<usize>,
    ) -> Result<Vec<Entry>> {
        let (kd, qk, gb) = (self.kd, h / self.shared_by * self.kd, h / 32 * 32);
        let gates = (self.heads - gb).min(BLOCK);
        let v0 = h * self.vd + cols.start;
        let mut reads = Vec::with_capacity(5 * 3);
        for (t, col, width, to, what) in [
            (self.q, qk, kd, at.q_raw, "a block's Q"),
            (self.k, qk, kd, at.k_raw, "a block's K"),
            (self.v, v0, cols.len(), at.v_raw, "a block's V"),
            (self.g, gb, gates, at.g_tile, "a block's g"),
            (self.beta, gb, gates, at.beta_tile, "a block's beta"),
        ] {
            reads.extend(read_tiles(t, [b * BLOCK, col], [BLOCK, width], to, what)?);
        }
        Ok(reads)
    }

    /// Block `b`'s outputs of head `h` in its columns `cols`, at `from`, written by token to `out`.
    pub(super) fn write_block(
        &self,
        out: &DramTensor,
        [h, b]: [usize; 2],
        cols: &Range<usize>,
        from: u32,
    ) -> Result<[Entry; 3]> {
        let (to, extent) = ([b * BLOCK, h * self.vd + cols.start], [BLOCK, cols.len()]);
        write_tiles(out, to, extent, from, "a block's token-major output")
    }

    /// Value head `h`'s state in its columns `cols`, at `from`, written to `s_out`.
    pub(super) fn write_state(
        &self,
        s_out: &DramTensor,
        h: usize,
        cols: &Range<usize>,
        from: u32,
    ) -> Result<Vec<Entry>> {
        let (to, extent) = ([h * self.kd, cols.start], [self.kd, cols.len()]);
        write_rows(s_out, to, extent, from, "a head's state written")
    }
}

/// Fused L1-resident chunkwise delta rule starting directly from token-major
/// `[s, q, k, v, g, beta]` and writing token-major `out` `[T, vh * vd_full]` (`T = nb * 32`).
///
/// - `s`: `[vh * kd, vd_full]`
/// - `q`, `k`: `[T, kh * kd]` (`vh % kh == 0`)
/// - `v`: `[T, vh * vd_full]`
/// - `g`, `beta`: `[T, vh]` (padding rows already masked to `0.0`)
///
/// `dims` are `[kh, vh, kd, vd_full]`.
pub fn delta_blocks_raw(
    alloc: &mut DramAlloc,
    operands: [&DramTensor; 6],
    s_out: Option<&DramTensor>,
    dims: [usize; 4],
    how: Arithmetic,
    units: usize,
) -> Result<(Work, Option<DramTensor>)> {
    let rule = RawRule::checked(operands, s_out, dims, how.route)?;
    let (s, heads, kd) = (rule.s, rule.heads, rule.kd);
    let split = slices(heads, [kd, rule.vd], units.max(1));
    let vd = rule.vd / split;
    if !fits_raw([kd, vd]) {
        return Err(shape_error(format!("raw [{kd}, {vd}] does not fit L1")));
    }
    let tiles = [kd / 32, vd / 32];
    let at = plan_raw_slots(tiles).ok_or_else(|| shape_error("a raw job does not fit L1"))?;

    let out = DramTensor::alloc(alloc, operands[1].rows, heads * rule.vd)?;
    let fresh = match s_out {
        Some(_) => None,
        None => Some(DramTensor::alloc(alloc, s.rows, s.cols)?),
    };
    let s_out = s_out.or(fresh.as_ref()).expect("a state to write");

    let mut jobs = Vec::with_capacity(heads * split);
    for h in 0..heads {
        let steps = raw_kernels(tiles, (h % 32) as u32, how)?;
        for slice in 0..split {
            let cols = slice * vd..(slice + 1) * vd;
            let mut job = Vec::with_capacity(3 * steps.len() * rule.blocks);
            for b in 0..rule.blocks {
                let mut gather: Vec<Entry> = Vec::new();
                if b == 0 {
                    gather.extend(rule.read_state(h, &cols, at.inner.s)?);
                }
                gather.extend(rule.read_block(&at, [h, b], &cols)?);
                let mut writes = rule.write_block(&out, [h, b], &cols, at.inner.o)?.to_vec();
                if b + 1 == rule.blocks {
                    writes.extend(rule.write_state(s_out, h, &cols, at.inner.s)?);
                }
                push_block(&mut job, LISTS, gather, steps.iter().cloned(), writes);
            }
            crate::tensor::share_semaphore_init(&mut job);
            jobs.push(job);
        }
    }
    let desc = crate::graph::OpDesc::new("delta_wy_raw", operands, [&out, s_out]);
    Ok((Work { desc, out, jobs }, fresh))
}
