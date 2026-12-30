//! Reductions over rows or columns, split and chunked where one run cannot hold them.

use tt_isa::dm::{record, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::programs::reduce_group;
use super::work::{runs, Step, Work};
use super::{DramTensor, Elem};
use crate::code::Programs;
use crate::memo::{KeptPrograms, MemoCache};
use crate::sfpu::reduce::{ChunkLayout, LayoutKey};
use crate::sfpu::SfpuOp;
use crate::tile_op::distribute::Overlap;

/// `a` reduced over `axis` by `op` on the SFPU (`crate::sfpu::reduce`):
/// `[rows, 1]` over columns, `[1, cols]` over rows. Each run of output tiles is
/// a job: the mover gathers their lines of input tiles (column-major for a
/// reduction over rows), the kernel accumulates and folds them, the mover
/// writes the outputs.
pub fn sfpu_reduce(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    units: usize,
    overlap: Overlap,
) -> Result<Work> {
    sfpu_reduce_then(alloc, a, op, axis, units, overlap, None)
}

/// [`sfpu_reduce`] with `then`'s exact unary kind applied to the result before the pack
/// ([`ReduceThen`]): bit for bit the kind run on the stored result. A softmax's
/// `clamp_min(max(x))` and `clamp_min(sum(e))` are each one op so. Refused for a reduction too
/// long for one tile's programs (the chunked form has no finish to add to).
pub fn sfpu_reduce_then(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    units: usize,
    overlap: Overlap,
    then: ReduceThen,
) -> Result<Work> {
    crate::tile_op::reduce(a, op, axis, then)?.build(alloc, units, overlap)
}

/// Most tile rows whose too-long reduction over columns is split over units
/// ([`reduce_splits`]). More rows than this are jobs enough for a card as they are; the choice is
/// the shape's, not the card's, because a split sum's order is part of its result.
pub const SPLIT_ROWS: usize = 8;

/// Whether a `[rows, cols]` reduction over its columns is split ([`reduce_split_partials`]): too
/// long for one run ([`reduce_then_fits`]), so one unit a tile row folds it chunk after chunk,
/// and of at most [`SPLIT_ROWS`] tile rows, its partials then one run that takes `then`.
pub fn reduce_splits(
    op: crate::sfpu::reduce::ReduceOp,
    [rows, cols]: [usize; 2],
    then: ReduceThen,
) -> bool {
    use crate::sfpu::reduce::{Axis, ROW_CHUNK};
    (1..=SPLIT_ROWS).contains(&rows.div_ceil(32))
        && !reduce_then_fits(op, Axis::Cols, [rows, cols], None)
        && reduce_then_fits(
            op,
            Axis::Cols,
            [rows, 32 * cols.div_ceil(32 * ROW_CHUNK)],
            then,
        )
}

/// The first half of a split reduction over `a`'s columns (`Session::reduce_in`): each
/// [`ROW_CHUNK`](crate::sfpu::reduce::ROW_CHUNK) tiles of a tile row accumulated by a job of its
/// own, the unfolded accumulator a tile of the `[rows, 32 chunks]` result. Reduced over its
/// columns in turn, that is the row's reduction (`sfpu::reduce::reference_split`). The programs
/// are a chunked reduction's first chunk's ([`Combine::GddrPartials`]); the chunks are the
/// contract's, whatever the units.
///
/// [`Combine::GddrPartials`]: crate::tile_op::Combine::GddrPartials
pub fn reduce_split_partials(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    op: crate::sfpu::reduce::ReduceOp,
) -> Result<Work> {
    use crate::sfpu::reduce::{plan_chunk_layout, Axis, ROW_CHUNK};
    a.expect("a split reduction", op.elem())?;
    let [rt, ct] = a.grid();
    let chunks = ct.div_ceil(ROW_CHUNK);
    let c = plan_chunk_layout(1).map_err(|e| TensorError::Shape(e.to_string()))?;
    // Two programs at most: a whole chunk's, and the last's.
    let last = ct - (chunks - 1) * ROW_CHUNK;
    let valid = match a.cols % 32 {
        0 => 32,
        v => v as u32,
    };
    let code = |tiles: usize, valid: u32| {
        let chunk = Chunk {
            op,
            axis: Axis::Cols,
            prior: false,
            tiles,
            valid,
            last: false,
        };
        chunk_programs(&c, chunk)
    };
    let tail = code(last, valid);
    let whole = match (last, valid) {
        (ROW_CHUNK, 32) => tail.clone(),
        _ => code(ROW_CHUNK, 32),
    };
    let out = DramTensor::alloc_elem(alloc, a.rows, 32 * chunks, op.elem())?;
    let (ra, ro) = (a.tensor_ref().encode(), out.tensor_ref().encode());
    let mut jobs = Vec::with_capacity(rt * chunks);
    for row in 0..rt {
        for chunk in 0..chunks {
            let (tiles, programs) = match chunk + 1 == chunks {
                true => (last, tail.clone()),
                false => (ROW_CHUNK, whole.clone()),
            };
            let first = row * ct + chunk * ROW_CHUNK;
            let run = |op: u32, first: usize, tiles: usize, at: u64, ct: usize| {
                [
                    op,
                    first as u32,
                    tiles as u32,
                    at as u32,
                    0,
                    ct as u32,
                    0,
                    0,
                ]
            };
            jobs.push(vec![
                Step::List {
                    what: "reduce partial gather",
                    entries: vec![
                        run(record::READ_RUN, first, tiles, c.layout.in_at, ct),
                        ra[0],
                        ra[1],
                    ],
                },
                Step::kernel(programs, c.layout.init.clone(), None),
                Step::List {
                    what: "reduce partial scatter",
                    entries: vec![
                        run(
                            record::WRITE_RUN,
                            row * chunks + chunk,
                            1,
                            c.layout.out_at,
                            0,
                        ),
                        ro[0],
                        ro[1],
                    ],
                },
            ]);
        }
    }
    let desc = crate::graph::OpDesc::new("reduce_partials", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// What one chunk of a chunked reduction does ([`continuation_roles`]).
///
/// [`continuation_roles`]: crate::sfpu::reduce::continuation_roles
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Chunk {
    pub op: crate::sfpu::reduce::ReduceOp,
    pub axis: crate::sfpu::reduce::Axis,
    /// It reloads the partial before it.
    pub prior: bool,
    pub tiles: usize,
    /// Rows (or columns) of the last tile.
    pub valid: u32,
    /// It folds.
    pub last: bool,
}

/// `chunk`'s programs over `c`.
pub(crate) fn chunk_programs(c: &ChunkLayout, chunk: Chunk) -> Programs {
    static KEPT: KeptPrograms<(LayoutKey, u64, Chunk), Programs> =
        KeptPrograms::new("chunked reduction programs");
    let key = (c.layout.key(), c.prior_at, chunk);
    KEPT.get_or_build(key, c, |keep, &(_, _, chunk), c| {
        let Chunk {
            op,
            axis,
            prior,
            tiles,
            valid,
            last,
        } = chunk;
        keep.programs(crate::sfpu::reduce::continuation_roles(
            c, op, axis, prior, tiles, valid, last,
        ))
    })
}

/// The programs of `tiles` tiles of a long sum over rows, over `c`, the last with `valid` rows, after
/// the sums before it when `prior`.
fn long_sum_programs(c: &ChunkLayout, prior: bool, tiles: usize, valid: u32) -> Programs {
    type Key = (LayoutKey, u64, bool, usize, u32);
    static KEPT: KeptPrograms<Key, Programs> = KeptPrograms::new("long sum programs");
    let key = (c.layout.key(), c.prior_at, prior, tiles, valid);
    KEPT.get_or_build(key, c, |keep, &(_, _, prior, tiles, valid), c| {
        keep.plain(crate::sfpu::reduce::chunk_roles(c, prior, tiles, valid))
    })
}

/// An exact unary kind and its scalar's bits, applied to a reduction's result before its pack
/// ([`sfpu_reduce_then`]).
pub type ReduceThen = Option<(SfpuOp, u32)>;

/// A reduction's finishing program: the fold, then `then`'s kind in place on the result
/// (`sfpu::ops::exact_in_place`). `None` if `then` names no exact unary kind.
pub(super) fn finishing(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    then: ReduceThen,
) -> Option<Vec<tt_isa::isa::Instruction>> {
    let mut fin = crate::sfpu::reduce::finish(op, axis);
    if let Some((kind, s)) = then {
        fin.extend(crate::sfpu::ops::exact_in_place(
            kind,
            [f32::from_bits(s), 0.0],
            crate::sfpu::kernel::OUT_ROW,
            crate::sfpu::Scope::TILE,
        )?);
    }
    Some(fin)
}

/// Whether a reduction of a `[rows, cols]` tensor over `axis` with `then` runs as one tile's
/// programs a run ([`sfpu_reduce_then`] takes it), not chunked.
pub fn reduce_then_fits(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    [rows, cols]: [usize; 2],
    then: ReduceThen,
) -> bool {
    use crate::sfpu::reduce::Axis;
    let (per, valid) = match axis {
        Axis::Cols => (cols.div_ceil(32), cols % 32),
        Axis::Rows => (rows.div_ceil(32), rows % 32),
    };
    let valid = if valid == 0 { 32 } else { valid as u32 };
    reduce_group(op, axis, per, valid, false, then).is_some()
}

/// The sum over rows of `a`, as a `[1, cols]` tensor, in `burn-flex`'s order:
/// from `+0.0`, adding rows in order, on the SFPU
/// (`sfpu::reduce::accumulate_in_order`).
///
/// One run per group of output tiles when a column of `a`'s tiles fits one
/// ([`sfpu_reduce`]); otherwise in chunks of `ROW_CHUNK` row tiles, each
/// starting from the last's sums, all of a group's chunks one job on one unit.
pub fn sum_rows(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    units: usize,
    overlap: Overlap,
) -> Result<Work> {
    use crate::sfpu::reduce::{plan_chunk_layout, Axis, ReduceOp, ROW_CHUNK};
    a.expect("a sum over rows", Elem::F32)?;
    let [rt, ct] = a.grid();
    let valid = match (a.rows % 32) as u32 {
        0 => 32,
        v => v,
    };
    if reduce_group(ReduceOp::Sum, Axis::Rows, rt, valid, false, None).is_some() {
        return sfpu_reduce(alloc, a, ReduceOp::Sum, Axis::Rows, units, overlap);
    }
    // Longer columns stay plain: each chunk gathers the sums the chunk before
    // scattered, which a pipelined list would gather before they land.
    let group = chunk_group().ok_or_else(|| {
        TensorError::Shape("a chunk of a sum over rows does not fit one tile".into())
    })?;
    let out = DramTensor::alloc(alloc, 1, a.cols)?;
    let (ra, ro) = (a.tensor_ref(), out.tensor_ref());
    let mut jobs = Vec::new();
    for run in runs(ct, units, group) {
        let len = run.len();
        let c = match plan_chunk_layout(len) {
            Ok(c) => c,
            Err(e) => {
                return Err(TensorError::Shape(e.to_string()));
            }
        };
        let mut steps = Vec::new();
        for (i, r0) in (0..rt).step_by(ROW_CHUNK).enumerate() {
            let tiles = ROW_CHUNK.min(rt - r0);
            let last_valid = if r0 + tiles == rt { valid } else { 32 };
            let mut gather = Vec::new();
            if i > 0 {
                // Require NC release before reloading the prior sums.
                gather.push([tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                // The last chunk's sums, read back from the output.
                gather.extend([
                    [
                        record::READ_RUN,
                        run.start as u32,
                        len as u32,
                        c.prior_at as u32,
                        0,
                        ct as u32,
                        0,
                        0,
                    ],
                    ro.encode()[0],
                    ro.encode()[1],
                ]);
            }
            for k in 0..len {
                let at = c.layout.in_at + (k * ROW_CHUNK) as u64 * TILE_SLOT;
                gather.extend([
                    [
                        record::READ_RUN,
                        ((run.start + k) * rt + r0) as u32,
                        tiles as u32,
                        at as u32,
                        record::ReadRunFlags::COLUMN_MAJOR.bits(),
                        ct as u32,
                        rt as u32,
                        0,
                    ],
                    ra.encode()[0],
                    ra.encode()[1],
                ]);
            }
            steps.push(Step::List {
                what: "sum gather",
                entries: gather,
            });
            let programs = long_sum_programs(&c, i > 0, tiles, last_valid);
            steps.push(Step::kernel(programs, c.layout.init.clone(), None));
            steps.push(Step::List {
                what: "sum scatter",
                entries: vec![
                    [
                        record::WRITE_RUN,
                        run.start as u32,
                        len as u32,
                        c.layout.out_at as u32,
                        0,
                        0,
                        0,
                        0,
                    ],
                    ro.encode()[0],
                    ro.encode()[1],
                ],
            });
        }
        jobs.push(steps);
    }
    let mut desc = crate::graph::OpDesc::new("sum_rows", [a], [&out]);
    if rt > ROW_CHUNK {
        // Each chunk after the first reloads the sums the last wrote.
        desc = desc.reading(&out);
    }
    Ok(Work { out, jobs, desc })
}

/// Most output tiles one chunk of a long sum over rows may take: by the
/// arena's slots (a prior, `ROW_CHUNK` inputs and an output each) and by the
/// role programs' length; `None` if not even one fits.
fn chunk_group() -> Option<usize> {
    use crate::sfpu::reduce::{chunk_roles, plan_chunk_layout, ROW_CHUNK};
    // By the arena's end (`crate::l1::arena`).
    static MEMO: MemoCache<u64, Option<usize>> = MemoCache::new("long sum groups");
    let arena = crate::l1::arena();
    MEMO.get_or_build(arena.end, || {
        let slots = (arena.len() / TILE_SLOT) as usize;
        let by_slots = slots / (ROW_CHUNK + 2);
        let lens = |n: usize| -> Option<[usize; 3]> {
            let c = plan_chunk_layout(n).ok()?;
            Some(chunk_roles(&c, true, ROW_CHUNK, 32).map(|p| p.len()))
        };
        let max = tt_isa::mailbox::PROGRAM_MAX as usize;
        let one = lens(1)?;
        if by_slots == 0 || one.iter().any(|&l| l > max) {
            return None;
        }
        let two = lens(2)?;
        let by_program = (0..3)
            .map(|r| {
                let per_out = (two[r] - one[r]).max(1);
                (max - (one[r] - per_out)) / per_out
            })
            .min()
            .unwrap();
        Some(64.min(by_slots).min(by_program).max(1))
    })
}
