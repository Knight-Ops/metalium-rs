//! The scores an index picks from each row, normalised as one op.

use std::sync::atomic::{AtomicBool, Ordering};

use tt_isa::dm::{fill, words, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::programs::{placed_reduction, placed_run, RowsOp, RunSlots};
use super::work::{scratch, Chain, Job, Step, Work};
use super::{DramTensor, Elem};
use crate::job::{read_part, slot, write_run, Entry};
use crate::sfpu::kernel::Formats;
use crate::sfpu::ops::{kind_sfpu, Broadcast};
use crate::sfpu::reduce::ReduceOp;
use crate::sfpu::SfpuOp;

/// Most source tiles a row [`pick_normalize_rows`] takes: a router's scores over its experts
/// (Inkling's 128, four tiles), its list a few entries a tile and an index.
pub const PICK_NORMALIZE_TILES: usize = 16;

/// Whether [`pick_normalize_rows`] takes `k` picks a row of a `[rows, cols]` input: 2 to
/// `index::PICK_MANY_MAX` picks, up to [`PICK_NORMALIZE_TILES`] tiles a row, any rows.
pub fn pick_normalize_fits(rows: usize, cols: usize, k: usize) -> bool {
    rows > 0
        && (1..=32 * PICK_NORMALIZE_TILES).contains(&cols)
        && (2..=crate::index::PICK_MANY_MAX).contains(&k)
}

/// For the gate's negative control: the scale applied to the picks before the division
/// (`(p s) / sum`, a reordering a contract lever might make), not to the quotient.
#[doc(hidden)]
static PROBE_PICK_NORMALIZE_SCALE_FIRST: AtomicBool = AtomicBool::new(false);

/// For `step323`'s negative control only: [`PROBE_PICK_NORMALIZE_SCALE_FIRST`].
#[doc(hidden)]
pub fn probe_pick_normalize_scale_first(on: bool) {
    PROBE_PICK_NORMALIZE_SCALE_FIRST.store(on, Ordering::Relaxed);
}

/// A router's weights from its picks (`docs/guide/mixture-of-experts.md`): `p = x[r, ids[r, j]]`,
/// then `p / (sum_j p + eps)`, then that times `scale` -- Burn's `x.gather(1, ids)`, `sum_dim(1)`,
/// `add_scalar(eps)`, the division by that column and `mul_scalar(scale)`, each step optional but
/// the pick, the sum and the division -- as one op. Inkling's router (`tt_models::inkling::route`,
/// both); a softmax router's renormalisation (`tt_models::moe::softmax_routing`, neither).
///
/// One job a tile row, on one unit: the mover picks into one tile where it lies in L1, as
/// [`crate::index::pick_many_jobs`] does but zeroing the output's padding with one `FILL` of it
/// (the separate op's output initialization is a `FILL` and a 1,024-word copy), then the
/// reduction's own programs (`sfpu::reduce::math_programs`, columns past `k` masked), `ADD_SCALAR`,
/// `DIV` by that column and `MUL_SCALAR` run on it in L1 (the programs `Session::eltwise` builds,
/// over whole tiles), and the mover writes the result. Bit for bit the separate ops, each
/// intermediate tile packed and unpacked raw FP32 in L1 where they pack and read it in GDDR. The
/// result's padding is what the kernels left (`Pad::Undefined`, as the separate ops leave it).
///
/// Refused unless [`pick_normalize_fits`] with `ids` `[rows, k]` I32 and `x` F32, and where a
/// kernel's program does not exist.
pub fn pick_normalize_rows(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    ids: &DramTensor,
    eps: Option<f32>,
    scale: Option<f32>,
) -> Result<Work> {
    pick_normalize_check(x, ids)?;
    let out = DramTensor::alloc_elem(alloc, x.rows, ids.cols, Elem::F32)?;
    let jobs = pick_normalize_jobs(x, ids, &out, eps, scale, None, crate::l1::arena())?;
    let desc = crate::graph::OpDesc::new("pick_normalize_rows", [x, ids], [&out]);
    Ok(Work { out, jobs, desc })
}

fn pick_normalize_check(x: &DramTensor, ids: &DramTensor) -> Result<()> {
    x.expect("a pick's normalisation", Elem::F32)?;
    ids.expect("a pick's normalisation indices", Elem::I32)?;
    let k = ids.cols;
    if !pick_normalize_fits(x.rows, x.cols, k) || ids.rows != x.rows {
        return Err(TensorError::Shape(format!(
            "a pick's normalisation of [{}, {}] by [{}, {k}] indices: 2 to {} picks a row, up to \
             {} columns",
            x.rows,
            x.cols,
            ids.rows,
            crate::index::PICK_MANY_MAX,
            32 * PICK_NORMALIZE_TILES
        )));
    }
    Ok(())
}

/// [`pick_normalize_rows`]' jobs, writing `out`, their slots planned in `arena`. With `from`
/// (`[indices, source]`, L1 slots this unit's job filled before them, one tile row): the indices'
/// tile and `x`'s tiles (from `source`, consecutive slots) are already in L1, and nothing is read.
pub(super) fn pick_normalize_jobs(
    x: &DramTensor,
    ids: &DramTensor,
    out: &DramTensor,
    eps: Option<f32>,
    scale: Option<f32>,
    from: Option<[u64; 2]>,
    arena: tt_isa::l1::Region,
) -> Result<Vec<Job>> {
    pick_normalize_check(x, ids)?;
    let at = Slots::plan(arena)?;
    let rt = x.grid()[0];
    if from.is_some() && rt != 1 {
        return Err(TensorError::Shape(format!(
            "a pick from L1 of [{}, {}]: one tile row",
            x.rows, x.cols
        )));
    }
    let to = out.tensor_ref();
    (0..rt)
        .map(|r| {
            let mut job = Chain::after("pick gather", pick_gather(x, ids, r, from, &at));
            normalize(&mut job, ids.cols, eps, scale, &at)?;
            let scatter = write_run(at.out, &to, r..r + 1).to_vec();
            Ok(job.written_by("pick scatter", scatter))
        })
        .collect()
}

/// Where a job has its tiles.
struct Slots {
    indices: u64,
    /// [`PICK_SOURCE_TILES`] of them.
    source: u64,
    picks: u64,
    sum: u64,
    denominator: u64,
    quotient: u64,
    out: u64,
}

impl Slots {
    fn plan(arena: tt_isa::l1::Region) -> Result<Self> {
        let runs = [
            ("pick indices", 1),
            ("pick source", PICK_SOURCE_TILES),
            ("picks", 1),
            ("pick sum", 1),
            ("pick denominator", 1),
            ("pick quotient", 1),
            ("pick out", 1),
        ];
        let [indices, source, picks, sum, denominator, quotient, out] = scratch(arena, runs)?;
        Ok(Slots {
            indices,
            source,
            picks,
            sum,
            denominator,
            quotient,
            out,
        })
    }
}

/// The list that puts tile row `r`'s picks in [`Slots::picks`], every other datum there zero.
fn pick_gather(
    x: &DramTensor,
    ids: &DramTensor,
    r: usize,
    from: Option<[u64; 2]>,
    at: &Slots,
) -> Vec<Entry> {
    let (tiles, k) = (x.grid()[1], ids.cols as u32);
    let rows = (x.rows - 32 * r).min(32) as u32;
    let read = |tile, to| read_part(tile, 0..TILE_SLOT, 0, to);
    let mut gather = Vec::new();
    let idx_at = match from {
        Some([indices, _]) => indices,
        None => {
            gather.push(read(ids.tile(r, 0), at.indices));
            at.indices
        }
    };
    // Every datum but the picks' `[rows, k]`, which the picks write.
    let kept = fill::param(rows, k);
    gather.push(
        words::Fill {
            op: words::FillOp::Words,
            value: 0,
            valid: kept,
            dst: at.picks as u32,
        }
        .encode(),
    );
    // Each group of up to `PICK_SOURCE_TILES` source tiles, consecutive in L1, one pick of
    // all `k` index columns into the picks' same columns (`op::INDEX_PICK`).
    for t0 in (0..tiles).step_by(PICK_SOURCE_TILES) {
        let n = (tiles - t0).min(PICK_SOURCE_TILES);
        let source_at = match from {
            Some([_, source]) => slot(source, t0),
            None => {
                gather.extend((0..n).map(|t| read(x.tile(r, t0 + t), slot(at.source, t))));
                at.source
            }
        };
        gather.push(
            words::Pick {
                indices: idx_at as u32,
                source: source_at as u32,
                output: at.picks as u32,
                bound: x.cols as u32,
                first: (t0 * 32) as u32,
                rows,
                shape: words::PickShape::new(4)
                    .with_columns(k)
                    .with_tiles(n as u32),
            }
            .encode(),
        );
    }
    gather
}

/// The kernels that make [`Slots::out`] of `k` picks a row: their sum, `eps` added to it, the
/// division by it and the product by `scale`.
fn normalize(
    job: &mut Chain,
    k: usize,
    eps: Option<f32>,
    scale: Option<f32>,
    at: &Slots,
) -> Result<()> {
    let by_scalar = |kind: SfpuOp, scalar: f32| RowsOp {
        scalar,
        ..RowsOp::whole(kind)
    };
    let div = RowsOp {
        bcast: Broadcast::Col,
        ..RowsOp::whole(kind_sfpu::DIV)
    };
    let kernel = |op, slots| -> Result<Step> { placed_run(op, slots, Formats::FP32) };
    let scaled = scale.map(|s| by_scalar(crate::kind::MUL_SCALAR, s));
    let scale_first = PROBE_PICK_NORMALIZE_SCALE_FIRST.load(Ordering::Relaxed);
    // The probe's reordering scales the picks first (into the quotient's slot).
    let numerator = match scaled.filter(|_| scale_first) {
        Some(op) => {
            let slots = RunSlots::unary(1, at.picks, at.quotient);
            job.then("pick scaled", kernel(op, slots)?);
            at.quotient
        }
        None => at.picks,
    };
    let sum = placed_reduction(ReduceOp::Sum, 1, k as u32, [at.picks, at.sum])?;
    job.then("pick sum", sum);
    let denominator = match eps {
        Some(eps) => {
            let slots = RunSlots::unary(1, at.sum, at.denominator);
            let op = by_scalar(crate::kind::ADD_SCALAR, eps);
            job.then("pick eps", kernel(op, slots)?);
            at.denominator
        }
        None => at.sum,
    };
    let last = scaled.filter(|_| !scale_first);
    let divided_at = if last.is_some() { at.quotient } else { at.out };
    let slots = RunSlots::unary(1, numerator, divided_at).by_column(denominator);
    job.then("pick div", kernel(div, slots)?);
    if let Some(op) = last {
        let slots = RunSlots::unary(1, divided_at, at.out);
        job.then("pick scale", kernel(op, slots)?);
    }
    Ok(())
}

/// The source tiles one of [`pick_normalize_rows`]' picks reads (`op::INDEX_PICK`'s `tiles`):
/// a `[rows, 256]` row of tiles a pick, its slots 32 KiB of L1.
const PICK_SOURCE_TILES: usize = 8;
