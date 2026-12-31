//! Softmax over rows of a few tiles as one op.

use tt_isa::dm::record::TensorRef;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::programs::{placed_reduction, placed_run, RowsOp, RunSlots};
use super::work::{scratch, Chain, Job, Step, Work};
use super::{DramTensor, Elem};
use crate::job::{read_run, write_run};
use crate::probe::Switch;
use crate::sfpu::kernel::{Formats, Operands};
use crate::sfpu::ops::{kind_sfpu, Broadcast};
use crate::sfpu::reduce::ReduceOp;
use crate::sfpu::SfpuOp;

/// The widest row, in tiles, whose plain softmax runs as one op ([`softmax_short_rows`]): a job
/// holds its tile row three times over in L1 (the row, `e` and the result).
pub const SOFTMAX_SHORT_TILES: usize = 8;

static PROBE_SOFTMAX_SHORT_UNZEROED: Switch = Switch::off();

/// A negative control for gates: [`softmax_short_rows`] leaves its padding as `DIV` left it,
/// though the session still declares it zero (`Session::softmax_short`), so a product along the
/// softmax's columns sums it. **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_softmax_short_unzeroed(on: bool) {
    PROBE_SOFTMAX_SHORT_UNZEROED.set(on);
}

static PROBE_SOFTMAX_SHORT_ROWS_SHORT: Switch = Switch::off();

/// A negative control for gates: [`softmax_short_rows`]' row-limited programs also take a tile row of
/// 5 to 8 live rows, at one 4-row group, one group fewer than its live rows, so its last live rows
/// are left as `Dst` held them. **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_softmax_short_rows_short(on: bool) {
    PROBE_SOFTMAX_SHORT_ROWS_SHORT.set(on);
}

/// Whether rows of `[rows, cols]` take [`softmax_short_rows`]: 2 to `32 SOFTMAX_SHORT_TILES`
/// columns, any rows.
pub fn softmax_short_fits(rows: usize, cols: usize) -> bool {
    rows > 0 && (2..=32 * SOFTMAX_SHORT_TILES).contains(&cols)
}

/// The zero mask [`softmax_short_rows`] reads for a tile row of `rows` rows of `cols` columns:
/// `[rows, cols]` of `1.0`, its padding zero. Made with zero padding (`Session::metadata`) and kept
/// by the session, one a shape: data, so the programs are every shape's.
pub fn softmax_short_mask_words(rows: usize, cols: usize) -> Vec<u32> {
    vec![1.0f32.to_bits(); rows * cols]
}

/// Burn's plain softmax over each row of `x` (F32 `[rows, cols]`, `ActivationOps::softmax`'s
/// default: the row maximum, `exp(x - max)`, its row sum, the division), as one op, its padding
/// written as zeros (the result claims `Pad::Zero`; `docs/guide/kernel-fusion.md`).
///
/// One job a tile row, on one unit: the mover reads the tile row once, then four kernels run on
/// it where it lies in L1 -- the maximum over columns (the reduction's own programs,
/// `sfpu::reduce::math_programs`, its padding columns masked), `SUB_EXP` by that column, the sum
/// over columns of `e`, and `DIV` of `e` by the sum (the column broadcast's programs,
/// `sfpu::ops::code_for_rows_as`, as `Session::eltwise3_as` builds them) -- and the mover writes
/// the result. Bit for bit [`Session::reduce`](crate::session::Session::reduce), the element-wise ops by their columns,
/// the second reduction and the division as separate ops, with each statistic's tile and `e`
/// packed and unpacked in L1 where the separate ops pack and read them in GDDR (raw FP32, as
/// [`row_statistic_apply`](super::row_statistic_apply) carries its statistic).
///
/// The only addition: where the tile row has padding (fewer than 32 rows, or a ragged last
/// column tile), a fifth kernel, the stock `MASK_WHERE` (a predicated move of raw words), takes
/// each datum of `DIV`'s result where `masks`' tile row for its rows (`[rows, cols]` of `1.0`,
/// zero padding: [`softmax_short_mask_words`]) is non-zero, and the mask's own `+0.0` elsewhere.
/// The data's bits are `DIV`'s; every padding datum is `+0.0`, where the separate ops left
/// whatever `Dst` held, so a product whose `K` is the columns (a residual mix's `P S`) needs no
/// refill of `P`'s padding. The shape is in the mask, not in a program: every shape of `per` tiles
/// a row runs the same element-wise programs (over whole tiles, the live rows' bits the
/// row-limited programs'), and only the reductions' masked columns specialise a program, as the
/// separate ops' own do; a trace of many shapes keeps fewer programs a unit than the separate ops
/// (`step321`'s footprint check; the per-shape zeroing program it replaced filled a unit's
/// program cache on the card, run `1796861221`).
///
/// `scale`, where given, is attention's `softmax(x * scale)`: a sixth kernel first, `MUL_SCALAR`
/// on the row in L1 (the program `Session::eltwise` builds for it), bit for bit the separate
/// `mul_scalar` whose result the separate ops read back from GDDR.
///
/// `masks`: `[the mask for 32 rows, the mask for the last tile row's rows]`, each where a tile
/// row of that height has padding. Refused unless [`softmax_short_fits`], where a needed mask is
/// missing or of another shape, and where a kernel's programs do not fit.
pub fn softmax_short_rows(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    masks: [Option<&DramTensor>; 2],
    scale: Option<f32>,
) -> Result<Work> {
    x.expect("a short-row softmax", Elem::F32)?;
    if !softmax_short_fits(x.rows, x.cols) {
        return Err(TensorError::Shape(format!(
            "a short-row softmax of [{}, {}]: 2 to {} columns",
            x.rows,
            x.cols,
            32 * SOFTMAX_SHORT_TILES
        )));
    }
    let [rt, per] = x.grid();
    runs_hold(per, scale)?;
    let softmax = ShortSoftmax {
        x,
        masks,
        scale,
        at: Slots::plan(per)?,
    };
    let out = DramTensor::alloc_elem(alloc, x.rows, x.cols, Elem::F32)?;
    let to = out.tensor_ref();
    let jobs = (0..rt)
        .map(|k| softmax.job(k, &to))
        .collect::<Result<_>>()?;
    let desc = crate::graph::OpDesc::new(
        "softmax_short_rows",
        [x].into_iter().chain(masks.into_iter().flatten()),
        [&out],
    );
    Ok(Work { out, jobs, desc })
}

/// `kind` of `rows` rows of each tile by the row's one column.
fn by_column(kind: SfpuOp, rows: u32) -> RowsOp {
    RowsOp {
        bcast: Broadcast::Col,
        rows,
        ..RowsOp::whole(kind)
    }
}

/// The scale over `rows` rows of each tile.
fn scaled_by(scale: f32, rows: u32) -> RowsOp {
    RowsOp {
        scalar: scale,
        rows,
        ..RowsOp::whole(crate::kind::MUL_SCALAR)
    }
}

/// Refuse a row of `per` tiles that a run of one of its element-wise kernels does not take whole.
fn runs_hold(per: usize, scale: Option<f32>) -> Result<()> {
    let of_column = |kind| by_column(kind, 32).most_tiles(Operands::ColBroadcast, Formats::FP32);
    let mut most = of_column(kind_sfpu::SUB_EXP).min(of_column(kind_sfpu::DIV));
    if let Some(s) = scale {
        most = most.min(scaled_by(s, 32).most_tiles(Operands::Unary, Formats::FP32));
    }
    if most < per {
        return Err(TensorError::Shape(format!(
            "a short-row softmax of {per} tiles a row: element-wise runs take {most}"
        )));
    }
    Ok(())
}

/// Where a job has its tiles: the same for every shape of so many tiles a row.
struct Slots {
    row: u32,
    maximum: u32,
    e: u32,
    sum: u32,
    mask: u32,
    out: u32,
}

impl Slots {
    fn plan(per: usize) -> Result<Self> {
        let runs = [
            ("softmax row", per),
            ("softmax maximum", 1),
            ("softmax e", per),
            ("softmax sum", 1),
            ("softmax mask", per),
            ("softmax out", per),
        ];
        let [row, maximum, e, sum, mask, out] = scratch(crate::l1::arena(), runs)?;
        Ok(Slots {
            row,
            maximum,
            e,
            sum,
            mask,
            out,
        })
    }
}

/// One [`softmax_short_rows`].
struct ShortSoftmax<'a> {
    x: &'a DramTensor,
    masks: [Option<&'a DramTensor>; 2],
    scale: Option<f32>,
    at: Slots,
}

impl ShortSoftmax<'_> {
    /// The live rows of tile row `k`.
    fn rows_of(&self, k: usize) -> usize {
        (self.x.rows - 32 * k).min(32)
    }

    /// The mask a tile row of `rows` live rows reads, where it has padding.
    fn mask_for(&self, rows: usize) -> Result<Option<TensorRef>> {
        let cols = self.x.cols;
        if rows == 32 && cols % 32 == 0 {
            return Ok(None);
        }
        let m = self.masks[usize::from(rows < 32)].ok_or_else(|| {
            TensorError::Shape(format!("a short-row softmax's [{rows}, {cols}] mask"))
        })?;
        if [m.rows, m.cols] != [rows, cols] || m.elem != Elem::F32 {
            return Err(TensorError::Shape(format!(
                "a short-row softmax's mask is [{}, {}] {:?}, not [{rows}, {cols}] F32",
                m.rows, m.cols, m.elem
            )));
        }
        let unzeroed = PROBE_SOFTMAX_SHORT_UNZEROED.on();
        Ok((!unzeroed).then(|| m.tensor_ref()))
    }

    /// Tile row `k`'s job, its result written to `to`.
    fn job(&self, k: usize, to: &TensorRef) -> Result<Job> {
        let (at, per) = (&self.at, self.x.grid()[1]);
        let row = k * per..(k + 1) * per;
        let rows = self.rows_of(k);
        let mask = self.mask_for(rows)?;
        let live = computed_rows(rows, mask.is_some());
        let mut gather = read_run(&self.x.tensor_ref(), row.clone(), per, at.row).to_vec();
        if let Some(m) = &mask {
            gather.extend(read_run(m, 0..per, per, at.mask));
        }
        let mut job = Chain::after("softmax row gather", gather);
        // Scaled, `x * scale` goes to the `e` slot and `e` to the row's: the slots swap.
        let (x_at, e_at) = match self.scale {
            Some(s) => {
                let slots = RunSlots::unary(per, at.row, at.e);
                let scaled = placed_run(scaled_by(s, live), slots, Formats::FP32)?;
                job.then("softmax scale", scaled);
                (at.e, at.row)
            }
            None => (at.row, at.e),
        };
        // `DIV` writes the result, or (masked) into `x`'s slot, `x` read by then.
        let divided_at = if mask.is_some() { x_at } else { at.out };
        job.then(
            "softmax maximum",
            self.reduction(ReduceOp::Max, x_at, at.maximum)?,
        );
        let slots = RunSlots::unary(per, x_at, e_at).by_column(at.maximum);
        let sub_exp = placed_run(by_column(kind_sfpu::SUB_EXP, live), slots, Formats::FP32)?;
        job.then("softmax sub_exp", sub_exp);
        job.then("softmax sum", self.reduction(ReduceOp::Sum, e_at, at.sum)?);
        let slots = RunSlots::unary(per, e_at, divided_at).by_column(at.sum);
        let div = placed_run(by_column(kind_sfpu::DIV, live), slots, Formats::FP32)?;
        job.then("softmax div", div);
        if mask.is_some() {
            // `MASK_WHERE(A, B, C)`: `A`, or `C` where `B` is non-zero; `A` and `B` the mask. Over
            // whole tiles: every row, the padding's included.
            let slots = RunSlots::unary(per, at.mask, at.out)
                .by(at.mask)
                .and(divided_at);
            let masked = RowsOp::whole(kind_sfpu::MASK_WHERE);
            job.then("softmax masked", placed_run(masked, slots, Formats::FP32)?);
        }
        let scatter = write_run(at.out, to, row).to_vec();
        Ok(job.written_by("softmax row scatter", scatter))
    }

    /// `op` over the row's columns at `from`, its last tile's padding columns masked.
    fn reduction(&self, op: ReduceOp, from: u32, to: u32) -> Result<Step> {
        let valid = match self.x.cols % 32 {
            0 => 32,
            v => v as u32,
        };
        placed_reduction(op, self.x.grid()[1], valid, [from, to])
    }
}

/// The rows of each tile the element-wise kernels compute, of `rows` live ones.
///
/// Whole tiles, whatever the rows: a row-limited program computes its rows bit for bit as the
/// whole-tile one does (`sfpu::ops::row_limited_programs_keep_the_computed_rows`), and the mask writes
/// the padding rows. One program a kind for every shape, where the separate ops build one for each
/// count of live rows (and a joined list's script names each).
///
/// But a `masked` tile row of one group of 4 rows (a decode step's 1 to 3 queries) computes that group
/// alone. The padding rows' results are left as `Dst` held them and `MASK_WHERE`, whole-tile, writes
/// them `+0.0` as before: the result's bits are unchanged. The reductions keep their whole-tile
/// programs: theirs depend on the columns, so a row-limited twin is a program a column count
/// (step321's footprint gate), where the element-wise ones are one a kind. More rows run the
/// whole-tile programs too: a limit for every group count put a program a kind, group and column count
/// in a prefill chunk's trace, and its fullest unit's program cache went from 217,716 to 237,488 of
/// 245,760 bytes (runs `1797181578`, `1797181817`).
fn computed_rows(rows: usize, masked: bool) -> u32 {
    let short = PROBE_SOFTMAX_SHORT_ROWS_SHORT.on();
    let most = if short { 8 } else { 4 };
    match masked && rows <= most {
        true => 4,
        false => 32,
    }
}
