//! Rows divided by, or otherwise given, their own statistic in one op.

use std::ops::Range;

use tt_isa::dm::record::TensorRef;
use tt_isa::dm::TILE_SLOT;

use super::alloc::DramAlloc;
use super::eltwise::{eltwise_rows, f32_result_formats, result_elem};
use super::error::{Result, TensorError};
use super::matmul_dram::batched::block_ref;
use super::programs::{placed_rms_division, placed_run, RowsOp, RunSlots};
use super::row_statistic::{packed_statistic_programs, row_programs};
use super::row_twins::packed_twin_writes;
use super::work::{last_tile, runs, scratch, Chain, Job, Step, Work};
use super::{DramTensor, Elem};
use crate::code::Programs;
use crate::job::{read_run, slot, write_run, Entry};
use crate::session::RowStatProbe;
use crate::sfpu::kernel::{Formats, Operands};
use crate::sfpu::norm::{self, Statistic};
use crate::sfpu::ops::{kind_sfpu, Broadcast};
use crate::sfpu::reduce;
use crate::sfpu::SfpuOp;

#[cfg(doc)]
use super::sfpu_row_statistic;

/// The element-wise kernels after a statistic's: a run of a row's tiles by the statistic, then the
/// products by a scale if there is one.
struct Applied {
    by_statistic: RowsOp,
    by_scale: Option<RowsOp>,
    /// The last kernel's; every value before it stays FP32.
    last: Formats,
}

/// Where a run's tiles are: `a`'s, the statistic's, the results, and with a scale its tiles and the
/// products.
struct AppliedAt {
    a: u32,
    statistic: u32,
    applied: u32,
    scale: Option<[u32; 2]>,
}

impl AppliedAt {
    /// The op's results.
    fn result(&self) -> u32 {
        self.scale.map_or(self.applied, |[_, products]| products)
    }
}

impl Applied {
    /// `kind` of `rows` rows by their column, and with `scale` (how its tiles meet the rows'), the
    /// products by it.
    fn new(kind: SfpuOp, rows: usize, scale: Option<Broadcast>, last: Formats) -> Self {
        let over_rows = |kind: SfpuOp, bcast: Broadcast| RowsOp {
            bcast,
            rows: eltwise_rows(kind, rows),
            ..RowsOp::whole(kind)
        };
        Applied {
            by_statistic: over_rows(kind, Broadcast::Col),
            by_scale: scale.map(|bcast| over_rows(crate::kind::MUL, bcast)),
            last,
        }
    }

    /// The statistic's op's formats.
    fn formats(&self) -> Formats {
        match self.by_scale {
            Some(_) => Formats::FP32,
            None => self.last,
        }
    }

    /// The kernels over `tiles` tiles.
    fn kernels(&self, tiles: usize, at: &AppliedAt) -> Result<(Step, Option<Step>)> {
        let slots = RunSlots::unary(tiles, at.a, at.applied).by_column(at.statistic);
        // A row is divided by nothing but its root mean square; its clip multiplies it.
        let applied = match self.by_statistic.kind {
            kind_sfpu::DIV => {
                placed_rms_division(self.by_statistic.rows, slots, self.formats().out)?
            }
            _ => placed_run(self.by_statistic, slots, self.formats())?,
        };
        let scaled = match (self.by_scale, at.scale) {
            (Some(op), Some([scale, products])) => {
                let slots = RunSlots::unary(tiles, at.applied, products).by(scale);
                Some(placed_run(op, slots, self.last)?)
            }
            _ => None,
        };
        Ok((applied, scaled))
    }
}

/// `a / sqrt(mean(a a) + eps)` for a decode row `a`: RMSNorm up to its scale, as one op, and with
/// `gamma` the product by it.
#[derive(Clone, Copy)]
pub struct RmsDivide<'a> {
    /// The row, `[1, K]`.
    pub a: &'a DramTensor,
    /// `a` packed, `[K / 32, 32]` ([`pack_row`]).
    ///
    /// [`pack_row`]: super::packed_rows::pack_row
    pub packed: &'a DramTensor,
    /// The norm's scale, `[1, K]`.
    pub gamma: Option<&'a DramTensor>,
    pub eps: f32,
    /// The result's type: `Elem::BF16` rounds the last kernel's result once in `Dst` and packs it
    /// BF16 (its twin too), bit for bit the F32 norm narrowed (`Session::bf16_from_f32`); every value
    /// before it stays FP32.
    pub out: Elem,
    /// Receives the result's packed row.
    pub twin: Option<&'a DramTensor>,
}

impl RmsDivide<'_> {
    /// Each job takes a run of `a`'s tiles and computes the statistic itself from `packed`
    /// ([`sfpu_rms_packed`]'s kernel), then divides its tiles by it (`kind_sfpu::DIV`, the column
    /// broadcast, one row): bit for bit the statistic op and the `DIV` after it, with no barrier
    /// between them and no unit waiting on one that computed the statistic alone. With `gamma`, each
    /// job then multiplies its tiles by `gamma`'s (`kind::MUL`, the element-wise op's program): bit
    /// for bit the norm, then the product by its scale.
    ///
    /// [`sfpu_rms_packed`]: super::row_statistic::sfpu_rms_packed
    pub fn work(self, alloc: &mut DramAlloc, units: usize) -> Result<Work> {
        let RmsDivide {
            a,
            packed,
            gamma,
            eps,
            out,
            twin,
        } = self;
        a.expect("an RMS division", Elem::F32)?;
        let last = f32_result_formats("an RMS norm's result", out)?;
        let elem = result_elem(kind_sfpu::DIV, last);
        if let Some(t) = twin {
            t.expect("an RMS norm's packed twin", elem)?;
        }
        packed.expect("a packed RMS statistic", Elem::F32)?;
        let cols = a.cols;
        if a.rows != 1 || cols % 32 != 0 || (packed.rows, packed.cols) != (cols / 32, 32) {
            return Err(TensorError::Shape(format!(
                "an RMS division of [{}, {cols}] by the packed row [{}, {}]",
                a.rows, packed.rows, packed.cols
            )));
        }
        if let Some(g) = gamma {
            g.expect("an RMS norm's scale", Elem::F32)?;
            if (g.rows, g.cols) != (1, cols) {
                return Err(TensorError::Shape(format!(
                    "an RMS norm of [1, {cols}] scaled by [{}, {}]",
                    g.rows, g.cols
                )));
            }
        }
        let [pt, _] = packed.grid();
        let ct = a.grid()[1];
        let applied = Applied::new(kind_sfpu::DIV, 1, gamma.map(|_| Broadcast::None), last);
        // A run's slots: the packed row, the statistic, its tiles of `a` and of the quotient, and
        // with a scale its tiles of `gamma` and of the product.
        let per_tile = if gamma.is_some() { 4 } else { 2 };
        let by_slots =
            ((crate::l1::arena().len() / TILE_SLOT) as usize).saturating_sub(pt + 1) / per_tile;
        let group = (applied.by_statistic)
            .most_tiles(Operands::ColBroadcast, Formats::FP32)
            .min(by_slots);
        if group == 0 {
            return Err(TensorError::Shape(format!(
                "an RMS division's packed row of {pt} tiles leaves no slots"
            )));
        }
        let packed_at = crate::l1::DATA_BASE;
        let stat_layout = reduce::Layout {
            in_at: packed_at,
            out_at: slot(packed_at, pt),
            ..reduce::plan_layout(1, pt).map_err(|e| TensorError::Shape(e.to_string()))?
        };
        let statistic = packed_statistic_programs(cols, eps, &stat_layout);
        let out = DramTensor::alloc_elem(alloc, 1, cols, elem)?;
        let mut jobs = Vec::new();
        for run in runs(ct, units, group) {
            let len = run.len();
            // One after another: `a`'s tiles, the quotient's, `gamma`'s, the product's.
            let [a_at, quotient, scale, products] =
                [0, 1, 2, 3].map(|n| slot(stat_layout.out_at, 1 + n * len));
            let at = AppliedAt {
                a: a_at,
                statistic: stat_layout.out_at,
                applied: quotient,
                scale: gamma.map(|_| [scale, products]),
            };
            crate::l1::note_planned_top(slot(at.result(), len).into());
            let (divided, scaled) = applied.kernels(len, &at)?;
            let mut gather = read_run(&packed.tensor_ref(), 0..pt, 1, packed_at).to_vec();
            gather.extend(read_run(&a.tensor_ref(), run.clone(), ct, at.a));
            if let Some(g) = gamma {
                gather.extend(read_run(&g.tensor_ref(), run.clone(), ct, scale));
            }
            let mut scatter = write_run(at.result(), &out.tensor_ref(), run.clone()).to_vec();
            if let Some(twin) = twin {
                scatter.extend(packed_twin_writes(twin, run.start, len, at.result()));
            }
            let mut job = Chain::after("rms divide gather", gather);
            let statistic = Step::kernel(statistic.clone(), stat_layout.init.clone(), None);
            job.then("rms divide statistic", statistic);
            job.then_between(["rms divide statistic", "rms divide"], divided);
            if let Some(scaled) = scaled {
                job.then_between(["rms divide quotient", "rms divide scale"], scaled);
            }
            jobs.push(job.written_by("rms divide scatter", scatter));
        }
        let desc = crate::graph::OpDesc::new(
            "rms_divide",
            [packed, a].into_iter().chain(gamma),
            [&out].into_iter().chain(twin),
        );
        Ok(Work { out, jobs, desc })
    }
}

/// `a` (F32 `[rows, cols]`) with each row's statistic of its sum of squares applied to it, as one
/// op: RMSNorm up to its scale (`Statistic::Rms`, the row divided by its statistic,
/// `kind_sfpu::DIV`) or an L2 clip (`Statistic::L2Clip`, the row times its factor, `kind::MUL`).
/// With `gamma` (`[1, cols]`), the result is then multiplied by it (`kind::MUL`, a row broadcast
/// down `a`'s rows). `out` is the result's type: `Elem::BF16` rounds the last kernel's result once
/// in `Dst` before a BF16 pack; every value before it stays FP32.
///
/// Each job takes a tile row and a run of its tiles (`runs(cols / 32, units, ..)`): it reads the
/// tile row's tiles once, computes every row's statistic from them ([`sfpu_row_statistic`]'s
/// kernel, its programs for the tile row's rows), divides or multiplies its run of those same tiles
/// by it (the column broadcast's kernel, its operand the statistic's tile where the statistic's
/// packer left it), then multiplies by `gamma`'s tiles, and writes its run. Bit for bit
/// [`sfpu_row_statistic`], the element-wise op by its column, the product by `gamma` and a BF16
/// result's narrowing as separate ops (`Session::rms_norm_as` and `Session::l2_clip` off this
/// path): the same programs on the same tiles, the statistic's tile packed and unpacked in L1 as
/// the separate ops pack and read it in GDDR. A job that shares a tile row with others computes
/// the same statistic again, so no unit waits on another's: no barrier inside the op.
///
/// Its slots (the tile row's tiles, the statistic, the run's results, `gamma`'s and the product's
/// tiles) are declared as one set of `l1::Requirements`. Refused for a row that does not fit one
/// statistic job (`sfpu::norm::fits`), for one column (whose divisor is no broadcast), and where
/// the tile row leaves no slots for a run.
pub fn row_statistic_apply(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    stat: Statistic,
    gamma: Option<&DramTensor>,
    units: usize,
    out: Elem,
) -> Result<Work> {
    row_statistic_apply_grouped(alloc, a, stat, gamma, 1, units, out)
}

/// [`row_statistic_apply`] with each row split into `groups` groups of `cols / groups` columns,
/// each with a statistic of its own: a grouped RMSNorm (`Statistic::Rms`, each group divided by
/// its own statistic, or `Statistic::InverseRms`, each multiplied by its own) and the whole row then scaled by `gamma` (`[1, cols]`, a scale a column).
/// Each job takes a tile row, a group and a run of that group's tiles (`runs(group tiles, units,
/// ..)`, `units` a group): it reads only its group's tiles, so the jobs of different groups
/// share no reads. Bit for bit, group by group, [`sfpu_row_statistic`] of the group's columns,
/// the division by its column and the product by `gamma`'s columns as separate ops. One group is
/// [`row_statistic_apply`] itself, its records unchanged. More than one group: the group's
/// width a whole number of tiles (no tile holds two groups) that fits one statistic job
/// (`sfpu::norm::fits`), and each tile row as tall as the tensor's (rows in any number: a
/// ragged last tile row has its own statistic programs, as [`sfpu_row_statistic`]'s).
pub fn row_statistic_apply_grouped(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    stat: Statistic,
    gamma: Option<&DramTensor>,
    groups: usize,
    units: usize,
    out: Elem,
) -> Result<Work> {
    row_statistic_apply_from(alloc, &RowSource::Whole(a), stat, gamma, groups, units, out)
}

/// What [`row_statistic_apply_from`] reads its rows from.
#[derive(Clone, Debug)]
pub enum RowSource<'a> {
    /// A tensor's rows, its groups side by side.
    Whole(&'a DramTensor),
    /// Each group's `[rows, width]` block of `tensor`, read where it lies at its own origin
    /// (whole tiles: R1-general's read in place, `restores/r1-general-spec.md` step 1): the
    /// groups of a row as the tile-aligned column blocks a view names (attention's heads of a
    /// joined projection, a head-major tensor's heads read token-major), with no copy made of
    /// them first. The result is `[rows, groups width]`, as the copy's would be.
    Blocks {
        tensor: &'a DramTensor,
        rows: usize,
        width: usize,
        at: Vec<[usize; 2]>,
    },
}

impl RowSource<'_> {
    fn tensor(&self) -> &DramTensor {
        match self {
            RowSource::Whole(t) | RowSource::Blocks { tensor: t, .. } => t,
        }
    }

    /// `[rows, cols]` of the rows read.
    fn dims(&self) -> [usize; 2] {
        match self {
            RowSource::Whole(t) => [t.rows, t.cols],
            RowSource::Blocks {
                rows, width, at, ..
            } => [*rows, width * at.len()],
        }
    }
}

/// [`row_statistic_apply_grouped`] over a [`RowSource`]: a tensor, or each group's block of one.
/// With blocks, `gamma` is `[1, cols]` (each group its own columns of it) or `[1, width]` (every
/// group the same scale), and `groups` is the blocks' count.
pub fn row_statistic_apply_from(
    alloc: &mut DramAlloc,
    source: &RowSource<'_>,
    stat: Statistic,
    gamma: Option<&DramTensor>,
    groups: usize,
    units: usize,
    out: Elem,
) -> Result<Work> {
    let a = source.tensor();
    let [rows, cols] = source.dims();
    let probe = crate::session::probing_row_stat();
    let gamma = gamma.filter(|_| probe != RowStatProbe::SkipGamma);
    a.expect("a row statistic's apply", Elem::F32)?;
    let width = group_width(source, groups)?;
    let last = f32_result_formats("a row statistic's apply", out)?;
    if let Some(g) = gamma {
        check_scale(source, g)?;
    }
    let kind = match stat {
        Statistic::Rms { .. } => kind_sfpu::DIV,
        Statistic::InverseRms { .. } | Statistic::L2Clip { .. } => crate::kind::MUL,
    };
    // The programs the separate ops run (`tile_op::eltwise_as`): the column broadcast of the
    // statistic, then `gamma` as `broadcast_of` meets it -- the same shape for one row, a row
    // broadcast for more -- each over the rows `eltwise_rows` gives `a`'s.
    let scale_bcast = if rows == 1 {
        Broadcast::None
    } else {
        Broadcast::Row
    };
    let applied = Applied::new(kind, rows, gamma.map(|_| scale_bcast), last);
    let tiles = width.div_ceil(32);
    let runs = runs(tiles, units, longest_run(&applied, tiles)?);
    let longest = runs.iter().map(ExactSizeIterator::len).max().unwrap_or(1);
    let (tiles_at, at) = plan_slots(tiles, longest, gamma.is_some())?;
    let result = DramTensor::alloc_elem(alloc, rows, cols, result_elem(kind, last))?;
    let op = RowsApplied {
        rows: rows.div_ceil(32),
        tiles,
        across: cols.div_ceil(32),
        read: GroupRefs::of(source)?,
        // A scale `[1, width]` every group shares: read from its own first tile for each group.
        scale: gamma.map(|g| match g.cols == cols {
            true => Scale::Whole(g.tensor_ref()),
            false => Scale::Shared(g.tensor_ref()),
        }),
        statistic: StatisticKernels::new(stat, [rows, width], [tiles_at, at.statistic], probe)?,
        applied,
        tiles_at,
        at,
        gather: match stat {
            Statistic::Rms { .. } | Statistic::InverseRms { .. } => "rms apply gather",
            Statistic::L2Clip { .. } => "l2 clip gather",
        },
        first_group_only: probe == RowStatProbe::FirstGroup,
    };
    let to = result.tensor_ref();
    let mut jobs = Vec::with_capacity(op.rows * groups * runs.len());
    for (k, group) in (0..op.rows).flat_map(|k| (0..groups).map(move |s| (k, s))) {
        for run in &runs {
            jobs.push(op.job(k, group, run.clone(), &to)?);
        }
    }
    let desc = crate::graph::OpDesc::new(
        match groups {
            1 => "row_statistic_apply",
            _ => "grouped_row_statistic_apply",
        },
        [a].into_iter().chain(gamma),
        [&result],
    );
    Ok(Work {
        out: result,
        jobs,
        desc,
    })
}

/// The columns of each of `groups` groups of `source`'s rows, where a statistic of one is one job's.
fn group_width(source: &RowSource<'_>, groups: usize) -> Result<usize> {
    let cols = source.dims()[1];
    if let RowSource::Blocks { at, width, .. } = source {
        if at.len() != groups || width % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "a row statistic over {} blocks of {width} columns in {groups} groups: one whole \
                 number of tiles a group",
                at.len()
            )));
        }
    }
    if (groups == 1 && !norm::fits(cols)) || cols < 2 {
        return Err(TensorError::Shape(format!(
            "a row statistic applied to rows of {cols} columns: one job takes 2 to {}",
            32 * norm::MAX_TILES
        )));
    }
    if groups == 0 || cols % groups != 0 {
        return Err(TensorError::Shape(format!(
            "{cols} columns in {groups} groups: not a whole number of columns a group"
        )));
    }
    let width = cols / groups;
    if groups > 1 && (width % 32 != 0 || !norm::fits(width)) {
        return Err(TensorError::Shape(format!(
            "groups of {width} columns: a grouped statistic takes whole tiles a group, 32 to {}",
            32 * norm::MAX_TILES
        )));
    }
    Ok(width)
}

/// Refuse a scale that is not a row of `source`'s columns, or of each of its blocks'.
fn check_scale(source: &RowSource<'_>, g: &DramTensor) -> Result<()> {
    g.expect("a row statistic's scale", Elem::F32)?;
    let [rows, cols] = source.dims();
    let shared = matches!(source, RowSource::Blocks { width, .. } if g.cols == *width);
    if g.rows != 1 || (g.cols != cols && !shared) {
        return Err(TensorError::Shape(format!(
            "a row statistic of [{rows}, {cols}] scaled by [{}, {}]",
            g.rows, g.cols
        )));
    }
    Ok(())
}

/// The most of a group's `tiles` tiles one job applies the statistic to.
fn longest_run(applied: &Applied, tiles: usize) -> Result<usize> {
    // A run's slots beside the tile row's and the statistic's: its results, and with a scale its
    // tiles of `gamma` and of the product.
    let per_tile = if applied.by_scale.is_some() { 3 } else { 1 };
    let by_slots =
        ((crate::l1::arena().len() / TILE_SLOT) as usize).saturating_sub(tiles + 1) / per_tile;
    let mut most = (applied.by_statistic)
        .most_tiles(Operands::ColBroadcast, applied.formats())
        .min(by_slots);
    if let Some(scale) = applied.by_scale {
        let operands = match scale.bcast {
            Broadcast::Row => Operands::RowBroadcast,
            _ => Operands::Binary,
        };
        most = most.min(scale.most_tiles(operands, applied.last));
    }
    if most == 0 {
        return Err(TensorError::Shape(format!(
            "a row statistic's group of {tiles} tiles leaves no slots"
        )));
    }
    Ok(most)
}

/// Where a job has its group's `tiles` tiles, and those of a run of at most `longest` of them, which
/// starts at the group's first.
fn plan_slots(tiles: usize, longest: usize, scaled: bool) -> Result<(u32, AppliedAt)> {
    let arena = crate::l1::arena();
    let group = ("row tiles", tiles);
    let statistic = ("row statistic", 1);
    let applied = ("row applied", longest);
    let ([a, statistic, applied], scale) = if scaled {
        let runs = [
            group,
            statistic,
            applied,
            ("row scale", longest),
            ("row scaled", longest),
        ];
        let [a, statistic, applied, scale, products] = scratch(arena, runs)?;
        ([a, statistic, applied], Some([scale, products]))
    } else {
        (scratch(arena, [group, statistic, applied])?, None)
    };
    let at = AppliedAt {
        a,
        statistic,
        applied,
        scale,
    };
    Ok((a, at))
}

/// The statistic's kernel for each tile row.
struct StatisticKernels {
    /// The tile rows' of 32 rows, where the last is not one of them.
    whole: Option<Programs>,
    last: Programs,
    layout: reduce::Layout,
}

impl StatisticKernels {
    /// `stat` of `rows` rows of `width` columns, read where the gather puts them (`from`) and packed
    /// where the kernel after it reads its column (`to`).
    fn new(
        stat: Statistic,
        [rows, width]: [usize; 2],
        [from, to]: [u32; 2],
        probe: RowStatProbe,
    ) -> Result<Self> {
        let tiles = width.div_ceil(32);
        let layout = reduce::Layout {
            in_at: from,
            out_at: to,
            ..reduce::plan_layout(1, tiles).map_err(|e| TensorError::Shape(e.to_string()))?
        };
        // A group's columns: a whole row's, its last tile ragged, for one group; whole tiles else.
        let valid = last_tile(width);
        let (whole, last) = match probe {
            RowStatProbe::FirstRows => {
                let (_, one_row) = row_programs(1, tiles, valid, stat, &layout);
                (Some(one_row.clone()), one_row)
            }
            _ => row_programs(rows, tiles, valid, stat, &layout),
        };
        Ok(StatisticKernels {
            whole,
            last,
            layout,
        })
    }

    fn of_row(&self, last: bool) -> Step {
        let programs = match &self.whole {
            Some(whole) if !last => whole,
            _ => &self.last,
        };
        Step::kernel(programs.clone(), self.layout.init.clone(), None)
    }
}

/// Where the groups' tiles are read.
enum GroupRefs {
    /// Side by side in one tensor.
    Whole(TensorRef),
    /// Each in a block of its own.
    Blocks(Vec<TensorRef>),
}

impl GroupRefs {
    fn of(source: &RowSource<'_>) -> Result<Self> {
        Ok(match source {
            RowSource::Whole(t) => GroupRefs::Whole(t.tensor_ref()),
            RowSource::Blocks {
                tensor,
                rows,
                width,
                at,
            } => GroupRefs::Blocks(
                at.iter()
                    .map(|&o| block_ref(tensor, o, [*rows, *width], "a row statistic's group"))
                    .collect::<Result<_>>()?,
            ),
        })
    }
}

/// The scale each group's columns are multiplied by.
enum Scale {
    /// Each group its own columns of it.
    Whole(TensorRef),
    /// Every group the same.
    Shared(TensorRef),
}

/// One [`row_statistic_apply_from`].
struct RowsApplied {
    /// Tile rows.
    rows: usize,
    /// Tiles of a group.
    tiles: usize,
    /// Tiles of a row.
    across: usize,
    read: GroupRefs,
    scale: Option<Scale>,
    statistic: StatisticKernels,
    applied: Applied,
    /// The group's tiles.
    tiles_at: u32,
    /// The first run's.
    at: AppliedAt,
    /// What the list that reads them is called.
    gather: &'static str,
    /// The negative control: every group reads the first one's tiles.
    first_group_only: bool,
}

impl RowsApplied {
    /// The job of group `group` of tile row `k` that applies the statistic to `run` of its tiles.
    fn job(&self, k: usize, group: usize, run: Range<usize>, to: &TensorRef) -> Result<Job> {
        let at = AppliedAt {
            a: slot(self.tiles_at, run.start),
            ..self.at
        };
        let (applied, scaled) = self.applied.kernels(run.len(), &at)?;
        // The run in a row of the groups side by side.
        let of_row = |g: usize| g * self.tiles + run.start..g * self.tiles + run.end;
        let mut gather = self.read_group(k, if self.first_group_only { 0 } else { group });
        if let (Some(scale), Some([scale_at, _])) = (&self.scale, at.scale) {
            gather.extend(match scale {
                Scale::Whole(g) => read_run(g, of_row(group), self.across, scale_at),
                Scale::Shared(g) => read_run(g, run.clone(), self.tiles, scale_at),
            });
        }
        let written = of_row(group);
        let row = k * self.across;
        let scatter = write_run(at.result(), to, row + written.start..row + written.end);
        let mut job = Chain::after(self.gather, gather);
        job.then("row statistic", self.statistic.of_row(k + 1 == self.rows));
        job.then_between(["row statistic", "row statistic apply"], applied);
        if let Some(scaled) = scaled {
            job.then_between(["row statistic applied", "row statistic scale"], scaled);
        }
        Ok(job.written_by("row statistic scatter", scatter.to_vec()))
    }

    /// The tiles of group `group` of tile row `k`.
    fn read_group(&self, k: usize, group: usize) -> Vec<Entry> {
        let n = self.tiles;
        let (from, first, ct) = match &self.read {
            GroupRefs::Whole(t) => (t, k * self.across + group * n, self.across),
            GroupRefs::Blocks(blocks) => (&blocks[group], k * n, n),
        };
        read_run(from, first..first + n, ct, self.tiles_at).to_vec()
    }
}
