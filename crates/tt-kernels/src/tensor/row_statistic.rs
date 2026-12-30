//! A statistic of each row (RMS and its kin), whole or from parts.

use tt_isa::dm::record;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::work::{Step, Work};
use super::{DramTensor, Elem};
use crate::code::Programs;
use crate::memo::{KeptPrograms, Scalar};
use crate::sandwich;
use crate::sfpu::norm::{Statistic, StatisticKey};
use crate::sfpu::reduce::{Layout, LayoutKey};

/// Each row's `sqrt(mean(a a) + eps)` over its columns, `[rows, 1]`, on the SFPU
/// (`crate::sfpu::norm`): bit for bit `MUL(a, a)`, the sum over columns, `MUL_SCALAR(1/cols)`,
/// `ADD_SCALAR(eps)` and `SQRT`, with no tensor between them. A reduction's kernel, one job a
/// tile row: the mover reads the row, the kernel sums its squares and takes the statistic, the
/// mover writes the column. A row longer than one job takes (`sfpu::norm::fits`) is refused.
pub fn sfpu_rms(alloc: &mut DramAlloc, a: &DramTensor, eps: f32) -> Result<Work> {
    sfpu_row_statistic(alloc, a, Statistic::Rms { eps })
}

/// [`sfpu_rms`] of any statistic of a row's sum of squares (`crate::sfpu::norm::Statistic`): an
/// L2 clip's factor as well as RMSNorm's statistic, `[rows, 1]`.
pub fn sfpu_row_statistic(alloc: &mut DramAlloc, a: &DramTensor, stat: Statistic) -> Result<Work> {
    use crate::sfpu::{norm, reduce};
    a.expect("a row statistic", Elem::F32)?;
    if !norm::fits(a.cols) {
        return Err(TensorError::Shape(format!(
            "a row of {} columns does not fit one row statistic job",
            a.cols
        )));
    }
    let [rt, per] = a.grid();
    let layout = reduce::plan_layout(1, per).map_err(|e| TensorError::Shape(e.to_string()))?;
    let valid = match a.cols % 32 {
        0 => 32,
        v => v as u32,
    };
    let (whole, last) = row_programs(a.rows, per, valid, stat, &layout);
    let out = DramTensor::alloc_elem(alloc, a.rows, 1, Elem::F32)?;
    let (ra, ro) = (a.tensor_ref(), out.tensor_ref());
    let jobs = (0..rt)
        .map(|k| {
            // As a reduction over columns gathers and scatters a run of one output. Whole
            // tiles even for a decode row: reading only its rows (`1024 + 64 r` bytes a tile)
            // measured slower, 21.0 us a 2048-wide row against 19.2 (`docs/learnings/performance-log.md`).
            let gather = [
                [
                    record::READ_RUN,
                    (k * per) as u32,
                    per as u32,
                    layout.in_at as u32,
                    0,
                    per as u32,
                    0,
                    0,
                ],
                ra.encode()[0],
                ra.encode()[1],
            ];
            let scatter = [
                [
                    record::WRITE_RUN,
                    k as u32,
                    1,
                    layout.out_at as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                ro.encode()[0],
                ro.encode()[1],
            ];
            let programs = match &whole {
                Some(w) if k + 1 < rt => w,
                _ => &last,
            };
            vec![
                Step::List {
                    what: "rms gather",
                    entries: gather.to_vec(),
                },
                Step::kernel(programs.clone(), layout.init.clone(), None),
                Step::List {
                    what: "rms scatter",
                    entries: scatter.to_vec(),
                },
            ]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("rms", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The first op of a split row statistic (`sfpu::norm::splits`): the squares of each
/// `sfpu::norm::PART_TILES` tiles of a tile row summed by a job of its own, `[rows, 32 parts]`, a
/// part's 32 column sums a tile. [`row_statistic_of_parts`] is the second.
pub fn row_statistic_parts(alloc: &mut DramAlloc, a: &DramTensor) -> Result<Work> {
    use crate::sfpu::norm;
    a.expect("a split row statistic", Elem::F32)?;
    if !norm::splits(a.cols) {
        return Err(TensorError::Shape(format!(
            "a row of {} columns does not split into parts of {} tiles",
            a.cols,
            norm::PART_TILES
        )));
    }
    let [rt, per] = a.grid();
    let parts = per.div_ceil(norm::PART_TILES);
    let out = DramTensor::alloc_elem(alloc, a.rows, 32 * parts, Elem::F32)?;
    let runs: Vec<[usize; 3]> = (0..rt * parts)
        .map(|j| {
            let (row, first) = (j / parts, j % parts * norm::PART_TILES);
            [row, row * per + first, norm::PART_TILES.min(per - first)]
        })
        .collect();
    let jobs = statistic_jobs(a, &out, &runs, StatisticOf::Part)?;
    let desc = crate::graph::OpDesc::new("rms_parts", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The second op of a split row statistic: each row's statistic, `[rows, 1]`, over `cols` columns
/// from [`row_statistic_parts`]' sums of them.
pub fn row_statistic_of_parts(
    alloc: &mut DramAlloc,
    parts: &DramTensor,
    cols: usize,
    stat: Statistic,
) -> Result<Work> {
    use crate::sfpu::norm;
    parts.expect("a split row statistic's parts", Elem::F32)?;
    let [rt, per] = parts.grid();
    if !norm::splits(cols) || per != (cols / 32).div_ceil(norm::PART_TILES) {
        return Err(TensorError::Shape(format!(
            "{per} parts of a row of {cols} columns"
        )));
    }
    let out = DramTensor::alloc_elem(alloc, parts.rows, 1, Elem::F32)?;
    let runs: Vec<[usize; 3]> = (0..rt).map(|row| [row, row * per, per]).collect();
    let stat = stat.into();
    let jobs = statistic_jobs(parts, &out, &runs, StatisticOf::Parts { cols, stat })?;
    let desc = crate::graph::OpDesc::new("rms", [parts], [&out]);
    Ok(Work { out, jobs, desc })
}

/// A job for each of `runs` (`[tile row, first tile, tiles]` of `a`), in the order of `out`'s
/// tiles: the run read, `of`'s programs (one an input tile, then the finishing one) run over it, and one tile written. The tile rows but the last hold 32 rows.
pub(crate) fn statistic_jobs(
    a: &DramTensor,
    out: &DramTensor,
    runs: &[[usize; 3]],
    of: StatisticOf,
) -> Result<Vec<Vec<Step>>> {
    use crate::sfpu::reduce;
    let [rt, per] = a.grid();
    let (ra, ro) = (a.tensor_ref().encode(), out.tensor_ref().encode());
    // A program a run length and rows held: four at most.
    let mut made: std::collections::BTreeMap<(usize, usize), (Programs, Layout)> =
        Default::default();
    let mut jobs = Vec::with_capacity(runs.len());
    for (k, &[row, first, tiles]) in runs.iter().enumerate() {
        let rows = if row + 1 < rt {
            32
        } else {
            a.rows - 32 * (rt - 1)
        };
        if let std::collections::btree_map::Entry::Vacant(e) = made.entry((tiles, rows)) {
            let layout =
                reduce::plan_layout(1, tiles).map_err(|e| TensorError::Shape(e.to_string()))?;
            let programs = statistic_programs(of, tiles, rows as u32, &layout);
            e.insert((programs, layout));
        }
        let (programs, layout) = &made[&(tiles, rows)];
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
                what: "rms part gather",
                entries: vec![
                    run(record::READ_RUN, first, tiles, layout.in_at, per),
                    ra[0],
                    ra[1],
                ],
            },
            Step::kernel(programs.clone(), layout.init.clone(), None),
            Step::List {
                what: "rms part scatter",
                entries: vec![run(record::WRITE_RUN, k, 1, layout.out_at, 0), ro[0], ro[1]],
            },
        ]);
    }
    Ok(jobs)
}

/// What a statistic's kernel makes of a tile row's input tiles.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum StatisticOf {
    /// `stat` of the row, `valid` columns of its last tile its own (`sfpu::norm::math_of`).
    Row { valid: u32, stat: StatisticKey },
    /// The column sums of the tiles' squares (`sfpu::norm::math_part`).
    Part,
    /// `stat` of `cols` columns from such sums, one a tile (`sfpu::norm::math_of_parts`).
    Parts { cols: usize, stat: StatisticKey },
    /// The reciprocal of an RMS of `cols` columns from such sums (`sandwich`).
    InverseOfParts { cols: usize, eps: Scalar },
    /// The same of `parts` such sums, two a tile, for half a tile's rows.
    InverseOfHalves {
        parts: usize,
        cols: usize,
        eps: Scalar,
    },
}

impl StatisticOf {
    /// The rows of a whole one.
    fn rows(self) -> u32 {
        match self {
            StatisticOf::InverseOfHalves { .. } => sandwich::HALF_ROWS,
            _ => 32,
        }
    }
}

/// The programs of a statistic of `tiles` input tiles over `layout`, for the first `rows` rows of the
/// tile row (`sfpu::reduce::roles_code`: their size does not grow with the tiles). They run over the row
/// groups those rows occupy: a ragged last tile row (a decode step's one row) has its own. Unrolled
/// over those row groups, they can outgrow a program slot (2048 columns at 18 to 31 rows; the mover
/// refuses the kernel with `PROGRAM`): there the whole tile row's, which compute each row the same way.
pub(crate) fn statistic_programs(
    of: StatisticOf,
    tiles: usize,
    rows: u32,
    layout: &Layout,
) -> Programs {
    use crate::sfpu::{norm, reduce};
    static KEPT: KeptPrograms<(StatisticOf, usize, u32, LayoutKey), Programs> =
        KeptPrograms::new("row statistic programs");
    KEPT.get_or_build(
        (of, tiles, rows, layout.key()),
        layout,
        |keep, k, layout| {
            let &(of, tiles, rows, _) = k;
            let (sums, finish) = match of {
                StatisticOf::Row { valid, stat } => norm::math_of(tiles, valid, stat.get(), rows),
                StatisticOf::Part => (norm::math_part(tiles, rows), Vec::new()),
                StatisticOf::Parts { cols, stat } => {
                    norm::math_of_parts(tiles, cols, stat.get(), rows)
                }
                StatisticOf::InverseOfParts { cols, eps } => {
                    sandwich::inverse_code(tiles, cols, eps.get(), rows)
                }
                StatisticOf::InverseOfHalves { parts, cols, eps } => {
                    sandwich::inverse_code_halves(parts, cols, eps.get(), rows)
                }
            };
            let made = reduce::roles_code(layout, &sums, &finish);
            let max = tt_isa::mailbox::PROGRAM_MAX as usize;
            if rows < of.rows() && made.0.iter().any(|p| p.len() > max) {
                return statistic_programs(of, tiles, of.rows(), layout);
            }
            keep.programs(made)
        },
    )
}

/// The programs of a row statistic over `per` tiles, the last one's first `valid` columns, for a tensor
/// of `rows` rows (or a group's tiles of a grouped statistic): a whole tile row's (`None` under 32
/// rows), and the last tile row's.
pub(super) fn row_programs(
    rows: usize,
    per: usize,
    valid: u32,
    stat: Statistic,
    layout: &Layout,
) -> (Option<Programs>, Programs) {
    let stat = stat.into();
    let of = |rows| statistic_programs(StatisticOf::Row { valid, stat }, per, rows, layout);
    let whole = (rows >= 32).then(|| of(32));
    let last = match (rows % 32, &whole) {
        (0, Some(whole)) => whole.clone(),
        (r, _) => of(r as u32),
    };
    (whole, last)
}

/// [`sfpu_rms`] of one row of `cols` columns (whole tiles) from its packed layout (`packed`,
/// `[cols / 32, 32]`, [`pack_row`]): one job, `cols / 1024` tiles read where the row is
/// `cols / 32` entries. The same sums in the same order (`sfpu::norm::math_packed`), so bit for
/// bit [`sfpu_rms`]'s `[1, 1]`.
pub fn sfpu_rms_packed(
    alloc: &mut DramAlloc,
    packed: &DramTensor,
    cols: usize,
    eps: f32,
) -> Result<Work> {
    use crate::sfpu::reduce;
    packed.expect("a packed RMS statistic", Elem::F32)?;
    if cols % 32 != 0 || (packed.rows, packed.cols) != (cols / 32, 32) {
        return Err(TensorError::Shape(format!(
            "[{}, {}] is not a packed row of {cols} columns",
            packed.rows, packed.cols
        )));
    }
    let [pt, _] = packed.grid();
    let layout = reduce::plan_layout(1, pt).map_err(|e| TensorError::Shape(e.to_string()))?;
    let programs = packed_statistic_programs(cols, eps, &layout);
    let out = DramTensor::alloc_elem(alloc, 1, 1, Elem::F32)?;
    let (rp, ro) = (packed.tensor_ref(), out.tensor_ref());
    let gather = [
        [
            record::READ_RUN,
            0,
            pt as u32,
            layout.in_at as u32,
            0,
            1,
            0,
            0,
        ],
        rp.encode()[0],
        rp.encode()[1],
    ];
    let scatter = [
        [record::WRITE_RUN, 0, 1, layout.out_at as u32, 0, 0, 0, 0],
        ro.encode()[0],
        ro.encode()[1],
    ];
    let jobs = vec![vec![
        Step::List {
            what: "rms gather",
            entries: gather.to_vec(),
        },
        Step::kernel(programs, layout.init.clone(), None),
        Step::List {
            what: "rms scatter",
            entries: scatter.to_vec(),
        },
    ]];
    let desc = crate::graph::OpDesc::new("rms_packed", [packed], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The programs of a packed row's RMS over `layout` (`sfpu::norm::math_packed`).
pub(super) fn packed_statistic_programs(cols: usize, eps: f32, layout: &Layout) -> Programs {
    static KEPT: KeptPrograms<(usize, Scalar, LayoutKey), Programs> =
        KeptPrograms::new("packed row statistic programs");
    let key = (cols, eps.into(), layout.key());
    KEPT.get_or_build(key, layout, |keep, &(cols, eps, _), layout| {
        let (squares, fin) = crate::sfpu::norm::math_packed(cols, eps.get());
        keep.plain(crate::sfpu::reduce::roles(layout, &squares, &fin))
    })
}
