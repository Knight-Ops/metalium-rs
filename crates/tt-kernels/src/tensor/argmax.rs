//! The index of each row's largest value.

use tt_isa::dm::record;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::work::{runs, Step, Work};
use super::{DramTensor, Elem};
use crate::code::Programs;
use crate::memo::KeptPrograms;
use crate::sfpu::reduce::{self, Layout, LayoutKey};

/// Most tiles of a row one partial of [`argmax_partials`] reads: its programs are a tile's each.
pub const ARGMAX_RUN_MAX: usize = 32;

/// What one job of an argmax does with its tiles.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
enum Stage {
    /// The best of each row's columns from `first` on, the row's last being `last`, as a partial.
    Partial { first: usize, last: usize },
    /// The best of each whole row, its last column `last`, as an index.
    Whole { last: usize },
    /// The best of partials, as an index or as a partial again.
    Combine { index: bool },
}

/// `stage`'s programs for `rows` rows over the tiles of `layout`.
fn argmax_programs(stage: Stage, rows: usize, layout: &Layout) -> Programs {
    static KEPT: KeptPrograms<(Stage, usize, LayoutKey), Programs> =
        KeptPrograms::new("argmax programs");
    KEPT.get_or_build((stage, rows, layout.key()), layout, |keep, k, layout| {
        use crate::sfpu::select::*;
        let &(stage, rows, _) = k;
        // One row has programs of its own.
        let (prologue, body, finish) = match (stage, rows) {
            (Stage::Partial { first, last }, 1) => (prologue(first), accumulate(last), fold()),
            (Stage::Partial { first, last }, _) => (
                prologue_rows(first, rows),
                accumulate_rows(last, rows),
                fold_rows(rows),
            ),
            (Stage::Whole { last }, _) => (
                prologue_rows(0, rows),
                accumulate_rows(last, rows),
                fold_index_rows(rows),
            ),
            (Stage::Combine { index }, 1) => (
                choice_prologue(),
                combine(),
                if index { index_out() } else { partial_out() },
            ),
            (Stage::Combine { index }, _) => (
                choice_prologue_rows(rows),
                combine_rows(rows),
                if index {
                    index_out_rows(rows)
                } else {
                    partial_out_rows(rows)
                },
            ),
        };
        keep.programs(roles(layout, layout.per, &prologue, &body, &finish))
    })
}

/// Phase 1 of a row's argmax ([`crate::sfpu::select`]): the `[rows, cols]` F32 rows `a` (`rows`
/// 1..=32, one tile row: a decode step's logits, or a batch's) dealt in runs of tiles over
/// `units`, each run's best key and its index (the row's own column) for each row, in a tile of
/// the `[rows, 32 runs]` result. One row takes the one-row programs, more the `*_rows` ones.
pub fn argmax_partials(alloc: &mut DramAlloc, a: &DramTensor, units: usize) -> Result<Work> {
    argmax_partials_from(alloc, a, units, 0)
}

/// [`argmax_partials`] of `a` read as columns `first..first + cols` of a wider row: each index
/// counted from `first`, so it is the wider row's own column (tensor parallelism's argmax of one
/// card's columns, `a` a column view of them). The partials combine with any other part's of the
/// row as one row's would: the order is total (the key, then the smaller index).
pub fn argmax_partials_from(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    units: usize,
    first: usize,
) -> Result<Work> {
    a.expect("an argmax", Elem::F32)?;
    if !(1..=32).contains(&a.rows) || a.cols == 0 {
        return Err(TensorError::Shape(format!(
            "an argmax of [{}, {}]: one tile row of rows",
            a.rows, a.cols
        )));
    }
    let rows = a.rows;
    let ct = a.grid()[1];
    let all = runs(ct, units, ARGMAX_RUN_MAX);
    let out = DramTensor::alloc(alloc, rows, 32 * all.len())?;
    let (ra, ro) = (a.tensor_ref(), out.tensor_ref());
    let mut jobs = Vec::with_capacity(all.len());
    let last = first + a.cols - 1;
    for (j, run) in all.into_iter().enumerate() {
        let len = run.len();
        let layout = match reduce::plan_layout(1, len) {
            Ok(l) => l,
            Err(e) => {
                return Err(TensorError::Shape(e.to_string()));
            }
        };
        let first = first + 32 * run.start;
        let programs = argmax_programs(Stage::Partial { first, last }, rows, &layout);
        let gather = [
            [
                record::READ_RUN,
                run.start as u32,
                len as u32,
                layout.in_at as u32,
                0,
                ct as u32,
                0,
                0,
            ],
            ra.encode()[0],
            ra.encode()[1],
        ];
        let scatter = [
            [
                record::WRITE_RUN,
                j as u32,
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
        jobs.push(vec![
            Step::List {
                what: "argmax gather",
                entries: gather.to_vec(),
            },
            Step::kernel(programs, layout.init.clone(), None),
            Step::List {
                what: "argmax scatter",
                entries: scatter.to_vec(),
            },
        ]);
    }
    let desc = crate::graph::OpDesc::new("argmax_partials", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Each row's argmax of a `[rows, cols]` F32 `a` of any number of rows, at most [`ARGMAX_RUN_MAX`]
/// tiles wide, as an I32 `[rows, 1]`: one op, a job a tile row that folds its tiles and chooses
/// ([`crate::sfpu::select::fold_index_rows`]).
pub fn argmax_tall(alloc: &mut DramAlloc, a: &DramTensor) -> Result<Work> {
    a.expect("an argmax", Elem::F32)?;
    let [rt, ct] = a.grid();
    if a.rows == 0 || a.cols == 0 || ct > ARGMAX_RUN_MAX {
        return Err(TensorError::Shape(format!(
            "an argmax of [{}, {}] in one op: rows of at most {} columns",
            a.rows,
            a.cols,
            32 * ARGMAX_RUN_MAX
        )));
    }
    let layout = reduce::plan_layout(1, ct).map_err(|e| TensorError::Shape(e.to_string()))?;
    let kernel = |rows: usize| {
        let programs = argmax_programs(Stage::Whole { last: a.cols - 1 }, rows, &layout);
        Step::kernel(programs, layout.init.clone(), None)
    };
    let out = DramTensor::alloc_elem(alloc, a.rows, 1, Elem::I32)?;
    let run = |what: u32, t: &DramTensor, first: usize, n: usize, at: u64| {
        let r = t.tensor_ref().encode();
        let stride = t.grid()[1] as u32;
        vec![
            [what, first as u32, n as u32, at as u32, 0, stride, 0, 0],
            r[0],
            r[1],
        ]
    };
    let whole = kernel(32);
    let jobs = (0..rt)
        .map(|tr| {
            let rows = (a.rows - 32 * tr).min(32);
            vec![
                Step::List {
                    what: "argmax gather",
                    entries: run(record::READ_RUN, a, tr * ct, ct, layout.in_at),
                },
                if rows == 32 {
                    whole.clone()
                } else {
                    kernel(rows)
                },
                Step::List {
                    what: "argmax scatter",
                    entries: run(record::WRITE_RUN, &out, tr, 1, layout.out_at),
                },
            ]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("argmax_tall", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Most partials one job of [`argmax_fold`] or [`argmax_choose`] reads: all of them sit in its L1
/// at once, and its unpacker's program is a tile's each. A row of up to 2,048 tiles (65,536
/// columns) has at most this many partials ([`ARGMAX_RUN_MAX`] tiles a run over at most
/// `ARGMAX_UNITS` units), so its choice is one job; a wider row's partials fold in levels first.
pub const ARGMAX_FAN_IN: usize = 64;

/// One job of a row's argmax past its partials: `tiles` of `partials` (each a best key in row 0
/// and its index in row 4, or for more rows each row's in its even and odd columns) in order, the best kept as [`crate::sfpu::select::combine`] keeps it,
/// then written to tile `at` of `out`, as an `index` or as a partial again.
fn argmax_combine_job(
    partials: &DramTensor,
    tiles: std::ops::Range<usize>,
    out: &DramTensor,
    at: usize,
    index: bool,
) -> Result<Vec<Step>> {
    let (len, pt) = (tiles.len(), partials.grid()[1]);
    let layout = reduce::plan_layout(1, len).map_err(|e| TensorError::Shape(e.to_string()))?;
    let programs = argmax_programs(Stage::Combine { index }, partials.rows, &layout);
    let (rp, ro) = (partials.tensor_ref(), out.tensor_ref());
    let gather = [
        [
            record::READ_RUN,
            tiles.start as u32,
            len as u32,
            layout.in_at as u32,
            0,
            pt as u32,
            0,
            0,
        ],
        rp.encode()[0],
        rp.encode()[1],
    ];
    let scatter = [
        [
            record::WRITE_RUN,
            at as u32,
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
    Ok(vec![
        Step::List {
            what: "argmax choice gather",
            entries: gather.to_vec(),
        },
        Step::kernel(programs, layout.init.clone(), None),
        Step::List {
            what: "argmax choice scatter",
            entries: scatter.to_vec(),
        },
    ])
}

/// A middle level of a row's argmax, for more partials than one choice takes
/// ([`ARGMAX_FAN_IN`]): `partials` in runs of at most that many, each run's best written as a
/// partial again ([`crate::sfpu::select::partial_out`]), one job a run. The best is a total
/// order's and every index is the row's own column, so the levels choose what one choice over
/// every partial would.
pub fn argmax_fold(alloc: &mut DramAlloc, partials: &DramTensor) -> Result<Work> {
    let pt = partials.grid()[1];
    if !(1..=32).contains(&partials.rows) || pt <= ARGMAX_FAN_IN {
        return Err(TensorError::Shape(format!(
            "an argmax level over [{}, {}]: one tile row of more than {ARGMAX_FAN_IN} partials",
            partials.rows, partials.cols
        )));
    }
    let all = runs(pt, 1, ARGMAX_FAN_IN);
    let out = DramTensor::alloc(alloc, partials.rows, 32 * all.len())?;
    let jobs = all
        .into_iter()
        .enumerate()
        .map(|(j, run)| argmax_combine_job(partials, run, &out, j, false))
        .collect::<Result<Vec<_>>>()?;
    Ok(Work {
        desc: crate::graph::OpDesc::new("argmax_fold", [partials], [&out]),
        out,
        jobs,
    })
}

/// A row's partials (at most [`ARGMAX_FAN_IN`]) chosen among as one partial again, written to
/// tile `at` of `into` (an F32 tensor of the partials' rows the caller holds): one part of a row
/// split over cards, whose parts' partials, side by side, [`argmax_choose`] chooses among. The
/// work's `out` is an alias of `into`.
pub fn argmax_partial_into(partials: &DramTensor, into: &DramTensor, at: usize) -> Result<Work> {
    let pt = partials.grid()[1];
    let rows = partials.rows;
    if !(1..=32).contains(&rows) || pt == 0 || pt > ARGMAX_FAN_IN {
        return Err(TensorError::Shape(format!(
            "an argmax's partial over [{}, {}]: one tile row of at most {ARGMAX_FAN_IN} partials",
            partials.rows, partials.cols
        )));
    }
    into.expect("an argmax's partials", Elem::F32)?;
    if into.rows != rows || at >= into.grid()[1] {
        return Err(TensorError::Shape(format!(
            "an argmax's partial of {rows} rows into tile {at} of [{}, {}]",
            into.rows, into.cols
        )));
    }
    let job = argmax_combine_job(partials, 0..pt, into, at, false)?;
    Ok(Work {
        desc: crate::graph::OpDesc::new("argmax_partial", [partials], [into]),
        out: into.clone(),
        jobs: vec![job],
    })
}

/// Phase 2 of a row's argmax: one job over the partials' tiles, in order (at most
/// [`ARGMAX_FAN_IN`]; [`argmax_fold`] makes fewer); each row's chosen index as an I32 `[rows, 1]`.
pub fn argmax_choose(alloc: &mut DramAlloc, partials: &DramTensor) -> Result<Work> {
    let pt = partials.grid()[1];
    let rows = partials.rows;
    if !(1..=32).contains(&rows) || pt == 0 || pt > ARGMAX_FAN_IN {
        return Err(TensorError::Shape(format!(
            "an argmax's choice over [{}, {}]: one tile row of at most {ARGMAX_FAN_IN} partials",
            partials.rows, partials.cols
        )));
    }
    let out = DramTensor::alloc_elem(alloc, rows, 1, Elem::I32)?;
    let job = argmax_combine_job(partials, 0..pt, &out, 0, true)?;
    Ok(Work {
        desc: crate::graph::OpDesc::new("argmax_choose", [partials], [&out]),
        out,
        jobs: vec![job],
    })
}
