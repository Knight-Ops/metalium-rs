//! The indices of each row's largest `k` values, and the ops that take them.

use tt_isa::dm::{record, words, TILE_SLOT};
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::padding::{OpPadding, Pad, PadNeed};
use super::pick_normalize::{pick_normalize_fits, pick_normalize_jobs, PICK_NORMALIZE_TILES};
use super::work::{runs, share_semaphore_init, Job, Step, Work};
use super::{DramTensor, Elem};
use crate::code::Programs;
use crate::job::{face_row, read_face_row, read_run, slot, write_part, write_run};
use crate::memo::KeptPrograms;
use crate::sfpu::reduce::{Layout, LayoutKey};

/// [`top_k_ids`]' padding rules. It reads only each row's first `cols` columns (a column past the
/// end is the smallest key, never chosen) and computes the padding rows apart from the real ones,
/// so it needs nothing of the input's padding; its output's padding (columns `k..32`, rows past
/// the last) is undefined.
pub struct TopKIds;

impl OpPadding for TopKIds {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, _: &[&DramTensor]) -> Pad {
        Pad::Undefined
    }
}

/// Most tiles of a row one job of [`top_k_ids`] or [`top_k_partials`] reads: all of them sit in its
/// L1 at once, and its unpacker's program is a tile's each (as [`ARGMAX_RUN_MAX`](super::ARGMAX_RUN_MAX)).
pub const TOP_K_RUN_MAX: usize = 32;

/// Most partials one job of [`top_k_fold`] or [`top_k_choose`] reads, all in its L1 at once (as
/// [`ARGMAX_FAN_IN`](super::ARGMAX_FAN_IN)): a row of up to `32 TOP_K_RUN_MAX TOP_K_FAN_IN` columns' partials are one
/// choice; a wider one's fold in levels first.
pub const TOP_K_FAN_IN: usize = 64;

/// What the tiles of one top-k job hold.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
enum Of {
    /// Each row's columns from `first` on, the row's last being `last`.
    Columns { first: usize, last: usize },
    /// Partials of each row.
    Partials,
}

/// A top-k job's choice: the `k` best of row group `group`, written as a partial or as their indices.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
struct Choice {
    of: Of,
    group: usize,
    k: usize,
    partial: bool,
}

/// `choice`'s programs over the tiles of `layout`.
fn top_k_programs(choice: Choice, layout: &Layout) -> Programs {
    static KEPT: KeptPrograms<(Choice, LayoutKey), Programs> = KeptPrograms::new("top-k programs");
    KEPT.get_or_build((choice, layout.key()), layout, |keep, &(c, _), layout| {
        use crate::sfpu::topk;
        let (first, body) = match c.of {
            Of::Columns { first, last } => (first, topk::accumulate(c.group, last, c.k)),
            Of::Partials => (0, topk::accumulate_pairs(c.group, c.k)),
        };
        let finish = if c.partial {
            topk::partial_finish(c.group, c.k)
        } else {
            topk::finish(c.group, c.k)
        };
        let outs = &[crate::sfpu::kernel::OUT_ROW];
        let prologue = topk::prologue(first, c.k);
        keep.programs(topk::roles(
            layout, layout.per, &prologue, &body, &finish, outs,
        ))
    })
}

/// Up to four rows of a tile row, which one top-k job chooses of.
#[derive(Copy, Clone)]
struct RowGroup {
    tile_row: usize,
    /// Its number in the tile row.
    group: usize,
    /// The rows the tile row holds.
    rows: usize,
}

/// The row groups of a tensor of `rows` rows.
fn row_groups(rows: usize) -> impl Iterator<Item = RowGroup> {
    (0..rows.div_ceil(32)).flat_map(move |tile_row| {
        let rows = (rows - 32 * tile_row).min(32);
        (0..rows.div_ceil(4)).map(move |group| RowGroup {
            tile_row,
            group,
            rows,
        })
    })
}

/// The `k` best of runs of each row's tiles of `input`, a tile of `out` a run.
struct TopK<'a> {
    input: &'a DramTensor,
    /// `input` holds partials, not the rows.
    of_partials: bool,
    k: usize,
    out: &'a DramTensor,
    /// `out` takes partials, not the indices.
    partial: bool,
}

impl TopK<'_> {
    /// A job a row group and run of tiles, run `j`'s choice written to tile column `j`.
    fn jobs(&self, runs: &[std::ops::Range<usize>]) -> Result<Vec<Job>> {
        let arena = crate::l1::arena();
        row_groups(self.input.rows)
            .flat_map(|group| runs.iter().enumerate().map(move |(j, run)| (group, run, j)))
            .map(|(group, run, j)| Ok(self.job(group, run.clone(), j, arena)?.0))
            .collect()
    }

    /// The choice of `rows` in `tiles` of their tile row, written to tile column `at`, and its slots,
    /// planned in `arena`: its input tiles from `in_at`, its output tile at `out_at`
    /// ([`top_k_pick_normalize`] picks from them).
    ///
    /// The whole tile is written where the tile row has one row group (four rows or fewer: the
    /// residency planner takes such writes as it takes any op's), otherwise only the group's rows
    /// of the left face, and of the right too for a partial (its indices), each 256 bytes of
    /// face-rows.
    fn job(
        &self,
        rows: RowGroup,
        tiles: std::ops::Range<usize>,
        at: usize,
        arena: tt_isa::l1::Region,
    ) -> Result<(Job, Layout)> {
        let layout = crate::sfpu::reduce::plan_layout_in(1, tiles.len(), arena)
            .map_err(|e| TensorError::Shape(e.to_string()))?;
        let RowGroup {
            tile_row, group, ..
        } = rows;
        let of = match self.of_partials {
            true => Of::Partials,
            false => Of::Columns {
                first: 32 * tiles.start,
                last: self.input.cols - 1,
            },
        };
        let choice = Choice {
            of,
            group,
            k: self.k,
            partial: self.partial,
        };
        let programs = top_k_programs(choice, &layout);
        let ct = self.input.grid()[1];
        let first = tile_row * ct;
        let tiles = first + tiles.start..first + tiles.end;
        let gather = read_run(&self.input.tensor_ref(), tiles, ct, layout.in_at);
        let write = if rows.rows <= 4 {
            let tile = tile_row * self.out.grid()[1] + at;
            write_run(layout.out_at, &self.out.tensor_ref(), tile..tile + 1).to_vec()
        } else {
            let to = self.out.tile(tile_row, at);
            (0..1 + usize::from(self.partial))
                .map(|half| {
                    let from = face_row(4 * group, half);
                    write_part(layout.out_at, to, from..from + 256, group + half)
                })
                .collect()
        };
        let job = vec![
            Step::list("top-k gather", gather),
            Step::kernel(programs, layout.init.clone(), None),
            Step::list("top-k write", write),
        ];
        Ok((job, layout))
    }
}

fn top_k_check(a: &DramTensor, k: usize) -> Result<()> {
    a.expect("a top-k", Elem::F32)?;
    if k == 0 || k > crate::sfpu::topk::MAX_K || k > a.cols {
        return Err(TensorError::Shape(format!(
            "a top-{k} of [{}, {}]: 1 to {} indices, at most the row's",
            a.rows,
            a.cols,
            crate::sfpu::topk::MAX_K
        )));
    }
    Ok(())
}

/// The indices of each row's `k` largest elements of the F32 `a` (`[rows, cols]`, at most
/// [`TOP_K_RUN_MAX`] tiles wide), ascending, as an I32 `[rows, k]` ([`crate::sfpu::topk`]: argmax's
/// order, the first of equal keys): one job a group of four rows of a tile row, over the row's
/// tiles. A wider row is [`top_k_partials`], then [`top_k_fold`] levels, then [`top_k_choose`]. The
/// result's padding is undefined. (Each job of a decode step's row writing only its rows, a traced
/// MoE's router made the residency planner's capture take minutes, `residency::assign`; its one job
/// writes the whole tile.)
pub fn top_k_ids(alloc: &mut DramAlloc, a: &DramTensor, k: usize) -> Result<Work> {
    top_k_check(a, k)?;
    let ct = a.grid()[1];
    if ct > TOP_K_RUN_MAX {
        return Err(TensorError::Shape(format!(
            "a top-{k} of [{}, {}] in one op: rows of at most {} columns (wider: partials first)",
            a.rows,
            a.cols,
            32 * TOP_K_RUN_MAX
        )));
    }
    let out = DramTensor::alloc_elem(alloc, a.rows, k, Elem::I32)?;
    let choice = TopK {
        input: a,
        of_partials: false,
        k,
        out: &out,
        partial: false,
    };
    let jobs = choice.jobs(&runs(ct, 1, ct))?;
    let desc = crate::graph::OpDesc::new("top-k ids", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The columns each row leaves out when it keeps its `k` best ([`crate::sfpu::choose`]): `dense` is
/// [`pack_rows`](super::pack_rows)' result for rows of `cols` whole-tile F32 scores, `limits` an I32 `[rows, 1]`, row
/// `r`'s complete columns its first `limits[r]`. The result is a Bool in `dense`'s form, 1 where a
/// complete column is left out, its padding undefined. One job a row.
pub fn leave_out_rows(
    alloc: &mut DramAlloc,
    dense: &DramTensor,
    cols: usize,
    limits: &DramTensor,
    k: usize,
) -> Result<Work> {
    use crate::sfpu::choose;
    dense.expect("a choice's scores", Elem::F32)?;
    limits.expect("a choice's limits", Elem::I32)?;
    let (rows, n) = (limits.rows, choose::tiles(cols));
    if cols == 0
        || n > choose::MAX_TILES
        || !(1..2048).contains(&k)
        || rows == 0
        || limits.cols != 1
        || dense.grid() != [rows * n, 1]
    {
        return Err(TensorError::Shape(format!(
            "the {k} best of {cols} columns a row: dense scores [{}, {}] and limits [{}, {}]; 1 to \
             2,047 of at most {} columns",
            dense.rows,
            dense.cols,
            limits.rows,
            limits.cols,
            1024 * choose::MAX_TILES
        )));
    }
    let layout = choose::plan_layout_in(n, crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    static KEPT: KeptPrograms<(usize, usize), Programs> = KeptPrograms::new("choice programs");
    let programs = KEPT.get_or_build((cols, k), &layout, |keep, &(cols, k), layout| {
        keep.programs(choose::roles(layout, cols, k))
    });
    let placement = alloc.alloc_slots(rows * n, TILE_SLOT)?;
    let dims = [dense.rows, dense.cols];
    let out = DramTensor::over(placement, dims, Elem::Bool, Pad::Undefined);
    let marks = out.tensor_ref().encode();
    let jobs = (0..rows)
        .map(|r| {
            let mut gather =
                read_run(&dense.tensor_ref(), r * n..(r + 1) * n, 1, layout.in_at).to_vec();
            // The face row that holds row `r`'s limit, to the slot's first.
            let limit = limits.tile(r / 32, 0);
            gather.push(read_face_row(
                limit,
                [r % 32, 0],
                r,
                layout.limit_at + SLOT_DATA,
            ));
            vec![
                Step::List {
                    what: "choice gather",
                    entries: gather,
                },
                Step::kernel(programs.clone(), layout.init.clone(), None),
                Step::List {
                    what: "choice write",
                    entries: vec![
                        record::WriteRun {
                            first: (r * n) as u32,
                            count: n as u32,
                            at: layout.out_at,
                            ct: 1,
                        }
                        .encode(),
                        marks[0],
                        marks[1],
                    ],
                },
            ]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("leave out", [dense, limits], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Whether [`top_k_pick_normalize`] takes a router's `[rows, cols]` scores and `k`: one top-k job
/// (at most four rows) over a row [`top_k_ids`] takes in one op, and a pick
/// [`pick_normalize_fits`] takes.
pub fn top_k_pick_normalize_fits(rows: usize, cols: usize, k: usize) -> bool {
    (1..=4).contains(&rows)
        && cols.div_ceil(32) <= TOP_K_RUN_MAX
        && k <= crate::sfpu::topk::MAX_K
        && k <= cols
        && pick_normalize_fits(rows, cols, k)
}

/// A router's choice and its weights as one op on one unit, `(ids, weights)`: the indices of each
/// row's `k` largest elements of `select` ([`top_k_ids`]), then `source`'s elements at them
/// normalised ([`pick_normalize_rows`](super::pick_normalize_rows): `p / (sum p + eps) * scale`) -- bit for bit those
/// two ops, the pick reading the top-k's indices from the tile its packer wrote and `source`'s tiles
/// from the slots its gather filled, where the two ops round-trip both through GDDR
/// (`docs/guide/mixture-of-experts.md`). `select` is `source` (one read) for
/// a softmax router (`tt_models::moe::softmax_routing`), `source` plus the selection bias for a
/// sigmoid router's (`sigmoid_routing`, Inkling's). The indices are written as [`top_k_ids`]
/// writes them, for the routed products. Refused unless [`top_k_pick_normalize_fits`].
pub fn top_k_pick_normalize(
    alloc: &mut DramAlloc,
    select: &DramTensor,
    source: &DramTensor,
    k: usize,
    eps: Option<f32>,
    scale: Option<f32>,
) -> Result<(Work, DramTensor)> {
    top_k_check(select, k)?;
    source.expect("a pick's normalisation", Elem::F32)?;
    if [source.rows, source.cols] != [select.rows, select.cols]
        || !top_k_pick_normalize_fits(select.rows, select.cols, k)
    {
        return Err(TensorError::Shape(format!(
            "a top-{k} and its pick of [{}, {}] from [{}, {}]: one to four rows of the same shape, \
             at most {} columns",
            select.rows,
            select.cols,
            source.rows,
            source.cols,
            32 * TOP_K_RUN_MAX.min(PICK_NORMALIZE_TILES)
        )));
    }
    let ct = select.grid()[1];
    let ids = DramTensor::alloc_elem(alloc, select.rows, k, Elem::I32)?;
    let out = DramTensor::alloc_elem(alloc, select.rows, k, Elem::F32)?;
    let job = {
        let arena = crate::l1::arena();
        let choice = TopK {
            input: select,
            of_partials: false,
            k,
            out: &ids,
            partial: false,
        };
        let rows = RowGroup {
            tile_row: 0,
            group: 0,
            rows: select.rows,
        };
        let (mut job, layout) = choice.job(rows, 0..ct, 0, arena)?;
        let after = |a: u32| a.next_multiple_of(crate::l1::address(tt_isa::dram::ALIGN));
        let mut end = after(slot(layout.in_at, ct).max(layout.out_at + SLOT_BYTES));
        let source_at = if source.placement == select.placement {
            layout.in_at
        } else {
            // `source`'s tiles beside `select`'s, read in the top-k's gather.
            let at = end;
            end = after(slot(at, ct));
            let Some(Step::List { entries, .. }) = job.first_mut() else {
                unreachable!("a top-k job begins with its gather");
            };
            entries.extend(read_run(&source.tensor_ref(), 0..ct, ct, at));
            at
        };
        if u64::from(end) >= arena.end {
            return Err(TensorError::Shape("a top-k's pick past the arena".into()));
        }
        let rest = tt_isa::l1::Region {
            name: arena.name,
            base: end.into(),
            end: arena.end,
        };
        let mut pick = pick_normalize_jobs(
            source,
            &ids,
            &out,
            eps,
            scale,
            Some([layout.out_at, source_at]),
            rest,
        )?;
        job.append(&mut pick[0]);
        share_semaphore_init(&mut job);
        job
    };
    let desc = crate::graph::OpDesc::new("top-k pick normalize", [select, source], [&ids, &out]);
    Ok((
        Work {
            out,
            jobs: vec![job],
            desc,
        },
        ids,
    ))
}

/// A wide row's top-k, its first phase: each row's runs of tiles dealt over `units`
/// ([`runs`], at most [`TOP_K_RUN_MAX`] a run), each run's `k` best of each row as a partial tile
/// of the `[rows, 32 runs]` result (keys in columns `0..k`, the row's own indices, as floats, in
/// `16..16 + k`: [`crate::sfpu::topk::partial_finish`]).
pub fn top_k_partials(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    k: usize,
    units: usize,
) -> Result<Work> {
    top_k_check(a, k)?;
    let all = runs(a.grid()[1], units, TOP_K_RUN_MAX);
    let out = DramTensor::alloc(alloc, a.rows, 32 * all.len())?;
    let choice = TopK {
        input: a,
        of_partials: false,
        k,
        out: &out,
        partial: true,
    };
    let jobs = choice.jobs(&all)?;
    let desc = crate::graph::OpDesc::new("top-k partials", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// A middle level of a wide row's top-k, for more partials than one choice takes
/// ([`TOP_K_FAN_IN`]), or for one that holds a row's `k` best with their values
/// ([`Session::top_k_pairs`](crate::session::Session::top_k_pairs)): each row's partials in runs of
/// at most that many, each run's `k` best a partial again. The order is total and every index the row's own, so the levels choose what one
/// choice over every partial would.
pub fn top_k_fold(alloc: &mut DramAlloc, partials: &DramTensor, k: usize) -> Result<Work> {
    use crate::sfpu::topk;
    let pt = partials.grid()[1];
    if pt < 2 || k == 0 || k > topk::MAX_K {
        return Err(TensorError::Shape(format!(
            "a top-{k} level over {pt} partials: at least two, up to {} a row",
            topk::MAX_K
        )));
    }
    let all = runs(pt, 1, TOP_K_FAN_IN);
    let out = DramTensor::alloc(alloc, partials.rows, 32 * all.len())?;
    let choice = TopK {
        input: partials,
        of_partials: true,
        k,
        out: &out,
        partial: true,
    };
    let jobs = choice.jobs(&all)?;
    let desc = crate::graph::OpDesc::new("top-k fold", [partials], [&out]);
    Ok(Work { out, jobs, desc })
}

/// A wide row's top-k, its choice: each row's partials (at most [`TOP_K_FAN_IN`];
/// [`top_k_fold`] makes fewer) merged, the `k` chosen indices ascending as an I32 `[rows, k]`.
pub fn top_k_choose(alloc: &mut DramAlloc, partials: &DramTensor, k: usize) -> Result<Work> {
    let pt = partials.grid()[1];
    if pt == 0 || pt > TOP_K_FAN_IN {
        return Err(TensorError::Shape(format!(
            "a top-k's choice over {pt} partials: 1 to {TOP_K_FAN_IN}"
        )));
    }
    let out = DramTensor::alloc_elem(alloc, partials.rows, k, Elem::I32)?;
    let choice = TopK {
        input: partials,
        of_partials: true,
        k,
        out: &out,
        partial: false,
    };
    let jobs = choice.jobs(&runs(pt, 1, pt))?;
    let desc = crate::graph::OpDesc::new("top-k choose", [partials], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The programs of run `run` of `runs` of [`top_k_candidates`] over its `tiles` tiles at `layout`, `last`
/// the last column of a row that ends within a tile.
fn candidates_programs(
    tiles: usize,
    [run, runs]: [usize; 2],
    last: Option<usize>,
    layout: &Layout,
) -> Programs {
    type Key = (usize, [usize; 2], Option<usize>, LayoutKey);
    static KEPT: KeptPrograms<Key, Programs> = KeptPrograms::new("candidate programs");
    let key = (tiles, [run, runs], last, layout.key());
    KEPT.get_or_build(key, layout, |keep, k, layout| {
        use crate::sfpu::{candidates, topk};
        let &(tiles, [run, runs], last, _) = k;
        let body = candidates::accumulate(last, runs);
        let finish = crate::code::Code::plain(candidates::finish());
        let prologue = candidates::prologue(run);
        let outs = &candidates::OUT_ROWS;
        keep.programs(topk::roles(layout, tiles, &prologue, &body, &finish, outs))
    })
}

/// Each row of the F32 `a` as short lists that mostly hold its largest elements and tell when they do
/// ([`crate::sfpu::candidates`]): an F32 `[rows, WIDTH runs]`, a job a run of a tile row, each
/// reading its tiles once. The result's padding is undefined.
pub fn top_k_candidates(alloc: &mut DramAlloc, a: &DramTensor) -> Result<Work> {
    use crate::sfpu::{candidates, reduce};

    // An entry's place in its run is eight bits of a word.
    const { assert!(TOP_K_RUN_MAX * candidates::KEEP <= 256) };
    a.expect("a row's candidates", Elem::F32)?;
    let [rt, ct] = a.grid();
    let runs = candidates::runs(ct, TOP_K_RUN_MAX);
    let last = (a.cols % 32 != 0).then_some(a.cols - 1);
    let out = DramTensor::alloc(alloc, a.rows, candidates::WIDTH * runs)?;
    let job = |tr: usize, j: usize| -> Result<Job> {
        let mine: Vec<usize> = (0..)
            .map(|n| candidates::tile_of(j, n, runs))
            .take_while(|&t| t < ct)
            .collect();
        let outs = candidates::OUT_ROWS.len();
        let layout = reduce::plan_layout(outs, mine.len().div_ceil(outs))
            .map_err(|e| TensorError::Shape(e.to_string()))?;
        let programs = candidates_programs(mine.len(), [j, runs], last, &layout);
        let gather = mine.iter().enumerate().map(|(n, &t)| {
            let from = a.tile(tr, t);
            words::Move {
                op: words::MoveOp::Read,
                channel: u32::from(from.channel().index()),
                port: n as u32 % u32::from(tt_isa::dram::PORTS),
                offset: from.offset32(),
                l1: slot(layout.in_at, n),
                len: SLOT_BYTES,
            }
            .encode()
        });
        let at = tr * out.grid()[1] + 2 * j;
        let to = out.tensor_ref().encode();
        let write = record::WriteRun {
            first: at as u32,
            count: 2,
            at: layout.out_at,
            ct: 0,
        }
        .encode();
        Ok(vec![
            Step::List {
                what: "candidates gather",
                entries: gather.collect(),
            },
            Step::kernel(programs, layout.init.clone(), None),
            Step::List {
                what: "candidates write",
                entries: vec![write, to[0], to[1]],
            },
        ])
    };
    let all = (0..rt).flat_map(|tr| (0..runs).map(move |j| (tr, j)));
    let jobs = all.map(|(tr, j)| job(tr, j)).collect::<Result<_>>()?;
    let desc = crate::graph::OpDesc::new("top-k candidates", [a], [&out]);
    Ok(Work { out, jobs, desc })
}
