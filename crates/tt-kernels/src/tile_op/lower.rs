//! Lowering (L1 to L3): each run of a [`Deal`] becomes a job of three steps, the mover's gather
//! of every operand's tiles into the run's slots, the body's kernel, and the mover's scatter of
//! the results.
//!
//! What the mover reads for an operand follows from its [`TileMap`] against the order a run
//! walks the domain: items (the parallel iterators, row-major), then each item's
//! [`TileOp::weight`] tiles (the reduction iterators). The mover's addressing modes are the
//! architecture's (`tt_isa::dm::record::READ_RUN`); which one an operand takes is read off its
//! map, never off the op:
//!
//! | rows | cols | read |
//! |---|---|---|
//! | outer parallel | inner parallel | the run's tiles, row-major |
//! | none | inner parallel | the row's tile for every item (`flags` 1) |
//! | outer parallel | none | the column's tile as it lies (`ReadRunFlags::COL_AS_IT_LIES`), once a run where held |
//! | none | any of `n` alike | one tile, once a run: run `j`'s is tile `j % n` |
//! | outer parallel, wrapped | inner parallel | the wrapped rows, a `READ_RUN` a wrap (`tensor::block_reads`) |
//! | column blocks of `by` tiles | none | tile row `t / by` for item `t`, as it lies (`ReadRunFlags::COL_AS_IT_LIES` over a grid `by` wide) |
//! | parallel | reduction | each item's tiles in turn, row-major |
//! | reduction | parallel | each item's tiles in turn, column-major (`ReadRunFlags::COLUMN_MAJOR`) |
//!
//! A domain of two parallel iterators and one reduction iterator, its runs blocks
//! ([`super::distribute::Deal::blocks`]), reads its **contraction pair** as one `GATHER`: the
//! operand whose map uses the outer parallel iterator and the reduction (`A`), and the one that
//! uses the reduction and the inner parallel iterator (`B`), each stored either way round (a map
//! with the reduction as `A`'s rows, or as `B`'s columns, is read transposed: `GATHER` bits 0
//! and 1). The record names the block's rows and columns and a chunk's terms; its formats are
//! the two edges' (bits 22-24 and 29-31), and an `A` whose last tile row is ragged is read to its
//! live rows where its access asks (bits 3-7).
//!
//! Any other map is refused by name: a mover access the description has no lowering for is a
//! missing concept (H6), not a special case.
//!
//! A reduction whose contract carries its partials through GDDR ([`Combine::GddrPartials`]) is
//! lowered by [`chunked_jobs`] (or, for a contraction, [`block_jobs`]): a job an item, a chunk of
//! its terms a step, each chunk after the first a link of one form ([`WAIT_FOR_PARTIAL`], its
//! reads, then [`reload`]) reloading the partial the last wrote to the result.

use tt_isa::dm::record::{self, ReadRunFlags};

use super::allocate;
use super::distribute::Deal;
use super::{Access, At, Combine, Dim, IterKind, Layout, TileMap, TileOp};
use crate::tensor::{self, Job, Result, Step, TensorError};

mod block;

use block::block_jobs;

pub fn jobs(op: &TileOp, deal: &Deal, units: usize, first: usize) -> Result<Vec<Job>> {
    if op.body.block().is_some() {
        return block_jobs(op, deal, units, first);
    }
    if let Some(chunk) = partials_chunk(op) {
        return chunked_jobs(op, chunk);
    }
    let walk = Walk::of(op);
    let [gather_what, scatter_what] = op.body.lists(false);
    let weight = op.weight();
    let mut jobs = Vec::with_capacity(deal.runs.len());
    for (j, run) in deal.runs.iter().enumerate() {
        let len = run.len();
        let half = deal.pipelined.then(|| super::distribute::half_of(j, units));
        let at = At::Run {
            len,
            half,
            held: &deal.held,
        };
        let code = allocate::run(&*op.body, &at, half)?;
        let mut gather = Vec::with_capacity(3 * op.operands.len());
        for (o, a) in op.operands.iter().enumerate() {
            if let Some(at) = code.operands.get(o).copied().flatten() {
                let span = run.start * weight..run.end * weight;
                let run = Run {
                    turn: j,
                    items: run.clone(),
                    span,
                };
                walk.read(a, &run, at, deal.held[o], &mut gather)?;
            }
        }
        let mut scatter = Vec::with_capacity(3 * op.results.len());
        for r in &op.results {
            write(r, run, code.out, &mut scatter);
        }
        jobs.push(vec![
            Step::List {
                what: gather_what,
                entries: gather,
            },
            Step::Kernel {
                programs: code.programs,
                init: code.init,
                mop: Box::new([None; 3]),
                half,
            },
            Step::List {
                what: scatter_what,
                entries: scatter,
            },
        ]);
    }
    Ok(jobs)
}

/// A link of a chain of partials through GDDR after the first: first in its gather, the wait that
/// orders its reload after the last link's write to the result.
const WAIT_FOR_PARTIAL: [u32; 8] = [tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0];

/// Last in such a link's gather, after its reads: the partial the last link wrote to the result's
/// tile `tile` (`result`, its reference), reloaded into the slot `prior`.
fn reload(tile: usize, prior: u64, result: &[[u32; 8]; 2]) -> [[u32; 8]; 3] {
    [
        [record::READ_RUN, tile as u32, 1, prior as u32, 0, 0, 0, 0],
        result[0],
        result[1],
    ]
}

/// The chunk a reduction iterator's contract splits its terms in, carrying partials through GDDR.
pub fn partials_chunk(op: &TileOp) -> Option<usize> {
    op.domain.iter().find_map(|i| match i.kind {
        IterKind::Reduction(c) => match c.combine {
            Combine::GddrPartials { chunk } => Some(chunk),
            Combine::InDst | Combine::L1Halves { .. } => None,
        },
        IterKind::Parallel => None,
    })
}

/// A reduction in chunks of `chunk` terms: each item's chunks in order, one job, so its partial
/// passes from chunk to chunk through the result's tile on one unit. A chunk after the first waits
/// for the last chunk's write, reads its terms, then reloads the partial
/// ([`super::RunCode::prior`]).
pub fn chunked_jobs(op: &TileOp, chunk: usize) -> Result<Vec<Job>> {
    let walk = Walk::of(op);
    let [gather_what, scatter_what] = op.body.lists(true);
    let weight = op.weight();
    let result = op
        .results
        .first()
        .ok_or_else(|| TensorError::Shape("a chunked reduction has no result".into()))?;
    let partial = tiles_of(result)?.encode();
    let mut jobs = Vec::with_capacity(op.items());
    for item in 0..op.items() {
        let mut steps = Vec::new();
        for first in (0..weight).step_by(chunk.max(1)) {
            let count = chunk.min(weight - first);
            let at = At::Item {
                prior: first > 0,
                count,
                last: first + count == weight,
            };
            let code = allocate::run(&*op.body, &at, None)?;
            let reloaded = match (first > 0, code.prior) {
                (false, _) => None,
                (true, Some(prior)) => Some(reload(item, prior, &partial)),
                (true, None) => {
                    return Err(TensorError::Shape(
                        "a chunk after the first has no slot for its partial".into(),
                    ))
                }
            };
            let mut gather = Vec::new();
            if reloaded.is_some() {
                gather.push(WAIT_FOR_PARTIAL);
            }
            let run = Run {
                turn: item,
                items: item..item + 1,
                span: item * weight + first..item * weight + first + count,
            };
            for (o, a) in op.operands.iter().enumerate() {
                if let Some(at) = code.operands.get(o).copied().flatten() {
                    walk.read(a, &run, at, false, &mut gather)?;
                }
            }
            gather.extend(reloaded.into_iter().flatten());
            steps.push(Step::List {
                what: gather_what,
                entries: gather,
            });
            steps.push(Step::Kernel {
                programs: code.programs,
                init: code.init,
                mop: Box::new([None; 3]),
                half: None,
            });
            let mut scatter = Vec::with_capacity(3);
            write(result, &run.items, code.out, &mut scatter);
            steps.push(Step::List {
                what: scatter_what,
                entries: scatter,
            });
        }
        jobs.push(steps);
    }
    Ok(jobs)
}

/// The `READ_RUN` header of a run of `count` tiles from `first`, into slots from `at`.
fn run_record(
    first: usize,
    count: usize,
    at: u64,
    flags: ReadRunFlags,
    ct: usize,
    rt: u32,
) -> [u32; 8] {
    [
        record::READ_RUN,
        first as u32,
        count as u32,
        at as u32,
        flags.bits(),
        ct as u32,
        rt,
        0,
    ]
}

fn tiles_of(a: &Access) -> Result<tt_isa::dm::record::TensorRef> {
    match &a.layout {
        Layout::Tiles(r) | Layout::Packed { tiles: r, .. } | Layout::Stacked { tiles: r, .. } => {
            Ok(*r)
        }
        Layout::PackedRow(_) | Layout::StackedRows { .. } => Err(TensorError::Shape(
            "an operand read packed one row is not a tile edge".into(),
        )),
    }
}

/// An op's domain as its reads walk it: the iterators whose items are dealt, and those folded.
struct Walk<'a> {
    op: &'a TileOp,
    parallel: Vec<usize>,
    reductions: Vec<usize>,
}

/// One run of a [`Walk`]: the `turn`-th dealt.
struct Run {
    turn: usize,
    items: std::ops::Range<usize>,
    /// The tiles of the walk that the items fold: items times [`TileOp::weight`], or a chunk of one
    /// item's.
    span: std::ops::Range<usize>,
}

impl<'a> Walk<'a> {
    fn of(op: &'a TileOp) -> Self {
        Walk {
            op,
            parallel: op.parallel().collect(),
            reductions: op.reductions().collect(),
        }
    }

    /// The tiles of operand `a` that `run` takes, as its map says (the module's table), into slots from
    /// `at`; one tile for them all where it is `held`.
    fn read(
        &self,
        a: &Access,
        run: &Run,
        at: u64,
        held: bool,
        out: &mut Vec<[u32; 8]>,
    ) -> Result<()> {
        let (parallel, reductions) = (&self.parallel[..], &self.reductions[..]);
        let r = tiles_of(a)?.encode();
        let tiles = |i: usize| self.op.domain[i].tiles();
        let Run { turn, items, span } = run;
        let (first, len) = (items.start, items.len());
        let unsupported = || {
            TensorError::Shape(format!(
                "no mover access lowers the map {:?} over parallel {parallel:?} and reductions \
                 {reductions:?}",
                a.map
            ))
        };
        let mut push = |h: [u32; 8]| out.extend([h, r[0], r[1]]);
        match (parallel, reductions, a.map) {
            // Element-wise: the domain's two parallel iterators.
            ([outer, inner], [], TileMap { rows, cols }) => {
                let ct = tiles(*inner);
                match (rows, cols) {
                    (
                        Dim::Iter { iter, wrap: None },
                        Dim::Iter {
                            iter: c,
                            wrap: None,
                        },
                    ) if iter == *outer && c == *inner => {
                        push(run_record(first, len, at, ReadRunFlags::empty(), ct, 0))
                    }
                    (
                        Dim::Fixed,
                        Dim::Iter {
                            iter: c,
                            wrap: None,
                        },
                    ) if c == *inner => push(run_record(
                        first,
                        len,
                        at,
                        ReadRunFlags::BROADCAST_ROW,
                        ct,
                        0,
                    )),
                    (Dim::Fixed, Dim::AnyOf { of }) if held && of > 0 => {
                        push(run_record(turn % of, 1, at, ReadRunFlags::empty(), of, 0))
                    }
                    // A column-block operand: item `t` (row-major over the domain) reads tile row
                    // `t / by` of the operand's one tile column, the column broadcast's count over a
                    // grid `by` tiles wide, its tile read as it lies.
                    (Dim::Blocks { by }, Dim::Fixed) if by > 0 && ct % by == 0 => push(run_record(
                        first,
                        len,
                        at,
                        ReadRunFlags::COL_AS_IT_LIES,
                        by,
                        0,
                    )),
                    (Dim::Iter { iter, wrap: None }, Dim::Fixed) if iter == *outer => {
                        let count = if held { 1 } else { len };
                        push(run_record(
                            first,
                            count,
                            at,
                            ReadRunFlags::COL_AS_IT_LIES,
                            ct,
                            0,
                        ))
                    }
                    (
                        Dim::Iter {
                            iter,
                            wrap: Some(w),
                        },
                        Dim::Iter {
                            iter: c,
                            wrap: None,
                        },
                    ) if iter == *outer && c == *inner => {
                        for h in block_reads(first, len, w * ct, at, ct) {
                            push(h);
                        }
                    }
                    _ => return Err(unsupported()),
                }
            }
            // A reduction: each item's terms in turn.
            ([p], [k], TileMap { rows, cols }) => match (rows, cols) {
                (
                    Dim::Iter { iter, wrap: None },
                    Dim::Iter {
                        iter: c,
                        wrap: None,
                    },
                ) if iter == *p && c == *k => push(run_record(
                    span.start,
                    span.len(),
                    at,
                    ReadRunFlags::empty(),
                    tiles(*k),
                    0,
                )),
                (
                    Dim::Iter { iter, wrap: None },
                    Dim::Iter {
                        iter: c,
                        wrap: None,
                    },
                ) if iter == *k && c == *p => push(run_record(
                    span.start,
                    span.len(),
                    at,
                    ReadRunFlags::COLUMN_MAJOR,
                    tiles(*p),
                    tiles(*k) as u32,
                )),
                _ => return Err(unsupported()),
            },
            _ => return Err(unsupported()),
        }
        Ok(())
    }
}

/// `B`'s reads for a [`crate::sfpu::ops::Broadcast::Block`] run over `A`'s tiles `first..first + count` (row-major,
/// `ct` a tile row), the slots from `at` on: output tile `t` reads `B`'s tile `t % period`
/// (`period` its tiles, `B`'s tile rows times `ct`), as plain `READ_RUN`s over `B`'s own grid, one
/// for each stretch between wraps. What a row gather expanding `B` to `A`'s shape would put in
/// each slot, with no list of rows.
///
/// [`Broadcast::Block`]: crate::sfpu::ops::Broadcast::Block
fn block_reads(first: usize, count: usize, period: usize, at: u64, ct: usize) -> Vec<[u32; 8]> {
    let mut out = Vec::new();
    let mut n = 0;
    while n < count {
        let t = (first + n) % period;
        let len = (period - t).min(count - n);
        out.push([
            record::READ_RUN,
            t as u32,
            len as u32,
            (at + n as u64 * tt_isa::dm::TILE_SLOT) as u32,
            0,
            ct as u32,
            0,
            0,
        ]);
        n += len;
    }
    out
}

/// A result's tiles for one run, from the slots at `at`.
fn write(r: &Access, run: &std::ops::Range<usize>, at: u64, out: &mut Vec<[u32; 8]>) {
    match &r.layout {
        Layout::Tiles(t) | Layout::Packed { tiles: t, .. } | Layout::Stacked { tiles: t, .. } => {
            let t = t.encode();
            out.extend([
                [
                    record::WRITE_RUN,
                    run.start as u32,
                    run.len() as u32,
                    at as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                t[0],
                t[1],
            ]);
        }
        Layout::PackedRow(twin) => {
            out.extend(tensor::packed_twin_writes(twin, run.start, run.len(), at))
        }
        Layout::StackedRows { stack, rows } => out.extend(tensor::stack_writes(
            stack,
            *rows,
            run.clone(),
            at + tt_isa::dm::TILE_DATA,
            tt_isa::dm::TILE_SLOT,
        )),
    }
}
