//! Grid distribution (X3): an op's output items dealt over units in contiguous runs.
//!
//! Items are the parallel iterators' tiles, row-major; each folds [`TileOp::weight`] tiles of
//! input. A run holds at most the body's group ([`Microkernel::group`](super::Microkernel::group)). Where the op is
//! long enough on every unit, runs are pipelined: staged in alternating halves of the arena, so a
//! unit's mover moves one run while its roles compute another (`tensor::pipelined_runs`).
//!
//! A body that computes blocks ([`Microkernel::block`](super::Microkernel::block)) is dealt blocks instead: the two
//! parallel iterators' tiles cut into `[rows, cols]` blocks, rows outer, a block a run.
//!
//! An operand whose map does not use the innermost parallel iterator reads one tile for a whole
//! row of items. Where runs that keep inside one such row are cheaper in transfers than the
//! plain runs (`tensor::row_runs`), the op takes them and each run reads that operand's tile
//! once and holds it. An operand of the same datums for every item ([`Dim::AnyOf`]) is read once a run
//! and held whatever the runs.

use std::ops::Range;

use super::{Blocks, Cols, Dim, Layout, TileOp};
use crate::tensor::{self, Result, TensorError};

/// How an op's items are dealt: run `j` to unit `j % units`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Deal {
    pub runs: Vec<Range<usize>>,
    /// Where the body computes blocks, each run a block of the two parallel iterators' tiles,
    /// `[rows, cols]`, rows outer; `runs` is then empty.
    pub blocks: Vec<[Range<usize>; 2]>,
    /// Staged in alternating halves of the arena.
    pub pipelined: bool,
    /// Each operand's one tile read once a run and held (the runs keep inside its rows, or its tiles are
    /// all alike).
    pub held: Vec<bool>,
    /// Blocks dealt so that the units reading the same first-operand strip stay together
    /// ([`TileOp::share`], `tile_op::reuse`); `None`: block `j` to unit `j % units`.
    pub shared: Option<Shared>,
}

/// A block deal in which units share their operands' reads (X4, `tile_op::reuse`).
///
/// The units are cut into groups of consecutive units, and each group takes whole block rows
/// (group `k` rows `k`, `k + G`, ...). Within a group, member `m` takes the row's column blocks
/// `m`, `m + g`, ..., and each sub-group's first member is its holder: it reads the row's strip
/// of the first operand from GDDR, and the others copy it from its L1. A member never has more
/// jobs in a row than its holder, so a member's `t`-th job of a row is its holder's `t`-th.
///
/// With the second operand shared too, every group has the same size (the units past
/// `G x g` run nothing), so member `m` of every group takes the same column blocks in the same
/// rounds: the members `m` of the groups are a column group, and each of its sub-groups' first
/// member holds the column's strips of the second operand for the others: a column reader's
/// strips are its holder's, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shared {
    /// Job position `j` (unit `j % units`) runs block `order[j]` of [`Deal::blocks`], or nothing:
    /// a unit whose group has fewer column blocks in a row than members sits that round out.
    pub order: Vec<Option<usize>>,
    /// Each unit's holder of the first operand, the unit whose reads it copies; `None` for a
    /// holder, or a unit with nothing to share.
    pub holder_of: Vec<Option<usize>>,
    /// Each unit's holder of the second operand, as [`Shared::holder_of`]; all `None` where the
    /// second operand is not shared.
    pub b_holder_of: Vec<Option<usize>>,
}

pub fn deal(op: &TileOp, units: usize, overlap: Overlap) -> Result<Deal> {
    let (items, weight) = (op.items(), op.weight());
    if let Some(cut) = op.body.block() {
        return blocks(op, cut, units);
    }
    // Partials through GDDR chain an item's chunks on one unit: a job an item
    // (`lower::chunked_jobs`).
    if super::lower::partials_chunk(op).is_some() {
        return Ok(Deal {
            runs: (0..items).map(|i| i..i + 1).collect(),
            blocks: Vec::new(),
            pipelined: false,
            held: vec![false; op.operands.len()],
            shared: None,
        });
    }
    let group = |half: bool| op.body.group(half);
    let piped = pipelined_runs(items, weight, units, group(true).unwrap_or(0), overlap);
    let pipelined = piped.is_some();
    let plain = match piped {
        Some(r) => r,
        None => {
            let g = group(false).ok_or_else(|| {
                TensorError::Shape(format!(
                    "a run of one item of {weight} tiles does not fit one tile's L1 and program \
                     slots"
                ))
            })?;
            tensor::runs(items, units, g)
        }
    };
    let alike: Vec<bool> = (op.operands.iter())
        .map(|a| matches!(a.map.cols, Dim::AnyOf { .. }))
        .collect();
    let holdable = holdable(op);
    let by_rows = match (holdable.iter().any(|&h| h), op.parallel().last()) {
        (true, Some(inner)) if col_once() => {
            let ct = op.domain[inner].tiles();
            let rt = items / ct.max(1);
            let moved = |held: bool| {
                op.operands
                    .iter()
                    .zip(&holdable)
                    .filter(|(_, &h)| !(held && h))
                    .count()
                    + op.results
                        .iter()
                        .filter(|r| matches!(r.layout, Layout::Tiles(_)))
                        .count()
            };
            let held = holdable.iter().filter(|&&h| h).count();
            let max = group(pipelined).unwrap_or(0);
            row_runs(
                rt,
                ct,
                units,
                max,
                pipelined,
                &plain,
                [moved(false), moved(true), held],
            )
        }
        _ => None,
    };
    Ok(match by_rows {
        Some(runs) => Deal {
            runs,
            blocks: Vec::new(),
            pipelined,
            held: std::iter::zip(holdable, alike)
                .map(|(row, alike)| row || alike)
                .collect(),
            shared: None,
        },
        None => Deal {
            runs: plain,
            blocks: Vec::new(),
            pipelined,
            held: alike,
            shared: None,
        },
    })
}

/// The two parallel iterators' tiles in blocks as `cut` says, rows outer; with the op's
/// [`TileOp::share`], dealt by [`shared`].
fn blocks(op: &TileOp, cut: Blocks<'_>, units: usize) -> Result<Deal> {
    let parallel: Vec<usize> = op.parallel().collect();
    let &[outer, inner] = &parallel[..] else {
        return Err(TensorError::Shape(format!(
            "blocks of a domain of {} parallel iterators",
            parallel.len()
        )));
    };
    let [rt, ct] = [op.domain[outer].tiles(), op.domain[inner].tiles()];
    let mb = cut.rows;
    let cols: Vec<Range<usize>> = match cut.cols {
        Cols::Every(nb) if nb > 0 => (0..ct)
            .step_by(nb)
            .map(|j0| j0..(j0 + nb).min(ct))
            .collect(),
        Cols::Runs(runs) if runs.iter().all(|r| !r.is_empty() && r.end <= ct) => runs.to_vec(),
        _ => {
            return Err(TensorError::Shape(
                "a block's columns are empty or past the domain".into(),
            ))
        }
    };
    if mb == 0 {
        return Err(TensorError::Shape("an empty block".into()));
    }
    let blocks: Vec<_> = (0..rt)
        .step_by(mb)
        .flat_map(|i0| cols.iter().map(move |c| [i0..(i0 + mb).min(rt), c.clone()]))
        .collect();
    let shared = op.share.as_ref().and_then(|s| match s.multicast {
        Some((a, b)) => grid(rt.div_ceil(mb), cols.len(), &s.tiles, units, a, b),
        None => shared(rt.div_ceil(mb), cols.len(), units, s.holders, s.b_holders),
    });
    Ok(Deal {
        runs: Vec::new(),
        blocks,
        pipelined: cut.pipelined,
        held: vec![false; op.operands.len()],
        shared,
    })
}

/// [`Shared`] for `rows x cols` blocks (rows outer, block `r * cols + c`) over `units`, with at
/// most `holders` holders a group, and with `b_holders` the second operand shared too, at most
/// that many holders a column group; `None` where no two units would share a row.
pub fn shared(
    rows: usize,
    cols: usize,
    units: usize,
    holders: usize,
    b_holders: Option<usize>,
) -> Option<Shared> {
    // As many groups as rows, so the rows spread as they would unshared; a group of one shares
    // nothing.
    let groups = rows.min(units);
    if groups == 0 || units <= groups || cols < 2 {
        return None;
    }
    // Sharing the second operand pairs member `m` of every group, so the groups are one size
    // and the remainder sits out (`docs/guide/matmul.md`).
    let (base, extra) = match b_holders {
        Some(_) => (units / groups, 0),
        None => (units / groups, units % groups),
    };
    let size = |k: usize| base + usize::from(k < extra);
    let start = |k: usize| k * base + k.min(extra);
    // Sub-group `m * h / g` of a group of `g` with `h` holders; its first member holds.
    let first = |m: usize, h: usize, g: usize| (m * h / g * g).div_ceil(h);
    let mut sequences: Vec<Vec<Option<usize>>> = vec![Vec::new(); units];
    let mut holder_of = vec![None; units];
    let mut b_holder_of = vec![None; units];
    for k in 0..groups {
        let g = size(k);
        let h = holders.clamp(1, g);
        // A row takes its group as many rounds as its first member has blocks in it; a member
        // with fewer sits the last out, so every member's `t`-th block of a row runs in the same
        // round as its holder's.
        let rounds = cols.div_ceil(g);
        for m in 0..g {
            let u = start(k) + m;
            sequences[u] = (k..rows)
                .step_by(groups)
                .flat_map(|r| {
                    (0..rounds).map(move |t| {
                        let c = m + t * g;
                        (c < cols).then_some(r * cols + c)
                    })
                })
                .collect();
            let f = first(m, h, g);
            if f != m {
                holder_of[u] = Some(start(k) + f);
            }
            if let Some(hb) = b_holders {
                let f = first(k, hb.clamp(1, groups), groups);
                if f != k {
                    b_holder_of[u] = Some(start(f) + m);
                }
            }
        }
    }
    let longest = sequences.iter().map(Vec::len).max().unwrap_or(0);
    let mut order = vec![None; longest * units];
    for (u, sequence) in sequences.iter().enumerate() {
        for (t, &b) in sequence.iter().enumerate() {
            order[t * units + u] = b;
        }
    }
    // Trailing holes run nothing: the last round ends with the last unit that has a block.
    while order.last() == Some(&None) {
        order.pop();
    }
    Some(Shared {
        order,
        holder_of,
        b_holder_of,
    })
}

/// The grid that `units` of `tiles` (the first `units`, in the session's order) make: the width
/// of the first tile row they start, and how many whole rows of that width follow, each one
/// tile row further down with the first row's columns. `(width, rows)`.
pub fn grid_of(tiles: &[(u8, u8)], units: usize) -> (usize, usize) {
    let tiles = &tiles[..units.min(tiles.len())];
    let Some(&(_, y0)) = tiles.first() else {
        return (0, 0);
    };
    let width = tiles.iter().take_while(|t| t.1 == y0).count();
    let first = &tiles[..width];
    let mut rows = 0;
    while (rows + 1) * width <= tiles.len() {
        let row = &tiles[rows * width..(rows + 1) * width];
        let y = row[0].1;
        let aligned = row.iter().zip(first).all(|(t, f)| t.1 == y && t.0 == f.0);
        let below = rows == 0 || y > tiles[(rows - 1) * width].1;
        if !(aligned && below) {
            break;
        }
        rows += 1;
    }
    (width, rows)
}

/// [`Shared`] for `rows x cols` blocks (rows outer, block `r * cols + c`) over the grid the
/// units' tiles make ([`grid_of`]; [`crate::tensor::Reuse::Multicast`]): each grid row a group
/// that takes whole block rows (group `k` rows `k`, `k + G`, ...), its unit in grid column `m`
/// the row's column blocks `m`, `m + W`, ... in rounds, as [`shared`] deals a group. One unit of
/// a grid row holds `A` for the row (with `a`), and one unit of each grid column holds `B` for
/// the column (with `b`): the senders of `crate::tile_op::multicast`, each with a block in every
/// round its readers have one, and no unit sending both where another choice exists. Blocks are
/// one size, and a unit with fewer in a row or a column sits that round out. Units past the
/// grid's whole rows run nothing; `None` where nothing would be shared.
pub fn grid(
    rows: usize,
    cols: usize,
    tiles: &[(u8, u8)],
    units: usize,
    a: bool,
    b: bool,
) -> Option<Shared> {
    let (width, height) = grid_of(tiles, units);
    let groups = rows.min(height);
    let shares_a = a && width > 1 && cols > 1;
    let shares_b = b && groups > 1;
    if groups == 0 || !(shares_a || shares_b) {
        return None;
    }
    let mut sequences: Vec<Vec<Option<usize>>> = vec![Vec::new(); units];
    let mut holder_of = vec![None; units];
    let mut b_holder_of = vec![None; units];
    let rounds = cols.div_ceil(width);
    // A sender has a block in every round any of its readers does: a member with every round of
    // a row (`A`), a group with every row (`B`). Among those, no unit sends both where that can
    // be helped: a unit sending both reads twice what the others do (roadmap W2's probe).
    let full_members: Vec<usize> = (0..width.min(cols))
        .filter(|&m| (cols - m).div_ceil(width) == rounds)
        .collect();
    let full_groups: Vec<usize> = (0..groups)
        .filter(|&k| (rows - k).div_ceil(groups) == rows.div_ceil(groups))
        .collect();
    let a_sender = |k: usize| full_members[k % full_members.len()];
    let b_sender = |m: usize| {
        let n = full_groups.len();
        (0..n)
            .map(|i| full_groups[(m + 1 + i) % n])
            .find(|&k| !shares_a || a_sender(k) != m)
            .unwrap_or(full_groups[0])
    };
    for k in 0..groups {
        for m in 0..width {
            let u = k * width + m;
            sequences[u] = (k..rows)
                .step_by(groups)
                .flat_map(|r| {
                    (0..rounds).map(move |t| {
                        let c = m + t * width;
                        (c < cols).then_some(r * cols + c)
                    })
                })
                .collect();
            if shares_a && m != a_sender(k) {
                holder_of[u] = Some(k * width + a_sender(k));
            }
            if shares_b && k != b_sender(m) {
                b_holder_of[u] = Some(b_sender(m) * width + m);
            }
        }
    }
    let longest = sequences.iter().map(Vec::len).max().unwrap_or(0);
    let mut order = vec![None; longest * units];
    for (u, sequence) in sequences.iter().enumerate() {
        for (t, &b) in sequence.iter().enumerate() {
            order[t * units + u] = b;
        }
    }
    while order.last() == Some(&None) {
        order.pop();
    }
    Some(Shared {
        order,
        holder_of,
        b_holder_of,
    })
}

/// Each operand that reads one tile for a whole row of items: its map does not use the
/// innermost parallel iterator, and does use an outer one (one tile a row, not one for all).
fn holdable(op: &TileOp) -> Vec<bool> {
    let parallel: Vec<usize> = op.parallel().collect();
    let Some((&inner, outer)) = parallel.split_last() else {
        return vec![false; op.operands.len()];
    };
    op.operands
        .iter()
        .map(|a| {
            op.reductions().next().is_none()
                && !a.map.uses(inner)
                && outer
                    .iter()
                    .any(|&o| matches!(a.map.rows, Dim::Iter { iter, wrap: None } if iter == o))
        })
        .collect()
}

/// Fewest tiles a pipelined element-wise or reduce run may hold. Each run
/// is a launch and a gather and scatter record of its own: card 0 lost
/// 5-50% splitting ops into runs of 1-4 tiles.
pub const MIN_PIPELINED_RUN: usize = 12;

/// How the runs of an element-wise or reduce op may overlap: the movers moving
/// one run while the roles compute another. More runs cost the host a list
/// each, which a captured op pays once and a replay never, so a trace may
/// overlap where a fresh op may not.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Overlap {
    /// One run a unit, serialized (`Session::set_pipeline(false)`).
    Off,
    /// An op queued now: the host pays for every run.
    Fresh,
    /// An op being captured into a trace.
    Captured,
}

/// Fewest tiles a unit's share of a fresh pipelined op may hold on one unit.
/// Card 0 (`streaming_performance_sweep`, `sfpu_pipeline_sweep`; host end to
/// end, run 1791079325 and after): on one tile every element-wise op or
/// reduction from 49 tiles gained (0.63-0.89), and small ones forced to
/// overlap still did (a max over rows of 64 tiles 0.88).
pub const PIPELINE_SHARE: usize = 48;

/// What each further unit adds to [`PIPELINE_SHARE`], in tiles a unit. The host
/// queues the units' lists one after another (~6 us a unit an op), so with many
/// units a fresh op is the host's, and the extra runs overlap makes cost more
/// than it saves until each unit has a great deal to move. Adds on 8 tiles
/// lost 1.07-1.20 up to 1152 tiles a unit and gained from 1568 (0.97 there,
/// 0.87 at 2048 a unit); on 32 tiles they lost 1.37-1.44 at every size to 1152
/// a unit; reductions on 8 and 32 tiles lost up to 1.28 or broke even.
pub const PIPELINE_SHARE_PER_UNIT: usize = 180;

/// Fewest tiles a unit's share of a captured pipelined op may hold, per unit.
/// A replay pays no host time for its runs. Adds on 8 tiles gained 0.90 at 32
/// tiles a unit and 0.77 at 128; on 32 tiles 0.95 at 32 and 0.93 at 128, and
/// lost 1.016 at 8 a unit, where [`MIN_PIPELINED_RUN`] leaves one run anyway.
pub const CAPTURED_PIPELINE_SHARE: usize = 32;

/// Tiles a unit's share must hold for `overlap` on `units` units, scaled by
/// [`set_pipeline_share_percent`].
pub fn pipeline_share(overlap: Overlap, units: usize) -> usize {
    let share = match overlap {
        Overlap::Off => usize::MAX,
        Overlap::Fresh => PIPELINE_SHARE + PIPELINE_SHARE_PER_UNIT * (units.max(1) - 1),
        Overlap::Captured => CAPTURED_PIPELINE_SHARE,
    };
    if share == usize::MAX {
        return share;
    }
    share * PIPELINE_SHARE_PERCENT.load(std::sync::atomic::Ordering::Relaxed) / 100
}

/// Percent of [`pipeline_share`] that [`pipelined_runs`] asks for; 100 is the
/// constants as they stand. A benchmark lowers it to see what overlap does
/// where the constants say no (`sfpu_pipeline_sweep`,
/// `streaming_performance_sweep`); nothing else sets it.
static PIPELINE_SHARE_PERCENT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(100);

/// Set [`PIPELINE_SHARE_PERCENT`]; returns what it was.
pub fn set_pipeline_share_percent(percent: usize) -> usize {
    PIPELINE_SHARE_PERCENT.swap(percent, std::sync::atomic::Ordering::Relaxed)
}

/// The runs of a pipelined element-wise or reduce op over `len` items of
/// `weight` tiles each, at most `half_max` items a run (half the arena's
/// worth): at least two a unit, so every unit has a run moving while one
/// computes, and the same number on every unit -- the op takes as long as its
/// busiest unit, and one extra run on a few units cost card 0 up to 25%
/// (`exp` over 1024 tiles on 8: 18 runs, two units doing three). `None` where
/// `overlap` is off, that would leave a run under [`MIN_PIPELINED_RUN`] tiles,
/// a unit's share under [`pipeline_share`] tiles, or `half_max` is zero.
pub fn pipelined_runs(
    len: usize,
    weight: usize,
    units: usize,
    half_max: usize,
    overlap: Overlap,
) -> Option<Vec<std::ops::Range<usize>>> {
    let units = units.max(1);
    let share = pipeline_share(overlap, units);
    if half_max == 0 || overlap == Overlap::Off || len * weight < share.saturating_mul(units) {
        return None;
    }
    let parts = len.div_ceil(half_max).div_ceil(units).max(2) * units;
    // Contiguous, as even as integer division allows.
    let r: Vec<_> = (0..parts)
        .map(|p| p * len / parts..(p + 1) * len / parts)
        .collect();
    let shortest = r.iter().map(ExactSizeIterator::len).min()?;
    (shortest * weight >= MIN_PIPELINED_RUN).then_some(r)
}

/// Which half of the arena run `j` of a pipelined op is staged in: a unit
/// takes runs `j`, `j + units`, ... in turn, and alternates halves.
pub(crate) fn half_of(j: usize, units: usize) -> u8 {
    ((j / units.max(1)) % 2) as u8
}

/// Whether a column broadcast runs by tile rows ([`row_runs`]); on unless `TT_COL_ONCE=0`.
static COL_ONCE: std::sync::LazyLock<std::sync::atomic::AtomicBool> =
    std::sync::LazyLock::new(|| {
        std::sync::atomic::AtomicBool::new(crate::config::process().col_once)
    });

/// Set whether a column broadcast's runs keep to tile rows and read their `B` tile once
/// ([`row_runs`]); returns what it was. A gate's negative control and a benchmark's comparison.
pub fn set_col_once(on: bool) -> bool {
    COL_ONCE.swap(on, std::sync::atomic::Ordering::Relaxed)
}

/// Whether a column broadcast's runs keep to tile rows ([`set_col_once`]).
pub(crate) fn col_once() -> bool {
    COL_ONCE.load(std::sync::atomic::Ordering::Relaxed)
}

/// A run's fixed cost (its lists, the kernel's start and the handshakes) in tile transfers, which
/// [`row_runs`] weighs against the tiles a busiest unit moves.
const RUN_FIXED_TRANSFERS: usize = 4;

/// The runs of an op with an operand that reads one tile a row (a column broadcast, `B` a
/// `[rows, 1]` column) over `rt x ct` tiles, each inside one tile row, so a run reads its row's
/// one tile of that operand once (`kernel::Layout::b_once`), not once an output tile: on a long
/// softmax row that read was half the op's bytes, 120 units reading 64 small tiles
/// (`docs/guide/attention.md`). Each row is cut in `s` runs of
/// at most `max` tiles, as even as integer division allows. The runs are dealt `j % units`, so an
/// op takes as long as its busiest unit: `[old, new, held]` are the tiles a run moves for each of
/// its items in `old`'s runs (the ones it would replace: every operand in and every result out;
/// three for a column's broadcast), the same with the held operands read once (two), and the
/// held operands' tiles a run (one), each run with [`RUN_FIXED_TRANSFERS`]. `s` is the
/// cheapest from `ct.div_ceil(max)` up to twice that where pipelined (each run at least
/// [`MIN_PIPELINED_RUN`] tiles and two a unit), or up to one tile a run otherwise. `None` unless
/// that is cheaper than `old`: a decode row or a short chunk's rows keep their spread over the
/// units (cut by rows, one unit's share of a short row would be a whole one).
pub fn row_runs(
    rt: usize,
    ct: usize,
    units: usize,
    max: usize,
    pipelined: bool,
    old: &[std::ops::Range<usize>],
    [per_old, per_new, held]: [usize; 3],
) -> Option<Vec<std::ops::Range<usize>>> {
    let units = units.max(1);
    if max == 0 || rt == 0 || ct == 0 || (pipelined && ct < MIN_PIPELINED_RUN) {
        return None;
    }
    let least = ct.div_ceil(max);
    let most = if pipelined {
        (2 * least).min(ct / MIN_PIPELINED_RUN)
    } else {
        ct
    };
    let busiest = |runs: usize, longest: usize, per_tile: usize, extra: usize| {
        runs.div_ceil(units) * (longest * per_tile + extra + RUN_FIXED_TRANSFERS)
    };
    let now = busiest(
        old.len(),
        old.iter().map(ExactSizeIterator::len).max()?,
        per_old,
        0,
    );
    let (cost, s) = (least..=most)
        .filter(|&s| !pipelined || rt * s >= 2 * units)
        // On a tie, more units reading (up to one run each), then fewer runs.
        .map(|s| {
            (
                busiest(rt * s, ct.div_ceil(s), per_new, held),
                std::cmp::Reverse((rt * s).min(units)),
                s,
            )
        })
        .min()
        .map(|(cost, _, s)| (cost, s))?;
    if cost >= now {
        return None;
    }
    Some(
        (0..rt)
            .flat_map(|i| (0..s).map(move |p| i * ct + p * ct / s..i * ct + (p + 1) * ct / s))
            .collect(),
    )
}
