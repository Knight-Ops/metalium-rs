//! The dependencies between a capture's ops, and the class of each barrier.

use std::collections::{BTreeMap, BTreeSet};

use crate::parallel::{par_map, par_queue, par_shares, threads_for, OPS_A_THREAD};
use crate::trace::Capture;

use super::access::Access;
use super::footprint::{build_tracked_segments, footprint, SpaceAccess};
use super::memory::{
    merge_intervals, overlaps_any, space_index, DepAcc, SpaceMemory, Units, MAX_SPACES,
};
use super::{latest_of, Analysis, Class, OpDeps, IGNORE_DECLARED};

/// One dependency edge discovered by a per-space walk: in `op`, `unit` must follow `peer`'s `dep_op`.
#[derive(Clone, Copy)]
struct DepEdge {
    op: u32,
    unit: u16,
    peer: u16,
    dep_op: u32,
}

/// Walk all bucketed accesses of one active space `bucket` in `(op, unit)` order and return its
/// dependency edges (sorted by `op` ascending).
fn walk_space(
    tracked: &[(u64, u64)],
    chunks: &[Vec<Vec<SpaceAccess>>],
    bucket: usize,
) -> Vec<DepEdge> {
    let mut mem = SpaceMemory::from_intervals(tracked);
    let mut acc = DepAcc::default();
    let mut edges = Vec::new();
    for chunk in chunks {
        let accesses = &chunk[bucket];
        let mut i = 0;
        while i < accesses.len() {
            let op = accesses[i].op;
            let mut j = i + 1;
            while j < accesses.len() && accesses[j].op == op {
                j += 1;
            }
            // Phase 1: find every unit's dependencies before any unit of `op` records its own.
            let mut p = i;
            while p < j {
                let u = accesses[p].unit;
                acc.clear();
                while p < j && accesses[p].unit == u {
                    let a = &accesses[p];
                    mem.depends(a.lo, a.hi, a.write, &mut acc);
                    p += 1;
                }
                let mask = acc.mask.without(u);
                if !mask.is_empty() {
                    mask.for_each(|peer| {
                        edges.push(DepEdge {
                            op,
                            unit: u,
                            peer,
                            dep_op: acc.vals[usize::from(peer)],
                        });
                    });
                }
            }
            // Phase 2: record all accesses of `op` in stream `(unit, access)` order.
            for a in &accesses[i..j] {
                mem.record(a.lo, a.hi, a.write, a.unit, op);
            }
            i = j;
        }
    }
    edges
}

/// The dependency edges between the ops whose footprints are `feet`, by space, each space's sorted by
/// op. Each space's segments order only the moves in it: partition all accesses once by active
/// space (dropping reads that miss every tracked interval of their space), then process each
/// non-empty space independently with dynamic longest-first scheduling across host threads.
fn dependency_edges(
    feet: &[BTreeMap<u16, Vec<Access>>],
    tracked: &[Vec<(u64, u64)>],
) -> Vec<Vec<DepEdge>> {
    let active_spaces: Vec<usize> = (0..tracked.len())
        .filter(|&s| !tracked[s].is_empty())
        .collect();
    if active_spaces.is_empty() {
        return Vec::new();
    }
    let mut bucket_of = [None; MAX_SPACES];
    for (b, &s) in active_spaces.iter().enumerate() {
        bucket_of[s] = Some(b);
    }
    let n_buckets = active_spaces.len();
    let bucket_chunk =
        |start_op: usize, chunk: &[BTreeMap<u16, Vec<Access>>]| -> Vec<Vec<SpaceAccess>> {
            let mut local: Vec<Vec<SpaceAccess>> = vec![Vec::new(); n_buckets];
            for (off, per) in chunk.iter().enumerate() {
                let op = (start_op + off) as u32;
                for (&unit, accs) in per {
                    for a in accs {
                        if let Access::Range {
                            space,
                            lo,
                            hi,
                            write,
                        } = *a
                        {
                            if lo >= hi {
                                continue;
                            }
                            let s = space_index(space);
                            let Some(b) = bucket_of[s] else {
                                continue;
                            };
                            if !write && !overlaps_any(&tracked[s], lo, hi) {
                                continue;
                            }
                            local[b].push(SpaceAccess {
                                op,
                                unit,
                                write,
                                lo,
                                hi,
                            });
                        }
                    }
                }
            }
            local
        };
    let chunks = par_shares(feet.len(), threads_for(feet.len(), OPS_A_THREAD), |share| {
        bucket_chunk(share.start, &feet[share])
    });
    let mut counts: Vec<(usize, usize)> = (0..n_buckets)
        .filter_map(|b| {
            let count: usize = chunks.iter().map(|c| c[b].len()).sum();
            (count > 0).then_some((b, count))
        })
        .collect();
    // Longest processing time first: heavy GDDR channels start immediately on distinct cores
    // while lighter L1 spaces fill remaining cores.
    counts.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
    let total_accesses: usize = counts.iter().map(|&(_, c)| c).sum();
    let walk_threads = if total_accesses < 512 || counts.len() <= 1 {
        1
    } else {
        threads_for(counts.len(), 1)
    };
    let mut edges = par_queue(&counts, walk_threads, |&(b, _)| {
        walk_space(&tracked[active_spaces[b]], &chunks, b)
    });
    edges.retain(|e| !e.is_empty());
    edges
}

/// What each op must follow: [`Analysis::deps`] and its floors.
struct Dependencies {
    ops: Vec<OpDeps>,
    floor_of: Vec<Option<u32>>,
    floors: Vec<Vec<Option<u32>>>,
}

impl Dependencies {
    /// From the ops' footprints and [`dependency_edges`].
    fn of(feet: &[BTreeMap<u16, Vec<Access>>], all_edges: &[Vec<DepEdge>], n_units: usize) -> Self {
        // The latest op each unit ran so far: what "everything" means for an unplaced move.
        let mut latest: Vec<Option<u32>> = vec![None; n_units];
        let mut deps_all: Vec<OpDeps> = Vec::with_capacity(feet.len());
        let mut floor_of: Vec<Option<u32>> = Vec::with_capacity(feet.len());
        let mut floors: Vec<Vec<Option<u32>>> = Vec::new();
        let mut cursors: Vec<usize> = vec![0; all_edges.len()];
        let mut unit_accs: Vec<DepAcc> = vec![DepAcc::default(); n_units];
        for (k, per) in feet.iter().enumerate() {
            let k32 = k as u32;
            floor_of.push(floors.len().checked_sub(1).map(|f| f as u32));
            let mut active_units = Units::default();
            for (edges, cur) in all_edges.iter().zip(cursors.iter_mut()) {
                while *cur < edges.len() && edges[*cur].op == k32 {
                    let e = edges[*cur];
                    let ui = usize::from(e.unit);
                    if !active_units.contains(e.unit) {
                        active_units.insert(e.unit);
                        unit_accs[ui].clear();
                    }
                    unit_accs[ui].need(e.peer, e.dep_op);
                    *cur += 1;
                }
            }
            // An unplaced move follows every unit's latest op, and every unit of `k` with an unplaced
            // move must be recorded at `k32` in the new floor so later ops (even on one of those
            // units) wait for all the other units with unplaced moves in `k`.
            let mut floor: Option<Vec<Option<u32>>> = None;
            for (&u, accs) in per {
                if !accs.iter().any(|a| matches!(a, Access::Unknown)) {
                    continue;
                }
                floor.get_or_insert_with(|| latest.clone())[usize::from(u)] = Some(k32);
                let ui = usize::from(u);
                if !active_units.contains(u) {
                    active_units.insert(u);
                    unit_accs[ui].clear();
                }
                for (p, j) in latest_of(&latest).filter(|&(p, _)| p != u) {
                    unit_accs[ui].need(p, j);
                }
            }
            if let Some(floor) = floor {
                floors.push(floor);
            }
            let mut op_deps: Vec<(u16, Vec<(u16, u32)>)> = Vec::with_capacity(per.len());
            for &u in per.keys() {
                let mut d = Vec::new();
                if active_units.contains(u) {
                    let acc = &unit_accs[usize::from(u)];
                    acc.mask.for_each(|p| {
                        d.push((p, acc.vals[usize::from(p)]));
                    });
                }
                op_deps.push((u, d));
            }
            for &u in per.keys() {
                latest[usize::from(u)] = Some(k32);
            }
            deps_all.push(op_deps);
        }
        Dependencies {
            ops: deps_all,
            floor_of,
            floors,
        }
    }
}

/// The class of the barrier before each op but the first.
fn barrier_classes(
    feet: &[BTreeMap<u16, Vec<Access>>],
    deps_all: &[OpDeps],
    floor_of: &[Option<u32>],
    floors: &[Vec<Option<u32>>],
) -> Vec<Class> {
    // Keep barriers greedily: op `k` joins the run since the last kept barrier unless one of its
    // units depends on another unit's op in that run. `since` is the run's units so far, kept as
    // the run grows, not gathered again an op (that grew with the square of a run's length).
    let mut classes = Vec::with_capacity(feet.len().saturating_sub(1));
    let mut start = 0u32;
    let mut since = Units::default();
    for (k, deps) in deps_all.iter().enumerate().skip(1) {
        for &p in feet[k - 1].keys() {
            since.insert(p);
        }
        // The units a floor puts in the run: every unit of the op follows them (but itself).
        let floor: Units = match floor_of[k] {
            Some(f) => {
                let mut set = Units::default();
                let ran = latest_of(&floors[f as usize]).filter(|&(_, j)| j >= start);
                ran.for_each(|(p, _)| set.insert(p));
                set
            }
            None => Units::default(),
        };
        let needs = deps
            .iter()
            .any(|(u, d)| d.iter().any(|&(_, j)| j >= start) || !floor.without(*u).is_empty());
        if !needs {
            classes.push(Class::Unneeded);
            continue;
        }
        let missing = since.minus(&floor);
        let full = deps.iter().any(|(u, d)| {
            let mut from = Units::default();
            for &(p, j) in d {
                if j >= start {
                    from.insert(p);
                }
            }
            missing.without(*u).minus(&from).is_empty()
        });
        classes.push(if full { Class::Full } else { Class::Sparse });
        start = k as u32;
        since = Units::default();
    }
    classes
}

/// The dependencies and barrier classes of capture `c`, whose units are at `coords`. `in_l1`
/// names the tensors a planned capture's residency plan moved into L1, whose declarations are not
/// checked against the moves (the moves now name L1).
pub(crate) fn analyse(
    c: &Capture,
    coords: &[(u8, u8)],
    in_l1: &BTreeSet<crate::graph::TensorId>,
) -> Analysis {
    let n_units = coords.len().max(c.units.len());
    assert!(n_units <= 256, "at most 256 units are analysed");
    let check_declared = !IGNORE_DECLARED.load(std::sync::atomic::Ordering::Relaxed);
    use crate::startup::{span, Stage};
    let stage = span(Stage::Footprints);
    // Each (op, unit)'s footprint: each op's read-only over the capture, so in parallel.
    let pairs: Vec<crate::trace::CallIndex> =
        c.units.iter().map(crate::trace::CallIndex::of).collect();
    let found = par_map(&c.ops, threads_for(c.ops.len(), OPS_A_THREAD), |rec| {
        footprint(c, rec, &pairs, coords, check_declared, in_l1)
    });
    let mut feet: Vec<BTreeMap<u16, Vec<Access>>> = Vec::with_capacity(c.ops.len());
    let mut ops = Vec::with_capacity(c.ops.len());
    let mut unknown = 0u64;
    let mut unseen = Vec::new();
    for (k, ((per, units, n, missed), rec)) in found.into_iter().zip(&c.ops).enumerate() {
        unknown += n;
        unseen.extend(missed.into_iter().map(|t| (k, t)));
        feet.push(per);
        ops.push((rec.label, rec.what, units));
    }
    drop(stage);
    let stage = span(Stage::Segments);
    // What is written anywhere: only those maximal disjoint ranges are tracked, without
    // pre-splitting on every write boundary.
    let tracked = build_tracked_segments(&feet);
    drop(stage);
    let stage = span(Stage::Dependencies);
    let edges = dependency_edges(&feet, &tracked);
    let Dependencies {
        ops: deps,
        floor_of,
        floors,
    } = Dependencies::of(&feet, &edges, n_units);
    drop(stage);
    let stage = span(Stage::Classes);
    let classes = barrier_classes(&feet, &deps, &floor_of, &floors);
    drop(stage);
    let unread = crate::startup::timed(Stage::Unread, || unread(&feet));
    Analysis {
        ops,
        deps,
        floor_of,
        floors,
        classes,
        unknown,
        unseen,
        unread,
    }
}

/// Per op `k`, per unit `u` it ran on: whether op `k + 1` touches (reads or writes, on any unit)
/// none of what op `k` wrote on `u`. A move that cannot be placed touches everything; the last op
/// has no next op here, so is `false`.
pub(super) fn unread(feet: &[BTreeMap<u16, Vec<Access>>]) -> Vec<BTreeMap<u16, bool>> {
    let run_range = |range: std::ops::Range<usize>| -> Vec<BTreeMap<u16, bool>> {
        let mut spaces: Vec<Vec<(u64, u64)>> = vec![Vec::new(); MAX_SPACES];
        let mut used: Vec<usize> = Vec::new();
        let mut out = Vec::with_capacity(range.len());
        for k in range {
            let per = &feet[k];
            let Some(next_per) = feet.get(k + 1) else {
                out.push(per.keys().map(|&u| (u, false)).collect());
                continue;
            };
            for s in used.drain(..) {
                spaces[s].clear();
            }
            let mut anything = false;
            for a in next_per.values().flatten() {
                match *a {
                    Access::Range { space, lo, hi, .. } => {
                        let s = space_index(space);
                        if s >= spaces.len() {
                            spaces.resize_with(s + 1, Vec::new);
                        }
                        if spaces[s].is_empty() {
                            used.push(s);
                        }
                        spaces[s].push((lo, hi));
                    }
                    Access::Unknown => {
                        anything = true;
                        break;
                    }
                }
            }
            if anything {
                out.push(per.keys().map(|&u| (u, false)).collect());
                continue;
            }
            for &s in &used {
                merge_intervals(&mut spaces[s]);
            }
            let free = |accs: &[Access]| -> bool {
                accs.iter().all(|a| match *a {
                    Access::Range {
                        space,
                        lo,
                        hi,
                        write,
                    } => {
                        if !write {
                            return true;
                        }
                        let Some(ranges) = spaces.get(space_index(space)) else {
                            return true;
                        };
                        if ranges.is_empty() {
                            return true;
                        }
                        // The first range ending past `lo`: overlaps if it starts before `hi`.
                        let i = ranges.partition_point(|&(_, end)| end <= lo);
                        ranges.get(i).is_none_or(|&(start, _)| start >= hi)
                    }
                    Access::Unknown => false,
                })
            };
            out.push(per.iter().map(|(&u, accs)| (u, free(accs))).collect());
        }
        out
    };
    let n = feet.len();
    let shares = par_shares(n, threads_for(n, OPS_A_THREAD), run_range);
    shares.into_iter().flatten().collect()
}
