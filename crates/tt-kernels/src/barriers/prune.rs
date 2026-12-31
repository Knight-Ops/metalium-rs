//! Taking the unneeded barriers out of a capture.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use tt_isa::dm::words;

use crate::trace::{op_name, Capture, OpRecord};

use super::{Analysis, Class, PRUNE_ALL, UNORDERED};

/// The barriers [`analyse`] found unneeded, as `keep` (one per op: is the barrier after it kept?
/// the last op's always is). With [`probe_prune_every_barrier`] on (a negative control), every
/// barrier but the last is dropped, needed or not.
///
/// [`analyse`]: super::analyse
/// [`probe_prune_every_barrier`]: super::probe_prune_every_barrier
pub(crate) fn keep_from(a: &Analysis) -> Vec<bool> {
    let all = PRUNE_ALL.load(std::sync::atomic::Ordering::Relaxed);
    let unordered = UNORDERED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let free = |k: usize| a.ops.get(k).is_some_and(|op| unordered.contains(&op.0));
    let n = a.ops.len();
    (0..n)
        .map(|k| {
            k + 1 == n || (!all && a.classes[k] != Class::Unneeded && !free(k) && !free(k + 1))
        })
        .collect()
}

/// What [`prune`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pruned {
    /// Ops before, and after merging the runs between kept barriers.
    pub ops: [usize; 2],
    /// Arrivals a replay adds, before and after.
    pub arrivals: [u32; 2],
    /// `BARRIER` entries removed from the streams.
    pub entries: usize,
}

/// Each op's arrivals: the units with an arrival in its range of their streams.
fn op_arrivals(c: &Capture) -> Result<Vec<Vec<usize>>, String> {
    let mut arrivals: Vec<Vec<usize>> = vec![Vec::new(); c.ops.len()];
    for (k, o) in c.ops.iter().enumerate() {
        for (u, r) in o.entries.iter().enumerate() {
            let stream = &c.units[u].stream;
            let found = r.clone().filter(|&i| is_arrival(&stream[i])).count();
            match found {
                0 => {}
                1 => arrivals[k].push(u),
                _ => return Err(format!("op {k}: unit {u} arrives twice")),
            }
        }
        if arrivals[k].is_empty() {
            return Err(format!("op {k}: no unit arrives"));
        }
    }
    Ok(arrivals)
}

/// A barrier its unit arrives at, not one it only waits for (word 4, [`op::BARRIER`]).
fn is_arrival(e: &[u32; 8]) -> bool {
    words::Barrier::of(e).is_some_and(tt_isa::dm::words::Barrier::arrives)
}

/// The running sums of `counts`: each barrier's cumulative target.
fn targets(counts: impl Iterator<Item = usize>) -> Vec<u32> {
    counts
        .scan(0u32, |sum, n| {
            *sum += n as u32;
            Some(*sum)
        })
        .collect()
}

/// The ops of a capture cut into runs, each ending at a kept barrier.
struct Runs<'a> {
    keep: &'a [bool],
    /// Each op's run.
    of: Vec<usize>,
    /// The cumulative target of each op's barrier, as the capture has it.
    op_targets: Vec<u32>,
    /// The cumulative target of each run's barrier.
    targets: Vec<u32>,
    /// Each unit's last op with an arrival, by `(unit, run)`.
    last: BTreeMap<(usize, usize), usize>,
}

impl<'a> Runs<'a> {
    fn of(c: &Capture, keep: &'a [bool]) -> Result<Self, String> {
        let arrivals = op_arrivals(c)?;
        let op_targets = targets(arrivals.iter().map(Vec::len));
        let sum = op_targets.last().copied().unwrap_or(0);
        if sum != c.barriers {
            return Err(format!(
                "{sum} arrivals in the streams, {} counted",
                c.barriers
            ));
        }
        let mut of = Vec::with_capacity(keep.len());
        let mut runs = 0usize;
        for &kept in keep {
            of.push(runs);
            runs += usize::from(kept);
        }
        let mut units: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); runs];
        let mut last = BTreeMap::new();
        for (k, a) in arrivals.iter().enumerate() {
            for &u in a {
                units[of[k]].insert(u);
                last.insert((u, of[k]), k);
            }
        }
        Ok(Runs {
            keep,
            of,
            op_targets,
            targets: targets(units.iter().map(BTreeSet::len)),
            last,
        })
    }

    fn len(&self) -> usize {
        self.targets.len()
    }

    /// The arrivals a replay adds.
    fn arrivals(&self) -> u32 {
        self.targets.last().copied().unwrap_or(0)
    }

    /// The op whose barrier has cumulative target `target` in the capture.
    fn op_at(&self, target: u32) -> Option<usize> {
        self.op_targets.binary_search(&target).ok()
    }

    /// The run of the last kept barrier at or before op `k`'s, if there is one.
    fn kept_by(&self, k: usize) -> Option<usize> {
        if self.keep[k] {
            Some(self.of[k])
        } else {
            self.of[k].checked_sub(1)
        }
    }
}

/// A barrier in a rewritten stream, at entry `at`: an arrival at run `run`'s, or a wait for the
/// runs up to it.
struct Mark {
    at: usize,
    run: usize,
    arrives: bool,
}

/// A unit's stream rewritten for its [`Runs`].
struct Rewritten {
    stream: Vec<[u32; 8]>,
    /// Where each entry of the captured stream went, and its end.
    map: Vec<usize>,
    /// The `BARRIER` entries taken out.
    removed: usize,
}

impl Rewritten {
    fn remap(&self, r: &Range<usize>) -> Range<usize> {
        self.map[r.start]..self.map[r.end]
    }

    /// Unit `u`'s stream with one arrival a run, after its last op in it, and its waits for kept
    /// barriers; and those barriers, in order. What each wait stands for is [`stand_for`]'s.
    fn of(c: &Capture, u: usize, runs: &Runs<'_>) -> Result<(Self, Vec<Mark>), String> {
        let stream = &c.units[u].stream;
        // The op each entry belongs to, to tell which an arrival is of.
        let mut owner: Vec<Option<usize>> = vec![None; stream.len()];
        for (k, o) in c.ops.iter().enumerate() {
            owner[o.entries[u].clone()].fill(Some(k));
        }
        let mut out = Rewritten {
            stream: Vec::with_capacity(stream.len()),
            map: Vec::with_capacity(stream.len() + 1),
            removed: 0,
        };
        let mut marks: Vec<Mark> = Vec::new();
        let mut i = 0;
        while i < stream.len() {
            let e = stream[i];
            let at = out.stream.len();
            let end = (i + tt_isa::dm::entry_span(e)).min(stream.len());
            out.map.extend(at..at + (end - i));
            let Some(mut barrier) = words::Barrier::of(&e) else {
                out.stream.extend_from_slice(&stream[i..end]);
                i = end;
                continue;
            };
            let (arrives, target) = (barrier.arrives(), barrier.target);
            let run = if arrives {
                let k = owner[i].ok_or_else(|| format!("unit {u}: an arrival outside every op"))?;
                if runs.op_targets[k] != target {
                    return Err(format!(
                        "unit {u}, op {k}: arrival target {target} is not {}",
                        runs.op_targets[k]
                    ));
                }
                let run = runs.of[k];
                (runs.last.get(&(u, run)) == Some(&k)).then_some(run)
            } else {
                let k = runs
                    .op_at(target)
                    .ok_or_else(|| format!("unit {u}: a wait for {target}, no op's target"))?;
                runs.kept_by(k)
            };
            match run {
                Some(run) => {
                    barrier.target = runs.targets[run];
                    out.stream.push(barrier.encode());
                    marks.push(Mark { at, run, arrives });
                }
                None => out.removed += 1,
            }
            i = end;
        }
        out.map.push(out.stream.len());
        Ok((out, marks))
    }

    /// Take out the entries at `drop`, barriers that stand for nothing.
    fn take_out(&mut self, drop: &BTreeSet<usize>) {
        if drop.is_empty() {
            return;
        }
        self.removed += drop.len();
        let mut shift = Vec::with_capacity(self.stream.len() + 1);
        let mut kept = Vec::with_capacity(self.stream.len());
        for (j, e) in self.stream.iter().enumerate() {
            shift.push(kept.len());
            if !drop.contains(&j) {
                kept.push(*e);
            }
        }
        shift.push(kept.len());
        for m in &mut self.map {
            *m = shift[*m];
        }
        self.stream = kept;
    }
}

/// Write into `stream` what each of unit `u`'s waits stands for, the runs since the unit's last
/// count. Returns the entries of those that stand for none, and the runs the unit counts. Refused
/// where a wait names a run the unit arrives at later, or its count is not at each run it arrives at.
fn stand_for(
    u: usize,
    marks: &[Mark],
    stream: &mut [[u32; 8]],
) -> Result<(BTreeSet<usize>, usize), String> {
    // Each mark's next arrival's run, found once from the end (a search forward from every
    // wait grew with the square of a unit's marks).
    let mut next_arrival: Vec<Option<usize>> = vec![None; marks.len()];
    let mut seen = None;
    for (next, mark) in next_arrival.iter_mut().zip(marks).rev() {
        *next = seen;
        if mark.arrives {
            seen = Some(mark.run);
        }
    }
    let mut accounted = 0usize;
    let mut idle = BTreeSet::new();
    for (mark, next) in marks.iter().zip(next_arrival) {
        let h = mark.run;
        if mark.arrives {
            if h < accounted {
                return Err(format!(
                    "unit {u}: arrives at run {h} after counting {accounted}"
                ));
            }
            if h != accounted {
                return Err(format!(
                    "unit {u}: arrives at run {h} with {accounted} counted, no wait between"
                ));
            }
        } else {
            if let Some(later) = next.filter(|&later| h >= later) {
                return Err(format!(
                    "unit {u}: waits for run {h} before arriving at run {later}"
                ));
            }
            if h < accounted {
                idle.insert(mark.at);
                continue;
            }
            words::Barrier::edit(&mut stream[mark.at], |b| {
                b.stands_for = (h + 1 - accounted) as u32;
            });
        }
        accounted = h + 1;
    }
    Ok((idle, accounted))
}

/// Drop the barriers `keep` does not keep from capture `c`'s streams (`docs/guide/traced-execution.md`).
/// The ops between two kept barriers become one op (a run): every unit that ran any of
/// them arrives once, after its last, at the run's barrier; its earlier arrivals in the run go. A
/// wait-only entry waits for the last kept barrier at or before the one it waited for (none: it
/// goes), and stands for the runs since the unit's last count; one that stands for none goes. The
/// cumulative targets, the trace's arrivals, the ops' stream ranges, the `PAIR_CALL` positions and
/// the lists read ahead follow. Nothing changes unless every check holds: each arrival's target is
/// its op's, each wait's names an op's, no wait waits for a run its unit has still to arrive at,
/// and every unit's count ends at the number of runs.
pub(crate) fn prune(c: &mut Capture, keep: &[bool]) -> Result<Pruned, String> {
    let n = c.ops.len();
    if n == 0 || keep.len() != n || !keep[n - 1] {
        return Err("no ops, or the last barrier not kept".into());
    }
    if c.ops.iter().any(|o| !o.barrier) {
        return Err("an op without a barrier".into());
    }
    let runs = Runs::of(c, keep)?;
    let mut units = Vec::with_capacity(c.units.len());
    for u in 0..c.units.len() {
        let (mut unit, marks) = Rewritten::of(c, u, &runs)?;
        let (idle, counted) = stand_for(u, &marks, &mut unit.stream)?;
        if !c.units[u].stream.is_empty() && counted != runs.len() {
            return Err(format!("unit {u}: counts {counted} runs of {}", runs.len()));
        }
        unit.take_out(&idle);
        units.push(unit);
    }
    // Every check held: rewrite.
    let out = Pruned {
        ops: [n, runs.len()],
        arrivals: [c.barriers, runs.arrivals()],
        entries: units.iter().map(|unit| unit.removed).sum(),
    };
    c.ops = merged_ops(&c.ops, &runs, &units);
    for (uc, unit) in c.units.iter_mut().zip(units) {
        for p in &mut uc.pair_calls {
            *p = unit.map[*p];
        }
        uc.stream = unit.stream;
        uc.barriers_accounted = runs.len() as u32;
    }
    c.barriers = runs.arrivals();
    c.barrier_ops = runs.len() as u32;
    Ok(out)
}

/// The capture's ops, one a run, their ranges and targets those of the rewritten `units`.
fn merged_ops(ops: &[OpRecord], runs: &Runs<'_>, units: &[Rewritten]) -> Vec<OpRecord> {
    let names = run_names(ops, runs);
    let mut merged: Vec<OpRecord> = Vec::with_capacity(runs.len());
    for (k, o) in ops.iter().enumerate() {
        let mut o = o.clone();
        for (r, unit) in o.entries.iter_mut().zip(units) {
            *r = unit.remap(r);
        }
        for (u, r) in &mut o.ahead {
            *r = units[*u].remap(r);
        }
        for (_, t) in &mut o.ahead_waits {
            if let Some(run) = runs.op_at(*t).and_then(|k| runs.kept_by(k)) {
                *t = runs.targets[run];
            }
        }
        let run = runs.of[k];
        match merged.get_mut(run) {
            Some(m) => {
                (m.label, m.what) = names[run];
                // The run keeps its first op's section; each op from another one is a crossing.
                m.sections_crossed += u32::from(o.section != ops[k - 1].section);
                absorb(m, o);
            }
            None => merged.push(o),
        }
    }
    merged
}

/// Each run's label and list name, joined once ("a + b + c"): joined an op at a time, each
/// step's string was interned and kept, growing with the square of a run's length.
fn run_names(ops: &[OpRecord], runs: &Runs<'_>) -> Vec<(&'static str, &'static str)> {
    let mut joined: Vec<(Vec<&'static str>, Vec<&'static str>)> =
        vec![Default::default(); runs.len()];
    for (o, &run) in ops.iter().zip(&runs.of) {
        joined[run].0.push(o.label);
        joined[run].1.push(o.what);
    }
    joined
        .into_iter()
        .map(|(labels, whats)| match labels.len() {
            1 => (labels[0], whats[0]),
            _ => (op_name(&labels.join(" + ")), op_name(&whats.join(" + "))),
        })
        .collect()
}

/// Add `o`, the next op of its run, to the run's record `m`.
fn absorb(m: &mut OpRecord, o: OpRecord) {
    m.sections_crossed += o.sections_crossed;
    for (r, s) in m.entries.iter_mut().zip(&o.entries) {
        if r.start >= r.end {
            *r = s.clone();
        } else if s.start < s.end {
            *r = r.start.min(s.start)..r.end.max(s.end);
        }
    }
    m.ahead.extend(o.ahead);
    m.ahead_waits.extend(o.ahead_waits);
    m.l1_top = m.l1_top.max(o.l1_top);
    m.l1_need = m.l1_need.max(o.l1_need);
    m.allocs = m.allocs.max(o.allocs);
    m.cost.add(&o.cost);
    m.programs.extend(o.programs);
    m.products.extend(o.products);
    for (u, [free, of]) in o.writes_unread {
        match m.writes_unread.iter_mut().find(|(v, _)| *v == u) {
            Some((_, c)) => {
                c[0] += free;
                c[1] += of;
            }
            None => m.writes_unread.push((u, [free, of])),
        }
    }
}
