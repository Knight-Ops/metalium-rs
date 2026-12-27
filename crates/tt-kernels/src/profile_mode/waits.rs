//! What RISCV B did in each op, on every unit, from sums it kept itself (`tt_isa::dm::b_totals`).
//!
//! Stamps time an entry from outside and run out of buffer; a data entry is not stamped at all in
//! the normal detail, so its time used to be "unexplained". B adds up where its cycles went and
//! leaves one row a barrier, so every op in a window is told: the window's first op, whose start no
//! stamp marks, and an op whose stamps outran the buffer.
//!
//! An op's time on a unit runs from the release of the barrier before it to its arrival at its own:
//! the sums, the stamped entries, and [`UnitWork::rest`], what neither holds.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use tt_device::trace::TraceEvent;
use tt_isa::dm::{b_totals as bt, op, trace_mode};

use super::{median, mover, Event, OpTime, ProfileReport, TraceSamples, UnitBarrier};

/// One row B wrote ([`bt::ROW_WORDS`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    /// The replay's barriers B had passed, and whether it only waited at this one.
    pub barrier: u32,
    pub sat_out: bool,
    /// The tile's clock (its low word) where the row began, the last barrier's entry done (its
    /// release, or under split barriers B's arrival there), and at this arrival.
    pub released: u32,
    pub arrived: u32,
    pub sums: [u32; bt::COUNT],
    /// Under split barriers, B's deferred wait for the last barrier ([`bt::WAITED`]), its clocks:
    /// in the row's span and none of its op's work. What the op ran before it was under the
    /// barrier.
    pub waited: Option<(u32, u32)>,
}

/// One unit's rows since the last read, and how many did not fit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnitRows {
    pub rows: Vec<Row>,
    pub lost: u32,
}

impl Row {
    /// The rows in `words`, as they lie after the table's header.
    pub fn parse(words: &[u32]) -> Vec<Row> {
        words
            .chunks_exact(bt::ROW_WORDS as usize)
            .map(|w| Row {
                barrier: w[0] & !bt::SAT_OUT,
                sat_out: w[0] & bt::SAT_OUT != 0,
                released: w[1],
                arrived: w[2],
                sums: std::array::from_fn(|k| w[3 + k]),
                waited: Some((w[bt::WAITED as usize], w[bt::WAITED as usize + 1]))
                    .filter(|&(from, to)| (from, to) != (0, 0)),
            })
            .collect()
    }

    /// From the row's start to its arrival, the deferred wait and all.
    fn busy(&self) -> u32 {
        self.arrived.wrapping_sub(self.released)
    }

    /// The deferred wait's cycles ([`Row::waited`]).
    fn wait(&self) -> u32 {
        self.waited.map_or(0, |(from, to)| to.wrapping_sub(from))
    }
}

/// What a stamped entry is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stamped {
    /// Waiting for the unit's compute cores.
    Compute,
    /// Handing them data, and waiting for a free slot to put it in.
    Slots,
    /// Waiting for the core that writes results back.
    Writer,
    /// Waiting for reads issued ahead of their op.
    Ahead,
    /// Launching, with any wait for the operands to land, and fetching and patching the trace.
    Control,
}

impl Stamped {
    const COUNT: usize = 5;

    fn of(op: u32, arg: u32) -> Self {
        match op | arg << 8 {
            trace_mode::WRITER_WAIT => Self::Writer,
            trace_mode::PREFETCH_WAIT => Self::Ahead,
            _ if matches!(op, op::KERNEL | op::KERNEL_WAIT) => Self::Compute,
            _ if op == op::CB => Self::Slots,
            _ => Self::Control,
        }
    }
}

/// One op's time on one unit in one replay, in tile cycles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnitWork {
    pub unit: u16,
    /// All the op's work on the unit: from the barrier before (its release, or under split
    /// barriers B's arrival there) to the arrival at the op's own, less B's deferred wait for the
    /// barrier before, which is that barrier's.
    pub busy: u64,
    /// Of `busy`, under split barriers: what the op ran before B's deferred wait, hidden behind
    /// the barrier before.
    pub hidden: u64,
    pub sums: [u64; bt::COUNT],
    /// In the entries the detail stamps, by [`Stamped`]; `None` if the unit's stamps were lost.
    pub stamped: Option<[u64; Stamped::COUNT]>,
    pub clocks: Clocks,
}

/// How far a row's two clocks stand from the stamps of the same barriers, of the same unit in the
/// same replay: what `busy` holds beyond the stamps' own time. `None` where there is no stamp, as
/// at the release before a window's first op.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Clocks {
    /// The row's start is read before the barrier's end is stamped (or the replay's begin).
    pub released_before: Option<u32>,
    /// The arrival is read after the barrier's begin is stamped.
    pub arrived_after: Option<u32>,
    /// Under split barriers, the deferred wait's two clocks are each read before its stamp:
    /// `[begin, end]`. Both `Some(0)` where the row has no wait.
    pub waited_before: [Option<u32>; 2],
}

impl Clocks {
    /// The stamps nearest `r`'s clocks on the side the firmware puts them; a stamp no nearer than
    /// the barrier's other end is another barrier's.
    fn of(events: &[TraceEvent], r: &Row) -> Self {
        let (mut released_before, mut arrived_after) = (None, None);
        let mut waited_before = match r.waited {
            Some(_) => [None, None],
            None => [Some(0), Some(0)],
        };
        let nearer = |best: &mut Option<u32>, d: u32| {
            if d < i32::MAX as u32 && best.is_none_or(|b| d < b) {
                *best = Some(d);
            }
        };
        for (event, t) in events.iter().filter_map(mover) {
            let t = t as u32;
            match event {
                Event::List { begin: true, .. }
                | Event::Entry {
                    begin: false,
                    op: op::BARRIER,
                    ..
                } => nearer(&mut released_before, t.wrapping_sub(r.released)),
                Event::Entry { begin, op, arg } if op | arg << 8 == tt_isa::dm::SPLIT_WAIT => {
                    if let Some((from, to)) = r.waited {
                        let (clock, i) = if begin { (from, 0) } else { (to, 1) };
                        nearer(&mut waited_before[i], t.wrapping_sub(clock));
                    }
                }
                Event::Entry {
                    begin: true,
                    op: op::BARRIER,
                    ..
                } => nearer(&mut arrived_after, r.arrived.wrapping_sub(t)),
                _ => {}
            }
        }
        // With its own release not stamped, the next one found is past the arrival.
        Clocks {
            released_before: released_before.filter(|&d| d < r.busy()),
            arrived_after: arrived_after.filter(|&d| d < r.busy()),
            waited_before: waited_before.map(|d| d.filter(|&d| d < r.busy())),
        }
    }

    /// How much longer the row says the unit worked than its stamps do: the row begins before
    /// the stamp it is found from and arrives after its own, and its deferred wait, ending
    /// earlier than its stamp does, is shorter by the difference.
    pub fn apart(&self) -> Option<u32> {
        let [from, to] = self.waited_before;
        (self.released_before? + self.arrived_after? + to?).checked_sub(from?)
    }
}

impl UnitWork {
    /// What neither the sums nor the stamps hold: plain entries decoded and issued, and the loop
    /// that runs them. Below zero, something was counted twice.
    pub fn rest(&self) -> Option<i64> {
        let sums: u64 = self.sums[..bt::CYCLES].iter().sum();
        Some(self.busy as i64 - sums as i64 - self.stamped?.iter().sum::<u64>() as i64)
    }
}

/// The cycles of `events` inside a stamped entry between the clocks `from` and `to`: entries within
/// entries once, as the outer one's, and barriers never.
///
/// The timestamper drops and repeats stamps written back to back, so an end closes only a begin of
/// its own kind, and a begin replaces an open one of its kind, whose end was lost (as the ops' own
/// classes are read). What a lost stamp leaves untold is in [`UnitWork::rest`].
///
/// An entry open at `from` counts from there. B's deferred wait (`SPLIT_WAIT`) is the barrier's,
/// as the barriers are, and leaves the entry it is made inside: a trace chunk's fetch releases a
/// pending barrier before it reads (the mover's `before_fetch`).
fn stamped(events: &[TraceEvent], from: u32, to: u32) -> [u64; Stamped::COUNT] {
    let span = to.wrapping_sub(from);
    let mut open: Vec<(u32, u32)> = Vec::new();
    let mut told: Vec<(u32, u32, Stamped)> = Vec::new();
    let (mut waits, mut wait): (Vec<(u32, u32)>, Option<u32>) = (Vec::new(), None);
    for (event, t) in events.iter().filter_map(mover) {
        let at = (t as u32).wrapping_sub(from);
        let Event::Entry { begin, op, arg } = event else {
            continue;
        };
        let kind = op | arg << 8;
        if kind == tt_isa::dm::SPLIT_WAIT && at <= span {
            match (begin, wait.take()) {
                (true, _) => wait = Some(at),
                (false, Some(since)) => waits.push((since, at)),
                (false, None) => {}
            }
        }
        if op == op::BARRIER || kind == tt_isa::dm::SPLIT_WAIT {
            continue;
        }
        if at > span {
            // Before `from` (within half the clock's range): a begin is open at `from`, an end
            // closes what it began there and tells nothing. After `to`: nothing.
            if (at as i32) < 0 {
                open.retain(|&(k, _)| k != kind);
                if begin {
                    open.push((kind, 0));
                }
            }
            continue;
        }
        let since = open
            .iter()
            .position(|&(k, _)| k == kind)
            .map(|i| open.swap_remove(i).1);
        match (begin, since) {
            (true, _) => open.push((kind, at)),
            (false, Some(since)) => told.push((since, at, Stamped::of(op, arg))),
            (false, None) => {}
        }
    }
    // The outer of two that begin together first.
    told.sort_by_key(|&(since, until, _)| (since, std::cmp::Reverse(until)));
    let mut sum = [0u64; Stamped::COUNT];
    let mut done = 0;
    for (since, until, kind) in told {
        let since = since.max(done);
        let inside: u32 = (waits.iter())
            .map(|&(a, b)| b.min(until).saturating_sub(a.max(since)))
            .sum();
        sum[kind as usize] += u64::from(until.saturating_sub(since).saturating_sub(inside));
        done = done.max(until);
    }
    sum
}

/// A unit's rows as its ops' work: row by row, the barrier it counted is `seq`'s at the same count.
/// Rows of barriers it sat out are no op of its own. `None` if a row is of no barrier in `seq`.
pub fn unit_work(
    unit: u16,
    rows: &[Row],
    seq: &[UnitBarrier],
    events: Option<&[TraceEvent]>,
) -> Option<Vec<(usize, UnitWork)>> {
    let mut at = BTreeMap::new();
    let mut count = 0u32;
    for b in seq {
        at.insert(count, b.arrival_of);
        count += b.counts;
    }
    let mut out = Vec::new();
    for r in rows {
        match (at.get(&r.barrier)?, r.sat_out) {
            (Some(op), false) => out.push((
                *op as usize,
                UnitWork {
                    unit,
                    busy: u64::from(r.busy() - r.wait()),
                    hidden: r
                        .waited
                        .map_or(0, |(from, _)| from.wrapping_sub(r.released).into()),
                    sums: r.sums.map(u64::from),
                    stamped: events.map(|e| stamped(e, r.released, r.arrived)),
                    clocks: events.map_or(Clocks::default(), |e| Clocks::of(e, r)),
                },
            )),
            (None, true) => {}
            _ => return None,
        }
    }
    Some(out)
}

/// What an op's replays told: the unit that worked longest, replay by replay, and the mean unit.
#[derive(Clone, Debug, Default)]
pub struct OpWork {
    pub slowest: Vec<UnitWork>,
    /// Summed over units and replays, and how many.
    pub sum: UnitWork,
    pub units: u64,
    /// The unit and replay whose clocks stood furthest from its stamps ([`Clocks::apart`]).
    pub furthest: Option<UnitWork>,
    /// Unit 0's, replay by replay: whose stamps the ops' own times are read from
    /// ([`TraceSamples::cross_check`]).
    pub unit0: Vec<UnitWork>,
}

/// The stamps as this module reads them against how the ops' own times do, on unit 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrossCheck {
    /// Ops' replays that both read.
    pub compared: usize,
    pub differ: usize,
    /// The op furthest apart, and by how many cycles in all its classes.
    pub worst: Option<(usize, u64)>,
}

/// One replay's stamps on every unit, and the rows of sums beside them, as they were read: the
/// window of a trace with the most stamps, kept so that a fault in reading them can be put right
/// without the card.
#[derive(Clone, Debug, Default)]
pub struct RawWindow {
    pub lo: u32,
    pub hi: u32,
    pub units: Vec<Vec<TraceEvent>>,
    pub rows: Vec<UnitRows>,
}

impl RawWindow {
    fn stamps(&self) -> usize {
        self.units.iter().map(Vec::len).sum()
    }
}

impl OpWork {
    fn add(&mut self, replay: &[UnitWork]) {
        self.slowest
            .extend(replay.iter().max_by_key(|w| w.busy).copied());
        for w in replay {
            if w.unit == 0 {
                self.unit0.push(*w);
            }
            self.sum.busy += w.busy;
            for (s, v) in self.sum.sums.iter_mut().zip(w.sums) {
                *s += v;
            }
            self.units += 1;
            if w.clocks.apart() > self.furthest.and_then(|f| f.clocks.apart()) {
                self.furthest = Some(*w);
            }
        }
    }

    /// The slowest unit of the replay in the middle: its parts belong to one another, as medians
    /// taken part by part would not.
    pub fn middle(&self) -> Option<UnitWork> {
        let mut v = self.slowest.clone();
        v.sort_by_key(|w| w.busy);
        v.get(v.len() / 2).copied()
    }
}

/// What ops that do the same spent launching ([`TraceSamples::launching`]), and which of them are
/// unlike the rest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Twins {
    /// Over every op and replay: the least, 10%, the median, 90% and the most.
    pub at: [u64; 5],
    /// Ops beyond the 90% (or the 10%) point in every one of their replays.
    pub unlike: Vec<usize>,
}

impl Twins {
    /// Of each op's replays. With `n` replays an op that is like its twins has all of them beyond
    /// one of the two points with a chance of 0.1^n.
    pub fn of(launching: &[(usize, Vec<u64>)]) -> Option<Self> {
        let mut all: Vec<u64> = launching.iter().flat_map(|(_, v)| v.clone()).collect();
        all.sort_unstable();
        let last = all.len().checked_sub(1)?;
        let at = [0, 10, 50, 90, 100].map(|q| all[last * q / 100]);
        let unlike = launching
            .iter()
            .filter(|(_, v)| v.iter().all(|&c| c > at[3]) || v.iter().all(|&c| c < at[1]))
            .map(|&(k, _)| k)
            .collect();
        Some(Twins { at, unlike })
    }
}

impl TraceSamples {
    /// The cycles unit 0 spent launching in op `k`, for each replay that stamped it whole: what
    /// the stamps hold as [`Stamped::Control`], less the fetches of the trace, which the other
    /// reader tells apart in the same replay (known by the op's work to the cycle). Every op of a
    /// trace fetches its own reader chunk, and some a piece of the stream besides.
    pub fn launching(&self, k: usize) -> Vec<u64> {
        let told = |u: &UnitWork| {
            let (apart, s) = (u.clocks.apart()?, u.stamped?);
            let work = u.busy - u64::from(apart);
            let mut fetched = self.samples[k]
                .iter()
                .filter(|o| owned(o) == work)
                .map(|o| o.fetch + o.read_ahead + o.patch);
            let first = fetched.next()?;
            // Two replays of the same work that fetched for longer and shorter tell neither.
            fetched
                .all(|f| f == first)
                .then(|| s[Stamped::Control as usize].checked_sub(first))?
        };
        self.waits[k].unit0.iter().filter_map(told).collect()
    }

    /// Each op's whole time, the median over the replays that stamped it.
    fn op_spans(&self) -> Vec<Option<u64>> {
        self.samples
            .iter()
            .map(|s| (!s.is_empty()).then(|| median(s.iter().map(|o| o.span).collect())))
            .collect()
    }

    /// Keep a replay's stamps if they are the most of one window so far.
    pub(super) fn keep_raw(
        &mut self,
        lo: u32,
        hi: u32,
        units: &[Vec<TraceEvent>],
        rows: &[UnitRows],
    ) {
        if units.iter().map(Vec::len).sum::<usize>() > self.raw.stamps() {
            self.raw = RawWindow {
                lo,
                hi,
                units: units.to_vec(),
                rows: rows.to_vec(),
            };
        }
    }

    /// Unit 0's stamped parts against the ops' own classes, which another reader makes of the same
    /// stamps: in a replay both told, known by the work to the cycle, each class is the same.
    pub fn cross_check(&self) -> CrossCheck {
        let mut out = CrossCheck::default();
        for (k, (w, samples)) in self.waits.iter().zip(&self.samples).enumerate() {
            for u in &w.unit0 {
                let (Some(apart), Some(s)) = (u.clocks.apart(), u.stamped) else {
                    continue;
                };
                let part = |p: Stamped| s[p as usize];
                let least = samples
                    .iter()
                    .filter(|o| owned(o) == u.busy - u64::from(apart))
                    .map(|o| {
                        // A `KERNEL` entry posts and waits: it is in `launch` there.
                        let rest = o.kernels
                            + o.launch
                            + o.poke
                            + o.pair_start
                            + o.patch
                            + o.fetch
                            + o.read_ahead;
                        part(Stamped::Slots).abs_diff(o.cb)
                            + part(Stamped::Writer).abs_diff(o.writer)
                            + part(Stamped::Ahead).abs_diff(o.prefetch)
                            + (part(Stamped::Compute) + part(Stamped::Control)).abs_diff(rest)
                    })
                    .min();
                let Some(d) = least else { continue };
                out.compared += 1;
                out.differ += usize::from(d > 0);
                if d > out.worst.map_or(0, |(_, w)| w) {
                    out.worst = Some((k, d));
                }
            }
        }
        out
    }

    /// One replay's rows, by unit.
    pub(super) fn see_rows(
        &mut self,
        rows: &[UnitRows],
        units: &[Vec<TraceEvent>],
        overflow: &[u16],
    ) {
        let mut ops: BTreeMap<usize, Vec<UnitWork>> = BTreeMap::new();
        for (u, r) in rows.iter().enumerate() {
            self.rows_lost += u64::from(r.lost);
            let Some(seq) = self.unit_barriers.get(u).filter(|s| !s.is_empty()) else {
                continue;
            };
            let events = units
                .get(u)
                .filter(|_| !overflow.contains(&(u as u16)))
                .map(Vec::as_slice);
            match unit_work(u as u16, &r.rows, seq, events) {
                Some(work) => {
                    for (k, w) in work {
                        ops.entry(k).or_default().push(w);
                    }
                }
                None => self.rows_unmatched += 1,
            }
        }
        for (k, replay) in ops {
            if let Some(w) = self.waits.get_mut(k) {
                w.add(&replay);
            }
        }
    }
}

/// The stamped columns, as [`PARTS`].
const STAMPED: [(&str, &str, Stamped); Stamped::COUNT] = [
    ("compute", "waiting for the compute cores", Stamped::Compute),
    (
        "slots",
        "handing them data, and waiting for a free slot",
        Stamped::Slots,
    ),
    (
        "writer",
        "waiting for the core that writes results back",
        Stamped::Writer,
    ),
    ("ahead", "waiting for reads issued ahead", Stamped::Ahead),
    (
        "control",
        "launching, with any wait for the operands to land, and fetching the trace",
        Stamped::Control,
    ),
];

/// The columns in their order, with what each is called in the summary.
const PARTS: [(&str, &str, bt::What); bt::CYCLES] = [
    ("land", "waiting for its reads to land", bt::What::Land),
    ("room", "waiting for room for more reads", bt::What::Room),
    (
        "credits",
        "credits to and from other tiles",
        bt::What::Credits,
    ),
    ("copy", "copying words in L1", bt::What::Copy),
    (
        "rearrange",
        "rearranging tiles value by value",
        bt::What::Rearrange,
    ),
    ("loops", "fills, picks and tilizing", bt::What::Loops),
    (
        "register",
        "finding the NoC's command register busy",
        bt::What::Register,
    ),
    (
        "packed",
        "waiting for a result slot: the compute cores have not packed it yet",
        bt::What::Packed,
    ),
    (
        "written",
        "waiting for a result slot: it is not written back yet",
        bt::What::Written,
    ),
    (
        "gather",
        "gather records: read from the list, expanded, their requests made and issued",
        bt::What::Gather,
    ),
    (
        "select",
        "row-select records: read from the list, expanded, their requests made and issued",
        bt::What::Select,
    ),
    (
        "indexed",
        "indexed gather records: read from the list, expanded, their requests made and issued",
        bt::What::Indexed,
    ),
    (
        "records",
        "other records: read from the list, expanded, their requests made and issued",
        bt::What::Records,
    ),
    (
        "reads",
        "GDDR reads of their own: read from the list, checked, made and issued",
        bt::What::Reads,
    ),
    (
        "l1",
        "L1 moves of their own: read from the list, checked and issued",
        bt::What::L1,
    ),
    (
        "copies",
        "copies, fills, picks and tilizing: read from the list and checked, their loops not",
        bt::What::Copies,
    ),
    (
        "singles",
        "other entries of their own (credits, releases): read from the list and run, their waits not",
        bt::What::Singles,
    ),
];

/// The sums that hold entries' own time (`bt::ENTRIES` to `bt::CYCLES`).
pub(super) const ENTRY_SUMS: [bt::What; super::TIMED] = [
    bt::What::Gather,
    bt::What::Select,
    bt::What::Indexed,
    bt::What::Records,
    bt::What::Reads,
    bt::What::L1,
    bt::What::Copies,
    bt::What::Singles,
];

/// Ops' parts added up, in cycles.
#[derive(Clone, Debug, Default)]
struct Parts {
    ops: usize,
    span: i64,
    busy: i64,
    sums: [i64; bt::COUNT],
    stamped: [i64; Stamped::COUNT],
    rest: i64,
    /// What the sums leave of ops whose stamps were lost.
    blind: i64,
    /// Of `busy`, under split barriers: run before B's deferred wait ([`UnitWork::hidden`]).
    hidden: i64,
}

impl Parts {
    fn add(&mut self, w: &UnitWork, span: u64) {
        self.ops += 1;
        self.span += span as i64;
        self.busy += w.busy as i64;
        self.hidden += w.hidden as i64;
        for (s, v) in self.sums.iter_mut().zip(w.sums) {
            *s += v as i64;
        }
        match (w.stamped, w.rest()) {
            (Some(stamped), Some(rest)) => {
                for (s, v) in self.stamped.iter_mut().zip(stamped) {
                    *s += v as i64;
                }
                self.rest += rest;
            }
            _ => self.blind += w.busy as i64 - w.sums[..bt::CYCLES].iter().sum::<u64>() as i64,
        }
    }

    fn sum(&self, parts: &[bt::What]) -> i64 {
        parts.iter().map(|&p| self.sums[p as usize]).sum()
    }

    /// From the slowest unit's arrival to the next op's start.
    fn after(&self) -> i64 {
        self.span - self.busy
    }
}

impl ProfileReport {
    pub fn has_waits(&self) -> bool {
        self.traces
            .values()
            .any(|t| t.waits.iter().any(|w| w.units > 0))
    }

    /// Every traced op's time on the unit that worked longest, and on the mean unit, in
    /// microseconds. `compute_us` to `rest_us` are empty where the unit's stamps were lost. `span_us` is the
    /// op's whole time, to the next op's start.
    pub fn waits_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from("source\tindex\tsection\tlabel\twhat\treplays\tunit\tbusy_us");
        for (p, ..) in PARTS {
            let _ = write!(out, "\t{p}_us");
        }
        for (p, ..) in STAMPED {
            let _ = write!(out, "\t{p}_us");
        }
        out.push_str("\trest_us\tcopied_words\tspan_us\thidden_us\tmean_busy_us");
        for (p, ..) in PARTS {
            let _ = write!(out, "\tmean_{p}_us");
        }
        // The unit's requests, from the trace (`mover::Requests`).
        out.push_str(
            "\treads_to_64\treads_to_1024\treads_to_tile\treads_larger\tplain_reads\tl1_moves\
             \tcopies\tcredits",
        );
        out.push('\n');
        for (&id, t) in &self.traces {
            let source = name(id);
            let spans = t.op_spans();
            for (i, (o, w)) in t.ops.iter().zip(&t.waits).enumerate() {
                let Some(m) = w.middle() else { continue };
                let _ = write!(
                    out,
                    "{source}\t{i}\t{}\t{}\t{}\t{}\t{}\t{:.3}",
                    o.section,
                    o.label,
                    o.what,
                    w.slowest.len(),
                    m.unit,
                    self.us(m.busy)
                );
                for (.., p) in PARTS {
                    let _ = write!(out, "\t{:.3}", self.us(m.sums[p as usize]));
                }
                match (m.stamped, m.rest()) {
                    (Some(s), Some(r)) => {
                        for v in s {
                            let _ = write!(out, "\t{:.3}", self.us(v));
                        }
                        let _ = write!(out, "\t{:.3}", r as f64 * self.us(1));
                    }
                    _ => out.push_str(&"\t".repeat(Stamped::COUNT + 1)),
                }
                let _ = write!(
                    out,
                    "\t{}\t{:.3}\t{:.3}",
                    m.sums[bt::What::Words as usize],
                    self.us(spans[i].unwrap_or(0)),
                    self.us(m.hidden)
                );
                let mean = |v: u64| self.us(v) / w.units as f64;
                let _ = write!(out, "\t{:.3}", mean(w.sum.busy));
                for (.., p) in PARTS {
                    let _ = write!(out, "\t{:.3}", mean(w.sum.sums[p as usize]));
                }
                match mover::Requests::on(o, m.unit) {
                    Some(r) => {
                        for v in r.sizes {
                            let _ = write!(out, "\t{v}");
                        }
                        let plain: u64 = r.plain.iter().sum();
                        let _ = write!(out, "\t{plain}\t{}\t{}\t{}", r.l1, r.copies, r.credits);
                    }
                    None => out.push_str(&"\t".repeat(8)),
                }
                out.push('\n');
            }
        }
        out
    }

    /// What the mover was doing over each trace's ops, on the unit that worked longest in each: one
    /// table that adds up to the ops' whole time, then the classes of ops that took the most.
    pub fn waits_summary(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::new();
        for (&id, t) in &self.traces {
            let spans = t.op_spans();
            let mut all = Parts::default();
            let mut classes: BTreeMap<(&str, &str), Parts> = BTreeMap::new();
            let (mut twice, mut untimed) = (0usize, 0usize);
            for (k, w) in t.waits.iter().enumerate() {
                let Some(m) = w.middle() else { continue };
                // No replay stamped it, but the rows need no stamp: its slowest unit's time.
                untimed += usize::from(spans[k].is_none());
                let span = spans[k].unwrap_or(m.busy);
                twice += usize::from(m.rest().is_some_and(|r| r < 0));
                all.add(&m, span);
                classes
                    .entry((t.ops[k].label, t.ops[k].what))
                    .or_default()
                    .add(&m, span);
            }
            if all.ops == 0 {
                continue;
            }
            let ms = |v: i64| v as f64 * self.us(1) / 1e3;
            let _ = writeln!(
                out,
                "\nWhat the data mover is doing while an op runs ({}, {} of {} ops): in each op, on \
                 the unit that worked longest, from sums the mover kept itself (`waits.tsv`).\n\n\
                 | | ms a replay | share |\n|---|--:|--:|",
                name(id),
                all.ops,
                t.ops.len()
            );
            let mut line = |what: &str, v: i64| {
                let share = 100.0 * v as f64 / all.span.max(1) as f64;
                let _ = writeln!(out, "| {what} | {:.2} | {share:.1}% |", ms(v));
            };
            for (_, what, p) in PARTS {
                line(what, all.sums[p as usize]);
            }
            for (_, what, p) in STAMPED {
                line(what, all.stamped[p as usize]);
            }
            line(
                "in no sum and no stamp: stepping past the stamped entries, and adding up the sums",
                all.rest,
            );
            if all.blind != 0 {
                line("not told apart: the stamps were lost", all.blind);
            }
            line("after the slowest unit was done: the barrier", all.after());
            line("**the ops' whole time**", all.span);
            if all.hidden != 0 {
                let _ = writeln!(
                    out,
                    "\nOf the mover's work, {:.2} ms a replay ({:.1}%) ran under the barrier \
                     before its op, before B waited for it: hidden behind it by split barriers \
                     (`hidden_us` in `waits.tsv`).",
                    ms(all.hidden),
                    100.0 * all.hidden as f64 / all.busy.max(1) as f64
                );
            }
            let mut v: Vec<_> = classes.into_iter().collect();
            v.sort_by_key(|(_, p)| std::cmp::Reverse(p.span));
            out.push_str(
                "\nThe classes of ops that took the most, in ms a replay:\n\n\
                 | ops | how many | whole time | waiting for memory | command register busy | other \
                 units | copying and rearranging | issuing moves | compute | launch and writer | \
                 barrier | not told |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|\n",
            );
            for ((label, what), p) in v.into_iter().take(10) {
                let _ = writeln!(
                    out,
                    "| {label} ({what}) | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
                    p.ops,
                    ms(p.span),
                    ms(p.sum(&[bt::What::Land, bt::What::Room]) + p.stamped[Stamped::Ahead as usize]),
                    ms(p.sum(&[bt::What::Register])),
                    ms(p.sum(&[bt::What::Credits])),
                    ms(p.sum(&[bt::What::Copy, bt::What::Rearrange, bt::What::Loops])),
                    ms(p.sum(&ENTRY_SUMS) + p.rest),
                    ms(p.sum(&[bt::What::Packed])
                        + p.stamped[Stamped::Compute as usize]
                        + p.stamped[Stamped::Slots as usize]),
                    ms(p.sum(&[bt::What::Written])
                        + p.stamped[Stamped::Writer as usize]
                        + p.stamped[Stamped::Control as usize]),
                    ms(p.after()),
                    ms(p.blind),
                );
            }
            self.requests_table(&mut out, t);
            let check = t.cross_check();
            let _ = writeln!(
                out,
                "\nThe stamps read twice, by two readers: {} times an op ran on unit 0, {} of them \
                 read differently{}.",
                check.compared,
                check.differ,
                check.worst.map_or(String::new(), |(k, d)| format!(
                    " (the furthest, op {k}, by {:.2} us)",
                    self.us(d)
                ))
            );
            for (n, what) in [
                (
                    untimed as u64,
                    "ops have no stamps, which did not fit one buffer: their time is their slowest \
                     unit's, by the sums",
                ),
                (
                    t.rows_lost,
                    "rows did not fit the table: their ops are missing above",
                ),
                (
                    u64::from(t.rows_unmatched),
                    "units' replays had a row of no known barrier: left out",
                ),
                (
                    twice as u64,
                    "ops have more time in parts than in all: something is counted twice",
                ),
            ] {
                if n > 0 {
                    let _ = writeln!(out, "\n**{n} {what}.**");
                }
            }
        }
        out
    }

    /// The stamps each trace keeps ([`RawWindow`]): `stamp` lines hold a unit's event (its token and
    /// its clock), `row` lines a row of sums.
    pub fn raw_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from("source\tlo\thi\tunit\tkind\ttoken or barrier\tcycles\tsums\n");
        for (&id, t) in &self.traces {
            let head = format!("{}\t{}\t{}", name(id), t.raw.lo, t.raw.hi);
            for (u, events) in t.raw.units.iter().enumerate() {
                for e in events {
                    let _ = writeln!(out, "{head}\t{u}\tstamp\t{:#x}\t{}\t", e.token, e.cycles);
                }
            }
            for (u, rows) in t.raw.rows.iter().enumerate() {
                for r in &rows.rows {
                    let _ = writeln!(
                        out,
                        "{head}\t{u}\trow\t{}{}\t{} {}\t{:?}",
                        r.barrier,
                        if r.sat_out { " sat out" } else { "" },
                        r.released,
                        r.arrived,
                        r.sums
                    );
                }
            }
        }
        out
    }

    /// Ops whose parts exceed their time, over every trace and replay.
    pub fn waits_counted_twice(&self) -> usize {
        self.traces
            .values()
            .flat_map(|t| &t.waits)
            .flat_map(|w| &w.slowest)
            .filter(|w| w.rest().is_some_and(|r| r < 0))
            .count()
    }
}

/// An op's work on unit 0, as its sums row holds it: the span less the barrier. Under split
/// barriers what it ran under the previous op's barrier is its own, and B's deferred wait for
/// that barrier already the previous op's ([`OpTime::deferred`]).
fn owned(o: &OpTime) -> u64 {
    o.span.saturating_sub(o.barrier)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile_mode::Detail;
    use tt_isa::mailbox::trace as ev;

    fn arrive(k: u32) -> UnitBarrier {
        UnitBarrier {
            arrival_of: Some(k),
            counts: 1,
        }
    }

    fn row(barrier: u32, released: u32, arrived: u32, copy: u32) -> Row {
        let mut sums = [0; bt::COUNT];
        sums[bt::What::Copy as usize] = copy;
        Row {
            barrier,
            sat_out: false,
            released,
            arrived,
            sums,
            waited: None,
        }
    }

    fn entry(event: u32, op: u32, t: u64) -> TraceEvent {
        super::super::tests::e(event, op, t)
    }

    /// A chain of 40 ops that do the same, on unit 0, in 8 replays, as both readers take it. In op
    /// `odd` the stamps go through `fault`.
    fn chain(odd: usize, fault: fn(&mut Vec<(u32, u32, u64)>)) -> TraceSamples {
        use ev::{ENTRY_BEGIN as BEGIN, ENTRY_END as END};
        const OPS: usize = 40;
        let seq: Vec<_> = (0..OPS as u32).map(arrive).collect();
        let mut t = TraceSamples {
            samples: vec![Vec::new(); OPS],
            waits: vec![OpWork::default(); OPS],
            ..Default::default()
        };
        for replay in 0..8 {
            let mut now = 1000u64;
            let (mut events, mut rows) = (vec![entry(ev::LIST_BEGIN, 0, now)], Vec::new());
            for k in 0..OPS {
                let from = now;
                let late = ((k * 7 + replay * 13) % 40) as u64;
                // Every op fetches its chunk, one in ten a piece of the stream too.
                let fetch = 300 + 11 * late + if k % 10 == 3 { 900 } else { 0 };
                let mut op = Vec::new();
                for (kind, gap, takes) in [
                    (trace_mode::FETCH, 20, fetch),
                    (op::LAUNCH, 30, 400 + late),
                    (op::KERNEL_WAIT, 50, 1100 + 3 * late),
                ] {
                    op.push((BEGIN, kind, now + gap));
                    now += gap + takes;
                    op.push((END, kind, now));
                }
                if k == odd {
                    fault(&mut op);
                }
                now += 25;
                op.push((BEGIN, op::BARRIER, now));
                rows.push(row(k as u32, from as u32 - 5, now as u32 + 7, 0));
                now += 90;
                op.push((END, op::BARRIER, now));
                events.extend(op.into_iter().map(|(v, o, at)| entry(v, o, at)));
            }
            events.push(entry(ev::LIST_END, 0, now + 10));
            for (k, o) in super::super::attribute_replay(&events, 0, Detail::Ops)
                .into_iter()
                .enumerate()
            {
                t.samples[k].push(o);
            }
            for (k, w) in unit_work(0, &rows, &seq, Some(&events)).unwrap() {
                t.waits[k].add(&[w]);
            }
        }
        t
    }

    /// The comparison of ops that do the same has every op to compare, though each fetches a piece
    /// of the trace, and finds the one whose launch lost a stamp for good.
    #[test]
    fn an_op_that_lost_a_stamp_is_unlike_its_twins() {
        let twins = |t: &TraceSamples| {
            let launching: Vec<_> = (2..38).map(|k| (k, t.launching(k))).collect();
            assert!(launching.iter().all(|(_, v)| v.len() == 8), "{launching:?}");
            Twins::of(&launching).unwrap()
        };
        let sound = chain(usize::MAX, |_| {});
        assert!(sound.samples[2..38].iter().flatten().all(|o| o.fetch > 0));
        assert_eq!(twins(&sound).unlike, []);
        assert_eq!((twins(&sound).at[0], twins(&sound).at[4]), (400, 439));
        assert_eq!(sound.cross_check().differ, 0);
        // Either stamp of the launch lost: its time is in no part.
        for fault in [
            (|e| _ = e.remove(2)) as fn(&mut Vec<(u32, u32, u64)>),
            |e| _ = e.remove(3),
        ] {
            assert_eq!(twins(&chain(17, fault)).unlike, [17]);
        }
        // Its end lost and the next entry's taken for it: the wait for the cores is in the launch.
        let runs_on = |e: &mut Vec<(u32, u32, u64)>| {
            e.remove(3);
            e.remove(3);
            e[3].1 = op::LAUNCH;
        };
        assert_eq!(twins(&chain(17, runs_on)).unlike, [17]);
        assert_eq!(Twins::of(&[]), None);
    }

    /// The summary says what ran hidden behind a barrier when rows hold some, and nothing of it
    /// when none do.
    #[test]
    fn the_summary_tells_what_ran_hidden_behind_a_barrier() {
        let op = |hidden| {
            let w = UnitWork {
                busy: 1000,
                hidden,
                ..UnitWork::default()
            };
            OpWork {
                slowest: vec![w],
                sum: w,
                units: 1,
                ..OpWork::default()
            }
        };
        let report = |hidden| {
            let t = TraceSamples {
                ops: vec![crate::profile_mode::OpInfo::default()],
                waits: vec![op(hidden)],
                samples: vec![Vec::new()],
                ..TraceSamples::default()
            };
            let p = ProfileReport {
                traces: [(1, t)].into(),
                ..ProfileReport::default()
            };
            p.waits_summary(&|id| id.to_string())
        };
        assert!(
            report(250).contains("(25.0%) ran under the barrier"),
            "{}",
            report(250)
        );
        assert!(!report(0).contains("ran under the barrier"));
    }

    #[test]
    fn a_row_is_read_back_as_written() {
        let mut words = vec![5 | bt::SAT_OUT, 100, 250];
        words.extend((0..bt::COUNT as u32).map(|k| 10 + k));
        words.extend([120, 170]);
        let rows = Row::parse(&words);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].waited, rows[0].wait()), (Some((120, 170)), 50));
        // No deferred wait: both clocks 0.
        let n = words.len();
        words[n - 2..].fill(0);
        assert_eq!(Row::parse(&words)[0].waited, None);
        assert_eq!(
            (rows[0].barrier, rows[0].sat_out, rows[0].busy()),
            (5, true, 150)
        );
        assert_eq!(
            rows[0].sums[bt::What::Words as usize],
            10 + bt::What::Words as u32
        );
        // Half a row is none.
        assert!(Row::parse(&words[..5]).is_empty());
    }

    #[test]
    fn a_windows_first_op_is_told_and_its_parts_sum_to_its_time() {
        // The unit runs op 3, sits out two, then runs op 6; the window opens on op 3.
        let seq = [
            UnitBarrier {
                arrival_of: None,
                counts: 3,
            },
            arrive(3),
            UnitBarrier {
                arrival_of: None,
                counts: 2,
            },
            arrive(6),
        ];
        // The clock's low word wraps inside op 3.
        let from = u32::MAX - 49;
        let rows = [
            row(3, from, 150, 40),
            Row {
                sat_out: true,
                ..row(4, 160, 170, 0)
            },
            row(6, 300, 400, 30),
        ];
        let base = 1u64 << 32;
        let events = [
            entry(ev::ENTRY_BEGIN, op::LAUNCH, base + 10),
            // An entry within an entry counts once.
            entry(ev::ENTRY_BEGIN, op::CB, base + 20),
            entry(ev::ENTRY_END, op::CB, base + 30),
            entry(ev::ENTRY_END, op::LAUNCH, base + 60),
            entry(ev::ENTRY_BEGIN, op::BARRIER, base + 150),
            entry(ev::ENTRY_END, op::BARRIER, base + 290),
        ];
        let work = unit_work(7, &rows, &seq, Some(&events)).unwrap();
        assert_eq!(work.iter().map(|w| w.0).collect::<Vec<_>>(), [3, 6]);
        let first = work[0].1;
        assert_eq!((first.busy, first.rest()), (200, Some(110)));
        let mut stamps = [0; Stamped::COUNT];
        stamps[Stamped::Control as usize] = 50;
        assert_eq!(first.stamped, Some(stamps));
        // The window's first op: its release has no stamp, its arrival does.
        let clocks = |released_before, arrived_after| Clocks {
            released_before,
            arrived_after,
            waited_before: [Some(0), Some(0)],
        };
        assert_eq!(first.clocks, clocks(None, Some(0)));
        assert_eq!(first.clocks.apart(), None);
        assert_eq!(work[1].1.rest(), Some(70));
        // Stamps lost: the sums still stand, and the rest is not made up.
        let blind = unit_work(7, &rows, &seq, None).unwrap()[0].1;
        assert_eq!((blind.busy, blind.rest()), (200, None));
        // A row of a barrier the unit does not have is refused.
        assert_eq!(unit_work(7, &[row(5, 0, 1, 0)], &seq, None), None);
        // So is an arrival where the unit sat out.
        assert_eq!(unit_work(7, &[row(4, 0, 1, 0)], &seq, None), None);
    }

    #[test]
    fn a_deferred_wait_made_inside_an_entry_is_not_the_entrys() {
        // A fetch, 146..180, with B's deferred wait inside it, 150..170.
        let fetch = tt_isa::dm::trace_mode::FETCH;
        let wait = tt_isa::dm::SPLIT_WAIT;
        let events = |wait_at: u64| {
            [
                entry(ev::ENTRY_BEGIN, op::BARRIER, 100),
                entry(ev::ENTRY_END, op::BARRIER, 105),
                entry(ev::ENTRY_BEGIN, fetch, 146),
                entry(ev::ENTRY_BEGIN, wait, wait_at),
                entry(ev::ENTRY_END, wait, wait_at + 20),
                entry(ev::ENTRY_END, fetch, 180),
                entry(ev::ENTRY_BEGIN, op::LAUNCH, 185),
                entry(ev::ENTRY_END, op::LAUNCH, 190),
            ]
        };
        let s = stamped(&events(150), 104, 200);
        // The fetch less the wait, and the launch: the wait is the barrier's.
        assert_eq!(s.iter().sum::<u64>(), 34 - 20 + 5);
        // Both are the unit's control (a fetch is launching's, less the trace's fetches).
        assert_eq!(s[Stamped::Control as usize], 34 - 20 + 5);
        // Negative controls: a wait made outside the fetch takes nothing from it, and an entry
        // open at `from` counts from there.
        assert_eq!(stamped(&events(120), 104, 200).iter().sum::<u64>(), 34 + 5);
        assert_eq!(stamped(&events(150), 171, 200).iter().sum::<u64>(), 9 + 5);
    }

    #[test]
    fn a_split_rows_deferred_wait_is_found_from_its_stamps() {
        // Op 1's barrier arrives and its entry ends at once; B waits for the release in op 2's
        // span (`SPLIT_WAIT`, stamped 150..210). The row of op 2 runs from 104, read before op
        // 1's barrier entry ends, to 300, read after op 2's begins, and holds the wait's clocks,
        // each read before its stamp.
        let seq = [arrive(1), arrive(2)];
        let rows = [Row {
            waited: Some((148, 208)),
            ..row(1, 104, 300, 0)
        }];
        let wait = tt_isa::dm::SPLIT_WAIT;
        let events = |wait_end| {
            [
                entry(ev::ENTRY_BEGIN, op::BARRIER, 100),
                entry(ev::ENTRY_END, op::BARRIER, 105),
                entry(ev::ENTRY_BEGIN, op::LAUNCH, 120),
                entry(ev::ENTRY_END, op::LAUNCH, 140),
                entry(ev::ENTRY_BEGIN, wait, 150),
                entry(ev::ENTRY_END, wait, wait_end),
                entry(ev::ENTRY_BEGIN, op::BARRIER, 290),
            ]
        };
        let work = |wait_end| unit_work(0, &rows, &seq, Some(&events(wait_end))).unwrap()[0].1;
        let w = work(210);
        // The op's work less the wait, and what of it ran before the wait, under the barrier.
        assert_eq!((w.busy, w.hidden), (300 - 104 - 60, 148 - 104));
        assert_eq!(w.clocks.waited_before, [Some(2), Some(2)]);
        // The stamps say the same less the clocks' distances: 105..290, less the wait 150..210.
        assert_eq!(w.clocks.apart(), Some(1 + 10));
        assert_eq!(
            w.busy - u64::from(w.clocks.apart().unwrap()),
            290 - 105 - 60
        );
        assert_eq!(w.stamped.unwrap()[Stamped::Control as usize], 20);
        // The negative control: the wait's end stamped before its clock is read leaves the row's
        // wait unfound, and the op untold (`launching`).
        assert_eq!(work(205).clocks.waited_before[1], None);
        assert_eq!(work(205).clocks.apart(), None);
    }

    #[test]
    fn a_lost_or_repeated_stamp_charges_nothing_that_follows() {
        use ev::{ENTRY_BEGIN as BEGIN, ENTRY_END as END};
        let sums = |events: &[(u32, u32, u64)]| {
            let e: Vec<_> = events.iter().map(|&(v, o, t)| entry(v, o, t)).collect();
            let s = stamped(&e, 0, 1000);
            (s[Stamped::Control as usize], s[Stamped::Slots as usize])
        };
        let whole = [
            (BEGIN, op::LAUNCH, 10),
            (END, op::LAUNCH, 30),
            (BEGIN, op::CB, 100),
            (END, op::CB, 160),
            (BEGIN, op::LAUNCH, 900),
            (END, op::LAUNCH, 910),
        ];
        assert_eq!(sums(&whole), (30, 60));
        // Each stamp lost in turn: its own entry goes untold and the others keep their time.
        let left = [(10, 60), (10, 60), (30, 0), (30, 0), (20, 60), (20, 60)];
        for (lost, left) in left.into_iter().enumerate() {
            let mut e = whole.to_vec();
            e.remove(lost);
            assert_eq!(sums(&e), left, "stamp {lost} lost");
        }
        // Each stamp repeated, at the same clock or the next: at most that cycle moves.
        for again in 0..whole.len() {
            for later in [0, 1] {
                let mut e = whole.to_vec();
                let (event, op, t) = e[again];
                e.insert(again + 1, (event, op, t + later));
                let (control, slots) = sums(&e);
                assert!(
                    control <= 30 && slots <= 60 && control + slots + later >= 90,
                    "stamp {again} repeated: {control} {slots}"
                );
            }
        }
    }

    #[test]
    fn the_summarys_parts_add_up_to_the_ops_whole_time() {
        let mut parts = Parts::default();
        let mut w = UnitWork {
            busy: 900,
            stamped: Some([100, 50, 0, 0, 30]),
            ..Default::default()
        };
        w.sums[bt::What::Copy as usize] = 400;
        w.sums[bt::What::Room as usize] = 70;
        // Words are no cycles: they are in no sum.
        w.sums[bt::What::Words as usize] = 50;
        parts.add(&w, 1000);
        parts.add(&UnitWork { stamped: None, ..w }, 980);
        let total = parts.sums[..bt::CYCLES].iter().sum::<i64>()
            + parts.stamped.iter().sum::<i64>()
            + parts.rest
            + parts.blind
            + parts.after();
        assert_eq!((total, parts.span), (1980, 1980));
        assert_eq!((parts.rest, parts.blind, parts.after()), (250, 430, 180));
        assert_eq!(Stamped::of(op::KERNEL_WAIT, 0), Stamped::Compute);
        assert_eq!(Stamped::of(op::PAIR_CALL, 0), Stamped::Writer);
        assert_eq!(Stamped::of(op::PAIR_CALL, 1), Stamped::Control);
    }
}
