//! A streamed pair's batches on one unit, from core B's credits and the roles' batch tables.

use std::cmp::Ordering;

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;

use super::attribute::mover;
use super::barriers::UnitBarrier;
use super::logs::CROSS_CORE_SLACK;
use super::nc::{NcCounts, NcStats};
use crate::profile::Event;

#[cfg(doc)]
use super::{splice_batch_log, unit_times, Detail, PUSH_BOUND_CYCLES_A_WORD};

/// One batch of a streamed pair on one unit ([`unit_pipes`]): when each step of it happened, in
/// tile cycles on the unit's own clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Batch {
    /// B began its input reserve: it wanted a slot for the batch.
    pub reserve: u64,
    /// The reserve returned: a slot was free (T0 had popped the batch that held it).
    pub granted: u64,
    /// B began its input push: the gather had issued the batch's last read (each waited for room
    /// under the stream's in-flight cap, so the earlier ones have landed).
    pub issued: u64,
    /// The push returned: the batch's reads had landed, and T0 may see it.
    pub landed: u64,
    /// T0 entering its input wait, the wait returning, and its pop (the batch unpacked).
    pub t0: [u64; 3],
    /// T2 entering its output reserve, the reserve returning, and its push (the batch packed).
    pub t2: [u64; 3],
    /// On a unit that hands what it reads to its NC to send on (a multicast sender,
    /// `tile_op::multicast`): B's transfer-stream reserve inside the batch, its begin and end, and
    /// its push, begin and end. The reserve waits for NC to free a half; the gather runs from its
    /// end to the push's begin. All zero on a unit that does not.
    pub transfer: [u64; 4],
    /// B's credit waits (`WAIT_CREDIT`) inside the batch, in cycles: a reader waiting for the
    /// strips its senders multicast.
    pub credit_wait: u64,
    /// `credit_wait` by the word waited on (`tt_isa::dm::credit_index`), the last one for a word elsewhere.
    pub credit_waits: [u64; CREDIT_WAITS],
    /// B's credits (`CREDIT`) inside the batch, in cycles: a reader freeing its half for a sender.
    pub credit: u64,
    /// The run's role totals, on its last batch only ([`RoleTotals`]); zero on the others.
    pub roles: RoleTotals,
}

/// The words [`Batch::credit_waits`] tells apart, and one for the rest.
pub const CREDIT_WAITS: usize = tt_isa::dm::CREDIT_WORDS as usize + 1;

/// One streamed run's totals for each role, T0, T1 and T2 (`tt_isa::mailbox::ROLE_TOTAL_WORDS`,
/// from B's batch log record), in cycles, to within 64. What tells a role's feed from the
/// backpressure on it: its pushing a word ([`RoleTotals::cycles_a_word`]) near the runner's own
/// rate ([`PUSH_BOUND_CYCLES_A_WORD`]) is the core's cost a word, which fused code or the `MOP`
/// would cut; far above it, the pushes stalled on a full instruction FIFO behind a busy unit or a
/// semaphore, which they would not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoleTotals {
    /// Pushing instruction words.
    pub push: [u64; 3],
    /// After pushing, waiting for the coprocessor to retire them (each batch's drain).
    pub drain: [u64; 3],
    /// The words pushed (fused code's not counted).
    pub words: [u64; 3],
    /// Waiting on the stream before a batch: T0's input wait, T2's output reserve; T1's is 0.
    pub wait: [u64; 3],
    /// Retiring each batch in lockstep with the other roles (the firmware's `Turns::meet`).
    pub retire: [u64; 3],
}

impl RoleTotals {
    /// From a record's tail: [`tt_isa::mailbox::ROLE_TOTAL_WORDS`] a role, T0's first.
    pub fn from_words(v: &[u64]) -> Self {
        let n = tt_isa::mailbox::ROLE_TOTAL_WORDS as usize;
        let mut r = Self::default();
        for t in 0..3 {
            let at = |k: usize| v.get(n * t + k).copied().unwrap_or(0);
            r.push[t] = at(0);
            r.drain[t] = at(1);
            r.words[t] = at(2);
            r.wait[t] = at(3);
            r.retire[t] = at(4);
        }
        r
    }

    pub fn add(&mut self, o: &RoleTotals) {
        for t in 0..3 {
            self.push[t] += o.push[t];
            self.drain[t] += o.drain[t];
            self.words[t] += o.words[t];
            self.wait[t] += o.wait[t];
            self.retire[t] += o.retire[t];
        }
    }

    /// Role `t`'s pushing a word, cycles; `None` if it pushed nothing counted.
    pub fn cycles_a_word(&self, t: usize) -> Option<f64> {
        (self.words[t] > 0).then(|| self.push[t] as f64 / self.words[t] as f64)
    }

    /// Whether any role measured anything (an image or a run that kept no totals has none).
    pub fn any(&self) -> bool {
        *self != Self::default()
    }
}

impl Batch {
    /// B's reads of the batch: from its grant to their landing.
    pub fn read(&self) -> (u64, u64) {
        (self.granted, self.landed)
    }

    /// The batch's kernel: from T0 seeing it to T2 pushing it.
    pub fn kernel(&self) -> (u64, u64) {
        (self.t0[1], self.t2[2])
    }

    /// Whether the batch ran no kernel: T0 popped it as soon as it saw it and T2 had nothing to pack, so T2's push
    /// need not wait for the data.
    fn without_a_kernel(&self) -> bool {
        let took = |t: [u64; 3]| t[2].saturating_sub(t[1]);
        took(self.t0) <= NO_KERNEL_CYCLES && took(self.t2) <= NO_KERNEL_CYCLES
    }

    /// Whether B handed the batch's reads to its NC to send on ([`Batch::transfer`]).
    pub fn sent(&self) -> bool {
        self.transfer[1] != 0
    }
}

/// One unit's share of one op in a replay, from its streamed batches ([`unit_pipes`]), in tile
/// cycles. B's figures (`ring`, `issue`, `land`) and the roles' (`starve`, `kernel`, `out_wait`)
/// run on different cores at once, so the shares of `work` do not sum to one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeStats {
    pub batches: u64,
    /// From the unit's previous barrier's release to its arrival at the op's.
    pub work: u64,
    /// Before the first batch's reserve: the op's control and anything before its pair.
    pub head: u64,
    /// B waiting for a slot ([`Batch::reserve`] to `granted`): its next reads not issued, the
    /// ring full of batches T0 had not popped.
    pub ring: u64,
    /// B running the gather (`granted` to `issued`): issuing the batch's reads, each waiting for
    /// room under the stream's in-flight cap (`dm::STREAM_CAP`), so most of the reads' flight is
    /// here, not in `land`.
    pub issue: u64,
    /// B waiting for the batch's last reads to land (`issued` to `landed`).
    pub land: u64,
    /// T0 waiting for a batch's data (its input wait).
    pub starve: u64,
    /// The batches' kernels, T0 seeing each to T2 pushing it ([`Batch::kernel`]).
    pub kernel: u64,
    /// T2 waiting for an output slot: NC behind on its writes.
    pub out_wait: u64,
    /// After the last batch's push to the barrier: the kernels' wait, NC's last writes.
    pub tail: u64,
    /// Reads in flight while a kernel ran: the overlap of the batches' [`Batch::read`] and
    /// [`Batch::kernel`] intervals.
    pub overlap: u64,
    /// From the first batch's grant to the last batch's push.
    pub pipe: u64,
    /// `pipe` had every batch's reads overlapped the kernel before (`r0 + Σ max(r_i, k_(i-1)) +
    /// k_last`): what a deeper ring could reach at the same read and kernel times.
    pub ideal: u64,
    /// Batches B handed to its NC to send on ([`Batch::sent`]): a multicast sender's strips.
    pub sent: u64,
    /// B waiting for a transfer half (NC still sending the strip before last), summed over the
    /// sent batches.
    pub transfer_ring: u64,
    /// B's gather of a sent batch, from its transfer reserve's end to its push's begin: the strip's
    /// GDDR reads issued.
    pub gather: u64,
    /// B's transfer push: waiting for the strip's reads to land.
    pub transfer_land: u64,
    /// B's credit waits inside its batches ([`Batch::credit_wait`]): a reader waiting for strips.
    pub credit_wait: u64,
    /// B's credits inside its batches ([`Batch::credit`]).
    pub credit: u64,
    /// The unit's NC on the op ([`NcStats`]), when its log was kept.
    pub nc: NcStats,
    /// The roles' totals over the op's runs on the unit ([`RoleTotals`]).
    pub roles: RoleTotals,
    /// Each batch's T0 pop to its T2 push, summed: how long a batch's input half outlives its
    /// consumption while its outputs pack (roadmap W2's (2): a gather guarded by the half's
    /// consumption, not its packing, would start this much earlier).
    pub packing_tail: u64,
}

impl PipeStats {
    /// A unit's batches for an op it worked on from `since` to `arrive`.
    pub fn of(since: u64, arrive: u64, batches: &[Batch]) -> PipeStats {
        let (Some(first), Some(last)) = (batches.first(), batches.last()) else {
            return PipeStats {
                work: arrive.saturating_sub(since),
                ..Default::default()
            };
        };
        let len = |(a, b): (u64, u64)| b.saturating_sub(a);
        let mut s = PipeStats {
            batches: batches.len() as u64,
            work: arrive.saturating_sub(since),
            head: first.reserve.saturating_sub(since),
            tail: arrive.saturating_sub(last.t2[2]),
            pipe: last.t2[2].saturating_sub(first.granted),
            ..Default::default()
        };
        let mut ideal = len(first.read());
        for (i, b) in batches.iter().enumerate() {
            s.ring += b.granted.saturating_sub(b.reserve);
            s.issue += b.issued.saturating_sub(b.granted);
            s.land += b.landed.saturating_sub(b.issued);
            s.starve += b.t0[1].saturating_sub(b.t0[0]);
            s.kernel += len(b.kernel());
            s.out_wait += b.t2[1].saturating_sub(b.t2[0]);
            if b.sent() {
                let t = b.transfer;
                s.sent += 1;
                s.transfer_ring += t[1].saturating_sub(t[0]);
                s.gather += t[2].saturating_sub(t[1]);
                s.transfer_land += t[3].saturating_sub(t[2]);
            }
            s.credit_wait += b.credit_wait;
            s.credit += b.credit;
            s.roles.add(&b.roles);
            s.packing_tail += b.t2[2].saturating_sub(b.t0[2]);
            if i > 0 {
                ideal += len(b.read()).max(len(batches[i - 1].kernel()));
            }
            for k in batches {
                let (r, q) = (b.read(), k.kernel());
                s.overlap += r.1.min(q.1).saturating_sub(r.0.max(q.0));
            }
        }
        s.ideal = ideal + len(last.kernel());
        s
    }

    /// These stats with the unit's NC on the op.
    pub fn with_nc(self, nc: NcStats) -> PipeStats {
        PipeStats { nc, ..self }
    }

    /// Whether the unit sent strips on the op: B handed batches to NC to send, or NC multicast.
    /// (NC's transfer waits alone do not say so: a plain transfer takes them too.)
    pub fn sender(&self) -> bool {
        self.sent > 0 || self.nc.multicast > 0
    }

    pub fn add(&mut self, o: &PipeStats) {
        self.batches += o.batches;
        self.work += o.work;
        self.head += o.head;
        self.ring += o.ring;
        self.issue += o.issue;
        self.land += o.land;
        self.starve += o.starve;
        self.kernel += o.kernel;
        self.out_wait += o.out_wait;
        self.tail += o.tail;
        self.overlap += o.overlap;
        self.pipe += o.pipe;
        self.ideal += o.ideal;
        self.sent += o.sent;
        self.transfer_ring += o.transfer_ring;
        self.gather += o.gather;
        self.transfer_land += o.transfer_land;
        self.credit_wait += o.credit_wait;
        self.credit += o.credit;
        self.nc.add(&o.nc);
        self.roles.add(&o.roles);
        self.packing_tail += o.packing_tail;
    }
}

/// One unit's batches on one op, on the unit's clock.
#[derive(Clone, Debug)]
pub struct UnitBatches {
    pub unit: u16,
    /// Its previous barrier's release.
    pub since: u64,
    /// Its arrival at the op's barrier.
    pub arrive: u64,
    pub batches: Vec<Batch>,
    /// Its NC's log: the sums, and its records, `(tag, time)` (`tt_isa::dm::nc_log`).
    pub nc: NcStats,
    pub nc_log: Vec<(u32, u64)>,
}

impl UnitBatches {
    pub fn stats(&self) -> PipeStats {
        PipeStats::of(self.since, self.arrive, &self.batches).with_nc(self.nc)
    }
}

/// One op's [`PipeStats`] in one replay: its slowest unit's (most `work`), and the sum over the
/// `units` that streamed batches for it; and of those, the units that sent strips
/// ([`PipeStats::sender`]): their slowest and their sum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeSample {
    pub slowest: PipeStats,
    pub sum: PipeStats,
    pub units: u64,
    pub slowest_sender: PipeStats,
    pub senders: PipeStats,
    pub sender_units: u64,
}

impl PipeSample {
    /// One more unit's. The later of two as slow is the slowest.
    pub(super) fn add(&mut self, unit: &PipeStats) {
        self.sum.add(unit);
        self.units += 1;
        if unit.work >= self.slowest.work {
            self.slowest = *unit;
        }
        if unit.sender() {
            self.senders.add(unit);
            self.sender_units += 1;
            if unit.work >= self.slowest_sender.work {
                self.slowest_sender = *unit;
            }
        }
    }
}

/// Why [`unit_pipes`] could not tell a pair's batches, an index into [`UnitPipes::dropped`]: its
/// reader stamped fewer input credits than two a batch of its table, or more; its table was
/// truncated (more batches than `mailbox::BATCH_TIMES_MAX`) or its roles' counts differed; it was
/// not in B's batch log (the log was full); another table began before its times were all read;
/// or the join broke the credit protocol's order ([`in_protocol_order`]).
pub const DROP_REASONS: [&str; 7] = [
    "fewer credits",
    "more credits",
    "truncated",
    "mismatched",
    "not in the log",
    "interrupted",
    "disordered",
];

/// The most cycles a role takes over a batch that has no kernel, from its wait's end to its pop or push.
const NO_KERNEL_CYCLES: u64 = 256;

/// Whether a pair's joined batches keep the credit protocol's order, which they always do if the
/// join is right ([`CROSS_CORE_SLACK`] across cores): each core's own steps in turn; a batch
/// landed before T0 saw it, and T0 saw it before T2 pushed it, if there was anything to push; each batch's T0 and T2 began after
/// they finished the one before (every role retires a batch before the next).
pub fn in_protocol_order(batches: &[Batch]) -> bool {
    let slack = CROSS_CORE_SLACK;
    batches.iter().all(|b| {
        b.reserve <= b.granted
            && b.granted <= b.issued
            && b.issued <= b.landed
            && b.t0[0] <= b.t0[1]
            && b.t0[1] <= b.t0[2]
            && b.t2[0] <= b.t2[1]
            && b.t2[1] <= b.t2[2]
            && b.landed <= b.t0[1] + slack
            && (b.t0[1] <= b.t2[2] + slack || b.without_a_kernel())
            && (!b.sent()
                || (b.granted <= b.transfer[0]
                    && b.transfer.windows(2).all(|w| w[0] <= w[1])
                    && b.transfer[3] <= b.issued))
    }) && batches.windows(2).all(|w| {
        w[0].t0[2] <= w[1].t0[0] && w[0].t2[2] <= w[1].t2[0] && w[0].landed <= w[1].reserve
    })
}

/// What [`unit_pipes`] found on one unit in one replay: each op it streamed batches for, or whose
/// NC logged, as `(op, since, arrive, batches, nc)` on the unit's clock; and the pairs whose
/// batches it could not tell, by reason ([`DROP_REASONS`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnitPipes {
    pub ops: Vec<(usize, u64, u64, Vec<Batch>, NcStats)>,
    /// The records of its NC's log for each of `ops`.
    pub nc_logs: Vec<Vec<(u32, u64)>>,
    /// Pairs told: their batches are in `ops`.
    pub told: u32,
    /// Bases the timestamper repeated ([`splice_batch_log`]), not pairs.
    pub repeats: u32,
    pub dropped: [u32; DROP_REASONS.len()],
    /// Of `dropped`, those within an op's work on the unit: `(op, pairs)`.
    pub dropped_ops: Vec<(usize, u32)>,
}

/// Why a pair's batches could not be told: its reason's place in [`DROP_REASONS`].
#[derive(Clone, Copy)]
enum Dropped {
    FewerCredits,
    MoreCredits,
    Truncated,
    Mismatched,
    NotInTheLog,
    Interrupted,
    Disordered,
}

/// B's input credits over the current pair, and what it did inside each of its batches.
#[derive(Default)]
struct PairCredits {
    /// `(begin, end)`: a reserve then a push for each batch.
    spans: Vec<(u64, u64)>,
    /// Per batch, from its input reserve's end to its push's begin: [`Batch::transfer`],
    /// `credit_wait` and `credit`, the rest default.
    inside: Vec<Batch>,
    /// The `CB` entry begun and not ended, `(arg, begin)`.
    open_cb: Option<(u32, u64)>,
    /// The `WAIT_CREDIT` or `CREDIT` entry begun and not ended, `(op, word, begin)`.
    open_wait: Option<(u32, u32, u64)>,
}

impl PairCredits {
    /// The next pair begins, or this one's are used up.
    fn clear(&mut self) {
        self.spans.clear();
        self.inside.clear();
    }

    /// The batch B is inside: its reserve stamped, its push not yet.
    fn batch(&mut self) -> Option<&mut Batch> {
        (self.spans.len() % 2 == 1)
            .then(|| self.inside.last_mut())
            .flatten()
    }

    /// The open `CB` entry ended at `t`.
    fn end_cb(&mut self, t: u64) {
        use tt_isa::dataflow::{Action, Stream};
        let Some((arg, b)) = self.open_cb.take() else {
            return;
        };
        let action = Action::decode(arg & 3);
        match Stream::decode(arg >> 2) {
            Some(Stream::Input) => {
                self.spans.push((b, t));
                if action == Some(Action::Reserve) {
                    self.inside.push(Batch::default());
                }
            }
            Some(Stream::Transfer) => {
                if let Some(x) = self.batch() {
                    match action {
                        Some(Action::Reserve) => x.transfer[..2].copy_from_slice(&[b, t]),
                        Some(Action::Push) => x.transfer[2..].copy_from_slice(&[b, t]),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    /// The open `WAIT_CREDIT` or `CREDIT` entry ended at `t`.
    fn end_wait(&mut self, t: u64) {
        let Some((o, word, b)) = self.open_wait.take() else {
            return;
        };
        if let Some(x) = self.batch() {
            let took = t.saturating_sub(b);
            if o == op::WAIT_CREDIT {
                x.credit_wait += took;
                x.credit_waits[(word as usize).min(CREDIT_WAITS - 1)] += took;
            } else {
                x.credit += took;
            }
        }
    }
}

/// NC's log since the last barrier.
#[derive(Default)]
struct NcLog {
    /// `(tag, time)`.
    records: Vec<(u32, u64)>,
    lost: u64,
    /// Its counter samples, `(kind, time, values)`; the last may be still being read.
    samples: Vec<(u32, u64, Vec<u32>)>,
    /// The half words the last sample still lacks.
    sample_left: usize,
    /// B's stamps of each pair's start, and of its writer wait's end.
    starts: Vec<u64>,
    writer_ends: Vec<u64>,
}

impl NcLog {
    fn record(&mut self, tag: u32, t: u64) {
        match tt_isa::dm::nc_counters::sample(tag) {
            Some(values) => {
                let values = values as usize;
                let kind = tt_isa::dm::nc_log::kind(tag);
                self.samples.push((kind, t, Vec::with_capacity(values)));
                self.sample_left = 2 * values;
            }
            None => self.records.push((tag, t)),
        }
    }

    /// Half a word of the sample being read, its low half first.
    fn value(&mut self, high: bool, bits: u32) {
        if self.sample_left == 0 {
            return;
        }
        self.sample_left -= 1;
        if let Some((_, _, values)) = self.samples.last_mut() {
            if !high {
                values.push(bits);
            } else if let Some(x) = values.last_mut() {
                *x |= bits << 16;
            }
        }
    }

    /// What it logged, and an empty log for the next op. A sample still being read goes on.
    fn take(&mut self) -> (NcStats, Vec<(u32, u64)>) {
        let mut stats = NcStats::of(&self.records, self.lost);
        stats.counters = NcCounts::of(&self.samples, &self.starts, &self.writer_ends);
        let next = NcLog {
            sample_left: self.sample_left,
            ..NcLog::default()
        };
        (stats, std::mem::replace(self, next).records)
    }
}

/// A pair's batch table being read.
struct Table {
    batches: usize,
    /// Why it cannot be used, if it cannot.
    refused: Option<Dropped>,
    times: Vec<u64>,
}

/// The run totals that follow a table's times.
struct Totals {
    /// Its pair's last batch, an index into [`UnitLog::batches`], if the pair was told.
    of: Option<usize>,
    words: Vec<u64>,
}

/// What the unit did from one barrier to the next.
struct Work {
    arrive: u64,
    release: u64,
    batches: Vec<Batch>,
    drops: u32,
    nc: NcStats,
    nc_log: Vec<(u32, u64)>,
}

/// A unit's replay as [`unit_pipes`] reads it, stamp by stamp.
#[derive(Default)]
struct UnitLog {
    out: UnitPipes,
    credits: PairCredits,
    table: Option<Table>,
    totals: Option<Totals>,
    /// The batches told since the last barrier, the pairs dropped, and NC's log.
    batches: Vec<Batch>,
    drops: u32,
    nc: NcLog,
    /// The barrier begun and not ended; its `release` is not known yet.
    open: Option<Work>,
    /// Where a split barrier's deferred wait began.
    deferred: Option<u64>,
    done: Vec<Work>,
}

impl UnitLog {
    /// The next stamp. `None` for a barrier's end without its begin.
    fn stamp(&mut self, event: Event, t: u64) -> Option<()> {
        match event {
            Event::Entry { begin, op, arg } => return self.entry(begin, op, arg, t),
            Event::NcRecord { tag } => self.nc.record(tag, t),
            Event::NcValue { high, bits } => self.nc.value(high, bits),
            Event::NcLost { records } => self.nc.lost += u64::from(records),
            // Not replaced by its record: not in the log.
            Event::BatchBase { .. } => self.drop_pair(Dropped::NotInTheLog),
            Event::BatchRepeat => self.out.repeats += 1,
            Event::BatchTotal { amount } => self.total(amount),
            Event::BatchTable {
                batches,
                truncated,
                mismatched,
            } => self.begin_table(batches as usize, truncated, mismatched),
            Event::BatchTime => self.batch_time(t),
            _ => {}
        }
        Some(())
    }

    fn entry(&mut self, begin: bool, op: u32, arg: u32, t: u64) -> Option<()> {
        use tt_isa::dm::{trace_mode, SPLIT_WAIT};
        let marked = op | arg << 8;
        match (op, begin) {
            (op::LAUNCH, true) => self.credits.clear(),
            (op::CB, true) => self.credits.open_cb = Some((arg, t)),
            (op::CB, false) => self.credits.end_cb(t),
            (op::WAIT_CREDIT | op::CREDIT, true) => self.credits.open_wait = Some((op, arg, t)),
            (op::WAIT_CREDIT | op::CREDIT, false) => self.credits.end_wait(t),
            (_, false) if marked == trace_mode::WRITER_WAIT => self.nc.writer_ends.push(t),
            (_, true) if marked == trace_mode::PAIR_START => self.nc.starts.push(t),
            (op::BARRIER, true) => {
                self.totals = None;
                let (nc, nc_log) = self.nc.take();
                self.open = Some(Work {
                    arrive: t,
                    release: t,
                    batches: std::mem::take(&mut self.batches),
                    drops: std::mem::take(&mut self.drops),
                    nc,
                    nc_log,
                });
            }
            (op::BARRIER, false) => {
                let work = self.open.take()?;
                self.done.push(Work { release: t, ..work });
            }
            // A split barrier's deferred wait is the barrier's, not the next op's work.
            _ if self.open.is_none() && marked == SPLIT_WAIT => {
                let began = self.deferred.take();
                if begin {
                    self.deferred = Some(t);
                } else if let (Some(began), Some(last)) = (began, self.done.last_mut()) {
                    last.release += t.saturating_sub(began);
                }
            }
            _ => {}
        }
        Some(())
    }

    fn drop_pair(&mut self, why: Dropped) {
        self.out.dropped[why as usize] += 1;
        self.drops += 1;
    }

    /// A pair's table of `n` batches begins: its times follow, unless one role logged none.
    fn begin_table(&mut self, n: usize, truncated: bool, mismatched: bool) {
        self.totals = None;
        if self.table.take().is_some() {
            self.drop_pair(Dropped::Interrupted);
        }
        if n == 0 {
            self.drop_pair(Dropped::Mismatched);
            self.credits.clear();
            return;
        }
        let credits = self.credits.spans.len();
        let refused = if truncated {
            Some(Dropped::Truncated)
        } else if mismatched {
            Some(Dropped::Mismatched)
        } else {
            match credits.cmp(&(2 * n)) {
                Ordering::Less => Some(Dropped::FewerCredits),
                Ordering::Greater => Some(Dropped::MoreCredits),
                Ordering::Equal => None,
            }
        };
        self.table = Some(Table {
            batches: n,
            refused,
            times: Vec::new(),
        });
    }

    /// A clock read of the table; its last one joins the table to the pair's credits.
    fn batch_time(&mut self, t: u64) {
        let words = 2 * tt_isa::mailbox::BATCH_TIME_WORDS as usize;
        let Some(table) = self.table.as_mut() else {
            return;
        };
        table.times.push(t);
        if table.times.len() < words * table.batches {
            return;
        }
        let Some(table) = self.table.take() else {
            return;
        };
        let joined = match table.refused {
            Some(why) => Err(why),
            None => {
                let pair = self.join(&table.times);
                (pair.len() == table.batches && in_protocol_order(&pair))
                    .then_some(pair)
                    .ok_or(Dropped::Disordered)
            }
        };
        let of = match joined {
            Ok(pair) => {
                self.out.told += 1;
                self.batches.extend(pair);
                self.batches.len().checked_sub(1)
            }
            Err(why) => {
                self.drop_pair(why);
                None
            }
        };
        self.totals = Some(Totals {
            of,
            words: Vec::new(),
        });
        self.credits.clear();
    }

    /// The pair's batches: B's credits beside the roles' `times`, both in the batches' order.
    fn join(&self, times: &[u64]) -> Vec<Batch> {
        let words = 2 * tt_isa::mailbox::BATCH_TIME_WORDS as usize;
        self.credits
            .spans
            .chunks_exact(2)
            .zip(times.chunks_exact(words))
            .enumerate()
            .map(|(i, (credits, at))| Batch {
                reserve: credits[0].0,
                granted: credits[0].1,
                issued: credits[1].0,
                landed: credits[1].1,
                t0: [at[0], at[1], at[2]],
                t2: [at[3], at[4], at[5]],
                ..self.credits.inside.get(i).copied().unwrap_or_default()
            })
            .collect()
    }

    /// A word of the run totals; the last one gives them to the pair's last batch.
    fn total(&mut self, amount: u64) {
        let Some(totals) = self.totals.as_mut() else {
            return;
        };
        totals.words.push(amount);
        if totals.words.len() < 3 * tt_isa::mailbox::ROLE_TOTAL_WORDS as usize {
            return;
        }
        if let Some(b) = totals.of.and_then(|i| self.batches.get_mut(i)) {
            b.roles = RoleTotals::from_words(&totals.words);
        }
        self.totals = None;
    }

    /// The work of the barriers in `lo..hi` by the op each is the arrival of, timed from the
    /// release before it (`begin` for the replay's first). `None` if the barriers stamped are not
    /// those of `seq`.
    fn by_op(self, seq: &[UnitBarrier], lo: u32, hi: u32, begin: u64) -> Option<UnitPipes> {
        let mut out = self.out;
        let mut done = self.done.into_iter();
        let mut since = (lo == 0).then_some(begin);
        let mut count = 0u32;
        for b in seq {
            if hi == 0 || (lo <= count && count < hi) {
                let work = done.next()?;
                if let (Some(k), Some(since)) = (b.arrival_of, since) {
                    let k = k as usize;
                    let logged = work.nc.records > 0 || work.nc.counters != NcCounts::default();
                    if !work.batches.is_empty() || logged {
                        out.ops.push((k, since, work.arrive, work.batches, work.nc));
                        out.nc_logs.push(work.nc_log);
                    }
                    if work.drops > 0 {
                        out.dropped_ops.push((k, work.drops));
                    }
                }
                since = Some(work.release);
            } else {
                since = None;
            }
            count += b.counts;
        }
        done.next().is_none().then_some(out)
    }
}

/// [`Detail::Pipeline`]: one replay's stamps on a unit whose barriers are `seq`, stamped within the
/// window `lo..hi` (as [`unit_times`]), as each op's streamed batches. A pair's reader stamps its
/// input credits as `CB` entries, a reserve then a push for each batch, after its `LAUNCH`; after
/// its kernel B logs the roles' batch tables, which [`splice_batch_log`] has put in the stream
/// (`Event::BatchTable`, then six `Event::BatchTime`s a batch: T0's three, then T2's) and which
/// pair with those credits in order. `None` if the barrier stamps and `seq` do not line up.
pub fn unit_pipes(
    events: &[TraceEvent],
    seq: &[UnitBarrier],
    lo: u32,
    hi: u32,
) -> Option<UnitPipes> {
    let stamps: Vec<(Event, u64)> = events.iter().filter_map(mover).collect();
    let Some(start) = stamps
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: true, .. }))
    else {
        return Some(UnitPipes::default());
    };
    let mut log = UnitLog::default();
    for &(event, t) in &stamps[start..] {
        log.stamp(event, t)?;
    }
    log.by_op(seq, lo, hi, stamps[start].1)
}
