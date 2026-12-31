//! The least time an op could take, limit by limit, beside the time it took; and what it reads and
//! writes against the distinct bytes it touches.
//!
//! Each limit is one resource at its best rate with everything else free. They are kept apart, each
//! with where its rate comes from ([`Limit::basis`]), so a wrong constant shows as a column that
//! cannot be right and does not disappear into a maximum. The largest is the op's best possible
//! time ([`Limits::best`]); what its span has over that is the time lost, to whatever cause.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::{
    named, OpBytes, OpInfo, ProfileReport, TraceSamples, CARD_READ_GBPS, CHANNELS, READ_SIZES,
};

/// The most GDDR reads a second the card has been seen to serve, in reads a microsecond: 120 units
/// each reading 64 bytes at a time (`silicon-operating-notes.md`, runs `1797727767`,
/// `1797727871`). What our units got, not a proven limit of the memory.
pub const CARD_READS_PER_US: f64 = 700.0;

/// One GDDR channel's rate, GB/s: the card's over its channels.
pub const CHANNEL_GBPS: f64 = CARD_READ_GBPS / CHANNELS as f64;

/// The most reads one GDDR channel has been seen to serve, in reads a microsecond: products whose
/// units read 64 bytes at a time, 65 to 89% of them from one channel, got 111 to 120 of it over the
/// time they spent moving data, and 97 to 111 over their whole spans (card 0, profile `1797747470`,
/// the `row gather list` products). Almost all were of the same two addresses, a shared row of
/// zeros, so it may be one address's rate and reads spread over the channel may go faster. More than
/// the card's [`CARD_READS_PER_US`] over its channels: neither is a proven limit.
pub const CHANNEL_READS_PER_US: f64 = 120.0;

/// How much longer than any other limit an op's busiest channel must take to be named as what holds
/// it back: a tenth, above the unevenness of tensors dealt round the channels.
pub const CHANNEL_MARGIN: f64 = 1.1;

/// One unit's best read rate alone (`performance-scoreboard.md`).
pub const UNIT_READ_GBPS: f64 = 81.4;

/// The fewest tile cycles one unit's mover has been seen to spend a read (the same runs, up to 32
/// units).
pub const UNIT_CYCLES_A_READ: f64 = 100.0;

/// The card's matrix units at one fidelity phase (LoFi), 120 tiles: derived from the tile's
/// arithmetic a cycle, never measured. `n` phases take `n` times as long.
pub const PEAK_TFLOPS: f64 = 663.6;

/// One resource an op cannot beat.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Limit {
    /// The bytes it moves through GDDR, at the card's rate.
    Bytes,
    /// The reads it asks of GDDR, at the most the card has been seen to serve.
    Reads,
    /// The bytes it moves through its busiest GDDR channel, at one channel's rate.
    ChannelBytes,
    /// The reads it asks of its busiest channel, at the most one has been seen to serve.
    ChannelReads,
    /// Its busiest unit's bytes read, at one unit's rate.
    UnitBytes,
    /// Its busiest unit's reads, at the mover's least cost a read.
    UnitReads,
    /// Its products, on every matrix unit at their fidelity.
    Math,
}

impl Limit {
    pub const ALL: [Limit; 7] = [
        Limit::Bytes,
        Limit::Reads,
        Limit::ChannelBytes,
        Limit::ChannelReads,
        Limit::UnitBytes,
        Limit::UnitReads,
        Limit::Math,
    ];

    /// Its column's name: `ops.tsv`'s is `limit_<name>_us`.
    pub const fn name(self) -> &'static str {
        match self {
            Limit::Bytes => "bytes",
            Limit::Reads => "reads",
            Limit::ChannelBytes => "channel_bytes",
            Limit::ChannelReads => "channel_reads",
            Limit::UnitBytes => "unit_bytes",
            Limit::UnitReads => "unit_reads",
            Limit::Math => "math",
        }
    }

    /// What the rate is and where it comes from.
    pub fn basis(self) -> String {
        match self {
            Limit::Bytes => format!(
                "bytes read and written through GDDR at {CARD_READ_GBPS} GB/s, measured here \
                 (reads alone; a mix of reads and writes has run slower)"
            ),
            Limit::Reads => format!(
                "reads asked of GDDR at {:.1} G/s, the highest rate seen here, not a known limit",
                CARD_READS_PER_US / 1e3
            ),
            Limit::ChannelBytes => format!(
                "bytes through the busiest of the {CHANNELS} GDDR channels at {CHANNEL_GBPS} GB/s, \
                 its share of the card's rate"
            ),
            Limit::ChannelReads => format!(
                "reads asked of the busiest channel at {CHANNEL_READS_PER_US} a us, the highest \
                 rate seen here, not a known limit"
            ),
            Limit::UnitBytes => format!(
                "the busiest unit's bytes read at {UNIT_READ_GBPS} GB/s, one unit's rate measured \
                 here"
            ),
            Limit::UnitReads => format!(
                "the busiest unit's reads at {UNIT_CYCLES_A_READ} cycles each, the least seen here"
            ),
            Limit::Math => format!(
                "products on every matrix unit, {PEAK_TFLOPS} TFLOPS over the fidelity's phases: \
                 derived, never measured"
            ),
        }
    }

    /// Whether the rate is only the best seen: an op at it is at the highest rate seen, which is not
    /// to say it can go no faster.
    pub const fn only_seen(self) -> bool {
        matches!(self, Limit::Reads | Limit::ChannelReads | Limit::UnitReads)
    }
}

/// An op's limits in microseconds, by [`Limit::ALL`]'s order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Limits {
    pub us: [f64; Limit::ALL.len()],
}

impl Limits {
    /// Of what `o` moves in its own span (what was read ahead of it ran under other ops), on tiles
    /// of `ticks_per_us`.
    pub fn of(o: &OpInfo, ticks_per_us: f64) -> Limits {
        let b = &o.bytes;
        let reads = |b: &OpBytes| b.reads - b.ahead_reads;
        let busiest = |f: &dyn Fn(&OpBytes) -> u64| {
            o.unit_bytes.iter().map(|(_, b)| f(b)).max().unwrap_or(0) as f64
        };
        let mut us = [0.0; Limit::ALL.len()];
        us[Limit::Bytes as usize] = (b.read + b.write - b.ahead) as f64 / CARD_READ_GBPS / 1e3;
        us[Limit::Reads as usize] = reads(b) as f64 / CARD_READS_PER_US;
        let channels = b.channel_loads();
        let most = |f: fn(&(u64, u64)) -> u64| channels.iter().map(f).max().unwrap_or(0) as f64;
        us[Limit::ChannelBytes as usize] = most(|c| c.0) / CHANNEL_GBPS / 1e3;
        us[Limit::ChannelReads as usize] = most(|c| c.1) / CHANNEL_READS_PER_US;
        us[Limit::UnitBytes as usize] = busiest(&|b| b.read - b.ahead) / UNIT_READ_GBPS / 1e3;
        us[Limit::UnitReads as usize] = if ticks_per_us > 0.0 {
            busiest(&reads) * UNIT_CYCLES_A_READ / ticks_per_us
        } else {
            0.0
        };
        us[Limit::Math as usize] = o.flop_phases as f64 / PEAK_TFLOPS / 1e6;
        Limits { us }
    }

    pub fn get(&self, l: Limit) -> f64 {
        self.us[l as usize]
    }

    /// The largest limit of one channel, or of everything else: the first of equals.
    fn most(&self, of_channel: bool) -> Option<(Limit, f64)> {
        Limit::ALL
            .into_iter()
            .filter(|l| matches!(l, Limit::ChannelBytes | Limit::ChannelReads) == of_channel)
            .map(|l| (l, self.get(l)))
            .filter(|&(_, us)| us > 0.0)
            .reduce(|a, b| if b.1 > a.1 { b } else { a })
    }

    /// What one channel alone needs, and the best time if its work lay evenly on every channel.
    pub fn channel(&self) -> (f64, f64) {
        let us = |l: Option<(Limit, f64)>| l.map_or(0.0, |(_, us)| us);
        (us(self.most(true)), us(self.most(false)))
    }

    /// Whether one channel holds the op back: it alone takes [`CHANNEL_MARGIN`] times what any other
    /// limit does.
    pub fn one_channel(&self) -> bool {
        let (one, even) = self.channel();
        one > even * CHANNEL_MARGIN
    }

    /// The binding limit and its time: the op's best possible time. `None` for an op with none (it
    /// moves nothing through GDDR and does no product). One channel is named only where it stands
    /// out ([`Limits::one_channel`]): no op's bytes lie quite evenly.
    pub fn best(&self) -> Option<(Limit, f64)> {
        let (one, other) = (self.most(true), self.most(false));
        match (one, other) {
            (Some(one), Some(other)) if !self.one_channel() => Some((other.0, other.1.max(one.1))),
            (Some(one), _) => Some(one),
            (None, other) => other,
        }
    }
}

/// An op's busiest channel, by what it takes alone, and its share of the op's bytes and reads in per
/// cent.
pub fn busiest_channel(b: &OpBytes) -> (usize, f64, f64) {
    let loads = b.channel_loads();
    let us = |(bytes, reads): (u64, u64)| {
        (bytes as f64 / CHANNEL_GBPS / 1e3).max(reads as f64 / CHANNEL_READS_PER_US)
    };
    // The first of equals.
    let c = (1..CHANNELS).fold(0, |c, d| if us(loads[d]) > us(loads[c]) { d } else { c });
    let share = |f: fn(&(u64, u64)) -> u64| {
        100.0 * f(&loads[c]) as f64 / loads.iter().map(f).sum::<u64>().max(1) as f64
    };
    (c, share(|l| l.0), share(|l| l.1))
}

/// How many times over an op that moves `moved` bytes goes over the `distinct` ones among them.
/// `None` where those were not counted.
pub fn times_over(moved: u64, distinct: u64) -> Option<f64> {
    (distinct > 0).then_some(moved as f64 / distinct as f64)
}

/// The bytes an op moves beyond one pass over the bytes it touches, reads and writes each.
pub fn excess_bytes(o: &OpInfo) -> u64 {
    let of = |moved: u64, distinct: u64| match distinct {
        0 => 0,
        distinct => moved.saturating_sub(distinct),
    };
    let [read, write] = o.bytes.placed();
    of(read, o.distinct_read) + of(write, o.distinct_write)
}

/// How often an op reads one address before [`ProfileReport`] lists it: more than eight times a unit
/// of a whole card, so that a tensor each unit reads once or a few times is not.
pub const HOT: u64 = 1000;

/// How many times over an op reads or writes the same bytes before [`ProfileReport`] lists it.
pub const REREAD: f64 = 2.0;

/// Whether an op reads or writes the same bytes more than [`REREAD`] times over.
pub fn rereads(o: &OpInfo) -> bool {
    let [read, write] = o.bytes.placed();
    [
        times_over(read, o.distinct_read),
        times_over(write, o.distinct_write),
    ]
    .into_iter()
    .flatten()
    .any(|t| t > REREAD)
}

/// One timed op beside its limits.
struct Timed<'a> {
    index: usize,
    op: &'a OpInfo,
    us: f64,
    replays: usize,
    limits: Limits,
}

impl Timed<'_> {
    fn best(&self) -> f64 {
        self.limits.best().map_or(0.0, |(_, us)| us)
    }

    fn lost(&self) -> f64 {
        self.us - self.best()
    }
}

impl ProfileReport {
    /// A trace's ops against their best possible time: by label, then the ops that lost the most.
    pub(super) fn limits_table(&self, out: &mut String, t: &TraceSamples) {
        let ops: Vec<Timed<'_>> = t
            .ops
            .iter()
            .zip(t.breakdowns())
            .enumerate()
            .filter_map(|(index, (op, b))| {
                Some(Timed {
                    index,
                    op,
                    us: self.us(b?.span),
                    replays: t.by_op[index].times.len(),
                    limits: Limits::of(op, self.ticks_per_us),
                })
            })
            .collect();
        if ops.iter().all(|o| o.limits.best().is_none()) {
            return;
        }
        let heads: String = Limit::ALL
            .iter()
            .map(|l| format!(" {} us |", l.name()))
            .collect();
        let _ = writeln!(
            out,
            "\nBest possible time, from each op's own bytes, reads and products ({} of {} ops \
             timed). `best` is the largest of the limits after it, op by op; `lost` is the time \
             over it, whatever the cause. What an op had read ahead of it is not in its limits.\n\n\
             | label | ops | us | best us | lost us |{heads}\n\
             |---|--:|--:|--:|--:|{}",
            ops.len(),
            t.ops.len(),
            "--:|".repeat(Limit::ALL.len())
        );
        #[derive(Default)]
        struct Sum {
            ops: u64,
            us: f64,
            best: f64,
            limits: [f64; Limit::ALL.len()],
        }
        let mut labels: BTreeMap<&str, Sum> = BTreeMap::new();
        let mut all = Sum::default();
        for o in &ops {
            for s in [labels.entry(o.op.label).or_default(), &mut all] {
                s.ops += 1;
                s.us += o.us;
                s.best += o.best();
                for (a, b) in s.limits.iter_mut().zip(o.limits.us) {
                    *a += b;
                }
            }
        }
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by(|a, b| (b.1.us - b.1.best).total_cmp(&(a.1.us - a.1.best)));
        labels.push(("all", all));
        for (label, s) in &labels {
            let limits: String = s.limits.iter().map(|us| format!(" {us:.1} |")).collect();
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.1} | {:.1} |{limits}",
                named(label),
                s.ops,
                s.us,
                s.best,
                s.us - s.best,
            );
        }
        out.push('\n');
        for l in Limit::ALL {
            let _ = writeln!(out, "- `{}`: {}.", l.name(), l.basis());
        }
        let quiet = ops
            .iter()
            .filter(|o| o.op.flops > 0 && o.op.flop_phases == 0)
            .count();
        if quiet > 0 {
            let _ = writeln!(
                out,
                "- {quiet} ops do arithmetic off the matrix unit, which `math` leaves out."
            );
        }
        let mut worst: Vec<&Timed<'_>> = ops.iter().collect();
        worst.sort_by(|a, b| b.lost().total_cmp(&a.lost()));
        let _ = writeln!(
            out,
            "\nOps by time lost:\n\n| op | label | what | units | replays | us | best us | lost us | \
             best / us | largest limit | GDDR MB | reads | of 64 B | other tiles' L1 reads |\n\
             |--:|---|---|--:|--:|--:|--:|--:|--:|---|--:|--:|--:|--:|"
        );
        for o in worst.into_iter().take(25) {
            let (limit, share) = match o.limits.best() {
                Some((l, us)) => (
                    format!("{}{}", l.name(), if l.only_seen() { " (seen)" } else { "" }),
                    format!("{:.0}%", 100.0 * us / o.us.max(f64::MIN_POSITIVE)),
                ),
                None => ("none known".into(), "-".into()),
            };
            let b = &o.op.bytes;
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} | {:.1} | {:.1} | {:.1} | {share} | {limit} | {:.2} | {} | \
                 {:.0}% | {} |",
                o.index,
                named(o.op.label),
                o.op.what,
                o.op.units,
                o.replays,
                o.us,
                o.best(),
                o.lost(),
                (b.read + b.write) as f64 / 1e6,
                b.reads,
                100.0 * b.sizes[0] as f64 / b.reads.max(1) as f64,
                b.peer_reads,
            );
        }
    }

    /// The ops one GDDR channel holds back: whose busiest channel alone takes longer than any other
    /// limit, by how much longer.
    pub(super) fn channels_table(&self, out: &mut String, t: &TraceSamples) {
        let parts = t.breakdowns();
        let mut held: Vec<(f64, usize, f64, f64)> = t
            .ops
            .iter()
            .enumerate()
            .filter_map(|(i, o)| {
                let l = Limits::of(o, self.ticks_per_us);
                let (one, even) = l.channel();
                l.one_channel().then_some((one - even, i, one, even))
            })
            .collect();
        if held.is_empty() {
            return;
        }
        held.sort_by(|a, b| b.0.total_cmp(&a.0));
        let timed: f64 = held
            .iter()
            .filter_map(|h| parts[h.1])
            .map(|b| self.us(b.span))
            .sum();
        let _ = writeln!(
            out,
            "\nOne memory channel: {} of {} ops are held back by the busiest of the {CHANNELS} GDDR \
             channels more than by anything else counted; those timed took {timed:.1} us. Spread \
             evenly over the channels, they could take {:.1} us less at best.\n\n\
             | op | label | what | us | channel | % of its bytes | % of its reads | reads | bytes a \
             read | different addresses | the one read most, times | its bytes | that channel alone, \
             us | best if spread, us |\n\
             |--:|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
            held.len(),
            t.ops.len(),
            held.iter().map(|h| h.0).sum::<f64>(),
        );
        for (_, i, one, even) in held.into_iter().take(25) {
            let o = &t.ops[i];
            let (channel, bytes, reads) = busiest_channel(&o.bytes);
            let us = parts[i].map_or_else(
                || "not sampled".into(),
                |b| format!("{:.1}", self.us(b.span)),
            );
            let _ = writeln!(
                out,
                "| {i} | {} | {} | {us} | {channel} | {bytes:.0} | {reads:.0} | {} | {:.0} | {} \
                 | {} | {} | {one:.1} | {even:.1} |",
                named(o.label),
                o.what,
                o.bytes.reads,
                o.bytes.read as f64 / o.bytes.reads.max(1) as f64,
                o.reuse.addresses,
                o.reuse.hottest,
                o.reuse.hottest_bytes,
            );
        }
    }

    /// The addresses read most often by one op, from [`HOT`] times on: the same few bytes asked for
    /// over and over, which one channel has to answer. Every op, timed or not: counted.
    pub(super) fn hot_table(&self, out: &mut String, t: &TraceSamples) {
        let mut hot: Vec<(usize, &OpInfo)> = t
            .ops
            .iter()
            .enumerate()
            .filter(|(_, o)| o.reuse.hottest >= HOT)
            .collect();
        if hot.is_empty() {
            return;
        }
        hot.sort_by_key(|(_, o)| std::cmp::Reverse(o.reuse.hottest));
        let _ = writeln!(
            out,
            "\nThe same address again and again: {} of {} ops read one address {HOT} times or more.\n\n\
             | op | label | what | reads | different addresses | reads an address | the one read \
             most, times | its bytes | its channel |\n|--:|---|---|--:|--:|--:|--:|--:|--:|",
            hot.len(),
            t.ops.len(),
        );
        for (i, o) in hot.into_iter().take(25) {
            let reads = o.bytes.reads - o.bytes.program_reads - o.bytes.hidden.reads;
            let r = &o.reuse;
            let _ = writeln!(
                out,
                "| {i} | {} | {} | {reads} | {} | {:.1} | {} | {} | {} |",
                named(o.label),
                o.what,
                r.addresses,
                reads as f64 / r.addresses.max(1) as f64,
                r.hottest,
                r.hottest_bytes,
                r.hottest_channel,
            );
        }
    }

    /// The ops that read or write the same bytes more than [`REREAD`] times over, by the bytes
    /// beyond one pass. Every op of the trace, timed or not: this is counted, not measured.
    pub(super) fn rereads_table(&self, out: &mut String, t: &TraceSamples) {
        if t.ops
            .iter()
            .all(|o| o.distinct_read + o.distinct_write == 0)
        {
            return;
        }
        let mut ops: Vec<(usize, &OpInfo)> = t
            .ops
            .iter()
            .enumerate()
            .filter(|(_, o)| rereads(o))
            .collect();
        ops.sort_by_key(|(_, o)| std::cmp::Reverse(excess_bytes(o)));
        let excess = ops.iter().map(|(_, o)| excess_bytes(o)).sum::<u64>() as f64;
        let _ = writeln!(
            out,
            "\nMoving the same bytes again: {} of {} ops read or write theirs more than {REREAD} \
             times over, {:.1} MB beyond one pass ({:.1} us at {CARD_READ_GBPS} GB/s). Some of it is \
             the algorithm's (a product's rows on many units); it is listed because it costs, not \
             because it is wrong.",
            ops.len(),
            t.ops.len(),
            excess / 1e6,
            excess / CARD_READ_GBPS / 1e3,
        );
        if ops.is_empty() {
            return;
        }
        let _ = writeln!(
            out,
            "\n| op | label | what | read MB | distinct MB | times over | write MB | distinct MB | \
             times over |\n|--:|---|---|--:|--:|--:|--:|--:|--:|"
        );
        let times = |moved, distinct| {
            times_over(moved, distinct).map_or_else(|| "-".to_string(), |t| format!("{t:.1}"))
        };
        for (i, o) in ops.into_iter().take(25) {
            let [read, write] = o.bytes.placed();
            let _ = writeln!(
                out,
                "| {i} | {} | {} | {:.2} | {:.2} | {} | {:.2} | {:.2} | {} |",
                named(o.label),
                o.what,
                read as f64 / 1e6,
                o.distinct_read as f64 / 1e6,
                times(read, o.distinct_read),
                write as f64 / 1e6,
                o.distinct_write as f64 / 1e6,
                times(write, o.distinct_write),
            );
        }
    }

    /// The ops that move rows or blocks an index on the card chooses: how much is counted, where is
    /// not, so the tables by channel and by address leave these moves out.
    pub(super) fn hidden_table(&self, out: &mut String, t: &TraceSamples) {
        let mut ops: Vec<(usize, &OpInfo)> = t
            .ops
            .iter()
            .enumerate()
            .filter(|(_, o)| o.bytes.hidden != Default::default())
            .collect();
        if ops.is_empty() {
            return;
        }
        ops.sort_by_key(|(_, o)| std::cmp::Reverse(o.bytes.hidden.read + o.bytes.hidden.write));
        let _ = writeln!(
            out,
            "\nIndices held on the card, addresses not known: {} of {} ops move rows or blocks that \
             an index on the card chooses. How much they move is counted, at most (an index that \
             repeats is written once, an empty page is not read). Where is not known here, so these \
             moves are in no table by channel, by address or of the same bytes moved again.\n\n\
             | op | label | what | reads | read MB | bytes a read | writes | write MB | all it writes, MB |\n\
             |--:|---|---|--:|--:|--:|--:|--:|--:|",
            ops.len(),
            t.ops.len(),
        );
        for (i, o) in ops.into_iter().take(25) {
            let h = &o.bytes.hidden;
            let _ = writeln!(
                out,
                "| {i} | {} | {} | {} | {:.2} | {:.0} | {} | {:.2} | {:.2} |",
                named(o.label),
                o.what,
                h.reads,
                h.read as f64 / 1e6,
                h.read as f64 / h.reads.max(1) as f64,
                h.writes,
                h.write as f64 / 1e6,
                o.bytes.write as f64 / 1e6,
            );
        }
    }

    /// A trace's GDDR reads by size, by label: whether its bytes come in few large requests or many
    /// small ones.
    pub(super) fn sizes_table(&self, out: &mut String, t: &TraceSamples) {
        let mut labels: BTreeMap<&str, OpBytes> = BTreeMap::new();
        for o in &t.ops {
            labels.entry(o.label).or_default().add(&o.bytes);
        }
        let mut labels: Vec<_> = labels
            .into_iter()
            .filter(|(_, b)| b.reads + b.l1_reads > 0)
            .collect();
        if labels.is_empty() {
            return;
        }
        labels.sort_by_key(|(_, b)| std::cmp::Reverse(b.reads));
        let heads: String = READ_SIZES.iter().map(|s| format!(" to {s} B |")).collect();
        let _ = writeln!(
            out,
            "\nReads by size (every op, timed or not): GDDR reads, then reads of a tile's L1, which \
             GDDR does not see.\n\n| label | GDDR reads | bytes a read |{heads} L1 reads | of other \
             tiles | their MB |\n|---|--:|--:|{}--:|--:|--:|",
            "--:|".repeat(READ_SIZES.len())
        );
        for (label, b) in labels {
            let sizes: String = b.sizes.iter().map(|n| format!(" {n} |")).collect();
            let _ = writeln!(
                out,
                "| {} | {} | {:.0} |{sizes} {} | {} | {:.2} |",
                named(label),
                b.reads,
                b.read as f64 / b.reads.max(1) as f64,
                b.l1_reads,
                b.peer_reads,
                b.peer_bytes as f64 / 1e6,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::entries::Core;
    use super::super::*;
    use super::*;
    use tt_isa::dm::words;

    const TICKS: f64 = 1350.0;

    fn read(len: u32) -> [u32; 8] {
        words::Move {
            op: words::MoveOp::Read,
            channel: 0,
            port: 0,
            offset: 0,
            l1: 0x2_0000,
            len,
        }
        .encode()
    }

    /// An op whose every unit runs `entries`, the GDDR reads going round the channels.
    fn op_of(entries: &[[u32; 8]], units: u16) -> OpInfo {
        let mut bytes = OpBytes::default();
        let unit_bytes: Vec<(u16, OpBytes)> = (0..units)
            .map(|u| {
                let mut unit = OpBytes::default();
                for (i, mut e) in entries.iter().copied().enumerate() {
                    words::Move::edit(&mut e, |m| {
                        if m.op == words::MoveOp::Read {
                            m.channel = ((i + u as usize) % CHANNELS) as u32;
                        }
                    });
                    unit.count_on(&[e], Some((1, 2)), Core::B, None);
                }
                bytes.add(&unit);
                (u, unit)
            })
            .collect();
        OpInfo {
            label: "x",
            what: "y",
            units: units as usize,
            bytes,
            unit_bytes,
            ..OpInfo::default()
        }
    }

    /// The same bytes in large and in small reads: bytes bind the first, reads the second, at the
    /// rates the card was measured at (64-byte reads on 120 units: ~45 GB/s).
    #[test]
    fn the_same_bytes_bind_by_bytes_or_by_reads() {
        let large = op_of(&[read(16384); 4], 120);
        let small = op_of(&vec![read(64); 1024], 120);
        assert_eq!(large.bytes.read, small.bytes.read);
        let (l, s) = (Limits::of(&large, TICKS), Limits::of(&small, TICKS));
        assert_eq!(l.get(Limit::Bytes), s.get(Limit::Bytes));
        assert_eq!(l.best().unwrap().0, Limit::Bytes);
        let (limit, us) = s.best().unwrap();
        assert_eq!(limit, Limit::Reads);
        assert!(limit.only_seen());
        let rate = small.bytes.read as f64 / us / 1e3;
        assert!((44.0..46.0).contains(&rate), "{rate} GB/s");
        assert_eq!(large.bytes.sizes, [0, 0, 0, 0, 480]);
        assert_eq!(small.bytes.sizes, [1024 * 120, 0, 0, 0, 0]);
    }

    /// One unit doing all of it is bound by itself, not by the card.
    #[test]
    fn one_unit_is_bound_by_its_own_rate() {
        let bytes = Limits::of(&op_of(&vec![read(16384); 64], 1), TICKS);
        assert_eq!(bytes.best().unwrap().0, Limit::UnitBytes);
        let reads = Limits::of(&op_of(&vec![read(64); 4096], 1), TICKS);
        let (limit, us) = reads.best().unwrap();
        assert_eq!(limit, Limit::UnitReads);
        assert!((us - 4096.0 * 100.0 / TICKS).abs() < 1e-9);
    }

    /// A product's time at its fidelity: two phases take twice as long as one. An op that moves
    /// nothing and multiplies nothing has no limit, and is not called fast or slow.
    #[test]
    fn math_is_held_to_the_fidelitys_phases() {
        let of = |phases: u64| {
            Limits::of(
                &OpInfo {
                    flops: 663_600_000,
                    flop_phases: 663_600_000 * phases,
                    ..OpInfo::default()
                },
                TICKS,
            )
        };
        let (one, two) = (of(1).best().unwrap(), of(2).best().unwrap());
        assert_eq!(one.0, Limit::Math);
        assert!((one.1 - 1.0).abs() < 1e-9, "{one:?}");
        assert!((two.1 - 2.0).abs() < 1e-9, "{two:?}");
        assert_eq!(Limits::of(&OpInfo::default(), TICKS).best(), None);
    }

    /// What was read ahead ran under other ops: it is in no limit of the op's own.
    #[test]
    fn reads_ahead_are_not_held_against_the_op() {
        let mut o = op_of(&[read(16384); 4], 1);
        for b in [&mut o.bytes, &mut o.unit_bytes[0].1] {
            b.ahead = b.read;
            b.ahead_reads = b.reads;
            b.ahead_endpoint = b.endpoint;
            b.ahead_channel_reads = b.channel_reads;
        }
        assert_eq!(Limits::of(&o, TICKS).best(), None);
    }

    /// A tile's reads of its own L1 and of another's: only the second is the NoC's.
    #[test]
    fn reads_of_other_tiles_are_told_from_its_own() {
        let l1 = |x, y| {
            words::L1Read {
                x,
                y,
                from: 0x2_0000,
                to: 0x3_0000,
                len: 256,
            }
            .encode()
        };
        let entries = [l1(1, 2), l1(3, 2), l1(3, 2)];
        let o = op_of(&entries, 1);
        assert_eq!((o.bytes.l1_reads, o.bytes.reads), (3, 0));
        assert_eq!((o.bytes.peer_reads, o.bytes.peer_bytes), (2, 512));
        let mut unknown = OpBytes::default();
        unknown.count(&entries);
        assert_eq!((unknown.l1_reads, unknown.peer_reads), (3, 0));
    }

    /// The Qwen4 mask step: it read 34,611,200 bytes of a mask of 4,259,840. **Control:** an op that
    /// reads its bytes once, and one whose distinct bytes were not counted, are not listed.
    #[test]
    fn an_op_that_reads_its_tensor_eight_times_over_is_listed() {
        let op = |label, read, distinct_read| OpInfo {
            label,
            bytes: OpBytes {
                read,
                write: 34_078_720,
                ..OpBytes::default()
            },
            distinct_read,
            distinct_write: 34_078_720,
            ..OpInfo::default()
        };
        let mask = op("mask", 34_611_200, 4_259_840);
        let once = op("once", 34_611_200, 34_611_200);
        let unknown = op("unknown", 34_611_200, 0);
        assert!(rereads(&mask) && !rereads(&once) && !rereads(&unknown));
        assert_eq!(excess_bytes(&mask), 34_611_200 - 4_259_840);
        assert_eq!(excess_bytes(&unknown), 0);
        let mut out = String::new();
        ProfileReport::default().rereads_table(
            &mut out,
            &TraceSamples {
                ops: vec![once, mask, unknown],
                ..TraceSamples::default()
            },
        );
        assert!(out.contains("1 of 3 ops"), "{out}");
        assert!(
            out.contains("| 1 | mask |  | 34.61 | 4.26 | 8.1 | 34.08 | 34.08 | 1.0 |"),
            "{out}"
        );
        assert!(!out.contains("| once |"), "{out}");
    }

    /// The table ranks by time lost, not by time taken: `long` takes more and loses less. It says
    /// when a limit's rate is only the best seen.
    #[test]
    fn ops_are_ranked_by_the_time_they_lost() {
        let time = |us| {
            let time = OpTime {
                span: us,
                ..OpTime::default()
            };
            OpSamples {
                times: vec![time],
                ..OpSamples::default()
            }
        };
        // At one tick a microsecond a unit's read costs 100 us: 80 reads take 8,000, 64 6,400.
        let t = TraceSamples {
            ops: vec![
                OpInfo {
                    label: "long",
                    ..op_of(&vec![read(16384); 80], 120)
                },
                OpInfo {
                    label: "wasteful",
                    ..op_of(&vec![read(64); 64], 120)
                },
            ],
            by_op: vec![time(8010), time(6500)],
            ..TraceSamples::default()
        };
        let report = ProfileReport {
            ticks_per_us: 1.0,
            ..ProfileReport::default()
        };
        let mut out = String::new();
        report.limits_table(&mut out, &t);
        let ranked = out.split("Ops by time lost").nth(1).unwrap();
        let at = |label: &str| {
            ranked
                .find(label)
                .unwrap_or_else(|| panic!("{label}: {out}"))
        };
        assert!(at("| wasteful |") < at("| long |"), "{out}");
        assert!(ranked.contains("unit_reads (seen)"), "{out}");
        assert!(out.contains("never measured"), "{out}");
    }

    /// Thirty-three units each reading one tensor whole, as the one-op grouped norm read its input:
    /// each byte counted once, whichever unit read it, records expanded like plain entries, and
    /// another channel's same offset another byte.
    #[test]
    fn a_tensor_every_unit_reads_is_counted_once() {
        let at = |channel, offset| {
            words::Move {
                op: words::MoveOp::Read,
                channel,
                port: 0,
                offset,
                l1: 0x2_0000,
                len: 4096,
            }
            .encode()
        };
        let tensor = [at(0, 0), at(0, 4096), at(1, 0)];
        let mut touched = Touched::default();
        let mut bytes = OpBytes::default();
        for _ in 0..33 {
            bytes.count_on(&tensor, None, Core::B, Some(&mut touched));
        }
        bytes.count_on(
            &[words::Move {
                op: words::MoveOp::Write,
                channel: 0,
                port: 0,
                offset: 0,
                l1: 0x2_0000,
                len: 64,
            }
            .encode()],
            None,
            Core::Nc,
            Some(&mut touched),
        );
        let [read, write] = touched.distinct();
        assert_eq!((read, write), (3 * 4096, 64));
        assert_eq!(times_over(bytes.read, read), Some(33.0));
        assert_eq!(times_over(bytes.write, write), Some(1.0));
    }

    /// Qwen4's hybrid layer at 256 rows (card 0, profile `1797747470`, read again from its files):
    /// six products read 64 bytes at a time, most of them from channel 0, and took a quarter of the
    /// time covered. By bytes alone channel 0 explains a tenth of it. They come out on top,
    /// over the trace's largest reader and an op of many small reads on every channel.
    #[test]
    fn ops_reading_from_one_channel_come_out_on_top() {
        // Op, span us, 64-byte reads, per cent of them from channel 0.
        const SIX: [(u32, f64, u32, u32); 6] = [
            (70, 1067.9, 147_456, 81),
            (73, 1047.8, 131_072, 89),
            (77, 543.4, 73_728, 81),
            (80, 532.5, 65_536, 89),
            (86, 273.4, 40_960, 65),
            (89, 258.4, 32_768, 78),
        ];
        let op_of = |label: &'static str, channels: [u32; CHANNELS], bytes: u32| {
            let mut unit = OpBytes::default();
            for (c, &n) in channels.iter().enumerate() {
                for _ in 0..n {
                    unit.count_on(
                        &[words::Move {
                            op: words::MoveOp::Read,
                            channel: c as u32,
                            port: 0,
                            offset: 0,
                            l1: 0x2_0000,
                            len: bytes,
                        }
                        .encode()],
                        None,
                        Core::B,
                        None,
                    );
                }
            }
            // Its units share it evenly, so no unit's own limit binds.
            let share = OpBytes {
                read: unit.read / 120,
                reads: unit.reads / 120,
                ..OpBytes::default()
            };
            OpInfo {
                label,
                bytes: unit,
                unit_bytes: (0..120).map(|u| (u, share)).collect(),
                ..OpInfo::default()
            }
        };
        let mut t = TraceSamples::default();
        let mut push = |o: OpInfo, us: f64| {
            t.ops.push(o);
            t.by_op.push(OpSamples {
                times: vec![OpTime {
                    span: (us * 1350.0) as u64,
                    ..OpTime::default()
                }],
                ..OpSamples::default()
            });
        };
        push(op_of("large", [7_000; CHANNELS], 2112), 400.0);
        push(op_of("small", [20_000; CHANNELS], 64), 400.0);
        for (_, us, reads, share) in SIX {
            let first = reads * share / 100;
            let mut channels = [(reads - first) / 7; CHANNELS];
            channels[0] = first;
            push(op_of("one channel", channels, 64), us);
        }
        for (o, (_, us, ..)) in t.ops[2..].iter().zip(SIX) {
            let l = Limits::of(o, 1350.0);
            let (limit, best) = l.best().unwrap();
            assert_eq!(limit, Limit::ChannelReads);
            assert!((0.8..1.0).contains(&(best / us)), "{best} of {us}");
            assert!(l.get(Limit::ChannelBytes) < 0.15 * us);
        }
        let report = ProfileReport {
            ticks_per_us: 1350.0,
            ..ProfileReport::default()
        };
        let mut out = String::new();
        report.channels_table(&mut out, &t);
        assert!(out.contains("6 of 8 ops are held back"), "{out}");
        let mut rows: Vec<usize> = out
            .lines()
            .filter(|l| l.contains("| one channel |"))
            .map(|l| l.split('|').nth(1).unwrap().trim().parse().unwrap())
            .collect();
        rows.sort_unstable();
        assert_eq!(rows, [2, 3, 4, 5, 6, 7], "{out}");
        assert!(
            !out.contains("| large |") && !out.contains("| small |"),
            "{out}"
        );
        assert!(out.contains("| 0 | 81 | 81 | 147"), "{out}");
    }

    /// 114,688 of an op's reads are of two 64-byte addresses on channel 0, a row of zeros, beside
    /// data read once: the address read most says so, and half of what it writes it reads again.
    /// **Control:** the data alone has no address read twice and nothing read back.
    #[test]
    fn one_row_of_zeros_read_for_every_padded_row_is_named() {
        let read = |channel, at| {
            words::Move {
                op: words::MoveOp::Read,
                channel,
                port: 0,
                offset: at,
                l1: 0x2_0000,
                len: 64,
            }
            .encode()
        };
        let data: Vec<[u32; 8]> = (0..16_384)
            .map(|i| read(i % 8, 0x10_0000 + i * 64))
            .collect();
        let zeros = (0..114_688).map(|i| read(0, 64 * (i % 2)));
        let written = words::Move {
            op: words::MoveOp::Write,
            channel: 1,
            port: 0,
            offset: 0x10_0000 + 64,
            l1: 0x2_0000,
            len: 128,
        }
        .encode();
        let reuse = |entries: &[[u32; 8]]| {
            let (mut b, mut t) = (OpBytes::default(), Touched::default());
            b.count_on(entries, None, Core::B, Some(&mut t));
            t.reuse()
        };
        let clean = reuse(&data);
        assert_eq!(
            (clean.addresses, clean.hottest, clean.read_back),
            (16_384, 1, 0)
        );
        let mut all = data;
        all.extend(zeros);
        all.push(written);
        let r = reuse(&all);
        assert_eq!(
            (r.addresses, r.hottest, r.hottest_bytes),
            (16_386, 57_344, 64)
        );
        assert_eq!((r.hottest_channel, r.read_back), (0, 64));
    }

    /// Records whose rows or block an index on the card chooses, at indices that are not zero: what
    /// is counted is what the mover moves at those indices, no channel or address is claimed for
    /// it, and an indexed gather's `A`, which no index moves, keeps its place. **Controls:** the
    /// mover's own addresses differ from the host's at index 0, which would have been claimed; and
    /// a repeated index writes less than is counted, never more.
    #[test]
    fn rows_an_index_chooses_are_counted_and_not_placed() {
        use tt_isa::dm::{face_index, record, TILE_SLOT};
        const IDX: u32 = 0x3_0000;
        let x = record::TensorRef {
            n: 8,
            channels: core::array::from_fn(|c| c as u8),
            base: [0x10_0000; 8],
            ct: 2,
            ..Default::default()
        };
        let [x0, x1] = x.encode();
        let word = |r: u32| IDX + 16 + 4 * face_index(0, r as usize) as u32;
        // What the mover emits when its L1 holds `ids`.
        let mover = |rec: &[[u32; 8]], ids: &[u32], write: bool| {
            let index = |at| {
                let r = (0..32).find(|&r| word(r) == at).expect("an index's word");
                ids[r as usize]
            };
            let mut out: Vec<[u32; 8]> = Vec::new();
            let emit = |e| {
                out.push(e);
                Ok(())
            };
            match write {
                true => record::expand_writes(rec, index, emit),
                false => record::expand_reads(rec, index, emit),
            }
            .unwrap();
            out
        };
        let count = |rec: &[[u32; 8]]| {
            let (mut b, mut t) = (OpBytes::default(), Touched::default());
            b.count_on(rec, None, Core::B, Some(&mut t));
            (b, t)
        };
        let bytes = |moves: &[[u32; 8]]| -> u64 {
            let moves = moves.iter().filter_map(words::Move::of);
            moves.map(|m| u64::from(m.len)).sum()
        };
        let places = |moves: &[[u32; 8]]| {
            let moves = moves.iter().filter_map(words::Move::of);
            let mut p: Vec<_> = moves.map(|m| (m.channel, m.offset)).collect();
            p.sort_unstable();
            p.dedup();
            p
        };
        // Rows of every tile row and channel, no two alike.
        let ids: Vec<u32> = (0..32).map(|r| (r * 37 + 5) % 256).collect();
        let zeros = [0; 32];

        let select = [
            record::SelectRows {
                idx_at: IDX,
                count: 32,
                bound: 256,
                j0: 0,
                cols: 2,
                stage_at: 0x2_0000,
                word: record::SelectRowsWord::default(),
            }
            .encode(),
            x0,
            x1,
        ];
        let (b, mut t) = count(&select);
        let moved = mover(&select, &ids, false);
        assert_eq!((b.reads, b.read), (moved.len() as u64, bytes(&moved)));
        assert_eq!((b.hidden.reads, b.hidden.read), (b.reads, b.read));
        assert_eq!((b.channel_reads, b.placed()), ([0; CHANNELS], [0, 0]));
        assert_eq!((t.reuse(), t.distinct()), (Reuse::default(), [0, 0]));
        assert!(places(&moved).len() > 8 * places(&mover(&select, &zeros, false)).len());

        let scatter = [
            record::ScatterRows {
                idx_at: IDX,
                count: 32,
                bound: 256,
                j0: 0,
                cols: 2,
                stage_at: 0x2_0000,
                word: record::ScatterRowsWord::default(),
            }
            .encode(),
            x0,
            x1,
        ];
        let (b, t) = count(&scatter);
        let moved = mover(&scatter, &ids, true);
        assert_eq!((b.writes, b.write), (moved.len() as u64, bytes(&moved)));
        assert_eq!((b.hidden.writes, b.hidden.write), (b.writes, b.write));
        assert_eq!((b.channel_writes, t.distinct()), ([0; CHANNELS], [0, 0]));
        // A run of rows goes as whole tiles: fewer writes of the same bytes.
        let run: Vec<u32> = (64..96).collect();
        assert_eq!(bytes(&mover(&scatter, &run, true)), b.write);
        // The host's own expansion, and any repeat, write less.
        assert_eq!(bytes(&mover(&scatter, &zeros, true)), b.write / 32);

        let kt = 2;
        let gather = [
            record::Gather {
                op: record::GatherOp::Indexed,
                word: record::GatherWord::new(kt),
                a_at: 0x2_0000,
                b_at: 0x6_0000,
                i0: 0,
                rows: 1,
                j0: 0,
                cols: 2,
            }
            .encode(),
            x0,
            x1,
            x0,
            x1,
            record::IndexedBy {
                idx_at: IDX,
                r: 7,
                block: kt,
                bound: 4,
                mode: record::GATHER_INDEXED_ROWS,
                skip: 0,
            }
            .encode(),
        ];
        let (b, t) = count(&gather);
        let moved = mover(
            &gather,
            &{
                let mut i = zeros;
                i[7] = 3;
                i
            },
            false,
        );
        assert_eq!((b.reads, b.read), (moved.len() as u64, bytes(&moved)));
        let (a, kt) = (u64::from(kt) * TILE_SLOT, u64::from(kt));
        assert_eq!((b.hidden.reads, b.hidden.read), (2 * kt, 2 * a));
        assert_eq!((b.placed(), t.distinct()), ([a, 0], [a, 0]));
    }
}
