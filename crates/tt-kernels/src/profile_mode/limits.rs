//! The least time an op could take, limit by limit, beside the time it took; and what it reads and
//! writes against the distinct bytes it touches.
//!
//! Each limit is one resource at its best rate with everything else free. They are kept apart, each
//! with where its rate comes from ([`Limit::basis`]), so a wrong constant shows as a column that
//! cannot be right and does not disappear into a maximum. The largest is the op's best possible
//! time ([`Limits::best`]); what its span has over that is the time lost, to whatever cause.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::{named, OpBytes, OpInfo, ProfileReport, TraceSamples, CARD_READ_GBPS, READ_SIZES};

/// The most GDDR reads a second the card has been seen to serve, in reads a microsecond: 120 units
/// each reading 64 bytes at a time (`silicon-operating-notes.md`, runs `1797727767`,
/// `1797727871`). What our units got, not a proven limit of the memory.
pub const CARD_READS_PER_US: f64 = 700.0;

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
    /// Its busiest unit's bytes read, at one unit's rate.
    UnitBytes,
    /// Its busiest unit's reads, at the mover's least cost a read.
    UnitReads,
    /// Its products, on every matrix unit at their fidelity.
    Math,
}

impl Limit {
    pub const ALL: [Limit; 5] = [
        Limit::Bytes,
        Limit::Reads,
        Limit::UnitBytes,
        Limit::UnitReads,
        Limit::Math,
    ];

    /// Its column's name: `ops.tsv`'s is `limit_<name>_us`.
    pub const fn name(self) -> &'static str {
        match self {
            Limit::Bytes => "bytes",
            Limit::Reads => "reads",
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
        matches!(self, Limit::Reads | Limit::UnitReads)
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

    /// The binding limit and its time: the op's best possible time. `None` for an op with none (it
    /// moves nothing through GDDR and does no product).
    pub fn best(&self) -> Option<(Limit, f64)> {
        Limit::ALL
            .into_iter()
            .map(|l| (l, self.get(l)))
            .filter(|&(_, us)| us > 0.0)
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }
}

/// How many times over an op that moves `moved` bytes goes over the `distinct` ones among them.
/// `None` where those were not counted.
pub fn times_over(moved: u64, distinct: u64) -> Option<f64> {
    (distinct > 0).then(|| moved as f64 / distinct as f64)
}

/// The bytes an op moves beyond one pass over the bytes it touches, reads and writes each.
pub fn excess_bytes(o: &OpInfo) -> u64 {
    let of = |moved: u64, distinct: u64| match distinct {
        0 => 0,
        distinct => moved.saturating_sub(distinct),
    };
    of(o.bytes.tensor_read(), o.distinct_read) + of(o.bytes.write, o.distinct_write)
}

/// How many times over an op reads or writes the same bytes before [`ProfileReport`] lists it.
pub const REREAD: f64 = 2.0;

/// Whether an op reads or writes the same bytes more than [`REREAD`] times over.
pub fn rereads(o: &OpInfo) -> bool {
    [
        times_over(o.bytes.tensor_read(), o.distinct_read),
        times_over(o.bytes.write, o.distinct_write),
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
        let ops: Vec<Timed> = t
            .ops
            .iter()
            .zip(t.breakdowns())
            .enumerate()
            .filter_map(|(index, (op, b))| {
                Some(Timed {
                    index,
                    op,
                    us: self.us(b?.span),
                    replays: t.samples[index].len(),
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
        let mut worst: Vec<&Timed> = ops.iter().collect();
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
            times_over(moved, distinct).map_or("-".to_string(), |t| format!("{t:.1}"))
        };
        for (i, o) in ops.into_iter().take(25) {
            let _ = writeln!(
                out,
                "| {i} | {} | {} | {:.2} | {:.2} | {} | {:.2} | {:.2} | {} |",
                named(o.label),
                o.what,
                o.bytes.tensor_read() as f64 / 1e6,
                o.distinct_read as f64 / 1e6,
                times(o.bytes.tensor_read(), o.distinct_read),
                o.bytes.write as f64 / 1e6,
                o.distinct_write as f64 / 1e6,
                times(o.bytes.write, o.distinct_write),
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
    use tt_isa::dm::op;

    const TICKS: f64 = 1350.0;

    fn read(len: u32) -> [u32; 8] {
        [op::READ, 0, 0, 0, 0x2_0000, len, 0, 0]
    }

    /// An op whose every unit runs `entries`.
    fn op_of(entries: &[[u32; 8]], units: u16) -> OpInfo {
        let mut unit = OpBytes::default();
        unit.count_on(entries, Some((1, 2)), Core::B, None);
        let mut bytes = OpBytes::default();
        for _ in 0..units {
            bytes.add(&unit);
        }
        OpInfo {
            label: "x",
            what: "y",
            units: units as usize,
            bytes,
            unit_bytes: (0..units).map(|u| (u, unit)).collect(),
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
        }
        assert_eq!(Limits::of(&o, TICKS).best(), None);
    }

    /// A tile's reads of its own L1 and of another's: only the second is the NoC's.
    #[test]
    fn reads_of_other_tiles_are_told_from_its_own() {
        let l1 = |x, y| [op::READ_L1, x, y, 0x2_0000, 0x3_0000, 256, 0, 0];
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
            vec![OpTime {
                span: us,
                ..OpTime::default()
            }]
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
            samples: vec![time(8010), time(6500)],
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
        let at = |channel, offset| [op::READ, channel, 0, offset, 0x2_0000, 4096, 0, 0];
        let tensor = [at(0, 0), at(0, 4096), at(1, 0)];
        let mut touched = Touched::default();
        let mut bytes = OpBytes::default();
        for _ in 0..33 {
            bytes.count_on(&tensor, None, Core::B, Some(&mut touched));
        }
        bytes.count_on(
            &[[op::WRITE, 0, 0, 0, 0x2_0000, 64, 0, 0]],
            None,
            Core::Nc,
            Some(&mut touched),
        );
        let [read, write] = touched.distinct();
        assert_eq!((read, write), (3 * 4096, 64));
        assert_eq!(times_over(bytes.read, read), Some(33.0));
        assert_eq!(times_over(bytes.write, write), Some(1.0));
    }
}
