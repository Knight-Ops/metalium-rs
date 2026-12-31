//! The movers' entries: how many an op puts on each unit, by the core that steps through them and by
//! what they are, and what it costs that the units' shares are uneven. Every op's barrier waits
//! for its slowest unit, so a trace's path through its entries is each op's busiest unit summed over
//! the ops, not any one unit's total.

use std::fmt::Write as _;

use super::{named, OpBytes, OpInfo, ProfileReport, TraceSamples};
use tt_isa::dm::{op, record};

/// The two cores that step through entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Core {
    /// Runs the unit's own stream and every `PAIR` section's reads.
    B,
    /// Runs the `PAIR` sections' writes.
    Nc,
}

impl Core {
    pub const ALL: [Core; 2] = [Core::B, Core::Nc];

    pub const fn name(self) -> &'static str {
        match self {
            Core::B => "b",
            Core::Nc => "nc",
        }
    }
}

/// What an entry does. Every entry slot is of one kind, so the kinds add up to the slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Read,
    Write,
    /// L1 to L1 over the NoC.
    L1,
    /// In the unit's own L1: copies, fills, tilizing, index picks.
    Copy,
    /// The slots of records, each of which the mover expands into many reads or writes.
    Record,
    /// Flow control between the movers and the kernels, and between units.
    Credit,
    /// Starting kernels, writing their parameters, waiting for them.
    Kernel,
    /// Waits for reads or writes to land, and barriers.
    Wait,
    /// Naming a `PAIR`'s two sections.
    Pair,
    /// Copies of programs back into the cache in the middle of a replay.
    Program,
    Other,
}

impl Kind {
    pub const COUNT: usize = 11;
    pub const ALL: [Kind; Self::COUNT] = [
        Kind::Read,
        Kind::Write,
        Kind::L1,
        Kind::Copy,
        Kind::Record,
        Kind::Credit,
        Kind::Kernel,
        Kind::Wait,
        Kind::Pair,
        Kind::Program,
        Kind::Other,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Kind::Read => "read",
            Kind::Write => "write",
            Kind::L1 => "l1",
            Kind::Copy => "copy",
            Kind::Record => "record",
            Kind::Credit => "credit",
            Kind::Kernel => "kernel",
            Kind::Wait => "wait",
            Kind::Pair => "pair",
            Kind::Program => "program",
            Kind::Other => "other",
        }
    }

    /// The kind of the entry, or of the record, that begins with `e`.
    pub fn of(e: &[u32; 8]) -> Kind {
        if crate::trace::program_copy(e).is_some() {
            return Kind::Program;
        }
        if record::is_record(e[0]) {
            return Kind::Record;
        }
        match e[0] {
            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => Kind::Read,
            op::WRITE => Kind::Write,
            op::WRITE_L1 | op::WRITE_L1_MCAST | op::READ_L1 => Kind::L1,
            op::COPY_WORDS
            | op::COPY_HALFWORDS
            | op::FILL_HALFWORDS
            | op::FILL
            | op::INDEX_PICK
            | op::COMPACT
            | op::TILIZE
            | op::UNTILIZE => Kind::Copy,
            op::CB | op::SHARED | op::RELEASED | op::CREDIT | op::WAIT_CREDIT => Kind::Credit,
            op::KERNEL | op::LAUNCH | op::KERNEL_WAIT | op::POKE | op::CHECK_FLAGS => Kind::Kernel,
            op::WAIT | op::BARRIER => Kind::Wait,
            op::PAIR | op::PAIR_CALL => Kind::Pair,
            _ => Kind::Other,
        }
    }
}

/// Entry slots by [`Core::ALL`] and [`Kind::ALL`].
pub type Kinds = [[u64; Kind::COUNT]; 2];

/// One count over a trace's units: its sum, its largest and its median unit, over all of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Share {
    pub total: u64,
    pub max: u64,
    pub median: u64,
}

impl Share {
    /// `counts` are those of the units that have some, of `units`.
    fn of(mut counts: Vec<u64>, units: usize) -> Share {
        counts.resize(units.max(counts.len()), 0);
        counts.sort_unstable();
        Share {
            total: counts.iter().sum(),
            max: counts.last().copied().unwrap_or(0),
            median: counts.get(counts.len() / 2).copied().unwrap_or(0),
        }
    }
}

/// An op's entries over the units of its trace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Entries {
    /// The trace's units, and those the op has entries on.
    pub units: u32,
    pub used: u32,
    /// Slots of both cores, and of each ([`Core::ALL`]).
    pub all: Share,
    pub core: [Share; 2],
    /// What each core runs once its records are expanded: an entry counts one, a record as many
    /// as it expands to.
    pub steps: [Share; 2],
    /// Slots by kind, over the units and on the unit with the most.
    pub kinds: Kinds,
    pub kinds_busiest: Kinds,
    /// What core B works through value by value ([`super::mover::Soft::ALL`]), over the units.
    pub soft: [Share; super::mover::Soft::COUNT],
}

impl Entries {
    /// From each unit's counts, of a trace on `units` units.
    pub fn of(per_unit: &[(u16, OpBytes)], units: usize) -> Entries {
        let share = |f: &dyn Fn(&OpBytes) -> u64| {
            Share::of(per_unit.iter().map(|(_, b)| f(b)).collect(), units)
        };
        let core = |b: &OpBytes, c: usize| b.slots[c].iter().map(|&n| u64::from(n)).sum::<u64>();
        let mut out = Entries {
            units: units as u32,
            used: per_unit.iter().filter(|(_, b)| b.listed > 0).count() as u32,
            all: share(&|b| b.listed),
            core: [share(&|b| core(b, 0)), share(&|b| core(b, 1))],
            steps: [
                share(&|b| u64::from(b.steps[0])),
                share(&|b| u64::from(b.steps[1])),
            ],
            ..Entries::default()
        };
        for (k, s) in out.soft.iter_mut().enumerate() {
            *s = share(&|b| u64::from(b.soft[k]));
        }
        for (_, b) in per_unit {
            add(&mut out.kinds, b);
        }
        // The first of equals, so a plan says the same twice.
        let busiest = per_unit
            .iter()
            .max_by_key(|(u, b)| (b.listed, std::cmp::Reverse(*u)));
        if let Some((_, b)) = busiest {
            add(&mut out.kinds_busiest, b);
        }
        out
    }

    /// `share`'s mean over every unit of the trace, those the op leaves idle too.
    pub fn mean(&self, share: &Share) -> f64 {
        share.total as f64 / f64::from(self.units.max(1))
    }
}

/// Add `b`'s slots to `kinds`.
pub fn add(kinds: &mut Kinds, b: &OpBytes) {
    for (core, slots) in kinds.iter_mut().zip(&b.slots) {
        for (k, n) in core.iter_mut().zip(slots) {
            *k += u64::from(*n);
        }
    }
}

/// A trace's path through its entries: each op's busiest unit summed over the ops, beside what it
/// would be if every op's entries lay evenly on all units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Path {
    pub busiest: f64,
    pub mean: f64,
}

impl Path {
    /// Over `ops`, of the count `share` picks.
    pub fn of<'a>(
        ops: impl Iterator<Item = &'a Entries>,
        share: impl Fn(&Entries) -> Share,
    ) -> Path {
        ops.fold(Path::default(), |p, e| {
            let s = share(e);
            Path {
                busiest: p.busiest + s.max as f64,
                mean: p.mean + e.mean(&s),
            }
        })
    }

    /// What uneven shares add to the path, in entries.
    pub fn uneven(&self) -> f64 {
        self.busiest - self.mean
    }
}

impl ProfileReport {
    /// What the movers step through: the trace's path by core, and the ops whose units' shares are
    /// the most uneven, beside their time.
    pub(super) fn entries_table(&self, out: &mut String, t: &TraceSamples) {
        let all = || t.ops.iter().map(|o| &o.load);
        let whole = Path::of(all(), |e| e.all);
        if whole.busiest == 0.0 {
            return;
        }
        let _ = writeln!(
            out,
            "\nThe movers' entries. Every op waits for its slowest unit, so the trace's path is each \
             op's busiest unit, summed: {:.0} entries, where an even deal over {} units would be \
             {:.0}. The uneven part is {:.1}% of the path. `run`: the same once records are \
             expanded, which is what the mover does one at a time.\n\n\
             | core | path, entries | even | uneven | path, run | even | uneven |\n\
             |---|--:|--:|--:|--:|--:|--:|",
            whole.busiest,
            all().map(|e| e.units).max().unwrap_or(0),
            whole.mean,
            100.0 * whole.uneven() / whole.busiest,
        );
        for (c, core) in Core::ALL.into_iter().enumerate() {
            let held = Path::of(all(), |e| e.core[c]);
            let run = Path::of(all(), |e| e.steps[c]);
            let _ = writeln!(
                out,
                "| {} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} |",
                core.name().to_uppercase(),
                held.busiest,
                held.mean,
                held.uneven(),
                run.busiest,
                run.mean,
                run.uneven()
            );
        }
        let mut ops: Vec<(usize, &OpInfo)> = t.ops.iter().enumerate().collect();
        let uneven = |o: &OpInfo| o.load.all.max as f64 - o.load.mean(&o.load.all);
        ops.sort_by(|a, b| uneven(b.1).total_cmp(&uneven(a.1)));
        let _ = writeln!(
            out,
            "\n| op | label | what | units | busiest unit's entries | mean | B | NC | B run | NC run \
             | most of them | span us |\n|--:|---|---|--:|--:|--:|--:|--:|--:|--:|---|--:|"
        );
        let parts = t.breakdowns();
        for (i, o) in ops.into_iter().take(25) {
            let e = &o.load;
            let span = parts.get(i).and_then(Option::as_ref).map_or_else(
                || "not sampled".into(),
                |b| format!("{:.1}", self.us(b.span)),
            );
            let _ = writeln!(
                out,
                "| {i} | {} | {} | {} | {} | {:.0} | {} | {} | {} | {} | {} | {span} |",
                named(o.label),
                o.what,
                e.used,
                e.all.max,
                e.mean(&e.all),
                e.core[0].max,
                e.core[1].max,
                e.steps[0].max,
                e.steps[1].max,
                most(&e.kinds_busiest),
            );
        }
    }
}

/// The two largest kinds of `kinds` with their shares, `B read 61%, NC write 30%`.
pub fn most(kinds: &Kinds) -> String {
    let all: u64 = kinds.iter().flatten().sum();
    let mut by: Vec<(u64, String)> = Core::ALL
        .into_iter()
        .zip(kinds)
        .flat_map(|(c, k)| {
            Kind::ALL
                .into_iter()
                .zip(k)
                .map(move |(kind, &n)| (n, format!("{} {}", c.name().to_uppercase(), kind.name())))
        })
        .filter(|(n, _)| *n > 0)
        .collect();
    by.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
    by.iter()
        .take(2)
        .map(|(n, name)| format!("{name} {:.0}%", 100.0 * *n as f64 / all.max(1) as f64))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use tt_isa::dm::words;

    const READ: [u32; 8] = words::Move {
        op: words::MoveOp::Read,
        channel: 0,
        port: 0,
        offset: 0,
        l1: 0x2_0000,
        len: 64,
    }
    .encode();
    const WRITE: [u32; 8] = words::Move {
        op: words::MoveOp::Write,
        channel: 0,
        port: 0,
        offset: 0,
        l1: 0x2_0000,
        len: 64,
    }
    .encode();

    fn unit(u: u16, reads: usize, writes: usize) -> (u16, OpBytes) {
        let mut b = OpBytes::default();
        b.count_on(&vec![READ; reads], None, Core::B, None);
        b.count_on(&vec![WRITE; writes], None, Core::Nc, None);
        (u, b)
    }

    /// The path is the sum of the ops' busiest units, whichever units those are: two ops, each
    /// with its work on one of two units, take both units' time though the units' totals are equal.
    #[test]
    fn the_path_is_each_ops_busiest_unit() {
        let ops = [
            Entries::of(&[unit(0, 10, 0)], 2),
            Entries::of(&[unit(1, 4, 6)], 2),
        ];
        let path = Path::of(ops.iter(), |e| e.all);
        assert_eq!((path.busiest, path.mean), (20.0, 10.0));
        assert_eq!(path.uneven(), 10.0);
        let nc = Path::of(ops.iter(), |e| e.core[1]);
        assert_eq!((nc.busiest, nc.mean), (6.0, 3.0));
        // Dealt evenly, the same work is half as long.
        let even = [Entries::of(&[unit(0, 7, 3), unit(1, 7, 3)], 2)];
        assert_eq!(Path::of(even.iter(), |e| e.all).uneven(), 0.0);
        assert_eq!((ops[0].used, ops[0].units), (1, 2));
        assert_eq!(ops[0].all.median, 10, "the upper median of 0 and 10");
    }

    /// Every slot is one core's and one kind's, so the kinds add up to the slots, a record's
    /// included; and a copy of a program is told from a read of a tensor.
    #[test]
    fn the_kinds_add_up_to_the_slots() {
        let program = words::Move {
            op: words::MoveOp::Read,
            channel: crate::trace::PROGRAM_STORE,
            port: 0,
            offset: 7,
            l1: 0x3_0000,
            len: 640,
        }
        .encode();
        let stream = [
            program,
            READ,
            words::Wait::MOVES.encode(),
            [op::CB, 0, 0, 0, 0, 0, 0, 0],
            words::L1Copy {
                op: words::CopyOp::Words,
                src: 0,
                dst: 0,
                count: 0,
                src_stride: 0,
                dst_stride: 0,
                reps: 0,
                steps: words::RepSteps::NONE,
            }
            .encode(),
        ];
        let mut touched = Touched::default();
        let mut b = OpBytes::default();
        b.count_on(&stream, None, Core::B, Some(&mut touched));
        b.count_on(&[WRITE, WRITE], None, Core::Nc, None);
        let e = Entries::of(&[(3, b)], 4);
        assert_eq!(e.kinds.iter().flatten().sum::<u64>(), b.listed);
        assert_eq!(b.listed, 7);
        let of = |c: Core, k: Kind| e.kinds[c as usize][k as usize];
        assert_eq!(of(Core::B, Kind::Program), 1);
        assert_eq!(of(Core::B, Kind::Read), 1);
        assert_eq!(of(Core::Nc, Kind::Write), 2);
        assert_eq!((b.program_reads, b.program_bytes), (1, 640));
        assert_eq!(
            b.read,
            640 + 64,
            "a program is read from GDDR like the rest"
        );
        assert_eq!(
            touched.distinct(),
            [64, 0],
            "but it is no tensor of the op's"
        );
        assert_eq!((e.steps[0].max, e.steps[1].max), (5, 2));
        assert_eq!(most(&e.kinds_busiest), "NC write 29%, B read 14%");
    }

    /// What core B works through value by value is counted apart from its slots: the tiles a
    /// transposed run's record expands to (one record slot, four tiles rearranged), a plain
    /// transposed read, the words of a copy, an index pick's rows by columns, a tile laid out and a
    /// fill. **Control:** the same run read as it lies rearranges nothing, and core NC's copies are
    /// not core B's.
    #[test]
    fn what_core_b_works_through_by_value_is_counted_apart() {
        use super::super::mover::Soft;
        use tt_isa::dm::record;
        let x = record::TensorRef {
            n: 8,
            channels: core::array::from_fn(|c| c as u8),
            base: [0x10_0000; 8],
            ct: 2,
            ..Default::default()
        };
        let run = |flags: record::ReadRunFlags| {
            let [x0, x1] = x.encode();
            [
                record::ReadRun {
                    first: 0,
                    count: 4,
                    at: 0x2_0000,
                    flags,
                    ct: 2,
                    rt: 0,
                }
                .encode(),
                x0,
                x1,
            ]
        };
        let soft = |entries: &[[u32; 8]], core: Core| {
            let mut b = OpBytes::default();
            b.count_on(entries, None, core, None);
            Entries::of(&[(0, b)], 1).soft.map(|s| s.max)
        };
        let at = |s: Soft| s as usize;
        let transposed = soft(&run(record::ReadRunFlags::TRANSPOSED), Core::B);
        assert_eq!(transposed[at(Soft::Rearranged)], 4);
        assert_eq!(
            soft(&run(record::ReadRunFlags::empty()), Core::B),
            [0; Soft::COUNT]
        );
        let plain = [
            words::Move {
                op: words::MoveOp::ReadTransposed,
                channel: 0,
                port: 0,
                offset: 0x1000,
                l1: 0x2_0000,
                len: 4160,
            }
            .encode(),
            words::L1Copy {
                op: words::CopyOp::Words,
                src: 0x2_0000,
                dst: 0x3_0000,
                count: 48,
                src_stride: 4,
                dst_stride: 4,
                reps: 0,
                steps: words::RepSteps::NONE,
            }
            .encode(),
            words::L1Copy {
                op: words::CopyOp::Halfwords,
                src: 0x2_0000,
                dst: 0x3_0000,
                count: 16,
                src_stride: 2,
                dst_stride: 2,
                reps: 0,
                steps: words::RepSteps::NONE,
            }
            .encode(),
            words::Pick {
                indices: 0x2_0000,
                source: 0x3_0000,
                output: 0x4_0000,
                bound: 64,
                first: 0,
                rows: 32,
                shape: words::PickShape::new(4).with_columns(3).with_tiles(1),
            }
            .encode(),
            words::Tilize {
                op: words::TilizeOp::Untilize,
                block: 0x2_0000,
                stride: 128,
                slot: 0x3_0000,
                valid: 0,
            }
            .encode(),
            words::Fill {
                op: words::FillOp::Words,
                value: 0,
                valid: 0x0101,
                dst: 0x3_0000,
            }
            .encode(),
        ];
        let b = soft(&plain, Core::B);
        assert_eq!(b, [1, 64, 96, 1, 1]);
        assert_eq!(soft(&plain, Core::Nc), [0; Soft::COUNT]);
        for (i, s) in Soft::ALL.into_iter().enumerate() {
            assert_eq!(s as usize, i);
        }
    }

    /// Both enumerations index arrays by their discriminants.
    #[test]
    fn kinds_and_cores_are_in_order() {
        for (i, k) in Kind::ALL.into_iter().enumerate() {
            assert_eq!(k as usize, i);
        }
        for (i, c) in Core::ALL.into_iter().enumerate() {
            assert_eq!(c as usize, i);
        }
    }
}
