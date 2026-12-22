//! The movers' own work: what stepping through an op's moves costs the busiest unit's core B, at
//! rates measured move by move, beside the time the op took. An op whose moves alone fill its span
//! is held back by the mover's software, not by the memory.
//!
//! An estimate from counts, and a low one: credits, waits and a record's own start have no rate
//! measured apart, so they are left out and said to be.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::{named, OpBytes, OpInfo, ProfileReport, TraceSamples};

/// One kind of move core B makes, each with a cost of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    /// A read from an entry of its own.
    Read,
    /// One row of a tile's face, its number read from an index on the card.
    Select,
    /// One read of a gather whose pages an index on the card names.
    Indexed,
    /// One read of any other record.
    Gather,
    /// A tile rearranged value by value as it is read: transposed, or one column spread over it.
    Rearrange,
    /// A copy within the unit's own L1.
    Copy,
    /// A move between L1s, its own or another unit's.
    L1,
}

impl Move {
    pub const COUNT: usize = 7;
    pub const ALL: [Move; Self::COUNT] = [
        Move::Read,
        Move::Select,
        Move::Indexed,
        Move::Gather,
        Move::Rearrange,
        Move::Copy,
        Move::L1,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Move::Read => "reads",
            Move::Select => "selected rows",
            Move::Indexed => "indexed reads",
            Move::Gather => "gathered reads",
            Move::Rearrange => "tiles rearranged value by value",
            Move::Copy => "local copies",
            Move::L1 => "L1 moves",
        }
    }

    /// Tile cycles one costs.
    pub const fn cycles(self) -> u64 {
        match self {
            Move::Read => 402,
            Move::Select => 217,
            Move::Indexed => 177,
            Move::Gather => 154,
            Move::Rearrange => 10_570,
            Move::Copy => 240,
            Move::L1 => 365,
        }
    }

    /// Where the rate comes from.
    pub const fn basis(self) -> &'static str {
        match self {
            Move::Read => {
                "measured alone, the same on 1 and 120 units and from 64 bytes to 1 KB (run \
                 `1797754219`)"
            }
            Move::Select => {
                "measured alone on 1 to 32 units (run `1797727767`). On 120 units the memory serves \
                 64-byte reads no faster than this, so a faster mover would not help there"
            }
            Move::Indexed => "measured alone on 1 to 32 units (run `1797727767`)",
            Move::Gather => {
                "worked out from gathers of 4 and 16 tiles on one unit (run `1797754219`): each \
                 further tile's. The record's own start is left out, because that run had waits in it"
            }
            Move::Rearrange => {
                "from two ops that do little else (profile `1797753313`), never measured alone"
            }
            Move::Copy | Move::L1 => {
                "fitted to the ops that only move data (profiles `1797753313` and `1797753585`), \
                 never measured alone"
            }
        }
    }
}

/// How many of each [`Move::ALL`] core B makes.
pub type Moves = [u32; Move::COUNT];

/// What core B works through one value at a time in its own code, not on the NoC: each such entry
/// first waits for every read it has in flight to land, then walks its tile or its words. A plan
/// prices them apart (`tt_tests::plan::CostModel::soft_us`), since their time follows these counts,
/// not the entry's slot or its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Soft {
    /// Tiles read into the scratch slot, then rearranged value by value into theirs
    /// (`READ_TRANSPOSED`, `READ_BROADCAST_COL`, and what records expand to them: a `READ_RUN`
    /// with bit 3, a gather's transposed F32 operand).
    Rearranged,
    /// Words or halfwords copied one at a time (`COPY_WORDS`, `COPY_HALFWORDS`: their counts).
    Copied,
    /// Datums picked by index (`INDEX_PICK`: rows by index columns, each checked, then copied).
    Picked,
    /// Tiles laid out between rows and tile order (`TILIZE`, `UNTILIZE`).
    Laid,
    /// Tiles filled outside a region (`FILL`, `FILL_HALFWORDS`: every datum visited).
    Filled,
}

impl Soft {
    pub const COUNT: usize = 5;
    pub const ALL: [Soft; Self::COUNT] = [
        Soft::Rearranged,
        Soft::Copied,
        Soft::Picked,
        Soft::Laid,
        Soft::Filled,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Soft::Rearranged => "rearranged",
            Soft::Copied => "copied",
            Soft::Picked => "picked",
            Soft::Laid => "laid",
            Soft::Filled => "filled",
        }
    }

    /// How much of it entry `e` gives core B, if `e` is of its kind.
    pub fn of(e: &[u32; 8]) -> Option<(Soft, u32)> {
        use tt_isa::dm::op;
        Some(match e[0] {
            op::READ_TRANSPOSED | op::READ_BROADCAST_COL => (Soft::Rearranged, 1),
            op::COPY_WORDS | op::COPY_HALFWORDS => (Soft::Copied, e[3]),
            // Rows by index columns (`tt_isa::dm::index_pick_flags`, 0 columns meaning 1).
            op::INDEX_PICK => (Soft::Picked, e[6] * ((e[7] >> 8) & 0xff).max(1)),
            op::TILIZE | op::UNTILIZE => (Soft::Laid, 1),
            op::FILL | op::FILL_HALFWORDS => (Soft::Filled, 1),
            _ => return None,
        })
    }
}

/// How much of each [`Soft::ALL`] core B works through.
pub type Softs = [u32; Soft::COUNT];

/// The cycles they cost.
pub fn cycles(moves: &Moves) -> u64 {
    Move::ALL
        .iter()
        .zip(moves)
        .map(|(m, &n)| m.cycles() * u64::from(n))
        .sum()
}

/// The unit whose moves cost most, and its moves.
pub fn busiest(o: &OpInfo) -> Moves {
    o.unit_bytes
        .iter()
        .map(|(_, b): &(u16, OpBytes)| b.moves)
        .max_by_key(cycles)
        .unwrap_or_default()
}

/// Whether the op only moves data: no kernel runs in it.
fn only_moves(o: &OpInfo) -> bool {
    o.bytes.launches == 0
}

impl ProfileReport {
    /// The reads in one sentence: how many, how small, and whose the small ones are.
    pub(super) fn reads_line(&self, out: &mut String, t: &TraceSamples) {
        let reads: u64 = t.ops.iter().map(|o| o.bytes.reads).sum();
        let small: u64 = t.ops.iter().map(|o| o.bytes.sizes[0]).sum();
        if reads == 0 {
            return;
        }
        let _ = write!(
            out,
            "Reads a replay: {:.2} M, {:.0}% of them of 64 bytes or less",
            reads as f64 / 1e6,
            100.0 * small as f64 / reads as f64
        );
        let mut by: Vec<&OpInfo> = t.ops.iter().collect();
        by.sort_by_key(|o| std::cmp::Reverse(o.bytes.sizes[0]));
        let top: u64 = by.iter().take(4).map(|o| o.bytes.sizes[0]).sum();
        if small > 0 && t.ops.len() > 4 {
            let _ = write!(
                out,
                "; {:.0}% of those from 4 ops (most: `{}`)",
                100.0 * top as f64 / small as f64,
                named(by[0].label)
            );
        }
        out.push_str(".\n\n");
    }

    /// Each label's mover work against its time, the ops without kernels first in the sum.
    pub(super) fn mover_table(&self, out: &mut String, t: &TraceSamples) {
        #[derive(Default)]
        struct Sum {
            ops: u64,
            us: f64,
            work: f64,
            moves: [u64; Move::COUNT],
        }
        let mut labels: BTreeMap<(&str, &str), Sum> = BTreeMap::new();
        let (mut moving, mut all) = (Sum::default(), Sum::default());
        for (o, b) in t.ops.iter().zip(t.breakdowns()) {
            let Some(b) = b else { continue };
            let moves = busiest(o);
            for s in [labels.entry((o.label, o.what)).or_default(), &mut all]
                .into_iter()
                .chain(only_moves(o).then_some(&mut moving))
            {
                s.ops += 1;
                s.us += self.us(b.span);
                s.work += self.us(cycles(&moves));
                for (a, n) in s.moves.iter_mut().zip(moves) {
                    *a += u64::from(n);
                }
            }
        }
        if all.work == 0.0 {
            return;
        }
        let pct = |s: &Sum| 100.0 * s.work / s.us.max(f64::MIN_POSITIVE);
        let heads: String = Move::ALL
            .iter()
            .map(|m| format!(" {} |", m.name()))
            .collect();
        let _ = writeln!(
            out,
            "\nThe mover's own work: what the moves of each op's busiest unit cost its mover, at the rates \
             below. An estimate from counts, not a measurement, and a low one: credits, waits and \
             starting a record are left out. Near the op's time, the mover is what holds it back. In \
             the {} ops where no kernel runs it explains {:.1} of {:.1} us ({:.0}%); over all timed ops \
             it is {:.1} of {:.1} us, much of it while kernels run.\n\n\
             | label | what | ops | us | mover's work us | % |{heads}\n|---|---|--:|--:|--:|--:|{}",
            moving.ops,
            moving.work,
            moving.us,
            pct(&moving),
            all.work,
            all.us,
            "--:|".repeat(Move::COUNT)
        );
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by(|a, b| b.1.work.total_cmp(&a.1.work));
        for ((label, what), s) in labels.iter().take(25) {
            let moves: String = s.moves.iter().map(|n| format!(" {n} |")).collect();
            let _ = writeln!(
                out,
                "| {} | {what} | {} | {:.1} | {:.1} | {:.0}% |{moves}",
                named(label),
                s.ops,
                s.us,
                s.work,
                pct(s),
            );
        }
        out.push('\n');
        for (m, n) in Move::ALL.iter().zip(all.moves) {
            if n > 0 {
                let _ = writeln!(
                    out,
                    "- {}: {} cycles each ({:.2} us), {}.",
                    m.name(),
                    m.cycles(),
                    self.us(m.cycles()),
                    m.basis()
                );
            }
        }
    }
}

/// What core B asked of the memory and of its own L1 on one unit in one op, counted from the trace:
/// its GDDR reads by size ([`super::READ_SIZES`]), those of entries of their own as against those a record
/// expands, and its other moves by kind. B's cost is per request more than per byte, so the counts say
/// which requests an op's mover time went to ([`ProfileReport::requests_table`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Requests {
    /// GDDR reads of up to 64 bytes, up to 1 KB, up to a tile slot, and larger.
    pub sizes: [u64; 4],
    /// Of `sizes`, the reads that are entries of their own, not a record's.
    pub plain: [u64; 4],
    /// Moves between L1s, its own or another tile's.
    pub l1: u64,
    /// Copies, fills, picks and tilizing within its own L1.
    pub copies: u64,
    /// Credits and dataflow entries.
    pub credits: u64,
}

impl Requests {
    /// The classes of [`Requests::sizes`], by the largest request each holds.
    pub const SIZES: [&'static str; 4] = [
        "64 B or less",
        "65 B to 1 KB",
        "to a tile (4,160 B)",
        "larger",
    ];

    /// Core B's on the unit whose counts are `b`.
    pub fn of(b: &OpBytes) -> Requests {
        use super::entries::{Core, Kind};
        let s = &b.sizes;
        let slots = |k: Kind| u64::from(b.slots[Core::B as usize][k as usize]);
        Requests {
            sizes: [s[0], s[1] + s[2], s[3], s[4..].iter().sum()],
            plain: {
                let p = &b.plain_sizes;
                [p[0], p[1] + p[2], p[3], p[4..].iter().sum()]
            },
            l1: slots(Kind::L1),
            copies: slots(Kind::Copy),
            credits: slots(Kind::Credit),
        }
    }

    /// Of `o`, on unit `u`; none where the trace does not say.
    pub fn on(o: &OpInfo, u: u16) -> Option<Requests> {
        o.unit_bytes
            .iter()
            .find(|(v, _)| *v == u)
            .map(|(_, b)| Requests::of(b))
    }

    pub fn reads(&self) -> u64 {
        self.sizes.iter().sum()
    }

    pub fn add(&mut self, o: &Requests) {
        for (a, b) in self.sizes.iter_mut().zip(o.sizes) {
            *a += b;
        }
        for (a, b) in self.plain.iter_mut().zip(o.plain) {
            *a += b;
        }
        self.l1 += o.l1;
        self.copies += o.copies;
        self.credits += o.credits;
    }
}

impl ProfileReport {
    /// Which requests each op's mover time went to: on the unit whose row says it worked longest
    /// ([`super::waits::OpWork::middle`]), its requests by size and its other entries by kind, counted
    /// from the trace, beside the sums B kept there. Counts, not rates: what a request of each kind
    /// costs is for the sums to say, not this table.
    pub(super) fn requests_table(&self, out: &mut String, t: &TraceSamples) {
        use tt_isa::dm::b_totals::What;
        #[derive(Default)]
        struct Sum {
            ops: u64,
            req: Requests,
            records: i64,
            rest: i64,
            room: i64,
        }
        let mut labels: BTreeMap<(&str, &str), Sum> = BTreeMap::new();
        let mut all = Sum::default();
        for (o, w) in t.ops.iter().zip(&t.waits) {
            let Some(m) = w.middle() else { continue };
            let Some(req) = Requests::on(o, m.unit) else {
                continue;
            };
            let rest = m.rest().unwrap_or(0);
            for s in [labels.entry((o.label, o.what)).or_default(), &mut all] {
                s.ops += 1;
                s.req.add(&req);
                s.records += m.sums[What::Records as usize] as i64;
                s.room += m.sums[What::Room as usize] as i64;
                s.rest += rest;
            }
        }
        let reads = all.req.reads();
        if all.ops == 0 || reads + all.req.l1 + all.req.copies == 0 {
            return;
        }
        let ms = |v: i64| v as f64 * self.us(1) / 1e3;
        let _ = writeln!(
            out,
            "\nWhich requests the mover's time went to: on each op's unit that worked longest (as \
             above), its requests counted from the trace ({} ops). B's cost is per request more than \
             per byte. Its sums there: expanding records and issuing them {:.2} ms, single entries and \
             stepping through the list {:.2} ms, waiting for room for more reads {:.2} ms.\n\n\
             | request | how many | share | entries of their own | in records |\n\
             |---|--:|--:|--:|--:|",
            all.ops,
            ms(all.records),
            ms(all.rest),
            ms(all.room),
        );
        for (k, name) in Requests::SIZES.iter().enumerate() {
            let n = all.req.sizes[k];
            let _ = writeln!(
                out,
                "| GDDR reads, {name} | {n} | {:.0}% | {} | {} |",
                100.0 * n as f64 / reads.max(1) as f64,
                all.req.plain[k],
                n - all.req.plain[k]
            );
        }
        let _ = writeln!(
            out,
            "| L1 moves | {} | | {} | |\n| local copies, fills, picks, tilizing | {} | | {} | |\n\
             | credits and dataflow entries | {} | | {} | |",
            all.req.l1,
            all.req.l1,
            all.req.copies,
            all.req.copies,
            all.req.credits,
            all.req.credits
        );
        let mut v: Vec<_> = labels.into_iter().collect();
        v.sort_by_key(|(_, s)| std::cmp::Reverse(s.records + s.rest));
        out.push_str(
            "\nThe classes of ops whose records and single entries took B longest, on that unit:\n\n\
             | ops | how many | records ms | single entries ms | room ms | reads to 64 B | to 1 KB | \
             to a tile | larger | plain reads | L1 moves | copies | credits |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|\n",
        );
        for ((label, what), s) in v.into_iter().take(12) {
            let r = &s.req;
            let _ = writeln!(
                out,
                "| {} ({what}) | {} | {:.2} | {:.2} | {:.2} | {} | {} | {} | {} | {} | {} | {} | {} |",
                named(label),
                s.ops,
                ms(s.records),
                ms(s.rest),
                ms(s.room),
                r.sizes[0],
                r.sizes[1],
                r.sizes[2],
                r.sizes[3],
                r.plain.iter().sum::<u64>(),
                r.l1,
                r.copies,
                r.credits
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use tt_isa::dm::op;

    fn moves(entries: &[[u32; 8]]) -> Moves {
        let mut b = OpBytes::default();
        b.count(entries);
        b.moves
    }

    /// A tile read transposed or spread costs its mover a rearrangement, not a read.
    #[test]
    fn a_tile_rearranged_as_it_is_read_is_not_a_plain_read() {
        let read = |o: u32| [o, 0, 0, 0x1000, 0x2_0000, 4160, 0, 0];
        let m = moves(&[
            read(op::READ),
            read(op::READ_TRANSPOSED),
            read(op::READ_BROADCAST_COL),
        ]);
        assert_eq!(m[Move::Read as usize], 1);
        assert_eq!(m[Move::Rearrange as usize], 2);
        assert!(cycles(&m) > 20_000);
        let copies = moves(&[[op::COPY_WORDS, 0, 0, 0, 0, 16, 0, 0]; 3]);
        assert_eq!(copies[Move::Copy as usize], 3);
    }

    /// Core NC's entries are not core B's work.
    #[test]
    fn the_writers_moves_are_not_the_readers() {
        let mut b = OpBytes::default();
        let copy = [op::READ_L1, 1, 2, 0x1000, 0x2000, 64, 0, 0];
        b.count_on(&[copy], Some((1, 2)), entries::Core::Nc, None);
        assert_eq!(b.moves, Moves::default());
        b.count_on(&[copy], Some((1, 2)), entries::Core::B, None);
        assert_eq!(b.moves[Move::L1 as usize], 1);
    }

    #[test]
    fn the_first_line_says_how_small_the_reads_are_and_whose() {
        let op = |label, reads, small| OpInfo {
            label,
            bytes: OpBytes {
                reads,
                sizes: {
                    let mut s = [0; READ_SIZES.len()];
                    s[0] = small;
                    s
                },
                ..OpBytes::default()
            },
            ..OpInfo::default()
        };
        let t = TraceSamples {
            ops: vec![
                op("gather", 700_000, 700_000),
                op("a", 100_000, 100_000),
                op("b", 100_000, 0),
                op("c", 50_000, 0),
                op("d", 50_000, 0),
            ],
            ..TraceSamples::default()
        };
        let mut out = String::new();
        ProfileReport::default().reads_line(&mut out, &t);
        assert_eq!(out, "Reads a replay: 1.00 M, 80% of them of 64 bytes or less; 100% of those from 4 ops (most: `gather`).\n\n");
    }
    /// A read that is an entry of its own is told from a record's by size, and B's other moves by
    /// kind; NC's entries are not B's requests.
    #[test]
    fn a_units_requests_are_counted_by_size_and_kind() {
        let read = |len| [op::READ, 0, 0, 0x1000, 0x2_0000, len, 0, 0];
        let l1 = [op::READ_L1, 1, 2, 0x1000, 0x2000, 64, 0, 0];
        let copy = [op::COPY_WORDS, 0, 0, 0, 0, 16, 0, 0];
        let mut b = OpBytes::default();
        b.count_on(
            &[read(64), read(64), read(4160), read(16384), l1, copy],
            Some((1, 2)),
            entries::Core::B,
            None,
        );
        b.count_on(&[copy, l1], Some((1, 2)), entries::Core::Nc, None);
        let r = Requests::of(&b);
        assert_eq!(r.sizes, [2, 0, 1, 1]);
        assert_eq!(r.plain, r.sizes);
        assert_eq!((r.l1, r.copies, r.credits), (1, 1, 0));
        // A record's reads are in `sizes` and not in `plain`.
        b.sizes[0] += 5;
        assert_eq!(Requests::of(&b).sizes[0] - Requests::of(&b).plain[0], 5);
    }

    /// The table reads each op on the unit its row says worked longest, not on another.
    #[test]
    fn the_requests_table_reads_the_slowest_unit() {
        use super::super::waits::{OpWork, UnitWork};
        let read = |len| [op::READ, 0, 0, 0x1000, 0x2_0000, len, 0, 0];
        let (mut slow, mut other) = (OpBytes::default(), OpBytes::default());
        slow.count(&[read(64), read(64), read(64)]);
        other.count(&[read(4160)]);
        let op = OpInfo {
            label: "float_select",
            what: "resident row select",
            unit_bytes: vec![(3, other), (7, slow)],
            ..OpInfo::default()
        };
        let mut sums = [0; tt_isa::dm::b_totals::COUNT];
        sums[tt_isa::dm::b_totals::What::Records as usize] = 1_350_000;
        let work = UnitWork {
            unit: 7,
            busy: 2_000_000,
            sums,
            ..UnitWork::default()
        };
        let t = TraceSamples {
            ops: vec![op],
            waits: vec![OpWork {
                slowest: vec![work],
                ..OpWork::default()
            }],
            ..TraceSamples::default()
        };
        let mut out = String::new();
        ProfileReport::default().requests_table(&mut out, &t);
        assert!(
            out.contains("| GDDR reads, 64 B or less | 3 | 100% | 3 | 0 |"),
            "{out}"
        );
        assert!(
            out.contains("| GDDR reads, to a tile (4,160 B) | 0 | 0% |"),
            "{out}"
        );
        assert!(
            out.contains("| float_select (resident row select) | 1 |"),
            "{out}"
        );
    }
}
