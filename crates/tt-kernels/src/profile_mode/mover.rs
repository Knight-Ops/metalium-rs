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
}
