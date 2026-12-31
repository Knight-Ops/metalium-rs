//! The movers' own work: what stepping through an op's moves costs the busiest unit's core B, at
//! rates measured move by move, beside the time the op took. An op whose moves alone fill its span
//! is held back by the mover's software, not by the memory.
//!
//! An estimate from counts, and a low one: credits, waits and a record's own start have no rate
//! measured apart, so they are left out and said to be.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use tt_isa::dm::{op, words};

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
    /// with `ReadRunFlags::TRANSPOSED`, a gather's transposed F32 operand).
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
        if let Some(copy) = words::L1Copy::of(e) {
            return Some((Soft::Copied, copy.count.saturating_mul(copy.reps.max(1))));
        }
        if let Some(pick) = words::Pick::of(e) {
            return Some((Soft::Picked, pick.rows * pick.shape.columns()));
        }
        Some(match e[0] {
            op::READ_TRANSPOSED | op::READ_BROADCAST_COL => (Soft::Rearranged, 1),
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
    /// Its entries by the sum their own time goes to (`tt_isa::dm::b_totals::of_entry`, from
    /// `ENTRIES`), a record once, and what they expand to ([`OpBytes::timed`]).
    pub timed: [u64; super::TIMED],
    pub timed_steps: [u64; super::TIMED],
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
            timed: b.timed.map(u64::from),
            timed_steps: b.timed_steps.map(u64::from),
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
        for (a, b) in self.timed.iter_mut().zip(o.timed) {
            *a += b;
        }
        for (a, b) in self.timed_steps.iter_mut().zip(o.timed_steps) {
            *a += b;
        }
    }
}

/// What the rows' entry sums are called in the table of what an entry costs, by
/// [`super::waits::ENTRY_SUMS`]: four kinds of record, then four of entries of their own.
const ENTRY_NAMES: [&str; super::TIMED] = [
    "gather records",
    "row-select records",
    "indexed gather records",
    "other records",
    "GDDR reads of their own",
    "L1 moves of their own",
    "copies, fills, picks, tilizing",
    "other entries of their own",
];

impl ProfileReport {
    /// Which requests each op's mover time went to: on the unit whose row says it worked longest
    /// ([`super::waits::OpWork::middle`]), its requests by size and its other entries by kind, counted
    /// from the trace, beside the sums B kept there. Counts, not rates: what a request of each kind
    /// costs is for the sums to say, not this table.
    pub(super) fn requests_table(&self, out: &mut String, t: &TraceSamples) {
        use super::waits::ENTRY_SUMS;
        use tt_isa::dm::b_totals::What;
        #[derive(Default)]
        struct Sum {
            ops: u64,
            req: Requests,
            /// The rows' entry sums ([`ENTRY_SUMS`]), in cycles.
            entries: [i64; super::TIMED],
            rest: i64,
            room: i64,
        }
        impl Sum {
            /// The records' sums, then the other entries' ([`ENTRY_NAMES`]).
            fn records(&self) -> i64 {
                self.entries[..4].iter().sum()
            }
            fn singles(&self) -> i64 {
                self.entries[4..].iter().sum()
            }
        }
        let mut labels: BTreeMap<(&str, &str), Sum> = BTreeMap::new();
        let mut all = Sum::default();
        for (o, op) in t.ops.iter().zip(&t.by_op) {
            let Some(m) = op.waits.middle() else { continue };
            let Some(req) = Requests::on(o, m.unit) else {
                continue;
            };
            let rest = m.rest().unwrap_or(0);
            for s in [labels.entry((o.label, o.what)).or_default(), &mut all] {
                s.ops += 1;
                s.req.add(&req);
                for (e, w) in s.entries.iter_mut().zip(ENTRY_SUMS) {
                    *e += m.sums[w as usize] as i64;
                }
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
             per byte. Its sums there: records, read from the list, expanded and issued {:.2} ms; entries \
             of their own {:.2} ms; waiting for room for more reads {:.2} ms; in no sum and no stamp \
             {:.2} ms.\n\n\
             | request | how many | share | entries of their own | in records |\n\
             |---|--:|--:|--:|--:|",
            all.ops,
            ms(all.records()),
            ms(all.singles()),
            ms(all.room),
            ms(all.rest),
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
        self.entry_costs(
            out,
            &all.req.timed,
            &all.req.timed_steps,
            &all.entries,
            all.room,
            reads,
        );
        let mut v: Vec<_> = labels.into_iter().collect();
        v.sort_by_key(|(_, s)| std::cmp::Reverse(s.records() + s.singles() + s.rest));
        out.push_str(
            "\nThe classes of ops whose records and entries took B longest, on that unit:\n\n\
             | ops | how many | records ms | entries of their own ms | room ms | in no sum ms | reads \
             to 64 B | to 1 KB | to a tile | larger | plain reads | L1 moves | copies | credits |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|\n",
        );
        for ((label, what), s) in v.into_iter().take(12) {
            let r = &s.req;
            let _ = writeln!(
                out,
                "| {} ({what}) | {} | {:.2} | {:.2} | {:.2} | {:.2} | {} | {} | {} | {} | {} | {} | {} | {} |",
                named(label),
                s.ops,
                ms(s.records()),
                ms(s.singles()),
                ms(s.room),
                ms(s.rest),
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

impl ProfileReport {
    /// What an entry of each kind costs core B, measured: the rows' entry sums over the entries the
    /// trace gives the same units (`entries`, `steps`: [`Requests::timed`], [`Requests::timed_steps`]),
    /// and the wait for room over the GDDR reads (`reads`). Answers "is B slow per request, or is the
    /// memory behind?" without a rate measured elsewhere.
    fn entry_costs(
        &self,
        out: &mut String,
        entries: &[u64; super::TIMED],
        steps: &[u64; super::TIMED],
        cycles: &[i64; super::TIMED],
        room: i64,
        reads: u64,
    ) {
        if cycles.iter().all(|&c| c == 0) {
            return;
        }
        let ms = |v: i64| v as f64 * self.us(1) / 1e3;
        let _ = writeln!(
            out,
            "\nWhat an entry costs B, measured: on the same units, each entry's own time (from reading \
             it out of the list to its end, less what the other sums count inside it) over the entries \
             the trace gives them. A record's is its start and all its moves; `a move` is its time over \
             the moves it expands to. Waiting for room is apart: {:.2} ms, {:.0} cycles a GDDR read.\n\n\
             | entries | how many | moves | ms | cycles an entry | cycles a move | us a move |\n\
             |---|--:|--:|--:|--:|--:|--:|",
            ms(room),
            room as f64 / reads.max(1) as f64,
        );
        // Records are timed in every profile with the sums; entries of their own only with the
        // per-entry meter (`trace_mode::TraceFlags::ENTRIES`), which then costs every entry.
        let metered = cycles[4..].iter().any(|&c| c != 0);
        for (k, name) in ENTRY_NAMES.iter().enumerate() {
            let (n, m, c) = (entries[k], steps[k], cycles[k]);
            if n == 0 && c == 0 || k >= 4 && !metered {
                continue;
            }
            let each = |d: u64| c as f64 / d.max(1) as f64;
            let _ = writeln!(
                out,
                "| {name} | {n} | {m} | {:.2} | {:.0} | {:.0} | {:.3} |",
                ms(c),
                each(n),
                each(m),
                each(m) * self.us(1),
            );
        }
        let timed: u64 = entries.iter().sum();
        if metered {
            let _ = writeln!(
                out,
                "\n**Measured with the per-entry meter on** (`TT_PROFILE_ENTRIES=1`): it costs B ~{METER_CYCLES} \
                 cycles an entry, ~{METER_INSIDE} of them inside each entry's own time above, so these \
                 {timed} entries ran ~{:.2} ms longer on this path, and ops bound by their entries ran up \
                 to ~50% slower than without it. Take op times from a run without it.",
                ms((METER_CYCLES * timed) as i64)
            );
        } else {
            out.push_str(
                "\nEntries of their own are not timed in this run (`TT_PROFILE_ENTRIES=1` times them, at a \
                 cost to every entry); their time is in no sum.\n",
            );
        }
    }
}

/// What the per-entry meter (`tt_isa::dm::trace_mode::TraceFlags::ENTRIES`) costs B an entry, and how much of it
/// falls inside the entry's own time: a plain read alone, 194 cycles without it (run `1797805396`),
/// 219 of its own and 69 between entries with it (`step403_mover_totals`, card 0, run `1797911830`).
const METER_CYCLES: u64 = 94;
const METER_INSIDE: u64 = 25;

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use tt_isa::dm::words;

    fn moves(entries: &[[u32; 8]]) -> Moves {
        let mut b = OpBytes::default();
        b.count(entries);
        b.moves
    }

    /// A tile read transposed or spread costs its mover a rearrangement, not a read.
    #[test]
    fn a_tile_rearranged_as_it_is_read_is_not_a_plain_read() {
        let read = |op| {
            words::Move {
                op,
                channel: 0,
                port: 0,
                offset: 0x1000,
                l1: 0x2_0000,
                len: 4160,
            }
            .encode()
        };
        let m = moves(&[
            read(words::MoveOp::Read),
            read(words::MoveOp::ReadTransposed),
            read(words::MoveOp::ReadBroadcastCol),
        ]);
        assert_eq!(m[Move::Read as usize], 1);
        assert_eq!(m[Move::Rearrange as usize], 2);
        assert!(cycles(&m) > 20_000);
        let copies = moves(
            &[words::L1Copy {
                op: words::CopyOp::Words,
                src: 0,
                dst: 0,
                count: 0,
                src_stride: 0,
                dst_stride: 16,
                reps: 0,
                steps: words::RepSteps::NONE,
            }
            .encode(); 3],
        );
        assert_eq!(copies[Move::Copy as usize], 3);
    }

    /// Core NC's entries are not core B's work.
    #[test]
    fn the_writers_moves_are_not_the_readers() {
        let mut b = OpBytes::default();
        let copy = words::L1Read {
            x: 1,
            y: 2,
            from: 0x1000,
            to: 0x2000,
            len: 64,
        }
        .encode();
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
        let read = |len| {
            words::Move {
                op: words::MoveOp::Read,
                channel: 0,
                port: 0,
                offset: 0x1000,
                l1: 0x2_0000,
                len,
            }
            .encode()
        };
        let l1 = words::L1Read {
            x: 1,
            y: 2,
            from: 0x1000,
            to: 0x2000,
            len: 64,
        }
        .encode();
        let copy = words::L1Copy {
            op: words::CopyOp::Words,
            src: 0,
            dst: 0,
            count: 0,
            src_stride: 0,
            dst_stride: 16,
            reps: 0,
            steps: words::RepSteps::NONE,
        }
        .encode();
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
        use super::super::waits::UnitWork;
        let read = |len| {
            words::Move {
                op: words::MoveOp::Read,
                channel: 0,
                port: 0,
                offset: 0x1000,
                l1: 0x2_0000,
                len,
            }
            .encode()
        };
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
        let mut t = TraceSamples::of(vec![op]);
        t.by_op[0].waits.slowest.push(work);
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
