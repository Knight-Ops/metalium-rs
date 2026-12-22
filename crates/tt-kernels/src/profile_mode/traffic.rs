//! Where a trace's GDDR traffic comes from: what each op reads, by who wrote it, and what becomes of
//! what it writes. Told by address, op by op in the trace's order, so it is counted and not
//! estimated. What an address cannot tell is said and not guessed: padding looks like data, and the
//! rows an index on the card chooses have no address here ([`super::Hidden`]).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::{named, replays, OpBytes, ProfileReport, Touched, TraceSamples, CARD_READ_GBPS};

/// Who wrote the bytes an op reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Source {
    /// The op right before it.
    Before,
    /// An op further back in the trace.
    Earlier,
    /// The op itself: partial results put back and fetched again, or a tensor changed in place.
    Itself,
    /// Nobody in the trace until later: state carried from replay to replay.
    Carried,
    /// Nobody in the trace.
    Constant,
    /// The trace's own programs, copied back into the units' caches as it runs.
    Programs,
    /// Not known: an index on the card chooses the address.
    Unknown,
}

impl Source {
    pub const COUNT: usize = 7;
    pub const ALL: [Source; Self::COUNT] = [
        Source::Before,
        Source::Earlier,
        Source::Itself,
        Source::Carried,
        Source::Constant,
        Source::Programs,
        Source::Unknown,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Source::Before => "written by the op right before",
            Source::Earlier => "written earlier in the trace",
            Source::Itself => "written by the same op",
            Source::Carried => "carried state",
            Source::Constant => "weights and inputs",
            Source::Programs => "the trace's own programs",
            Source::Unknown => "address not known",
        }
    }

    pub const fn meaning(self) -> &'static str {
        match self {
            Source::Before => {
                "made by one op and read back by the next: traffic that keeping it in the units' own \
                 memory, or joining the two, could save"
            }
            Source::Earlier => "made by an op further back",
            Source::Itself => {
                "partial results put back and fetched again, or a tensor changed in place"
            }
            Source::Carried => {
                "read before the trace first writes there. Also an input whose memory is used again \
                 later, which looks the same"
            }
            Source::Constant => "never written by the trace",
            Source::Programs => "copied back into the units' caches as the trace runs",
            Source::Unknown => "rows an index on the card chooses",
        }
    }
}

/// An op's GDDR bytes by where they come from and where they go.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Traffic {
    /// Bytes read by [`Source::ALL`]: each byte's first read in the op, then every read of it after.
    pub read: [[u64; 2]; Source::COUNT],
    /// Of the bytes read again, those a product's operands are read by: by a unit that has read them
    /// in this op, and by other units, which need them too.
    pub again_same_unit: u64,
    pub again_other_units: u64,
    /// Of the bytes at places not known, those whose tensor the trace made, and those of weights and
    /// inputs.
    pub picked_made: u64,
    pub picked_constant: u64,
    /// Bytes written, each once: read by a later op of the trace, or by the op itself (a run's op
    /// handing the next its value).
    pub used: u64,
    /// Read by the next replay (carried state), or still held when the capture ended.
    pub kept: u64,
    /// Read by no op at a known place, in an op some of whose rows an index on the card picks later.
    pub maybe: u64,
    /// Read by no op, and given back before the capture ended.
    pub unread: u64,
    /// Bytes written again by the same op, and bytes written to places not known.
    pub rewritten: u64,
    pub written_unknown: u64,
}

impl Traffic {
    pub fn add(&mut self, o: &Traffic) {
        for (a, b) in self.read.iter_mut().zip(&o.read) {
            a[0] += b[0];
            a[1] += b[1];
        }
        self.again_same_unit += o.again_same_unit;
        self.again_other_units += o.again_other_units;
        self.picked_made += o.picked_made;
        self.picked_constant += o.picked_constant;
        self.used += o.used;
        self.kept += o.kept;
        self.maybe += o.maybe;
        self.unread += o.unread;
        self.rewritten += o.rewritten;
        self.written_unknown += o.written_unknown;
    }

    pub fn read_bytes(&self) -> u64 {
        self.read.iter().flatten().sum()
    }

    pub fn write_bytes(&self) -> u64 {
        self.used + self.kept + self.maybe + self.unread + self.rewritten + self.written_unknown
    }

    /// The bytes read again that are no product's: what an op fetches twice for no such reason.
    pub fn again_elsewhere(&self) -> u64 {
        let again: u64 = self.read.iter().map(|r| r[1]).sum();
        again - self.again_same_unit - self.again_other_units
    }
}

/// Address ranges that do not overlap, each with a value.
#[derive(Clone, Debug, Default)]
struct Ranges(BTreeMap<u64, (u64, usize)>);

impl Ranges {
    /// Give `at..end` the value `v`, over whatever was there.
    fn set(&mut self, at: u64, end: u64, v: usize) {
        if at >= end {
            return;
        }
        if let Some((&a, &(e, old))) = self.0.range(..at).next_back() {
            if e > at {
                self.0.insert(a, (at, old));
                if e > end {
                    self.0.insert(end, (e, old));
                }
            }
        }
        let over: Vec<u64> = self.0.range(at..end).map(|(&a, _)| a).collect();
        for a in over {
            let (e, old) = self.0.remove(&a).unwrap_or_default();
            if e > end {
                self.0.insert(end, (e, old));
            }
        }
        self.0.insert(at, (end, v));
    }

    /// Call `f(at, end, value)` over `at..end` in order, `None` where nothing lies.
    fn over(&self, at: u64, end: u64, mut f: impl FnMut(u64, u64, Option<usize>)) {
        let from = self.0.range(..=at).next_back().map_or(at, |(&a, _)| a);
        let mut done = at;
        for (&a, &(e, v)) in self.0.range(from..end) {
            let (a, e) = (a.max(done), e.min(end));
            if e <= a {
                continue;
            }
            if a > done {
                f(done, a, None);
            }
            f(a, e, Some(v));
            done = e;
        }
        if done < end {
            f(done, end, None);
        }
    }
}

/// Each op's [`Traffic`], from what the ops before and after it touch.
#[derive(Debug, Default)]
pub struct Sources {
    ops: Vec<Traffic>,
    /// The last op to write each address.
    writer: Ranges,
    /// Reads of addresses nothing had written yet: the op, the range, and its bytes read first and
    /// again.
    unwritten: Vec<(usize, u64, u64, u64)>,
    /// What each op's writes still wait to be read: the op's bytes, each once, by address.
    waiting: Ranges,
    /// Rows picked on the card from a tensor nothing had written yet: the op, its row 0, the bytes.
    picked: Vec<(usize, u64, u64)>,
    /// The ops whose output has rows picked from it on the card.
    picked_from: std::collections::BTreeSet<usize>,
    /// By reader and writer: the bytes read once, and again.
    pairs: BTreeMap<(usize, usize), [u64; 2]>,
}

impl Sources {
    /// The trace's next op: what it touches, and, of `bytes`, what no address is known of and the
    /// programs copied back.
    pub fn op(&mut self, touched: &Touched, bytes: &OpBytes) {
        let k = self.ops.len();
        let mut t = Traffic::default();
        t.read[Source::Programs as usize][0] = bytes.program_bytes;
        t.read[Source::Unknown as usize][0] = bytes.hidden.read;
        t.written_unknown = bytes.hidden.write;
        let bytes_of = |v: &[(u64, u64)]| v.iter().map(|w| w.1 - w.0).sum::<u64>();
        let written = replays::merged(touched.write.clone());
        t.rewritten = bytes_of(&touched.write) - bytes_of(&written);
        // Second reads by products: within each unit, then what several units read.
        let sum = |v: &[(u64, u64)]| v.iter().map(|r| r.1 - r.0).sum::<u64>();
        let (mut all, mut once) = (0, Vec::new());
        let mut reads = touched.products.clone();
        reads.sort_unstable();
        for unit in reads.chunk_by(|a, b| a.0 == b.0) {
            let unit: Vec<(u64, u64)> = unit.iter().map(|r| (r.1, r.2)).collect();
            all += sum(&unit);
            once.extend(replays::merged(unit));
        }
        let units_once = sum(&once);
        t.again_same_unit = all - units_once;
        t.again_other_units = units_once - sum(&replays::merged(once));
        for &(at, bytes) in &touched.picked {
            let mut by = None;
            self.writer.over(at, at + 1, |_, _, w| by = w);
            match by {
                Some(j) => {
                    t.picked_made += bytes;
                    self.pairs.entry((k, j)).or_default()[0] += bytes;
                    self.picked_from.insert(j);
                }
                None => self.picked.push((k, at, bytes)),
            }
        }
        // Its own: what a unit read after writing it itself in this op. A read of an address the
        // op overwrites only later (a run's later op reusing a freed tensor's place) is the writer's
        // before it.
        let mut own = Ranges::default();
        for &(at, end) in &replays::merged(touched.self_read.clone()) {
            own.set(at, end, k);
        }
        // Each stretch of addresses read the same number of times.
        let mut edges: Vec<(u64, i64)> = Vec::with_capacity(touched.read.len() * 2);
        for &(at, end) in &touched.read {
            edges.push((at, 1));
            edges.push((end, -1));
        }
        edges.sort_unstable();
        let (mut times, mut from) = (0i64, 0);
        for (at, d) in edges {
            if times > 0 && at > from {
                let times = times as u64;
                own.over(from, at, |a, e, mine| {
                    if mine.is_some() {
                        t.count(Source::Itself, e - a, times);
                        return;
                    }
                    let mut read = Vec::new();
                    self.writer.over(a, e, |a, e, by| match by {
                        Some(j) => {
                            let s = if j + 1 == k {
                                Source::Before
                            } else {
                                Source::Earlier
                            };
                            t.count(s, e - a, times);
                            let p = self.pairs.entry((k, j)).or_default();
                            p[0] += e - a;
                            p[1] += (e - a) * (times - 1);
                            read.push((a, e));
                        }
                        None => self.unwritten.push((k, a, e, times)),
                    });
                    // Read: no longer waiting, and its writer's bytes are used.
                    for (a, e) in read {
                        let mut found = Vec::new();
                        self.waiting
                            .over(a, e, |a, e, by| found.extend(by.map(|j| (a, e, j))));
                        for (a, e, j) in found {
                            if j != usize::MAX {
                                self.ops[j].used += e - a;
                                self.waiting.set(a, e, usize::MAX);
                            }
                        }
                    }
                });
            }
            times += d;
            from = at;
        }
        for &(at, end) in &written {
            t.unread += end - at;
            self.writer.set(at, end, k);
            self.waiting.set(at, end, k);
        }
        // What it read back itself is used: a run's op handing the next its value on a unit.
        for (a, e) in replays::merged(touched.self_read.clone()) {
            let mut found = Vec::new();
            self.waiting
                .over(a, e, |a, e, by| found.extend(by.map(|j| (a, e, j))));
            for (a, e, j) in found {
                if j == k {
                    t.used += e - a;
                    self.waiting.set(a, e, usize::MAX);
                }
            }
        }
        self.ops.push(t);
    }

    /// For each op, the ops whose values it reads.
    pub fn made_by(&self) -> Vec<Vec<super::pairs::MadeBy>> {
        let mut out = vec![Vec::new(); self.ops.len()];
        for (&(k, j), &[once, again]) in &self.pairs {
            if let Some(of) = out.get_mut(k) {
                of.push((j as u32, once, again));
            }
        }
        out
    }

    /// Every op's, once the last was seen. `given_back`: the memory freed before the trace's end;
    /// what lies elsewhere is kept.
    pub fn finish(mut self, given_back: Vec<(u64, u64)>) -> Vec<Traffic> {
        for (k, at, bytes) in std::mem::take(&mut self.picked) {
            let mut by = None;
            self.writer.over(at, at + 1, |_, _, w| by = w);
            match by {
                Some(j) => {
                    self.ops[k].picked_made += bytes;
                    self.picked_from.insert(j);
                }
                None => self.ops[k].picked_constant += bytes,
            }
        }
        // State: what the next replay reads before it is written again.
        for &(_, at, end, _) in &self.unwritten {
            let mut found = Vec::new();
            self.waiting
                .over(at, end, |a, e, by| found.extend(by.map(|j| (a, e, j))));
            for (a, e, j) in found {
                if j != usize::MAX {
                    self.ops[j].kept += e - a;
                    self.waiting.set(a, e, usize::MAX);
                }
            }
        }
        let mut freed = Ranges::default();
        for (at, end) in replays::merged(given_back) {
            freed.set(at, end, 0);
        }
        for (&at, &(end, j)) in &self.waiting.0 {
            if j != usize::MAX {
                let kept = &mut self.ops[j].kept;
                freed.over(at, end, |a, e, f| {
                    if f.is_none() {
                        *kept += e - a;
                    }
                });
            }
        }
        for (k, at, end, times) in std::mem::take(&mut self.unwritten) {
            let t = &mut self.ops[k];
            self.writer.over(at, end, |a, e, by| {
                let s = by.map_or(Source::Constant, |_| Source::Carried);
                t.count(s, e - a, times);
            });
        }
        for (j, t) in self.ops.iter_mut().enumerate() {
            t.unread -= t.used + t.kept;
            if self.picked_from.contains(&j) {
                t.maybe = std::mem::take(&mut t.unread);
            }
        }
        self.ops
    }
}

impl Traffic {
    /// Every byte moved, in four parts: what came from weights and inputs, what came from values the
    /// trace made, what was written, and the rest (carried state, programs).
    pub fn summary(&self) -> [(&'static str, u64); 4] {
        let from = |s: Source| self.read[s as usize].iter().sum::<u64>();
        let constant = from(Source::Constant) + self.picked_constant;
        let made = [Source::Before, Source::Earlier, Source::Itself]
            .into_iter()
            .map(from)
            .sum::<u64>()
            + self.picked_made;
        [
            ("weights and inputs read", constant),
            ("values the trace made read back", made),
            ("written", self.write_bytes()),
            (
                "state and programs read",
                self.read_bytes() - constant - made,
            ),
        ]
    }

    /// The bytes read again, by why.
    pub fn again_parts(&self) -> [(&'static str, u64); 3] {
        [
            (
                "products: other units need the same rows",
                self.again_other_units,
            ),
            (
                "products: the same unit reads them again (its block plan)",
                self.again_same_unit,
            ),
            ("everything else", self.again_elsewhere()),
        ]
    }

    /// The bytes written, by what becomes of them.
    pub fn written_parts(&self) -> [(&'static str, u64); 6] {
        [
            ("read by a later op, or by the op itself", self.used),
            ("kept after the trace: results and carried state", self.kept),
            (
                "perhaps read by a later op that picks rows on the card",
                self.maybe,
            ),
            ("read by no op: not known why", self.unread),
            ("written again by the same op", self.rewritten),
            ("address not known", self.written_unknown),
        ]
    }

    fn count(&mut self, s: Source, bytes: u64, times: u64) {
        let r = &mut self.read[s as usize];
        r[0] += bytes;
        r[1] += bytes * (times - 1);
    }
}

/// The time `bytes` take at the card's full rate, milliseconds.
pub(super) fn full_speed_ms(bytes: u64) -> f64 {
    bytes as f64 / CARD_READ_GBPS / 1e6
}

impl ProfileReport {
    /// The trace's traffic in one sentence.
    pub(super) fn traffic_line(&self, out: &mut String, t: &TraceSamples) {
        let mut all = Traffic::default();
        t.ops.iter().for_each(|o| all.add(&o.traffic));
        let total = all.read_bytes() + all.write_bytes();
        if total == 0 {
            return;
        }
        let parts: Vec<String> = all
            .summary()
            .iter()
            .filter(|p| p.1 > 0)
            .map(|(what, b)| {
                let (gb, share) = (*b as f64 / 1e9, 100.0 * *b as f64 / total as f64);
                format!("{what} {gb:.2} GB ({share:.0}%)")
            })
            .collect();
        let _ = writeln!(
            out,
            "**Memory traffic a replay: {:.2} GB, {:.1} ms at full speed:** {}.\n",
            total as f64 / 1e9,
            full_speed_ms(total),
            parts.join(", ")
        );
    }

    /// The trace's traffic at full speed, and where it comes from.
    pub(super) fn traffic_table(&self, out: &mut String, t: &TraceSamples) {
        let mut all = Traffic::default();
        t.ops.iter().for_each(|o| all.add(&o.traffic));
        let (read, write) = (all.read_bytes(), all.write_bytes());
        if read + write == 0 {
            return;
        }
        let total = full_speed_ms(read + write);
        let mb = |b: u64| b as f64 / 1e6;
        let _ = writeln!(
            out,
            "\n**Traffic at full speed: {total:.1} ms a replay.** The trace reads {:.1} MB and writes {:.1} \
             MB (every op, timed or not), and moving them takes that long at {CARD_READ_GBPS} GB/s with \
             nothing else in the way. A target below it needs less traffic, whatever else is done.\n\n\
             Where it comes from, by address. `again` is every read after an op's first of the same \
             bytes. Padding is not told apart: it has addresses like any data.\n\n\
             | read | MB | of it again | ms at full speed | % of the traffic |\n|---|--:|--:|--:|--:|",
            mb(read),
            mb(write),
        );
        let share = |b: u64| 100.0 * b as f64 / (read + write) as f64;
        for s in Source::ALL {
            let [first, again] = all.read[s as usize];
            if first + again > 0 {
                let again_mb = match s {
                    Source::Unknown => "not known".into(),
                    _ => format!("{:.1}", mb(again)),
                };
                let _ = writeln!(
                    out,
                    "| {} | {:.1} | {again_mb} | {:.1} | {:.1} |",
                    s.name(),
                    mb(first + again),
                    full_speed_ms(first + again),
                    share(first + again)
                );
            }
            if let (Source::Unknown, true) = (s, first + again > 0) {
                for (what, b) in [
                    ("of values the trace made", all.picked_made),
                    ("of weights and inputs", all.picked_constant),
                ] {
                    let _ = writeln!(
                        out,
                        "| - rows {what} | {:.1} | not known | {:.1} | {:.1} |",
                        mb(b),
                        full_speed_ms(b),
                        share(b)
                    );
                }
            }
        }
        let _ = writeln!(
            out,
            "\n| read again | MB | ms at full speed | % of the traffic |\n|---|--:|--:|--:|"
        );
        for (what, b) in all.again_parts() {
            let _ = writeln!(
                out,
                "| {what} | {:.1} | {:.1} | {:.1} |",
                mb(b),
                full_speed_ms(b),
                share(b)
            );
        }
        let _ = writeln!(
            out,
            "\n| written | MB | ms at full speed | % of the traffic |\n|---|--:|--:|--:|"
        );
        for (what, b) in all.written_parts() {
            if b > 0 {
                let _ = writeln!(
                    out,
                    "| {what} | {:.1} | {:.1} | {:.1} |",
                    mb(b),
                    full_speed_ms(b),
                    share(b)
                );
            }
        }
        out.push('\n');
        for s in Source::ALL {
            if all.read[s as usize] != [0; 2] {
                let _ = writeln!(out, "- {}: {}.", s.name(), s.meaning());
            }
        }
        let mut labels: BTreeMap<&str, (u64, Traffic)> = BTreeMap::new();
        for o in &t.ops {
            let l = labels.entry(o.label).or_default();
            l.0 += 1;
            l.1.add(&o.traffic);
        }
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by_key(|(_, (_, t))| std::cmp::Reverse(t.read_bytes() + t.write_bytes()));
        let _ = writeln!(
            out,
            "\n| label | ops | ms at full speed | read MB: op before | earlier | itself | carried | \
             weights, inputs | programs | not known | of it again | written MB |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
        );
        for (label, (ops, t)) in labels.iter().take(25) {
            let by: String = t
                .read
                .iter()
                .map(|r| format!(" {:.1} |", mb(r[0] + r[1])))
                .collect();
            let _ = writeln!(
                out,
                "| {} | {ops} | {:.2} |{by} {:.1} | {:.1} |",
                named(label),
                full_speed_ms(t.read_bytes() + t.write_bytes()),
                mb(t.read.iter().map(|r| r[1]).sum()),
                mb(t.write_bytes()),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    /// An op that wrote `write` before it read `read`: a read of what it wrote is its own.
    fn touched(read: &[(u64, u64)], write: &[(u64, u64)]) -> Touched {
        let self_read = read
            .iter()
            .flat_map(|&(a, b)| {
                write
                    .iter()
                    .filter(move |&&(c, d)| c < b && a < d)
                    .map(move |&(c, d)| (a.max(c), b.min(d)))
            })
            .collect();
        Touched {
            read: read.to_vec(),
            write: write.to_vec(),
            self_read,
            ..Touched::default()
        }
    }

    /// An op's moves in its units' stream order.
    fn in_order(moves: &[(usize, u32, u32, u32)]) -> Touched {
        let mut t = Touched::default();
        for &(unit, kind, at, len) in moves {
            t.unit = unit;
            t.see(&[kind, 0, 0, at, 0, len, 0, 0], false);
        }
        t
    }

    /// A run whose later op writes where its earlier op read (the place of a tensor freed inside the
    /// run): the read is of the op before's value, which is used, not the run's own. What a unit
    /// wrote and then read itself (an op of the run handing the next its value) is the run's own.
    #[test]
    fn a_runs_read_of_a_place_it_overwrites_later_is_the_writers_before() {
        use tt_isa::dm::op::{READ, WRITE};
        let mut s = Sources::default();
        let none = OpBytes::default();
        s.op(&in_order(&[(0, WRITE, 0, 100)]), &none);
        // Unit 0 reads 0..100, then writes 200..300 and reads it back, then writes 0..100 over the
        // value it read.
        s.op(
            &in_order(&[
                (0, READ, 0, 100),
                (0, WRITE, 200, 100),
                (0, READ, 200, 100),
                (0, WRITE, 0, 100),
            ]),
            &none,
        );
        let t = s.finish(vec![(0, u64::MAX)]);
        assert_eq!(read(&t[1], Source::Before), [100, 0]);
        assert_eq!(read(&t[1], Source::Itself), [100, 0]);
        assert_eq!((t[0].used, t[0].unread), (100, 0));
        // What it read back itself is used; what it wrote over the value it read, nobody reads.
        assert_eq!((t[1].used, t[1].unread), (100, 100));
    }

    fn of(ops: &[Touched]) -> Vec<Traffic> {
        let mut s = Sources::default();
        ops.iter().for_each(|t| s.op(t, &OpBytes::default()));
        s.finish(vec![(0, u64::MAX)])
    }

    fn read(t: &Traffic, s: Source) -> [u64; 2] {
        t.read[s as usize]
    }

    /// One read of each kind, and the split of one read that spans two of them.
    #[test]
    fn reads_are_told_by_who_wrote_the_bytes() {
        let t = of(&[
            // Weights at 0..100; state at 500..600, which op 2 writes.
            touched(&[(0, 100), (500, 600)], &[(1000, 1100)]),
            // Half from the op before, half never written.
            touched(&[(1050, 1150)], &[(2000, 2100)]),
            touched(&[(1000, 1100), (2000, 2100)], &[(500, 600)]),
        ]);
        assert_eq!(read(&t[0], Source::Constant), [100, 0]);
        assert_eq!(read(&t[0], Source::Carried), [100, 0]);
        assert_eq!(read(&t[1], Source::Before), [50, 0]);
        assert_eq!(read(&t[1], Source::Constant), [50, 0]);
        assert_eq!(read(&t[2], Source::Earlier), [100, 0]);
        assert_eq!(read(&t[2], Source::Before), [100, 0]);
        // What op 0 wrote was read twice over by two ops: used once. Op 2's state is the next replay's.
        assert_eq!((t[0].used, t[0].unread), (100, 0));
        assert_eq!((t[1].used, t[1].unread), (100, 0));
        assert_eq!((t[2].used, t[2].kept, t[2].unread), (0, 100, 0));
    }

    /// The parts add up to the bytes moved, however often each is read and however reads overlap.
    #[test]
    fn every_byte_moved_is_in_one_part() {
        let ops = [
            touched(
                &[(0, 64), (0, 64), (32, 96), (0, 64)],
                &[(200, 264), (232, 296)],
            ),
            touched(&[(200, 296), (280, 300), (40, 50)], &[(200, 210)]),
        ];
        let t = of(&ops);
        for (o, t) in ops.iter().zip(&t) {
            let sum = |v: &[(u64, u64)]| v.iter().map(|r| r.1 - r.0).sum::<u64>();
            assert_eq!(t.read_bytes(), sum(&o.read));
            assert_eq!(t.write_bytes(), sum(&o.write));
        }
        assert_eq!(read(&t[0], Source::Constant), [96, 160]);
        assert_eq!(t[0].rewritten, 32);
        assert_eq!(read(&t[1], Source::Itself), [10, 0]);
        // 210..296 is the op before's, its last 16 bytes read twice.
        assert_eq!(read(&t[1], Source::Before), [86, 16]);
    }

    /// An op's reads are put to the ops that wrote them; its own and the weights are not.
    #[test]
    fn each_read_names_its_writer() {
        let mut s = Sources::default();
        let none = OpBytes::default();
        s.op(&touched(&[], &[(0, 100)]), &none);
        s.op(&touched(&[], &[(100, 200)]), &none);
        s.op(
            &touched(
                &[(50, 150), (50, 100), (900, 950), (300, 310)],
                &[(300, 310)],
            ),
            &none,
        );
        assert_eq!(s.made_by()[2], [(0, 50, 50), (1, 50, 0)]);
    }

    /// Memory used again belongs to whoever wrote it last: a tensor's bytes are not credited to the
    /// one that lay there before.
    #[test]
    fn memory_used_again_is_its_last_writers() {
        let t = of(&[
            touched(&[], &[(0, 100)]),
            touched(&[], &[(0, 100)]),
            touched(&[(0, 100)], &[]),
        ]);
        assert_eq!(read(&t[2], Source::Before), [100, 0]);
        assert_eq!((t[0].used, t[0].unread), (0, 100));
        assert_eq!((t[1].used, t[1].unread), (100, 0));
    }

    /// Only what several units or one unit's blocks read again is put down to products.
    #[test]
    fn second_reads_are_split_by_why() {
        let t = of(&[Touched {
            read: vec![
                (0, 100),
                (0, 100),
                (0, 100),
                (50, 100),
                (500, 600),
                (500, 600),
            ],
            products: vec![(0, 0, 100), (1, 0, 100), (1, 0, 100), (2, 50, 100)],
            ..Touched::default()
        }]);
        assert_eq!(read(&t[0], Source::Constant), [200, 350]);
        assert_eq!((t[0].again_same_unit, t[0].again_other_units), (100, 150));
        assert_eq!(t[0].again_elsewhere(), 100);
        assert_eq!(t[0].again_parts().iter().map(|p| p.1).sum::<u64>(), 350);
    }

    /// Outputs are told from what was given back; a tensor with rows picked later is neither.
    #[test]
    fn what_no_op_reads_is_kept_or_perhaps_picked_or_not_known() {
        let mut s = Sources::default();
        let none = OpBytes::default();
        for at in [0, 100, 200] {
            s.op(&touched(&[], &[(at, at + 100)]), &none);
        }
        let picks = Touched {
            picked: vec![(100, 64), (9000, 32)],
            ..Touched::default()
        };
        s.op(&picks, &none);
        assert_eq!(s.made_by(), [vec![], vec![], vec![], vec![(1, 64, 0)]]);
        let t = s.finish(vec![(100, 300)]);
        assert_eq!((t[0].kept, t[0].maybe, t[0].unread), (100, 0, 0));
        assert_eq!((t[1].kept, t[1].maybe, t[1].unread), (0, 100, 0));
        assert_eq!((t[2].kept, t[2].maybe, t[2].unread), (0, 0, 100));
        assert_eq!((t[3].picked_made, t[3].picked_constant), (64, 32));
        let mut all = t[3];
        all.read[Source::Unknown as usize][0] = 96;
        all.read[Source::Earlier as usize] = [10, 5];
        all.read[Source::Constant as usize] = [7, 0];
        all.read[Source::Carried as usize] = [3, 0];
        assert_eq!(all.summary().map(|p| p.1), [39, 79, 0, 3]);
        assert!(t[..3].iter().all(|t| t.write_bytes() == 100));
    }

    #[test]
    fn bytes_at_unknown_places_are_neither_weights_nor_results() {
        let mut s = Sources::default();
        let hidden = Hidden {
            reads: 2,
            read: 128,
            writes: 1,
            write: 64,
        };
        let bytes = OpBytes {
            hidden,
            program_bytes: 32,
            ..OpBytes::default()
        };
        s.op(&touched(&[], &[]), &bytes);
        let t = s.finish(vec![(0, u64::MAX)]);
        assert_eq!(read(&t[0], Source::Unknown), [128, 0]);
        assert_eq!(read(&t[0], Source::Programs), [32, 0]);
        assert_eq!(t[0].written_unknown, 64);
        assert_eq!((t[0].read_bytes(), t[0].write_bytes()), (160, 64));
    }

    #[test]
    fn the_report_leads_with_the_traffic_at_full_speed() {
        let op = |label, traffic| OpInfo {
            label,
            traffic,
            ..OpInfo::default()
        };
        let mut a = Traffic {
            unread: 200_000_000,
            ..Traffic::default()
        };
        a.read[Source::Constant as usize] = [100_000_000, 212_000_000];
        let t = TraceSamples {
            ops: vec![op("product", a)],
            ..TraceSamples::default()
        };
        let mut out = String::new();
        ProfileReport::default().traffic_line(&mut out, &t);
        assert!(
            out.contains("0.51 GB, 1.0 ms at full speed:** weights and inputs read 0.31 GB (61%), written 0.20 GB (39%)."),
            "{out}"
        );
        ProfileReport::default().traffic_table(&mut out, &t);
        assert!(
            out.contains("Traffic at full speed: 1.0 ms a replay"),
            "{out}"
        );
        assert!(
            out.contains("| weights and inputs | 312.0 | 212.0 | 0.6 | 60.9 |"),
            "{out}"
        );
        assert!(
            out.contains("| read by no op: not known why | 200.0 | 0.4 |"),
            "{out}"
        );
        assert!(
            out.contains("| everything else | 212.0 | 0.4 | 41.4 |"),
            "{out}"
        );
    }
}
