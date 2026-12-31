//! The hardware counters NC samples a pair: the table of reads and writes it is given, and what they
//! counted.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use tt_isa::perf::{self, niu, Bank, Counter};

use super::nc::{NcCounts, COUNTER_MISS_CYCLES};
use super::samples::TraceSamples;
use super::{named, ProfileReport};

#[cfg(doc)]
use super::ProfileOptions;

/// What RISCV NC samples at each pair ([`tt_isa::dm::nc_counters`]): up to
/// [`tt_isa::dm::nc_counters::MAX_READS`] words to read, and the writes that arm the banks, made
/// once when NC takes the table up. Built only through [`CounterTable::new`], which checks every
/// access as NC will.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CounterTable {
    reads: [u32; tt_isa::dm::nc_counters::MAX_READS as usize],
    writes: [[u32; 2]; tt_isa::dm::nc_counters::MAX_WRITES as usize],
    counts: u32,
    /// What each read counts, as the summary names it ([`CounterTable::of_set`]); empty where the
    /// table was made from addresses.
    names: [&'static str; tt_isa::dm::nc_counters::MAX_READS as usize],
}

/// The counters `TT_PROFILE_COUNTERS` names together: at most one a bank, those that tell an op's
/// kinds of time apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CounterSet {
    /// The matrix unit busy, math with its operands, T1's next instruction held back.
    Compute,
    /// Math (either unit) busy, the packer busy, T2 held back.
    Pack,
    /// Math busy, unpacker A busy, T0 held back.
    Unpack,
    /// The 64-byte words NoC 0 brought in, and each NoC's write acknowledgements and words sent.
    Noc,
}

impl std::str::FromStr for CounterSet {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        Ok(match name {
            "compute" => Self::Compute,
            "pack" => Self::Pack,
            "unpack" => Self::Unpack,
            "noc" => Self::Noc,
            other => {
                return Err(format!(
                    "no counter set {other:?}: compute, pack, unpack or noc"
                ))
            }
        })
    }
}

impl CounterTable {
    /// A table of `reads` and `writes`, or what [`tt_isa::dm::nc_counters::check`] refuses.
    pub fn new(reads: &[u64], writes: &[(u64, u32)]) -> Result<Self, u32> {
        use tt_isa::dm::nc_counters as c;
        let mut table = CounterTable {
            reads: [0; c::MAX_READS as usize],
            writes: [[0; 2]; c::MAX_WRITES as usize],
            counts: c::counts(reads.len() as u32, writes.len() as u32),
            names: [""; c::MAX_READS as usize],
        };
        if reads.len() > table.reads.len() || writes.len() > table.writes.len() {
            return Err(c::BAD_COUNTS);
        }
        for (r, &a) in table.reads.iter_mut().zip(reads) {
            *r = u32::try_from(a).map_err(|_| c::BAD_COUNTS)?;
        }
        for (w, &(a, v)) in table.writes.iter_mut().zip(writes) {
            *w = [u32::try_from(a).map_err(|_| c::BAD_COUNTS)?, v];
        }
        match c::check(table.counts, &table.reads, &table.writes) {
            0 => Ok(table),
            refused => Err(refused),
        }
    }

    /// The tile's wall clock's low word, then one counter of each bank `counters` name, then the
    /// NoC counters `niu` names (`(noc, index)`), with the writes that start each bank under the
    /// counter's select. One counter a bank (a bank shows one select at a time), and none of the L1
    /// bank's: choosing its ports writes [`tt_isa::perf::L1_MUX`], which no card has been seen to
    /// take yet. Unpack's selects are 0 to 10 and Pack's 11 to 18 (`tt_isa::perf`).
    pub fn of_counters(counters: &[Counter], niu: &[(u8, u8)]) -> Result<Self, u32> {
        let mut reads = vec![tt_isa::tensix::timestamper::WALL_CLOCK_L];
        let mut writes = Vec::new();
        for (i, c) in counters.iter().enumerate() {
            let own = match c.bank {
                Bank::Unpack => c.select <= 10,
                Bank::Pack => (11..=18).contains(&c.select),
                Bank::L1 => false,
                Bank::Threads | Bank::Math => true,
            };
            if !own || c.mux.is_some() || counters[..i].iter().any(|o| o.bank == c.bank) {
                return Err(tt_isa::dm::nc_counters::BAD_COUNTS);
            }
            let r = c.bank.regs();
            reads.push(r.count);
            writes.extend([
                (r.period, perf::PERIOD_MAX),
                (r.mode, c.mode_word()),
                (r.control, 0),
                (r.control, perf::START),
            ]);
        }
        reads.extend(
            niu.iter()
                .map(|&(noc, index)| perf::niu::counter(noc, index)),
        );
        CounterTable::new(&reads, &writes)
    }

    /// The table of `set`: the tile's wall clock, then the set's counters.
    pub fn of_set(set: CounterSet) -> Self {
        match set {
            CounterSet::Compute => Self::of_named(
                &[Counter::FPU, Counter::SOURCE_READY, Counter::STALLED[1]],
                &[],
                &["FPU busy", "math had operands", "T1 held back"],
            ),
            CounterSet::Pack => Self::of_named(
                &[Counter::MATH, Counter::PACKER, Counter::STALLED[2]],
                &[],
                &["math busy", "packer busy", "T2 held back"],
            ),
            CounterSet::Unpack => Self::of_named(
                &[Counter::MATH, Counter::UNPACK_A, Counter::STALLED[0]],
                &[],
                &["math busy", "unpacker A busy", "T0 held back"],
            ),
            CounterSet::Noc => Self::of_named(
                &[],
                &[
                    (0, niu::READ_WORDS),
                    (0, niu::WRITE_ACKS),
                    (0, niu::WRITE_WORDS_SENT),
                    (1, niu::WRITE_ACKS),
                    (1, niu::WRITE_WORDS_SENT),
                ],
                &[
                    "NoC0 words read",
                    "NoC0 write acks",
                    "NoC0 words sent",
                    "NoC1 write acks",
                    "NoC1 words sent",
                ],
            ),
        }
    }

    /// [`CounterTable::of_counters`] of a set, and what the summary calls each counter.
    fn of_named(counters: &[Counter], niu: &[(u8, u8)], names: &[&'static str]) -> Self {
        let mut table = Self::of_counters(counters, niu)
            .expect("a set's counters are one a bank, and NC may read them");
        table.names[0] = "cycles";
        table.names[1..][..names.len()].copy_from_slice(names);
        table
    }

    /// What each read counts ([`CounterTable::of_set`]), the wall clock's first.
    pub fn names(&self) -> &[&'static str] {
        &self.names[..(self.counts & 0xff) as usize]
    }

    /// The words read at each sample, in order.
    pub fn reads(&self) -> &[u32] {
        &self.reads[..(self.counts & 0xff) as usize]
    }

    /// The writes made when NC takes the table up, in order.
    pub fn writes(&self) -> &[[u32; 2]] {
        &self.writes[..(self.counts >> 8) as usize]
    }

    /// The table's words from [`tt_isa::dm::nc_counters::COUNTS`] on: the counts, the reads, the
    /// writes.
    pub fn words(&self) -> Vec<u32> {
        let mut w = vec![self.counts];
        w.extend(self.reads);
        w.extend(self.writes.iter().flatten());
        w
    }
}

impl ProfileReport {
    /// [`ProfileOptions::counters`]: a trace's tile counters by label, as shares of NC's cycles
    /// between its samples (units and replays summed), with how far the samples lay from B's
    /// stamps of the same boundaries.
    pub(super) fn counter_table(&self, out: &mut String, t: &TraceSamples) {
        if t.by_op.iter().all(|op| op.streams.counts.pairs == 0) || self.counter_names.len() < 2 {
            return;
        }
        let names = &self.counter_names[1..];
        type Row = (u64, NcCounts, u64, std::collections::BTreeSet<u16>);
        let mut labels: BTreeMap<&str, Row> = BTreeMap::new();
        let mut all = NcCounts::default();
        let mut runs = 0;
        let mut distinct: std::collections::BTreeSet<u16> = std::collections::BTreeSet::new();
        for (o, op) in t.ops.iter().zip(&t.by_op) {
            let streams = &op.streams;
            let c = &streams.counts;
            if c.pairs == 0 && c.unpaired == 0 {
                continue;
            }
            let e = labels.entry(o.label).or_default();
            e.0 += 1;
            e.1.add(c);
            e.2 += streams.runs;
            e.3.extend(&streams.sampled);
            all.add(c);
            runs += streams.runs;
            distinct.extend(&streams.sampled);
        }
        // The units that streamed any op of the trace in the replays kept.
        let streamed = t
            .by_op
            .iter()
            .flat_map(|op| op.streams.first.iter().map(|u| u.unit))
            .collect::<std::collections::BTreeSet<u16>>()
            .len();
        let _ = write!(
            out,
            "\nTile counters, read by RISCV NC as it took each op's writer section and once its writes \
             had landed (`TT_PROFILE_COUNTERS`): each a share of NC's cycles between the two, units and \
             replays summed. A share is of NC's window, from taking the writer section to its writes \
             landed, not of the op's compute. {} pairs, {} samples unpaired. NC's first sample lay at \
             most {} cycles after B's start of its pair, and {} pairs had it over {} (NC took the pair \
             late: their counts may begin with what ran before). The most any pair lost to that late \
             start was {:.2}% of its window, the most a share below undercounts the op's own start by \
             (`worst lost %` a label). NC samples last just before it \
             publishes that it is done; B saw that up to {} cycles later (its poll, which can follow a \
             turn of its prefetch: not in the counts). Coverage: {} unit-op samples of {} that ran \
             these ops, on {} distinct units of the {} that streamed any; a unit not sampled is not in \
             the counts.\n\n| label | ops | units sampled of run | distinct units | pairs | cycles |",
            all.pairs,
            all.unpaired,
            all.begin_after.map_or_else(|| "-".into(), |c| c.to_string()),
            all.misses,
            COUNTER_MISS_CYCLES,
            all.lost_ppm as f64 / 1e4,
            all.end_before.map_or_else(|| "-".into(), |c| c.to_string()),
            all.units,
            runs,
            distinct.len(),
            streamed,
        );
        for n in names {
            let _ = write!(out, " {n} % |");
        }
        let _ = write!(out, " misses | worst lost % |\n|---|--:|--:|--:|--:|--:|");
        for _ in names {
            out.push_str("--:|");
        }
        out.push_str("--:|--:|\n");
        let mut rows: Vec<_> = labels.into_iter().collect();
        rows.sort_by_key(|(_, (_, c, _, _))| std::cmp::Reverse(c.cycles));
        for (label, (ops, c, run, us)) in rows {
            let _ = write!(
                out,
                "| {} | {ops} | {} of {run} | {} | {} | {} |",
                named(label),
                c.units,
                us.len(),
                c.pairs,
                c.cycles
            );
            for d in &c.deltas[1..=names.len()] {
                let _ = write!(out, " {:.1} |", 100.0 * *d as f64 / c.cycles.max(1) as f64);
            }
            let _ = writeln!(out, " {} | {:.2} |", c.misses, c.lost_ppm as f64 / 1e4);
        }
    }

    /// [`ProfileOptions::counters`]: every trace op's units from the first replay that logged it,
    /// one line a unit: NC's pairs, its cycles between samples, each counter's count, and the
    /// farthest its samples lay from B's stamps (cycles).
    pub fn counters_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from("source\tindex\tlabel\twhat\tunit\tpairs\tunpaired\tcycles");
        for n in self.counter_names.iter().skip(1) {
            let _ = write!(out, "\t{}", n.replace(' ', "_"));
        }
        out.push_str("\tbegin_after\tend_before\tmisses\n");
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, op)) in t.ops.iter().zip(&t.by_op).enumerate() {
                let streams = &op.streams;
                for unit in &streams.first {
                    let (u, c) = (unit.unit, &unit.nc.counters);
                    if c.pairs == 0 && c.unpaired == 0 {
                        continue;
                    }
                    let _ = write!(
                        out,
                        "{source}\t{i}\t{}\t{}\t{u}\t{}\t{}\t{}",
                        o.label, o.what, c.pairs, c.unpaired, c.cycles
                    );
                    for d in &c.deltas[1..self.counter_names.len().max(1)] {
                        let _ = write!(out, "\t{d}");
                    }
                    let o = |v: Option<u64>| v.map_or(String::new(), |v| v.to_string());
                    let _ = writeln!(
                        out,
                        "\t{}\t{}\t{}",
                        o(c.begin_after),
                        o(c.end_before),
                        c.misses
                    );
                }
            }
        }
        out
    }
}
