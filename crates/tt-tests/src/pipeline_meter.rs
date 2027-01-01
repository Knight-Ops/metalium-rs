//! One op captured and replayed in the profile mode's pipeline detail (a `--profile` build), its
//! slowest unit's streamed batches and the mean unit's printed in microseconds: what its units
//! wait for (`tt_kernels::profile_mode::PipeStats`), with every line's NC from its entry log
//! (`NcStats`). Under multicast also the slowest and the mean sender's, and the mean reader's.
//! Shared by the probes that meter an op this way (`silicon_probe_performance_contract`,
//! `silicon_probe_attention_rows`); it prints, the probes read the lines.

use tt_device::Transport;
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::profile_mode::{
    CounterSet, CounterTable, Detail, NcStats, PipeStats, ProfileOptions, TraceSamples,
};
use tt_kernels::session::Session;
use tt_kernels::tensor::DramTensor;

/// Capture `op` once, replay it three times in the pipeline detail and print `MEASURE pipeline
/// {what} ...` lines; `picked` units' own batches too. With `ranked` > 0 also the units set against
/// where they sit and what they read ([`ranked_units`]): the `ranked` slowest and fastest by B's
/// issue time, and the mean issue time by grid row, grid column and the channel a unit reads most.
pub fn pipeline<T: Transport>(
    s: &mut Session<T>,
    what: &str,
    picked: &[usize],
    ranked: usize,
    op: impl Fn(&mut Session<T>) -> DramTensor,
) {
    pipeline_counted(s, what, None, picked, ranked, op);
}

/// [`pipeline`], with the shares of `counters` too: one set of hardware counters a run.
pub fn pipeline_counted<T: Transport>(
    s: &mut Session<T>,
    what: &str,
    counters: Option<CounterSet>,
    picked: &[usize],
    ranked: usize,
    op: impl Fn(&mut Session<T>) -> DramTensor,
) {
    let counters = counters.map(CounterTable::of_set);
    let tiles = s.tiles();
    let options = ProfileOptions {
        detail: Detail::Pipeline,
        counters,
        ..ProfileOptions::default()
    };
    s.profile_mode(Some(options))
        .expect("the profile mode changes between steps");
    s.begin_trace().expect("a capture starts");
    let out = op(s);
    let id = s.end_trace().expect("the capture is a trace");
    s.profile_mode(None)
        .expect("the profile mode changes between steps");
    s.profile_mode(Some(options))
        .expect("the profile mode changes between steps");
    for _ in 0..3 {
        s.replay(id).expect("the trace replays");
    }
    s.sync().expect("the card finishes its queue");
    let report = s
        .profile_mode(None)
        .expect("the profile mode changes between steps")
        .expect("the mode was on");
    s.release_trace(id).expect("the trace is alive");
    s.free(out).expect("the tensor is alive");
    let us = |c: u64| c as f64 / report.ticks_per_us;
    for t in report.traces.values() {
        println!(
            "MEASURE pipeline {what}: dropped {:?}, overflowed {}",
            t.pipe_dropped, t.overflowed
        );
        let line = |name: &str, p: &PipeStats, n: u64| {
            print_stats(what, name, p, n, &us);
        };
        for streams in t.by_op.iter().map(|op| &op.streams) {
            if let Some(table) = counters.filter(|_| streams.counts.cycles > 0) {
                let c = &streams.counts;
                let shares = table.names().iter().zip(&c.deltas).skip(1);
                let shares: Vec<String> = shares
                    .map(|(n, &d)| format!("{n} {:.1}%", 100.0 * d as f64 / c.cycles as f64))
                    .collect();
                println!(
                    "MEASURE pipeline {what} counters: {} ({} pairs, {} misses, {:.0} us a pair)",
                    shares.join(", "),
                    c.pairs,
                    c.misses,
                    us(c.cycles) / c.pairs.max(1) as f64
                );
            }
            let Some(sample) = streams.samples.first() else {
                continue;
            };
            line("slowest unit", &sample.slowest, 1);
            line(
                &format!("mean of {} units", sample.units),
                &sample.sum,
                sample.units,
            );
            if sample.sender_units > 0 {
                line("slowest sender", &sample.slowest_sender, 1);
                line(
                    &format!("mean of {} senders", sample.sender_units),
                    &sample.senders,
                    sample.sender_units,
                );
                let mut readers = sample.sum;
                for (a, b) in [
                    (&mut readers.work, sample.senders.work),
                    (&mut readers.starve, sample.senders.starve),
                    (&mut readers.kernel, sample.senders.kernel),
                    (&mut readers.issue, sample.senders.issue),
                    (&mut readers.credit_wait, sample.senders.credit_wait),
                    (&mut readers.credit, sample.senders.credit),
                ] {
                    *a -= b;
                }
                let n = (sample.units - sample.sender_units).max(1) as f64;
                println!(
                    "MEASURE pipeline {what} mean of {} readers: work {:.0} us, starve {:.0}, \
                     kernel {:.0}, issue {:.0}, credit wait {:.0}, credit {:.0}",
                    sample.units - sample.sender_units,
                    us(readers.work) / n,
                    us(readers.starve) / n,
                    us(readers.kernel) / n,
                    us(readers.issue) / n,
                    us(readers.credit_wait) / n,
                    us(readers.credit) / n,
                );
            }
        }
        for b in t.by_op.iter().flat_map(|op| &op.streams.first) {
            if picked.contains(&usize::from(b.unit)) {
                line(&format!("unit {}", b.unit), &b.stats(), 1);
            }
        }
        if ranked > 0 {
            print_ranked(what, ranked, &tiles, t, &us);
        }
    }
}

/// Prints what one unit's streamed batches (or the sum of `n` units') were spent on, a unit.
fn print_stats(what: &str, name: &str, p: &PipeStats, n: u64, us: &impl Fn(u64) -> f64) {
    let n = n.max(1) as f64;
    println!(
        "MEASURE pipeline {what} {name}: {} batches, work {:.0} us, head {:.0}, ring \
                 {:.0}, issue {:.0}, land {:.0}, starve {:.0}, kernel {:.0}, out_wait {:.0}, \
                 tail {:.0}, pipe {:.0}, ideal {:.0}, packing tail {:.0}",
        p.batches as f64 / n,
        us(p.work) / n,
        us(p.head) / n,
        us(p.ring) / n,
        us(p.issue) / n,
        us(p.land) / n,
        us(p.starve) / n,
        us(p.kernel) / n,
        us(p.out_wait) / n,
        us(p.tail) / n,
        us(p.pipe) / n,
        us(p.ideal) / n,
        us(p.packing_tail) / n,
    );
    println!(
        "MEASURE pipeline {what} {name} B: sent {:.1}, gather {:.0} us, transfer ring {:.0}, \
                 transfer land {:.0}, credit wait {:.0}, credit {:.0}",
        p.sent as f64 / n,
        us(p.gather) / n,
        us(p.transfer_ring) / n,
        us(p.transfer_land) / n,
        us(p.credit_wait) / n,
        us(p.credit) / n,
    );
    let c: &NcStats = &p.nc;
    println!(
        "MEASURE pipeline {what} {name} NC: {:.0} records ({} lost), strips {:.1}, outputs \
                 {:.1}; transfer wait {:.0} us, credit wait {:.0}, multicast {:.0}, settle {:.0}, \
                 credit {:.0}, copy {:.0}, transfer pop {:.0}, output wait {:.0}, write {:.0}, \
                 output pop {:.0}, other {:.0}, idle {:.0}",
        c.records as f64 / n,
        c.lost,
        c.strips as f64 / n,
        c.outputs as f64 / n,
        us(c.transfer_wait) / n,
        us(c.credit_wait) / n,
        us(c.multicast) / n,
        us(c.settle) / n,
        us(c.credit) / n,
        us(c.copy) / n,
        us(c.transfer_pop) / n,
        us(c.output_wait) / n,
        us(c.write) / n,
        us(c.output_pop) / n,
        us(c.other) / n,
        us(c.idle) / n,
    );
    // Each role's pushing a word against the runner's own rate, and its time draining,
    // waiting on its stream and retiring batches (`RoleTotals`; the kernel meter, plan
    // K0). `c/w` at or under `PUSH_BOUND_CYCLES_A_WORD` is the role's own feed.
    let r = &p.roles;
    if r.any() {
        let mut roles = format!("MEASURE pipeline {what} {name} roles:");
        for t in 0..3 {
            let cw = r
                .cycles_a_word(t)
                .map_or_else(|| "-".to_string(), |c| format!("{c:.2}"));
            roles += &format!(
                " T{t} {cw} c/w ({:.0} words), push {:.0} us, drain {:.0}, wait {:.0}, \
                         retire {:.0};",
                r.words[t] as f64 / n,
                us(r.push[t]) / n,
                us(r.drain[t]) / n,
                us(r.wait[t]) / n,
                us(r.retire[t]) / n,
            );
        }
        println!("{roles}");
    }
}

/// Prints each op's units ranked by how long their reads took to issue ([`ranked_units`]).
fn print_ranked(
    what: &str,
    ranked: usize,
    tiles: &[NocCoord<Noc0>],
    t: &TraceSamples,
    us: &impl Fn(u64) -> f64,
) {
    for (k, op) in t.by_op.iter().map(|op| &op.streams).enumerate() {
        let Some(info) = t.ops.get(k) else {
            continue;
        };
        let units: Vec<UnitRead> = op
            .first
            .iter()
            .map(|b| {
                let tile = tiles.get(usize::from(b.unit));
                UnitRead {
                    unit: b.unit,
                    at: tile.map_or((0, 0), |t| (t.x(), t.y())),
                    stats: b.stats(),
                    channels: info.unit_bytes(b.unit).map_or(
                        [0; CHANNELS],
                        tt_kernels::profile_mode::OpBytes::span_channels,
                    ),
                }
            })
            .collect();
        for l in ranked_units(&units, ranked, &us) {
            println!("MEASURE pipeline {what} op {k}: {l}");
        }
    }
}

/// The units named by an environment variable (`0,1,12`), none if unset.
pub fn units_named(var: &str) -> Vec<usize> {
    std::env::var(var)
        .map(|v| v.split(',').filter_map(|u| u.trim().parse().ok()).collect())
        .unwrap_or_default()
}

const CHANNELS: usize = tt_isa::dram::CHANNELS as usize;

/// One unit's share of an op beside where it sits and what it read: its translated NoC #0
/// coordinate, its [`PipeStats`] and the GDDR bytes it read in the op's span by channel.
#[derive(Clone, Copy, Debug)]
pub struct UnitRead {
    pub unit: u16,
    pub at: (u8, u8),
    pub stats: PipeStats,
    pub channels: [u64; CHANNELS],
}

impl UnitRead {
    /// The channel it read most from (the lowest on a tie).
    pub fn busiest(&self) -> usize {
        (0..CHANNELS)
            .max_by_key(|&c| (self.channels[c], std::cmp::Reverse(c)))
            .unwrap_or(0)
    }
}

/// Lines that set units' B issue time against where they sit and what they read: the issue time's
/// spread (slowest over mean), its mean by grid row, by grid column and by the channel a unit
/// reads most, then the `k` slowest and the `k` fastest units with their coordinate, their other
/// times and their megabytes by channel. `us` turns cycles into microseconds.
pub fn ranked_units(units: &[UnitRead], k: usize, us: &dyn Fn(u64) -> f64) -> Vec<String> {
    let mut out = Vec::new();
    if units.is_empty() {
        return out;
    }
    let mean =
        |v: &[&UnitRead]| v.iter().map(|u| us(u.stats.issue)).sum::<f64>() / v.len().max(1) as f64;
    let all: Vec<&UnitRead> = units.iter().collect();
    let slowest = all.iter().map(|u| us(u.stats.issue)).fold(0.0f64, f64::max);
    out.push(format!(
        "issue over {} units: mean {:.0} us, slowest {:.0} ({:.2}x)",
        units.len(),
        mean(&all),
        slowest,
        slowest / mean(&all).max(f64::MIN_POSITIVE)
    ));
    let grouped = |name: &str, key: &dyn Fn(&UnitRead) -> usize| {
        let mut groups: std::collections::BTreeMap<usize, Vec<&UnitRead>> = Default::default();
        for u in units {
            groups.entry(key(u)).or_default().push(u);
        }
        let cells: Vec<String> = groups
            .iter()
            .map(|(g, v)| format!("{g}: {:.0} ({})", mean(v), v.len()))
            .collect();
        format!("issue by {name}: {}", cells.join(", "))
    };
    out.push(grouped("row (y)", &|u| u.at.1 as usize));
    out.push(grouped("column (x)", &|u| u.at.0 as usize));
    out.push(grouped("busiest channel", &|u| u.busiest()));
    let mut ranked: Vec<&UnitRead> = units.iter().collect();
    ranked.sort_by_key(|u| std::cmp::Reverse(u.stats.issue));
    let n = ranked.len();
    let picks = (0..k.min(n)).chain(n.saturating_sub(k).max(k.min(n))..n);
    for r in picks {
        let u = ranked[r];
        let mb: Vec<String> = u
            .channels
            .iter()
            .map(|&b| format!("{:.2}", b as f64 / 1e6))
            .collect();
        out.push(format!(
            "rank {r} unit {} at ({}, {}): issue {:.0} us, starve {:.0}, kernel {:.0}, work {:.0}, \
             {} batches; MB by channel [{}]",
            u.unit,
            u.at.0,
            u.at.1,
            us(u.stats.issue),
            us(u.stats.starve),
            us(u.stats.kernel),
            us(u.stats.work),
            u.stats.batches,
            mb.join(", ")
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(unit: u16, at: (u8, u8), issue: u64, busiest: usize) -> UnitRead {
        let mut channels = [1; CHANNELS];
        channels[busiest] = 10;
        UnitRead {
            unit,
            at,
            stats: PipeStats {
                issue,
                ..PipeStats::default()
            },
            channels,
        }
    }

    /// Rows, columns and channels group the units they name; the ranks list the slowest first and
    /// the fastest last, each unit once even when `k` covers them all.
    #[test]
    fn units_are_grouped_and_ranked() {
        let units = [
            unit(0, (1, 2), 300, 0),
            unit(1, (2, 2), 100, 1),
            unit(2, (1, 3), 200, 0),
        ];
        let lines = ranked_units(&units, 1, &|c| c as f64);
        assert_eq!(
            lines[0],
            "issue over 3 units: mean 200 us, slowest 300 (1.50x)"
        );
        assert_eq!(lines[1], "issue by row (y): 2: 200 (2), 3: 200 (1)");
        assert_eq!(lines[2], "issue by column (x): 1: 250 (2), 2: 100 (1)");
        assert_eq!(lines[3], "issue by busiest channel: 0: 250 (2), 1: 100 (1)");
        assert!(lines[4].starts_with("rank 0 unit 0 at (1, 2): issue 300 us"));
        assert!(lines[5].starts_with("rank 2 unit 1 at (2, 2): issue 100 us"));
        assert_eq!(lines.len(), 6);
        let all = ranked_units(&units, 5, &|c| c as f64);
        assert_eq!(all.len(), 4 + 3, "each unit once");
    }
}
