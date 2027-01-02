//! One op captured and replayed in the profile mode's pipeline detail (a `--profile` build), its
//! slowest unit's streamed batches and the mean unit's printed in microseconds: what its units
//! wait for (`tt_kernels::profile_mode::PipeStats`), with every line's NC from its entry log
//! (`NcStats`). Under multicast also the slowest and the mean sender's, and the mean reader's.
//! Shared by the probes that meter an op this way (`silicon_probe_performance_contract`,
//! `silicon_probe_attention_rows`); it prints, the probes read the lines.

use tt_device::Transport;
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::profile_mode::{
    Batch, CounterSet, CounterTable, Detail, NcStats, PipeStats, ProfileOptions, TraceSamples,
    UnitBatches,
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
    // A replay starts its units one after another, so its first op begins a hundred microseconds later on the last
    // unit than on the first: a copy before the one that is read puts a barrier between.
    let before = op(s);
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
    for made in [before, out] {
        s.free(made).expect("the tensor is alive");
    }
    let us = |c: u64| c as f64 / report.ticks_per_us;
    for t in report.traces.values() {
        println!(
            "MEASURE pipeline {what}: dropped {:?}, overflowed {}",
            t.pipe_dropped, t.overflowed
        );
        let by_op = &t.by_op[t.by_op.len() / 2..];
        if by_op.iter().all(|op| op.streams.first.is_empty()) {
            println!(
                "MEASURE pipeline {what}: no batch was told; an op of more stamps than the card's buffer \
                 holds is timed whole: meter a shorter one"
            );
        }
        let line = |name: &str, p: &PipeStats, n: u64| {
            print_stats(what, name, p, n, &us);
        };
        for streams in by_op.iter().map(|op| &op.streams) {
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
        for b in by_op.iter().flat_map(|op| &op.streams.first) {
            if picked.contains(&usize::from(b.unit)) {
                line(&format!("unit {}", b.unit), &b.stats(), 1);
            }
        }
        for op in by_op {
            print_steps(what, &op.streams.first, &tiles, &us);
            print_writers(what, &op.streams.first, &us);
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

/// Prints what the writer cores of the units that `TT_PIPELINE_NC` names did, a line an entry, from the barrier
/// before the op.
fn print_writers(what: &str, units: &[UnitBatches], us: &impl Fn(u64) -> f64) {
    use tt_isa::dm::nc_log as l;
    let named = units_named("TT_PIPELINE_NC");
    for u in units
        .iter()
        .filter(|u| named.contains(&usize::from(u.unit)))
    {
        for w in u.nc_log.windows(2) {
            let ((tag, at), (_, next)) = (w[0], w[1]);
            let name = match l::kind(tag) {
                l::ANCHOR => "list",
                l::CB => "stream",
                l::WAIT_CREDIT => "wait for credit",
                l::CREDIT => "credit",
                l::MCAST => "multicast",
                l::SETTLE => "settle",
                l::WRITE => "write",
                l::END => "end",
                _ => "other",
            };
            println!(
                "MEASURE pipeline {what} writer of unit {}: {:.2} us {name} {}, {:.2} us",
                u.unit,
                us(at.saturating_sub(u.since)),
                l::arg(tag),
                us(next.saturating_sub(at)),
            );
        }
    }
}

/// A batch on a unit: when its kernel starts and is done, in microseconds from the barrier before the op.
struct Started<'a> {
    unit: u16,
    starts: f64,
    done: f64,
    batch: &'a Batch,
}

/// Prints each batch over all units, from the barrier before the op: when its kernel starts on the first unit,
/// on the mean one and on the last, which that is, and how long the kernel takes and waits for its operands.
fn print_steps(
    what: &str,
    units: &[UnitBatches],
    tiles: &[NocCoord<Noc0>],
    us: &impl Fn(u64) -> f64,
) {
    let mut rows: std::collections::BTreeMap<u8, Vec<&UnitBatches>> = Default::default();
    for u in units {
        if let Some(tile) = tiles.get(usize::from(u.unit)) {
            rows.entry(tile.y()).or_default().push(u);
        }
    }
    let first = units.iter().map(|u| u.since).min().unwrap_or(0);
    for (name, of) in [
        ("begins", (|u| u.since) as fn(&UnitBatches) -> u64),
        ("ends", |u| u.arrive),
    ] {
        let cells: Vec<String> = rows
            .values()
            .map(|row| {
                let at: Vec<f64> = row
                    .iter()
                    .map(|u| us(of(u).saturating_sub(first)))
                    .collect();
                let (lo, hi) = at
                    .iter()
                    .fold((f64::MAX, 0f64), |(lo, hi), &t| (lo.min(t), hi.max(t)));
                format!("{lo:.0}-{hi:.0}")
            })
            .collect();
        println!(
            "MEASURE pipeline {what} {name} by row, by each unit's own clock: {}",
            cells.join(" ")
        );
    }
    for (y, row) in &rows {
        let mean = |f: &dyn Fn(&NcStats) -> u64| {
            row.iter().map(|u| us(f(&u.nc))).sum::<f64>() / row.len() as f64
        };
        println!(
            "MEASURE pipeline {what} NC of row {y}: transfer wait {:.0}, credit wait {:.0}, credit {:.0}, \
             multicast {:.0}, copy {:.0}, settle {:.0}, write {:.0}",
            mean(&|n| n.transfer_wait),
            mean(&|n| n.credit_wait),
            mean(&|n| n.credit),
            mean(&|n| n.multicast),
            mean(&|n| n.copy),
            mean(&|n| n.settle),
            mean(&|n| n.write),
        );
    }
    let most = units.iter().map(|u| u.batches.len()).max().unwrap_or(0);
    for b in 0..most {
        let of = units
            .iter()
            .filter_map(|u| Some((u, u.batches.get(b)?)))
            .map(|(u, batch)| {
                let at = |t: u64| us(t.saturating_sub(u.since));
                Started {
                    unit: u.unit,
                    starts: at(batch.t0[1]),
                    done: at(batch.t2[2]),
                    batch,
                }
            });
        let of: Vec<_> = of.collect();
        let mean = |f: &dyn Fn(&Started<'_>) -> f64| {
            of.iter().map(f).sum::<f64>() / of.len().max(1) as f64
        };
        let starts = |u: &Started<'_>| u.starts;
        let Some(last) = of.iter().max_by(|x, y| x.starts.total_cmp(&y.starts)) else {
            continue;
        };
        let first = of.iter().map(starts).fold(f64::MAX, f64::min);
        let tile = tiles.get(usize::from(last.unit)).map(|t| (t.x(), t.y()));
        println!(
            "MEASURE pipeline {what} batch {b}: starts {first:.1} / {:.1} / {:.1} us (unit {} at \
             {tile:?}), kernel {:.1}, waited {:.1}, done {:.1}; B: slot {:.1}, credits {:.1}",
            mean(&starts),
            last.starts,
            last.unit,
            mean(&|u| u.done - u.starts),
            mean(&|u| us(u.batch.t0[1].saturating_sub(u.batch.t0[0]))),
            mean(&|u| u.done),
            mean(&|u| us(u.batch.granted.saturating_sub(u.batch.reserve))),
            mean(&|u| us(u.batch.credit_wait)),
        );
        let waits: Vec<String> = (0..last.batch.credit_waits.len())
            .map(|w| {
                (
                    w,
                    mean(&|u| us(u.batch.credit_waits[w])),
                    us(last.batch.credit_waits[w]),
                )
            })
            .filter(|w| w.1 > 0.1)
            .map(|(w, mean, last)| format!("word {w} {mean:.1} (the last unit {last:.1})"))
            .collect();
        println!(
            "MEASURE pipeline {what} batch {b} waited for credits: {}",
            waits.join(", ")
        );
        let by = |name: &str, key: &dyn Fn(&NocCoord<Noc0>) -> u8| {
            let mut lines: std::collections::BTreeMap<u8, Vec<f64>> = Default::default();
            for u in &of {
                if let Some(tile) = tiles.get(usize::from(u.unit)) {
                    lines.entry(key(tile)).or_default().push(u.starts);
                }
            }
            let cells: Vec<String> = lines
                .values()
                .map(|v| format!("{:.0}", v.iter().sum::<f64>() / v.len() as f64))
                .collect();
            println!(
                "MEASURE pipeline {what} batch {b} starts by {name}: {}",
                cells.join(" ")
            );
        };
        by("row", &|t| t.y());
        by("column", &|t| t.x());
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
    let ops = t.by_op.iter().map(|op| &op.streams).enumerate();
    for (k, op) in ops.skip(t.by_op.len() / 2) {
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
