//! One op captured and replayed in the profile mode's pipeline detail (a `--profile` build), its
//! slowest unit's streamed batches and the mean unit's printed in microseconds: what its units
//! wait for (`tt_kernels::profile_mode::PipeStats`), with every line's NC from its entry log
//! (`NcStats`). Under multicast also the slowest and the mean sender's, and the mean reader's.
//! Shared by the probes that meter an op this way (`silicon_probe_performance_contract`,
//! `silicon_probe_attention_rows`); it prints, the probes read the lines.

use tt_device::Transport;
use tt_kernels::profile_mode::{Detail, NcStats, PipeStats, ProfileOptions};
use tt_kernels::session::Session;
use tt_kernels::tensor::DramTensor;

/// Capture `op` once, replay it three times in the pipeline detail and print `MEASURE pipeline
/// {what} ...` lines; `picked` units' own batches too.
pub fn pipeline<T: Transport>(
    s: &mut Session<T>,
    what: &str,
    picked: &[usize],
    op: impl Fn(&mut Session<T>) -> DramTensor,
) {
    let options = ProfileOptions {
        detail: Detail::Pipeline,
        ..ProfileOptions::default()
    };
    s.profile_mode(Some(options)).unwrap();
    s.begin_trace().unwrap();
    let out = op(s);
    let id = s.end_trace().unwrap();
    s.profile_mode(None).unwrap();
    s.profile_mode(Some(options)).unwrap();
    for _ in 0..3 {
        s.replay(id).unwrap();
    }
    s.sync().unwrap();
    let report = s.profile_mode(None).unwrap().expect("the mode was on");
    s.release_trace(id).unwrap();
    s.free(out).unwrap();
    let us = |c: u64| c as f64 / report.ticks_per_us;
    for t in report.traces.values() {
        println!(
            "MEASURE pipeline {what}: dropped {:?}, overflowed {}",
            t.pipe_dropped, t.overflowed
        );
        let line = |name: &str, p: &PipeStats, n: u64| {
            let n = n.max(1) as f64;
            println!(
                "MEASURE pipeline {what} {name}: {} batches, work {:.0} us, head {:.0}, ring \
                 {:.0}, issue {:.0}, land {:.0}, starve {:.0}, kernel {:.0}, out_wait {:.0}, \
                 tail {:.0}, pipe {:.0}, ideal {:.0}",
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
        };
        for samples in &t.pipes {
            let Some(sample) = samples.first() else {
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
        for op in &t.pipe_batches {
            for (u, since, arrive, batches, nc) in op {
                if picked.contains(&(*u as usize)) {
                    let p = PipeStats::of(*since, *arrive, batches).with_nc(*nc);
                    line(&format!("unit {u}"), &p, 1);
                }
            }
        }
    }
}

/// The units named by an environment variable (`0,1,12`), none if unset.
pub fn units_named(var: &str) -> Vec<usize> {
    std::env::var(var)
        .map(|v| v.split(',').filter_map(|u| u.trim().parse().ok()).collect())
        .unwrap_or_default()
}
