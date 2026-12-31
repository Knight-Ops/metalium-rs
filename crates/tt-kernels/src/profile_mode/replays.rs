//! What a replay costs outside its own ops: the host's time from one replay to the next, in phases
//! that do not overlap, and the programs put back in the units' caches before it, with why they
//! had left.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::{named, ProfileReport, TraceSamples};

/// One phase of the host's time from the end of a replay to the end of the next. They follow one
/// another and none holds another, so they add up. (The session's host stages do nest:
/// `session::HostStage::parent`.)
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    Between,
    Twins,
    Ensure,
    Scan,
    Restore,
    Drain,
    Queue,
    CatchUp,
    Call,
    Records,
    Other,
    Card,
    Stamps,
}

impl Phase {
    pub const ALL: [Phase; 13] = [
        Phase::Between,
        Phase::Twins,
        Phase::Ensure,
        Phase::Scan,
        Phase::Restore,
        Phase::Drain,
        Phase::Queue,
        Phase::CatchUp,
        Phase::Call,
        Phase::Records,
        Phase::Other,
        Phase::Card,
        Phase::Stamps,
    ];

    /// Its row's name: `replays.tsv`'s column is `host_<name>_us`.
    pub const fn name(self) -> &'static str {
        match self {
            Phase::Between => "between",
            Phase::Twins => "twins",
            Phase::Ensure => "ensure",
            Phase::Scan => "scan",
            Phase::Restore => "restore",
            Phase::Drain => "restore_drain",
            Phase::Queue => "restore_queue",
            Phase::CatchUp => "catch_up",
            Phase::Call => "call",
            Phase::Records => "records",
            Phase::Other => "other",
            Phase::Card => "card",
            Phase::Stamps => "stamps",
        }
    }

    pub const fn meaning(self) -> &'static str {
        match self {
            Phase::Between => {
                "outside the replay: the caller's own work, its input uploads and output reads"
            }
            Phase::Twins => "repacking a constant's copy whose source was written",
            Phase::Ensure => "checking that every unit's cores run",
            Phase::Scan => {
                "checking that a trace whose programs are copied in as it runs would not write over a \
                 paused capture's"
            }
            Phase::Restore => "working out which programs left the caches, and making room for them",
            Phase::Drain => "waiting for a unit to finish what runs in the room a program needs",
            Phase::Queue => "queueing the copies that put programs back",
            Phase::CatchUp => "units that sat out barriers told to wait for them",
            Phase::Call => "starting the trace on every unit",
            Phase::Records => {
                "the host's own records of the programs the trace copies in as it runs, made after the \
                 last unit was started"
            }
            Phase::Other => "the rest of starting the replay: a remainder",
            Phase::Card => "waiting for the card to finish",
            Phase::Stamps => "reading the profile's stamps back, which only a profiled run pays",
        }
    }

    /// What the card does meanwhile. A profiled replay runs alone, so nothing of the replay before it
    /// is left: the card is idle until the trace starts, but for the copies that put programs back.
    pub const fn card(self) -> &'static str {
        match self {
            Phase::Between
            | Phase::Twins
            | Phase::Ensure
            | Phase::Scan
            | Phase::Restore
            | Phase::Queue
            | Phase::CatchUp
            | Phase::Other
            | Phase::Stamps => "idle",
            Phase::Drain | Phase::Records | Phase::Card => "running",
            Phase::Call => "starting",
        }
    }
}

/// A replay's host time by [`Phase::ALL`], in microseconds.
pub type Phases = [f64; Phase::ALL.len()];

/// One program put back in one unit's cache before a replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reload {
    pub unit: u16,
    pub hash: u64,
    pub bytes: u64,
}

/// What `copies` put back on `unit`, for a replay that queues them without looking its programs up
/// (a kept replay, `session::HostStage::RestoreKept`): each is one of `own`, the trace's copies, which
/// are in `programs`' order.
pub(crate) fn put_back(
    unit: u16,
    copies: &[[u32; 8]],
    own: &[[u32; 8]],
    programs: &[(u64, std::sync::Arc<[u32]>, u64)],
) -> Vec<Reload> {
    let program = |copy: &[u32; 8]| {
        let i = own.iter().position(|o| o == copy);
        &programs[i.expect("a kept copy is one of the trace's own")]
    };
    copies
        .iter()
        .map(|copy| {
            let (_, words, hash) = program(copy);
            Reload {
                unit,
                hash: *hash,
                bytes: words.len() as u64 * 4,
            }
        })
        .collect()
}

/// Why programs had left a unit's cache: what the cache holds against what the live traces ask of
/// it, on the unit that took the most back.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheRoom {
    pub unit: u16,
    pub cache: u64,
    /// This trace's programs on the unit, each once.
    pub own: u64,
    /// Other live traces whose programs lie where this one's do, and the bytes they share.
    pub over: Vec<(u64, u64)>,
}

/// What the host knows of a replay once it is done.
#[derive(Clone, Debug, Default)]
pub struct ReplayHost {
    /// From queueing the replay to its stamps attributed, and the part spent reading them back.
    pub host: std::time::Duration,
    pub drain: std::time::Duration,
    /// Bytes of programs put back before it, by the B movers and by the host.
    pub mover_bytes: u64,
    pub host_bytes: u64,
    pub phases: Phases,
    /// Of `phases`, what came after unit 0's first list before the replay was queued: what unit 0
    /// waited through ([`super::ReplayRecord::lead`]). Zero where nothing was queued before it.
    pub lead: Phases,
    pub reloads: Vec<Reload>,
    pub room: Option<CacheRoom>,
    /// The units whose programs went back by a record of the same trace's last replay (kept), by
    /// what an earlier replay did from the same cache another trace left (moved), and walked.
    pub unit_records: [u32; 3],
}

/// The bytes `ranges` cover, each byte once. Sorts them.
pub fn covered(ranges: &mut [(u64, u64)]) -> u64 {
    ranges.sort_unstable();
    let (mut bytes, mut end) = (0, 0);
    for &(from, to) in ranges.iter() {
        let from = from.max(end);
        if to > from {
            bytes += to - from;
            end = to;
        }
    }
    bytes
}

/// `ranges` by address, those that touch or overlap made one.
pub fn merged(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        let joins = next.0 <= last.1;
        if joins {
            last.1 = last.1.max(next.1);
        }
        joins
    });
    ranges
}

fn kb(bytes: f64) -> f64 {
    bytes / 1e3
}

impl ProfileReport {
    /// The host's time a replay, by phase, the replays that put programs back apart from the rest.
    pub(super) fn phases_table(&self, out: &mut String, t: &TraceSamples) {
        let all = &t.replay_records;
        if all.iter().all(|r| r.phases == Phases::default()) {
            return;
        }
        let back: Vec<_> = all.iter().filter(|r| r.reloads > 0).collect();
        let rest: Vec<_> = all.iter().filter(|r| r.reloads == 0).collect();
        let mean = |v: &[&super::ReplayRecord], f: &dyn Fn(&super::ReplayRecord) -> f64| {
            v.iter().map(|r| f(r)).sum::<f64>() / v.len().max(1) as f64 / 1e3
        };
        let _ = writeln!(
            out,
            "\nThe host's time from one replay to the next, ms a replay (means over the replays each \
             column counts). The phases follow one another, so they add up. `lead`: of the replays \
             that put programs back, the part after unit 0 had its first list, which it waited \
             through.\n\n\
             | phase | the card | all {} replays, ms in total | {} that put programs back | of it, \
             lead | {} that did not |\n|---|---|--:|--:|--:|--:|",
            all.len(),
            back.len(),
            rest.len(),
        );
        for p in Phase::ALL {
            let i = p as usize;
            let total: f64 = all.iter().map(|r| r.phases[i]).sum();
            if total == 0.0 {
                continue;
            }
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.3} | {:.3} | {:.3} |",
                p.name(),
                p.card(),
                total / 1e3,
                mean(&back, &|r| r.phases[i]),
                mean(&back, &|r| r.lead_phases[i]),
                mean(&rest, &|r| r.phases[i]),
            );
        }
        let sum = |v: &Phases| v.iter().sum::<f64>();
        let _ = writeln!(
            out,
            "| sum | | {:.1} | {:.3} | {:.3} | {:.3} |",
            all.iter().map(|r| sum(&r.phases)).sum::<f64>() / 1e3,
            mean(&back, &|r| sum(&r.phases)),
            mean(&back, &|r| sum(&r.lead_phases)),
            mean(&rest, &|r| sum(&r.phases)),
        );
        let lead = |v: &[&super::ReplayRecord]| mean(v, &|r| self.us(r.lead.unwrap_or(0)));
        let _ = writeln!(
            out,
            "| unit 0's wait before the replay, on the card | | | | {:.3} | {:.3} |\n",
            lead(&back),
            lead(&rest),
        );
        // The two sides of one wait: what the host was doing, and how long the card waited.
        if !back.is_empty() {
            let steps: Vec<(Phase, f64)> = Phase::ALL
                .into_iter()
                .filter(|p| p.card() == "idle")
                .map(|p| (p, mean(&back, &|r| r.lead_phases[p as usize])))
                .filter(|(_, ms)| *ms >= 0.05)
                .collect();
            let named: Vec<String> = steps
                .iter()
                .map(|(p, ms)| format!("{} {ms:.1}", p.name()))
                .collect();
            let _ = writeln!(
                out,
                "Before its first op the card sat idle for {:.1} ms a replay that put programs back. The \
                 host's steps in that time add up to {:.1} ms: {}.",
                lead(&back),
                steps.iter().map(|(_, ms)| ms).sum::<f64>(),
                if named.is_empty() { "none over 0.05 ms".into() } else { named.join(", ") },
            );
        }
        let every: Vec<_> = all.iter().collect();
        let after = mean(&every, &|r| r.phases[Phase::Records as usize]);
        if after > 0.0 {
            let _ = writeln!(
                out,
                "After the last unit was started the host still worked for {after:.1} ms a replay, \
                 while the card ran. A run is not held back by it until a replay takes less than that."
            );
        }
        out.push('\n');
        for p in Phase::ALL {
            if all.iter().any(|r| r.phases[p as usize] > 0.0) {
                let _ = writeln!(out, "- `{}`: {}.", p.name(), p.meaning());
            }
        }
    }

    /// The programs put back before the trace's replays: whose they are, on how many units, and why
    /// they had left.
    pub(super) fn reloads_table(
        &self,
        out: &mut String,
        t: &TraceSamples,
        name: &dyn Fn(u64) -> String,
    ) {
        let back: Vec<_> = t.replay_records.iter().filter(|r| r.reloads > 0).collect();
        if back.is_empty() {
            return;
        }
        let n = back.len() as f64;
        let _ = writeln!(
            out,
            "\nPrograms put back: {} of {} replays began by putting programs back, a mean of {:.1} \
             KB in {:.0} copies on {:.0} units, and unit 0 waited {:.1} us before its replay began.",
            back.len(),
            t.replay_records.len(),
            kb(back
                .iter()
                .map(|r| r.restore_mover_bytes + r.restore_host_bytes)
                .sum::<u64>() as f64
                / n),
            back.iter().map(|r| f64::from(r.reloads)).sum::<f64>() / n,
            back.iter().map(|r| f64::from(r.reload_units)).sum::<f64>() / n,
            self.us(back.iter().filter_map(|r| r.lead).sum::<u64>()) / n,
        );
        if let Some(room) = &t.room {
            let _ = writeln!(
                out,
                "Why, on unit {}, which took the most back: the trace's programs there are {:.1} KB \
                 and the cache {:.1} KB.",
                room.unit,
                kb(room.own as f64),
                kb(room.cache as f64)
            );
            if room.own > room.cache {
                let _ = writeln!(
                    out,
                    "They do not fit together, so the trace copies them in as it runs and every \
                     replay begins by putting its first ones back."
                );
            }
            for (id, bytes) in &room.over {
                let _ = writeln!(
                    out,
                    "Trace {} has programs over {:.1} KB of the same room, so a replay of either \
                     sends the other's out.",
                    name(*id),
                    kb(*bytes as f64)
                );
            }
        }
        // By the op that brought each program first: a program shared by several is its.
        let mut owner: BTreeMap<u64, usize> = BTreeMap::new();
        for (i, o) in t.ops.iter().enumerate() {
            for &h in &o.programs {
                owner.entry(h).or_insert(i);
            }
        }
        #[derive(Default)]
        struct Sum {
            programs: u64,
            copies: u64,
            bytes: u64,
        }
        let mut ops: BTreeMap<Option<usize>, Sum> = BTreeMap::new();
        for (h, &(copies, bytes)) in &t.reloads {
            let s = ops.entry(owner.get(h).copied()).or_default();
            s.programs += 1;
            s.copies += copies;
            s.bytes += bytes;
        }
        let mut ops: Vec<_> = ops.into_iter().collect();
        ops.sort_by_key(|(_, s)| std::cmp::Reverse(s.bytes));
        let _ = writeln!(
            out,
            "\n| op | label | what | programs | units a replay | KB a replay |\n\
             |--:|---|---|--:|--:|--:|"
        );
        for (op, s) in ops.iter().take(25) {
            let (index, label, what) = match op.and_then(|i| Some((i, t.ops.get(i)?))) {
                Some((i, o)) => (i.to_string(), named(o.label), o.what),
                None => ("-".into(), "(not one op's: list scripts, setups)", ""),
            };
            let _ = writeln!(
                out,
                "| {index} | {label} | {what} | {} | {:.1} | {:.1} |",
                s.programs,
                s.copies as f64 / s.programs.max(1) as f64 / n,
                kb(s.bytes as f64 / n),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    /// Only the programs copied are listed, each as itself, also where two are of one size.
    #[test]
    fn a_kept_replay_lists_the_programs_its_copies_put_back() {
        let programs: Vec<(u64, std::sync::Arc<[u32]>, u64)> =
            [(0x100, 4, 7), (0x200, 4, 8), (0x300, 6, 9)]
                .map(|(at, words, hash)| (at, vec![0u32; words].into(), hash))
                .to_vec();
        let own: Vec<[u32; 8]> = programs
            .iter()
            .map(|(at, words, _)| {
                tt_isa::dm::words::Move {
                    op: tt_isa::dm::words::MoveOp::Read,
                    channel: 0,
                    port: 0,
                    offset: 64,
                    l1: *at as u32,
                    len: 4 * words.len() as u32,
                }
                .encode()
            })
            .collect();
        let listed = put_back(3, &[own[1], own[2]], &own, &programs);
        let of = |hash, bytes| Reload {
            unit: 3,
            hash,
            bytes,
        };
        assert_eq!(listed, [of(8, 16), of(9, 24)]);
        assert!(put_back(3, &[], &own, &programs).is_empty());
    }

    #[test]
    fn covered_counts_each_byte_once() {
        assert_eq!(covered(&mut []), 0);
        assert_eq!(covered(&mut [(0, 64), (64, 128)]), 128);
        assert_eq!(covered(&mut [(64, 128), (0, 100), (0, 100), (90, 95)]), 128);
        assert_eq!(covered(&mut [(0, 10), (20, 30), (5, 25)]), 30);
        assert_eq!(
            merged(vec![(20, 30), (0, 10), (5, 12), (6, 8), (30, 31)]),
            [(0, 12), (20, 31)]
        );
    }

    fn record(reloads: u32, lead: u64, restore_us: f64) -> ReplayRecord {
        let mut phases = Phases::default();
        phases[Phase::Between as usize] = 2000.0;
        phases[Phase::Restore as usize] = restore_us;
        phases[Phase::Records as usize] = 1000.0;
        phases[Phase::Card as usize] = 5000.0;
        let mut lead_phases = Phases::default();
        lead_phases[Phase::Restore as usize] = restore_us;
        ReplayRecord {
            lead: Some(lead),
            reloads,
            reload_units: reloads,
            restore_mover_bytes: u64::from(reloads) * 1000,
            phases,
            lead_phases,
            ..ReplayRecord::default()
        }
    }

    /// Replays that put programs back are averaged apart: spread over all of them, 1 ms in one of
    /// four would read as a quarter. The programs are named by the op that brought them, and the
    /// cause by what the cache could not hold.
    #[test]
    fn reloads_are_named_with_their_cause_and_averaged_over_the_replays_that_made_them() {
        let t = TraceSamples {
            ops: vec![
                OpInfo {
                    label: "norm",
                    what: "rms apply gather",
                    programs: vec![7, 8],
                    ..OpInfo::default()
                },
                OpInfo {
                    label: "after",
                    programs: vec![8, 9],
                    ..OpInfo::default()
                },
            ],
            replay_records: vec![
                record(0, 0, 0.0),
                record(4, 1000, 1000.0),
                record(0, 0, 0.0),
                record(0, 0, 0.0),
            ],
            reloads: [(7, (2, 2000)), (8, (2, 2000))].into(),
            room: Some(CacheRoom {
                unit: 3,
                cache: 40_000,
                own: 50_000,
                over: vec![(12, 8000)],
            }),
            ..TraceSamples::default()
        };
        let report = ProfileReport {
            ticks_per_us: 1.0,
            ..ProfileReport::default()
        };
        let mut out = String::new();
        report.phases_table(&mut out, &t);
        assert!(
            out.contains("| restore | idle | 1.0 | 1.000 | 1.000 | 0.000 |"),
            "{out}"
        );
        assert!(
            out.contains("| sum | | 33.0 | 9.000 | 1.000 | 8.000 |"),
            "{out}"
        );
        assert!(out.contains("on the card | | | | 1.000 | 0.000 |"), "{out}");
        assert!(
            out.contains("idle for 1.0 ms a replay that put programs back"),
            "{out}"
        );
        assert!(out.contains("add up to 1.0 ms: restore 1.0."), "{out}");
        // The host's work under a running card is not in the card's wait.
        assert!(
            out.contains("| records | running | 4.0 | 1.000 | 0.000 | 1.000 |"),
            "{out}"
        );
        assert!(out.contains("still worked for 1.0 ms a replay"), "{out}");
        let mut out = String::new();
        report.reloads_table(&mut out, &t, &|id| format!("T{id}"));
        assert!(out.contains("1 of 4 replays began"), "{out}");
        assert!(out.contains("waited 1000.0 us"), "{out}");
        assert!(out.contains("50.0 KB and the cache 40.0 KB"), "{out}");
        assert!(out.contains("do not fit together"), "{out}");
        assert!(out.contains("Trace T12 has programs over 8.0 KB"), "{out}");
        assert!(
            out.contains("| 0 | norm | rms apply gather | 2 | 2.0 | 4.0 |"),
            "a program two ops share is the first's: {out}"
        );
        assert!(!out.contains("| after |"), "{out}");
        // A trace whose replays put nothing back says nothing.
        let mut none = String::new();
        let quiet = TraceSamples {
            replay_records: vec![record(0, 0, 0.0)],
            ..TraceSamples::default()
        };
        report.reloads_table(&mut none, &quiet, &|_| String::new());
        assert!(none.is_empty());
    }
}
