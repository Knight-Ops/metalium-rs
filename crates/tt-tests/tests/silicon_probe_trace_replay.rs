//! Probe: where the device time of one replayed trace goes, on one tile's mover (B).
//!
//! `cargo xtask bench --device 0 --filter silicon_probe_trace_replay`
//!
//! A trace replay is one `CALL` per unit. B fetches the stream a chunk at a time, patches it, runs
//! the chunk, and waits for the NoC before the next; each streaming op is a `PAIR_CALL` whose reader
//! section is a nested `call`. The timestamper stamps every entry begin and end (`ENTRY_*`), every
//! kick of the roles and their completion (`KICK`, `ROLES_DONE`); the roles do not stamp
//! (`set_profile_roles(false)`: with both, a streaming export loses events). So the gaps between
//! one entry's end and the next's begin are the loop's own work (chunk fetch, patch, drain, entry
//! decode), the entries' spans are what each op costs, and `KICK` to `ROLES_DONE` is compute.
//!
//! The probe is a baseline for the trace hot path (`docs/plans`: single-digit microseconds an op):
//! what the control overhead of a replay is, against the work it carries. Each replay is stamped
//! (~12 cycles an event); the host-timed replay without stamps is printed beside it so the
//! perturbation shows.

#![cfg(feature = "silicon")]
// The profiling helpers serve only the tests that need the `profile` feature.
#![cfg_attr(not(feature = "profile"), allow(dead_code, unused_imports))]

use std::time::Instant;

use tt_isa::dm::op;
use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::profile::{op_name, DeviceProfile, Event};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_kernels::trace::TraceId;
use tt_tests::backend::device_index;
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

type Card = Session<tt_kmd::Kmd>;

/// A layer's forward pass at MNIST's size: matmul, add a row, relu, matmul.
fn layer(s: &mut Card) -> TraceId {
    let (batch, input, hidden, out) = (64usize, 784usize, 128usize, 10usize);
    let x = s.upload(&vec![0.5; batch * input], batch, input).unwrap();
    let w1 = s
        .upload(&vec![0.01; input * hidden], input, hidden)
        .unwrap();
    let b1 = s.upload(&vec![0.1; hidden], 1, hidden).unwrap();
    let w2 = s.upload(&vec![0.02; hidden * out], hidden, out).unwrap();
    s.begin_trace().unwrap();
    let mm = |s: &mut Card, a: &DramTensor, b: &DramTensor| {
        s.matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            BUDGET,
        )
        .unwrap()
    };
    let ew = |s: &mut Card, kind, a: &DramTensor, b: Option<&DramTensor>| {
        s.eltwise(
            Eltwise {
                scalar2: 0.0,
                kind,
                scalar: 0.0,
            },
            a,
            b,
        )
        .unwrap()
    };
    let h = mm(s, &x, &w1);
    let hb = ew(s, kind::ADD_ROW, &h, Some(&b1));
    let r = ew(s, kind::RELU, &hb, None);
    let _y = mm(s, &r, &w2);
    s.end_trace().unwrap()
}

/// `n` relus of one 64x64 tensor, one after another: ops with next to no compute, so a replay is
/// its own control cost.
fn chain(s: &mut Card, n: usize) -> TraceId {
    let x = s.upload(&vec![0.5; 64 * 64], 64, 64).unwrap();
    s.begin_trace().unwrap();
    let mut t = x;
    for _ in 0..n {
        t = s
            .eltwise(
                Eltwise {
                    scalar2: 0.0,
                    kind: kind::RELU,
                    scalar: 0.0,
                },
                &t,
                None,
            )
            .unwrap();
    }
    s.end_trace().unwrap()
}

fn replay_profiled(s: &mut Card, trace: TraceId) -> DeviceProfile {
    s.profile_start().unwrap();
    s.replay(trace).unwrap();
    s.sync().unwrap();
    s.profile_stop().unwrap()
}

/// Host-timed replays, `replay` then `sync` each, in microseconds: the median of `reps`.
fn host_replay_us(s: &mut Card, trace: TraceId, reps: usize) -> f64 {
    let mut v: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            s.replay(trace).unwrap();
            s.sync().unwrap();
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn dump(profile: &DeviceProfile, unit: usize) {
    let ev = &profile.units[unit].events;
    let t0 = ev.first().map_or(0, |e| e.cycles);
    let mut last = t0;
    println!(
        "DUMP unit {unit}: {} events, {:.1} ticks/us",
        ev.len(),
        profile.ticks_per_us
    );
    for e in ev {
        let what = match Event::decode(e.token) {
            Event::List { begin, entries } => {
                format!("LIST_{} {entries}", if begin { "BEGIN" } else { "END" })
            }
            Event::Entry { begin, op, .. } => {
                format!(
                    "ENTRY_{} {:#x} {}",
                    if begin { "BEGIN" } else { "END" },
                    op,
                    op_name(op)
                )
            }
            Event::Kick { done, generation } => {
                format!("{} {generation}", if done { "ROLES_DONE" } else { "KICK" })
            }
            other => format!("{other:?}"),
        };
        println!("DUMP {:>8} +{:>6}  {what}", e.cycles - t0, e.cycles - last);
        last = e.cycles;
    }
}

// Profiles its replays: firmware that can stamp (`--features tt-tests/profile`).
#[cfg(feature = "profile")]
#[test]
#[ignore = "benchmark"]
fn replay_dump() {
    let card = device_index();
    let tiles: Vec<usize> = std::env::var("SWEEP_TILES")
        .map(|s| s.split(',').map(|n| n.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![1]);
    for tiles in tiles {
        fork_scope(|| {
            let mut s =
                Session::open_card(card, tt_firmware_images::ROLES, TileChoice::Count(tiles))
                    .unwrap_or_else(|e| panic!("{e}"));
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            s.set_profile_roles(false);
            for (name, trace) in [("layer", layer(&mut s)), ("chain8", chain(&mut s, 8))] {
                for _ in 0..3 {
                    s.replay(trace).unwrap();
                    s.sync().unwrap();
                }
                let host = host_replay_us(&mut s, trace, 20);
                println!("DUMP {name} on {tiles} tiles: host replay {host:.1} us unstamped");
                let profile = replay_profiled(&mut s, trace);
                dump(&profile, 0);
                s.release_trace(trace).unwrap();
            }
        })
        .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// What an interval between two consecutive stamps of the mover is.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Part {
    /// `LIST_BEGIN` to the first entry.
    CallStart,
    /// One chunk's `LIST_END` to the next chunk's `LIST_BEGIN`: the progress write, the NoC fetch
    /// of the next 64 entries and the patch pass over them. A replay with a stream of more than
    /// 64 entries has one of these per extra chunk.
    ChunkGap,
    /// The trace's prologue: the role descriptor words written before the ops, as
    /// `POKE`s or `POKE_RUN` records (entry spans and the gaps between).
    Pokes,
    /// The trace's setup `KERNEL` entry (the host-run semaphore setup), span and gaps.
    SetupKernel,
    /// From the end of one op's last entry to the next op's `LAUNCH` (finishing the previous
    /// `PAIR_CALL`, which includes waiting for NC's writes, and starting the next: its mailbox
    /// handshakes and its reader section's fetch).
    PairGap,
    /// The first op's gap: starting the `PAIR_CALL` only, nothing to finish before it.
    PairBegin,
    /// A `LAUNCH` entry: posting the generation to the roles.
    Launch,
    /// A `CB` credit entry (reserve or release: partly waits for NC and the roles).
    Credit,
    /// A data record or read (`READ_RUN`, `GATHER`, ...).
    Data,
    /// A `KERNEL_WAIT` entry: the roles' run, wake to acknowledge.
    KernelWait,
    /// A `BARRIER`.
    Barrier,
    /// The loop's own gap between two entries inside a section.
    LoopGap,
    /// The last entry's end to `LIST_END`: the NoC drain, and for the last chunk finishing the
    /// last `PAIR_CALL`.
    ListEnd,
    /// Anything else.
    Other,
}

fn class(word: u32) -> Part {
    use tt_isa::dm::record;
    match word {
        op::POKE | record::POKE_RUN => Part::Pokes,
        op::KERNEL => Part::SetupKernel,
        op::LAUNCH => Part::Launch,
        op::KERNEL_WAIT => Part::KernelWait,
        op::CB => Part::Credit,
        op::BARRIER => Part::Barrier,
        record::GATHER
        | record::SCATTER
        | record::READ_RUN
        | record::WRITE_RUN
        | record::FILL_PAD
        | record::PAD_WRITE
        | record::SELECT_ROWS
        | record::SCATTER_ROWS
        | op::READ
        | op::WRITE => Part::Data,
        _ => Part::Other,
    }
}

/// One replay's cycles by [`Part`], from unit `unit`'s stamps; and how many ops (`KERNEL_WAIT`s)
/// and stamps it held. Every interval between two stamps lands in exactly one part: an entry's
/// span (begin to end, with any kick or completion stamps inside it) is its class's, the gap
/// before it is the loop's, a pair's or the prologue's, and anything unforeseen is `Other`.
fn account(
    profile: &DeviceProfile,
    unit: usize,
) -> (std::collections::BTreeMap<Part, u64>, usize, usize) {
    let ev: Vec<(Event, u64)> = profile.units[unit]
        .events
        .iter()
        .map(|e| (Event::decode(e.token), e.cycles))
        .collect();
    let mut by: std::collections::BTreeMap<Part, u64> = Default::default();
    let mut ops = 0;
    let mut open: Option<(u32, u64)> = None;
    // The entry that last ended, and whether a pair has started: until one has, gaps after the
    // trace's own entries are theirs.
    let mut ended: Option<u32> = None;
    let mut first_pair = true;
    let mut last = ev[0].1;
    let mut prev_was_list_begin = false;
    // A list has ended: the next `LIST_BEGIN` is another chunk's.
    let mut listed = false;
    for &(e, t) in &ev {
        let gap = t - last;
        match e {
            Event::List { begin: true, .. } => {
                if listed {
                    *by.entry(Part::ChunkGap).or_default() += gap;
                }
                prev_was_list_begin = true;
            }
            Event::List { begin: false, .. } => {
                listed = true;
                let part = if ended.is_some() {
                    Part::ListEnd
                } else {
                    Part::Other
                };
                *by.entry(part).or_default() += gap;
            }
            Event::Entry {
                begin: true, op: y, ..
            } => {
                let part = match (prev_was_list_begin, ended) {
                    (true, _) => Part::CallStart,
                    (false, Some(x)) if y == op::LAUNCH => {
                        let part = if x == op::KERNEL_WAIT {
                            Part::PairGap
                        } else if first_pair {
                            Part::PairBegin
                        } else {
                            // A barrier or another entry ended the last op's section.
                            Part::PairGap
                        };
                        first_pair = false;
                        part
                    }
                    (false, Some(x)) if first_pair && class(x) == Part::Pokes => Part::Pokes,
                    (false, Some(x)) if first_pair && class(x) == Part::SetupKernel => {
                        Part::SetupKernel
                    }
                    (false, Some(_)) => Part::LoopGap,
                    (false, None) => Part::Other,
                };
                *by.entry(part).or_default() += gap;
                prev_was_list_begin = false;
                open = Some((y, t));
            }
            Event::Entry {
                begin: false,
                op: x,
                ..
            } => {
                let Some((o, t0)) = open.take() else {
                    *by.entry(Part::Other).or_default() += gap;
                    last = t;
                    continue;
                };
                debug_assert_eq!(o, x);
                *by.entry(class(x)).or_default() += t - t0;
                if x == op::KERNEL_WAIT {
                    ops += 1;
                }
                ended = Some(x);
            }
            // Inside an entry they are part of its span; outside one they are unforeseen.
            Event::Kick { .. }
            | Event::Throttle { .. }
            | Event::RolePush { .. }
            | Event::ReadBytes { .. }
            | Event::BatchBase { .. }
            | Event::BatchTable { .. }
            | Event::BatchTime
            | Event::BatchTotal { .. }
            | Event::BatchRepeat
            | Event::NcRecord { .. }
            | Event::NcLost { .. }
            | Event::NcValue { .. }
            | Event::Release { .. }
            | Event::Role { .. }
            | Event::Unknown(_) => {
                if open.is_none() {
                    *by.entry(Part::Other).or_default() += gap;
                }
            }
        }
        last = t;
    }
    (by, ops, ev.len())
}

fn median_u64(mut v: Vec<u64>) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

/// Cycles by part for one replay of `trace`, medians over `reps` stamped replays, printed per
/// replay and per op. Checked against the stamps' own span: the parts partition it exactly.
fn breakdown(s: &mut Card, name: &str, tiles: usize, trace: TraceId, reps: usize) {
    for _ in 0..3 {
        s.replay(trace).unwrap();
        s.sync().unwrap();
    }
    let host = host_replay_us(s, trace, 20);
    let mut rows: Vec<std::collections::BTreeMap<Part, u64>> = Vec::new();
    let (mut ops, mut stamps, mut spans, mut ticks) = (0, 0, Vec::new(), 0.0);
    for _ in 0..reps {
        let profile = replay_profiled(s, trace);
        ticks = profile.ticks_per_us;
        let (by, n, stamped) = account(&profile, 0);
        let ev = &profile.units[0].events;
        assert!(
            matches!(Event::decode(ev[0].token), Event::List { begin: true, .. })
                && matches!(
                    Event::decode(ev.last().unwrap().token),
                    Event::List { begin: false, .. }
                ),
            "{name}: a replay is one list from LIST_BEGIN to LIST_END"
        );
        let span = ev.last().unwrap().cycles - ev[0].cycles;
        if by.values().sum::<u64>() != span {
            dump(&profile, 0);
            panic!(
                "{name}: the parts sum to {} of a span of {span}: {by:?}",
                by.values().sum::<u64>()
            );
        }
        spans.push(span);
        ops = n;
        stamps = stamped;
        rows.push(by);
    }
    let total = median_u64(spans);
    let us = |c: u64| c as f64 / ticks;
    println!(
        "MEASURE trace-replay {name} on {tiles} tiles: {} ops, {} stamps; device {:.1} us ({} cycles, median of {reps}); \
         host unstamped {host:.1} us (host - device = {:.1} us); {:.2} us per op",
        ops,
        stamps,
        us(total),
        total,
        host - us(total),
        us(total) / ops as f64
    );
    let parts: std::collections::BTreeSet<Part> =
        rows.iter().flat_map(|r| r.keys().copied()).collect();
    for part in parts {
        let c = median_u64(
            rows.iter()
                .map(|r| r.get(&part).copied().unwrap_or(0))
                .collect(),
        );
        println!(
            "MEASURE trace-replay {name} on {tiles} tiles:   {:<12} {:>7} cycles {:>6.2} us {:>5.1}%  {:>7.0} cycles/op",
            format!("{part:?}"),
            c,
            us(c),
            100.0 * c as f64 / total as f64,
            c as f64 / ops as f64
        );
    }
}

// Profiles its replays: firmware that can stamp (`--features tt-tests/profile`).
#[cfg(feature = "profile")]
#[test]
#[ignore = "benchmark"]
fn replay_breakdown() {
    let card = device_index();
    let tiles: Vec<usize> = std::env::var("SWEEP_TILES")
        .map(|s| s.split(',').map(|n| n.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![1, 8]);
    for tiles in tiles {
        fork_scope(|| {
            let mut s =
                Session::open_card(card, tt_firmware_images::ROLES, TileChoice::Count(tiles))
                    .unwrap_or_else(|e| panic!("{e}"));
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            s.set_profile_roles(false);
            let layer_trace = layer(&mut s);
            let chain_trace = chain(&mut s, 8);
            breakdown(&mut s, "layer", tiles, layer_trace, 7);
            breakdown(&mut s, "chain8", tiles, chain_trace, 7);
        })
        .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// A captured chain of `n` ops, each reading the last one's result: `relu`s of a `[32, cols]`
/// tensor, or (`matmul`) `x @ w` with `x` of `[1, 576]` and `w` of `[576, 576]`, SmolLM2's q
/// projection at decode.
fn chain_of(s: &mut Card, n: usize, cols: usize, matmul: bool) -> TraceId {
    if matmul {
        let x = s.upload(&vec![0.01; 576], 1, 576).unwrap();
        let w = s.upload(&vec![0.001; 576 * 576], 576, 576).unwrap();
        s.begin_trace().unwrap();
        let mut t = x;
        for _ in 0..n {
            t = s
                .matmul_dram(
                    &t,
                    false,
                    &w,
                    false,
                    SrcRoute::Tf32FromFp32,
                    Fidelity::HiFi4,
                    BUDGET,
                )
                .unwrap();
        }
        return s.end_trace().unwrap();
    }
    let x = s.upload(&vec![0.5; 32 * cols], 32, cols).unwrap();
    s.begin_trace().unwrap();
    let mut t = x;
    for _ in 0..n {
        t = s
            .eltwise(
                Eltwise {
                    scalar2: 0.0,
                    kind: kind::RELU,
                    scalar: 0.0,
                },
                &t,
                None,
            )
            .unwrap();
    }
    s.end_trace().unwrap()
}

/// What one more op costs a replay, against how many tiles the session has open and how many of
/// them the op runs on (`docs/completed-plans/replay-fixed-cost.md`, P0): host-timed replays of captured
/// chains of 16 and 64 ops, unstamped, the slope between them the cost an op. Each captured op
/// ends in a barrier every open unit reaches, so an op on one unit of many shows what the barrier
/// alone costs. `SWEEP_TILES` (default `1,8,32,all`) picks the session sizes.
///
/// `cargo xtask bench --device 0 --filter silicon_probe_trace_replay::replay_per_op_cost`
#[test]
#[ignore = "benchmark"]
fn replay_per_op_cost() {
    use tt_kernels::session::Spread;
    let card = device_index();
    let sizes: Vec<String> = std::env::var("SWEEP_TILES")
        .unwrap_or_else(|_| "1,8,32,all".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    for size in sizes {
        fork_scope(|| {
            let choice = match size.as_str() {
                "all" => TileChoice::All,
                n => TileChoice::Count(n.parse().unwrap()),
            };
            let mut s = Session::open_card(card, tt_firmware_images::ROLES, choice)
                .unwrap_or_else(|e| panic!("{e}"));
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            let tiles = s.tiles().len();
            // (name, spread, columns of the relu's tensor, matmul)
            let cases = [
                ("relu [32,64] on 1 unit", Spread::Fixed(1), 64, false),
                ("relu a tile a unit", Spread::All, 32 * tiles, false),
                ("m=1 matmul [1,576]@[576,576]", Spread::All, 0, true),
            ];
            for (name, spread, cols, matmul) in cases {
                s.set_spread(spread);
                let mut us = Vec::new();
                for n in [16usize, 64] {
                    let t = chain_of(&mut s, n, cols, matmul);
                    for _ in 0..3 {
                        s.replay(t).unwrap();
                        s.sync().unwrap();
                    }
                    us.push(host_replay_us(&mut s, t, 15));
                    s.release_trace(t).unwrap();
                }
                let per_op = (us[1] - us[0]) / 48.0;
                println!(
                    "MEASURE replay-per-op {name} on {tiles} tiles: 16 ops {:.1} us, 64 ops {:.1} us, \
                     {per_op:.2} us an op, intercept {:.1} us",
                    us[0],
                    us[1],
                    us[0] - 16.0 * per_op
                );
                tt_tests::bench::report(
                    &format!("replay per op, {name}, {tiles} tiles"),
                    "us",
                    "host",
                    tt_tests::bench::Stats::of([per_op]),
                );
            }
        })
        .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// One replay's start, host-timed: `replay` alone (the issue), its sync, and the host stages of
/// the issue (`HostStage::Replay*`) with their PCIe writes.
struct Start {
    issue_us: f64,
    sync_us: f64,
    check_us: f64,
    catch_up_us: f64,
    call_us: f64,
    writes: u64,
}

fn start_once(s: &mut Card, t: TraceId) -> Start {
    use tt_kernels::session::HostStage;
    s.reset_host_times();
    let t0 = Instant::now();
    s.replay(t).unwrap();
    let t1 = Instant::now();
    s.sync().unwrap();
    let t2 = Instant::now();
    let h = s.host_times();
    let stage = |st: HostStage| {
        h.stages
            .iter()
            .find(|(x, _)| *x == st)
            .map(|(_, v)| *v)
            .unwrap()
    };
    let us = |st| stage(st).time.as_secs_f64() * 1e6;
    Start {
        issue_us: (t1 - t0).as_secs_f64() * 1e6,
        sync_us: (t2 - t1).as_secs_f64() * 1e6,
        check_us: us(HostStage::ReplayCheck),
        catch_up_us: us(HostStage::ReplayCatchUp),
        call_us: us(HostStage::ReplayCall),
        writes: stage(HostStage::Replay).traffic.write_calls,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The replay's start against the units a trace runs on (roadmap W9, `docs/plans/replay-start.md`):
/// a trace of one `relu` of a tile a unit, replayed back to back (no catch-up), and replayed right
/// after a trace on two units, unsynced (every other unit catches up), each timed as its issue (`Session::replay`
/// returning), the host stages inside it, and its sync. With firmware that stamps
/// (`--feature profile`), one profiled replay places each unit's first stamp of its `CALL` on the
/// host's time line: when the last unit started after the first (the start's skew on the card)
/// and after the issue began. `SWEEP_TILES` (default `1,16,64,all`) picks the session sizes.
///
/// `cargo xtask bench --device 0 --filter silicon_probe_trace_replay::replay_start`
#[test]
#[ignore = "benchmark"]
fn replay_start() {
    use tt_kernels::session::Spread;
    let card = device_index();
    let sizes: Vec<String> = std::env::var("SWEEP_TILES")
        .unwrap_or_else(|_| "1,16,64,all".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let reps = 31;
    for size in sizes {
        fork_scope(|| {
            let choice = match size.as_str() {
                "all" => TileChoice::All,
                n => TileChoice::Count(n.parse().unwrap()),
            };
            let mut s = Session::open_card(card, tt_firmware_images::ROLES, choice)
                .unwrap_or_else(|e| panic!("{e}"));
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            let tiles = s.tiles().len();
            s.set_spread(Spread::All);
            let wide = chain_of(&mut s, 1, 32 * tiles, false);
            s.set_spread(Spread::Fixed(2));
            let pair = chain_of(&mut s, 1, 64, false);
            s.set_spread(Spread::All);
            for _ in 0..5 {
                s.replay(wide).unwrap();
                s.sync().unwrap();
            }
            for (case, before) in [("back to back", false), ("after a 2-unit trace", true)] {
                let mut runs = Vec::with_capacity(reps);
                for _ in 0..reps {
                    // Not synced: the other units catch up on the pair's barriers.
                    if before && tiles > 2 {
                        s.replay(pair).unwrap();
                    }
                    runs.push(start_once(&mut s, wide));
                }
                let m = |f: fn(&Start) -> f64| median(runs.iter().map(f).collect());
                let writes = runs[runs.len() / 2].writes;
                println!(
                    "MEASURE replay-start {case}, {tiles} units: issue {:.1} us ({:.2} us a unit; \
                     check {:.1}, catch-up {:.1}, CALLs {:.1}; {writes} PCIe writes), sync {:.1} us",
                    m(|r| r.issue_us),
                    m(|r| r.issue_us) / tiles as f64,
                    m(|r| r.check_us),
                    m(|r| r.catch_up_us),
                    m(|r| r.call_us),
                    m(|r| r.sync_us),
                );
                for (what, f) in [
                    ("issue", (|r: &Start| r.issue_us) as fn(&Start) -> f64),
                    ("sync", |r: &Start| r.sync_us),
                ] {
                    tt_tests::bench::report(
                        &format!("replay start, {case}, {what}, {tiles} units"),
                        "us",
                        "host",
                        tt_tests::bench::Stats::of(runs.iter().map(f)),
                    );
                }
            }
            #[cfg(feature = "profile")]
            start_skew(&mut s, wide, tiles);
            s.release_trace(pair).unwrap();
            s.release_trace(wide).unwrap();
        })
        .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// One profiled replay of `t`: each unit's first `LIST_BEGIN` (its `CALL`'s scope) on the host's
/// time line, against when `replay` was called.
#[cfg(feature = "profile")]
fn start_skew(s: &mut Card, t: TraceId, tiles: usize) {
    s.set_profile_roles(false);
    s.profile_start().unwrap();
    let called = Instant::now();
    s.replay(t).unwrap();
    let issued = called.elapsed().as_secs_f64() * 1e6;
    s.sync().unwrap();
    let p = s.profile_stop().unwrap();
    let mut starts: Vec<f64> = p
        .units
        .iter()
        .filter_map(|u| {
            let e = u
                .events
                .iter()
                .find(|e| matches!(Event::decode(e.token), Event::List { begin: true, .. }))?;
            let us = (e.cycles as f64 - u.counter_at_start as f64) / p.ticks_per_us;
            let at = u.host_at_start.duration_since(called).as_secs_f64() * 1e6
                - called.duration_since(u.host_at_start).as_secs_f64() * 1e6;
            Some(at + us)
        })
        .collect();
    starts.sort_by(f64::total_cmp);
    let (Some(first), Some(last)) = (starts.first(), starts.last()) else {
        println!("MEASURE replay-start skew, {tiles} units: no CALL stamped");
        return;
    };
    println!(
        "MEASURE replay-start skew, {tiles} units ({} stamped): issue {issued:.1} us; first unit \
         started {first:.1} us after the call, the last {last:.1} (skew {:.1} us, median unit {:.1})",
        starts.len(),
        last - first,
        starts[starts.len() / 2],
    );
}
