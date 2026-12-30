//! RISCV NC's counter samples (`tt_isa::dm::nc_counters`): for each pair whose writer section B
//! armed NC's entry log for, NC reads the tile's wall clock and the counters a table names as it
//! takes the pair and once the pair's writes have landed, and logs both. The profile mode's
//! pipeline detail turns them into each op's counts ([`tt_kernels::profile_mode::NcCounts`]).
//!
//! On ttsim, which has the wall clock and some of the NoC counters but none of the banks (divergence
//! row 110's neighbours, `probe_counters`):
//! - **Each pair is sampled as it is taken and once its writes have landed**: begins and ends
//!   alternate on every unit, each end after its begin, and NC took up the table the host set.
//! - **The samples count what NC did**: over every unit's pairs, the write acknowledgements NoC 1
//!   counted between each pair's two samples are the writes that unit's NC made.
//! - **A table off the lists is refused before any access** (the negative control), by the host and,
//!   written past it, by NC, which then samples nothing and logs as before; and with no table set,
//!   nothing is sampled.
//! - **Counters need no pipeline detail**: at the default detail, with a table, a traced copy's
//!   pairs are sampled on the units the pipeline detail samples, as many pairs; without a table,
//!   nothing is (`counters_at_the_default_detail`, on a card: ttsim has no timestamper stream).
//!
//! On a card, `known_answers_on_a_card` first checks the counters against work whose answer is known
//! before any model's ops are read through them:
//! - **A copy does no arithmetic**: over a plain copy's pairs (a transfer, no kernel) the matrix unit
//!   is never busy.
//! - **A copy's words are its slots'**: every unit the copy ran on is sampled, and the 64-byte words
//!   both NoCs sent over its pairs are 65 a tile slot (4,160 bytes), exactly. The upload before it, a
//!   tilize on the card, is a device op of its own: it is counted apart and only printed.
//! - **The matrix unit's busy cycles follow its work**: a product's grow with its inner dimension and
//!   with its fidelity's phases, and never exceed the cycles between the two samples.
//!
//! It prints each row's shares for the profile guide.
//!
//! Only a `profile` image samples, so the gate needs `tt-tests/profile`.
#![cfg(feature = "profile")]

use tt_isa::dm::nc_counters as c;
use tt_isa::perf::niu;
use tt_isa::tensix::timestamper::WALL_CLOCK_L;
use tt_kernels::matmul::{Fidelity, SrcRoute};
#[cfg(feature = "silicon")]
use tt_kernels::profile_mode::CounterSet;
use tt_kernels::profile_mode::{nc_samples, CounterTable};
use tt_kernels::session::{Session, TileChoice};
#[cfg(feature = "silicon")]
use tt_kernels::tensor::DramTensor;
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
fn with_session(choice: TileChoice, f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, choice, |_, _| Ok(None)).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn with_session(choice: TileChoice, f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            choice,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 73 + seed) % 257) as f32 / 131.0 - 1.0)
        .collect()
}

/// `[64, k] @ [k, 96]`, each unit reading its own strips.
fn product<T: tt_device::Transport>(s: &mut Session<T>, k: usize) {
    product_at(s, k, Fidelity::HiFi4);
}

fn product_at<T: tt_device::Transport>(s: &mut Session<T>, k: usize, fidelity: Fidelity) {
    let a = s.upload(&values(64 * k, 3), 64, k).unwrap();
    let b = s.upload(&values(k * 96, 4), k, 96).unwrap();
    let out = s
        .matmul_dram(&a, &b, (SrcRoute::Tf32FromFp32, fidelity), BUDGET * 40)
        .unwrap();
    s.sync().unwrap();
    for t in [a, b, out] {
        s.free(t).unwrap();
    }
}

/// What a unit's log holds of NC's work: its samples, and its write records.
fn writes_logged(log: &[u32]) -> usize {
    use tt_isa::dm::nc_log as l;
    let mut i = 0;
    let mut writes = 0;
    while i < log.len() {
        let tag = l::tag_of(log[i]);
        if let Some(n) = c::sample(tag) {
            i += 2 + n as usize;
            continue;
        }
        writes += usize::from(l::kind(tag) == l::WRITE);
        i += if l::kind(tag) == l::ANCHOR { 2 } else { 1 };
    }
    writes
}

#[test]
fn each_pair_is_sampled_as_taken_and_once_written() {
    with_session(TileChoice::Rect { cols: 3, rows: 2 }, |s| {
        // Started units first: the log is armed through each unit's mover.
        product(s, 64);
        s.probe_nc_log(true).unwrap();
        let acks = niu::counter(1, niu::WRITE_ACKS);
        let table = CounterTable::new(&[WALL_CLOCK_L, acks], &[]).unwrap();
        let generation = s.probe_counter_table(Some(&table)).unwrap();
        product(s, 128);
        let status = s.probe_counter_status().unwrap();
        let logs = s.probe_take_nc_logs().unwrap();
        let (mut pairs, mut acked) = (0usize, 0u64);
        for (u, ((log, lost), (loaded, refused))) in logs.iter().zip(&status).enumerate() {
            let what = format!("unit {u}");
            assert_eq!(*lost, 0, "{what}: records lost");
            if log.is_empty() {
                continue;
            }
            assert_eq!(
                (*loaded, *refused),
                (generation, 0),
                "{what}: the table taken up"
            );
            let samples = nc_samples(log);
            assert!(!samples.is_empty(), "{what}: logged but not sampled");
            assert_eq!(samples.len() % 2, 0, "{what}: {samples:?}");
            for pair in samples.chunks(2) {
                let [(begin, b, bv), (end, e, ev)] = pair else {
                    unreachable!()
                };
                assert_eq!(
                    (*begin, *end),
                    (c::BEGIN, c::END_KIND),
                    "{what}: {samples:?}"
                );
                // The table's own read of the clock follows the sample's clock word, within the
                // sample (a few loads and stores).
                for (word, read) in [(b, bv[0]), (e, ev[0])] {
                    assert!(
                        read.wrapping_sub(*word) < 1000,
                        "{what}: {word} then {read}"
                    );
                }
                assert!(
                    e.wrapping_sub(*b) > 0 && e.wrapping_sub(*b) < 1 << 31,
                    "{what}"
                );
                acked += u64::from(ev[1].wrapping_sub(bv[1]));
            }
            pairs += samples.len() / 2;
            eprintln!(
                "{what}: {} pairs, {} writes logged, {:?}",
                samples.len() / 2,
                writes_logged(log),
                samples
            );
        }
        assert!(pairs > 0, "no pair sampled");
        eprintln!("{pairs} pairs, {acked} write acknowledgements between their samples");
        assert!(acked > 0, "NoC 1 acknowledged no write inside a pair");
        s.probe_counter_table(None).unwrap();
        s.probe_nc_log(false).unwrap();
    });
}

#[test]
fn a_table_off_the_lists_is_refused_before_any_access() {
    let reset = tt_isa::tensix::SOFT_RESET_0;
    // The host's check.
    assert_eq!(CounterTable::new(&[WALL_CLOCK_L, reset], &[]), Err(2));
    assert_eq!(
        CounterTable::new(&[WALL_CLOCK_L], &[(reset, 0)]),
        Err(2),
        "a reset register is never written"
    );
    assert_eq!(CounterTable::new(&[], &[]), Err(c::BAD_COUNTS));
    with_session(TileChoice::Rect { cols: 2, rows: 1 }, |s| {
        product(s, 64);
        // NC's, written past the host's: refused, nothing sampled, the log as before.
        s.probe_nc_log(true).unwrap();
        let words = [c::counts(2, 0), WALL_CLOCK_L as u32, reset as u32];
        let generation = s.probe_counter_words(&words).unwrap();
        product(s, 64);
        let status = s.probe_counter_status().unwrap();
        let logs = s.probe_take_nc_logs().unwrap();
        let mut logged = 0;
        for (u, ((log, _), (loaded, refused))) in logs.iter().zip(&status).enumerate() {
            if log.is_empty() {
                continue;
            }
            logged += 1;
            assert_eq!((*loaded, *refused), (generation, 2), "unit {u}");
            assert!(
                nc_samples(log).is_empty(),
                "unit {u}: sampled under a refused table"
            );
            assert!(writes_logged(log) > 0, "unit {u}: the log as before");
        }
        assert!(logged > 0, "nothing logged");
        // No table: logged, never sampled.
        s.probe_counter_table(None).unwrap();
        product(s, 64);
        let logs = s.probe_take_nc_logs().unwrap();
        assert!(
            logs.iter().any(|(log, _)| !log.is_empty()),
            "nothing logged"
        );
        assert!(
            logs.iter().all(|(log, _)| nc_samples(log).is_empty()),
            "sampled with no table"
        );
        s.probe_nc_log(false).unwrap();
    });
}

/// What a table's counters counted over every unit's pairs of some work: the pairs, NC's cycles
/// between each pair's samples, each read's sum of differences (the clock's first), the most any
/// one pair counted of each against its cycles, and the writes NC logged.
#[cfg(feature = "silicon")]
#[derive(Debug, Default)]
struct Counted {
    pairs: u64,
    cycles: u64,
    deltas: Vec<u64>,
    over: Vec<bool>,
    writes: usize,
    /// Each pair's unit, cycles and differences, in order.
    each: Vec<(usize, u64, Vec<u64>)>,
    /// Units with a pair sampled, of the session's units.
    sampled: usize,
    units: usize,
}

#[cfg(feature = "silicon")]
fn counted<T: tt_device::Transport>(
    s: &mut Session<T>,
    table: &CounterTable,
    work: impl FnOnce(&mut Session<T>),
) -> Counted {
    s.probe_take_nc_logs().unwrap();
    let generation = s.probe_counter_table(Some(table)).unwrap();
    work(s);
    let status = s.probe_counter_status().unwrap();
    let logs = s.probe_take_nc_logs().unwrap();
    let n = table.reads().len();
    let mut c = Counted {
        deltas: vec![0; n],
        over: vec![false; n],
        units: status.len(),
        ..Counted::default()
    };
    for (u, ((log, lost), (loaded, refused))) in logs.iter().zip(&status).enumerate() {
        assert_eq!(*lost, 0, "unit {u}: records lost");
        if log.is_empty() {
            continue;
        }
        assert_eq!((*loaded, *refused), (generation, 0), "unit {u}");
        c.writes += writes_logged(log);
        let samples = nc_samples(log);
        assert_eq!(samples.len() % 2, 0, "unit {u}: {samples:?}");
        c.sampled += usize::from(!samples.is_empty());
        for pair in samples.chunks(2) {
            let [(c::BEGIN, b, bv), (c::END_KIND, e, ev)] = pair else {
                panic!("unit {u}: {pair:?}")
            };
            let cycles = u64::from(e.wrapping_sub(*b));
            c.pairs += 1;
            c.cycles += cycles;
            c.each.push((u, cycles, Vec::new()));
            for (i, (x, y)) in bv.iter().zip(ev).enumerate() {
                let d = u64::from(y.wrapping_sub(*x));
                c.deltas[i] += d;
                if i > 0 {
                    c.each.last_mut().unwrap().2.push(d);
                }
                // The clock's own read is the pair's length; a bank counts at most a cycle a cycle.
                c.over[i] |= i > 0 && d > cycles + 1000;
            }
        }
    }
    c
}

#[cfg(feature = "silicon")]
fn told(what: &str, table: &CounterTable, c: &Counted) {
    let mut line = format!(
        "{what}: {} units sampled of {}, {} pairs, {} cycles, {} writes logged",
        c.sampled, c.units, c.pairs, c.cycles, c.writes
    );
    for (name, d) in table.names().iter().zip(&c.deltas).skip(1) {
        line += &format!(
            ", {name} {d} ({:.1}%)",
            100.0 * *d as f64 / c.cycles.max(1) as f64
        );
    }
    eprintln!("{line}");
    for (u, cycles, d) in &c.each {
        eprintln!("  unit {u}: {cycles} cycles, {d:?}");
    }
}

#[cfg(feature = "silicon")]
#[test]
fn known_answers_on_a_card() {
    with_session(TileChoice::Rect { cols: 4, rows: 2 }, |s| {
        // Started units first: the log is armed through each unit's mover, and only a started
        // unit has one. A copy of 128 tiles starts every unit the copies below spread over.
        product(s, 64);
        let warm = s.upload(&values(256 * 512, 5), 256, 512).unwrap();
        let out = s.copy(&warm).unwrap();
        s.sync().unwrap();
        s.free(warm).unwrap();
        s.free(out).unwrap();
        s.probe_nc_log(true).unwrap();
        let mut failed = Vec::new();
        let mut check = |ok: bool, what: String| {
            eprintln!("{} {what}", if ok { "ok  " } else { "FAIL" });
            if !ok {
                failed.push(what);
            }
        };
        // A tensor uploaded and synced before the window opens, so only the copy's pairs count.
        let copy_of = |t: DramTensor| {
            move |s: &mut Session<_>| {
                let out = s.copy(&t).unwrap();
                s.sync().unwrap();
                s.free(t).unwrap();
                s.free(out).unwrap();
            }
        };
        let uploaded = |s: &mut Session<_>, cols: usize| {
            let t = s.upload(&values(256 * cols, 5), 256, cols).unwrap();
            s.sync().unwrap();
            t
        };

        // The NoC. NC writes each output tile's whole slot, 4,160 bytes, 65 words of 64 bytes, on
        // whichever NIU the channel's write takes; B reads each input slot on NoC 0. So over the
        // copy's pairs the words sent on both NoCs add up to 65 a tile, exactly. (The upload, a
        // card tilize B reads from host memory, is counted apart and only printed.)
        let noc = CounterTable::of_set(CounterSet::Noc);
        let words = tt_isa::dm::TILE_SLOT / 64;
        for cols in [256, 512] {
            let tiles = 8 * cols as u64 / 32;
            let c = counted(s, &noc, |s| {
                let t = s.upload(&values(256 * cols, 5), 256, cols).unwrap();
                s.sync().unwrap();
                s.free(t).unwrap();
            });
            told(&format!("noc, upload 256 x {cols} alone"), &noc, &c);
            let t = uploaded(s, cols);
            let c = counted(s, &noc, copy_of(t));
            told(&format!("noc, copy 256 x {cols} alone"), &noc, &c);
            let (read, sent, acks) = (
                c.deltas[1],
                c.deltas[3] + c.deltas[5],
                c.deltas[2] + c.deltas[4],
            );
            check(
                c.pairs > 0,
                format!("copy {cols}: sampled ({} pairs)", c.pairs),
            );
            // A copy spreads over as many units as it has tiles, up to the session's: every one
            // of them must be sampled, or the words below are a part of the copy's.
            let ran = (tiles as usize).min(c.units);
            check(
                c.sampled == ran,
                format!(
                    "copy {cols}: {} units sampled of the {ran} it ran on",
                    c.sampled
                ),
            );
            check(acks > 0, format!("copy {cols}: {acks} write acks"));
            check(
                sent == tiles * words,
                format!(
                    "copy {cols}: {sent} words sent on both NoCs, {tiles} slots of {words} words = {}",
                    tiles * words
                ),
            );
            eprintln!(
                "copy {cols}: {read} words read on NoC 0 inside the pairs, of {} (B's reads may begin before NC takes its pair)",
                tiles * words
            );
        }

        // The matrix unit, math's operands and T1's held instructions.
        let compute = CounterTable::of_set(CounterSet::Compute);
        let t = uploaded(s, 256);
        let c = counted(s, &compute, copy_of(t));
        told("compute, copy 256 x 256", &compute, &c);
        check(c.pairs > 0, format!("copy: sampled ({} pairs)", c.pairs));
        check(c.deltas[1] == 0, format!("copy: FPU busy {}", c.deltas[1]));
        let mut fpu = Vec::new();
        for (k, fidelity) in [
            (128, Fidelity::Lo),
            (128, Fidelity::HiFi4),
            (256, Fidelity::HiFi4),
        ] {
            let c = counted(s, &compute, |s| product_at(s, k, fidelity));
            told(
                &format!("compute, product k {k} {fidelity:?}"),
                &compute,
                &c,
            );
            check(c.pairs > 0, format!("product {k} {fidelity:?}: sampled"));
            check(
                !c.over.iter().any(|&o| o),
                format!("product {k} {fidelity:?}: no count past its pair's cycles"),
            );
            fpu.push(c.deltas[1]);
        }
        eprintln!(
            "FPU busy HiFi4 / LoFi at k 128: {:.2}; k 256 / k 128 at HiFi4: {:.2}",
            fpu[1] as f64 / fpu[0].max(1) as f64,
            fpu[2] as f64 / fpu[1].max(1) as f64
        );
        check(
            0 < fpu[0] && fpu[0] < fpu[1] && fpu[1] < fpu[2],
            format!("FPU busy grows with fidelity and k: {fpu:?}"),
        );
        s.probe_counter_table(None).unwrap();
        s.probe_nc_log(false).unwrap();
        assert!(failed.is_empty(), "known answers failed: {failed:?}");
    });
}

/// One traced copy, replayed three times, profiled at `detail` with `counters`: per op, the units
/// sampled and the pairs. (ttsim has no timestamper stream:
/// divergence row 54.)
#[cfg(feature = "silicon")]
fn counted_copy<T: tt_device::Transport>(
    s: &mut Session<T>,
    detail: tt_kernels::profile_mode::Detail,
    counters: Option<CounterTable>,
) -> (Vec<std::collections::BTreeSet<u16>>, Vec<u64>) {
    use tt_kernels::profile_mode::ProfileOptions;
    let options = ProfileOptions {
        detail,
        counters,
        ..ProfileOptions::default()
    };
    s.profile_mode(Some(options)).unwrap();
    let t = s.upload(&values(256 * 512, 5), 256, 512).unwrap();
    s.sync().unwrap();
    s.begin_trace().unwrap();
    let out = s.copy(&t).unwrap();
    let id = s.end_trace().unwrap();
    for _ in 0..3 {
        s.replay(id).unwrap();
    }
    s.sync().unwrap();
    let report = s.profile_mode(None).unwrap().expect("the mode was on");
    s.release_trace(id).unwrap();
    s.free(t).unwrap();
    s.free(out).unwrap();
    let tr = report.traces.values().next().expect("one trace");
    (
        tr.streams.iter().map(|s| s.sampled.clone()).collect(),
        tr.streams.iter().map(|s| s.counts.pairs).collect(),
    )
}

/// `TT_PROFILE_COUNTERS` at the default detail: an op too big for the pipeline detail's window
/// (its batches' stamps) can still be counted. NC's entry log is armed without B's credit stamps,
/// and the counts are the pipeline detail's: the same units sampled, as many pairs. (That the
/// default detail adds no credit stamps is `profile_mode`'s unit test: a copy streams no batches
/// to tell them by.)
#[cfg(feature = "silicon")]
#[test]
fn counters_at_the_default_detail() {
    use tt_kernels::profile_mode::Detail;
    with_session(TileChoice::Rect { cols: 4, rows: 2 }, |s| {
        let table = CounterTable::of_set(CounterSet::Noc);
        let (pipe_units, pipe_pairs) = counted_copy(s, Detail::Pipeline, Some(table));
        let (units, pairs) = counted_copy(s, Detail::Ops, Some(table));
        let (none, none_pairs) = counted_copy(s, Detail::Ops, None);
        eprintln!(
            "pipeline: {pipe_units:?} {pipe_pairs:?}; default: {units:?} {pairs:?}; no table: \
             {none_pairs:?}"
        );
        let sampled: std::collections::BTreeSet<u16> = units.iter().flatten().copied().collect();
        assert!(
            sampled.len() > 1,
            "the copy's units were sampled: {units:?}"
        );
        assert_eq!(units, pipe_units, "the same units, op by op");
        assert_eq!(pairs, pipe_pairs, "as many pairs, op by op");
        assert!(
            none.iter().all(|u| u.is_empty()) && none_pairs.iter().all(|&p| p == 0),
            "no table, nothing sampled"
        );
    });
}

/// Profile mode samples every unit, not only those started before the profile: a fresh session
/// begins its profile with unit 0's mover alone, and the copy captured after it starts the rest,
/// each of which must be given the counter table as it starts (`Session::ensure_unit`). Without
/// that, only unit 0's pairs were sampled on a card (profile 1797813729: 845 Chunk rows, one unit).
#[cfg(feature = "silicon")]
#[test]
fn every_unit_started_during_a_profile_is_sampled() {
    use tt_kernels::profile_mode::{Detail, ProfileOptions};
    with_session(TileChoice::Rect { cols: 4, rows: 2 }, |s| {
        let table = CounterTable::of_set(CounterSet::Compute);
        let options = ProfileOptions {
            detail: Detail::Pipeline,
            counters: Some(table),
            ..ProfileOptions::default()
        };
        s.profile_mode(Some(options)).unwrap();
        let cols = 512;
        let tiles = 8 * cols / 32;
        let t = s.upload(&values(256 * cols, 5), 256, cols).unwrap();
        s.sync().unwrap();
        s.begin_trace().unwrap();
        let out = s.copy(&t).unwrap();
        let id = s.end_trace().unwrap();
        for _ in 0..3 {
            s.replay(id).unwrap();
        }
        s.sync().unwrap();
        let report = s.profile_mode(None).unwrap().expect("the mode was on");
        s.release_trace(id).unwrap();
        s.free(t).unwrap();
        s.free(out).unwrap();
        let tr = report.traces.values().next().expect("one trace");
        let ran: std::collections::BTreeSet<u16> = tr
            .streams
            .iter()
            .flat_map(|s| &s.first)
            .map(|u| u.unit)
            .collect();
        let sampled: std::collections::BTreeSet<u16> = tr
            .streams
            .iter()
            .flat_map(|s| &s.sampled)
            .copied()
            .collect();
        eprintln!(
            "{} units ran the copy's pairs, {} sampled: {sampled:?}",
            ran.len(),
            sampled.len()
        );
        assert!(
            ran.len() > 1 && ran.len() <= tiles,
            "the copy spread: {ran:?}"
        );
        assert_eq!(sampled, ran, "every unit that ran a pair was sampled");
        eprintln!("{}", report.summary(&|id| id.to_string()));
    });
}
