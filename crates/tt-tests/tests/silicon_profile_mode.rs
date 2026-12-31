//! The profile mode (`burn_tt::profile`, `tt_kernels::profile_mode`): one switch that attributes
//! the card's time to Burn ops, eager and traced.
//!
//! The claims, on silicon (the simulator does not model the timestamps, divergence row 54):
//!
//! * **Eager ops are attributed to their Burn ops.** An add, a matmul and an attention each come
//!   back under their labels (the attention by its parts), with positive spans.
//! * **A trace too long for one stamp buffer is covered window by window.** A chain of 600 captured
//!   ops (whose launch stamps alone outrun a buffer), replayed, gets every op attributed after a few
//!   replays, none twice in one replay, and no replay overflows. B's fetches of the trace and its
//!   waits for its writer core are attributed too, within each op's span; a chain reads nothing
//!   ahead, so no time is a prefetch's (the trace's chunk-padding `WAIT`s are not).
//! * **Every unit's own stamps are attributed op by op.** Each unit's barriers line up with its
//!   stream in every replay, every covered op has its units' times, and unit 0's work and wait
//!   at each op are, sample by sample, that op's span.
//! * **What B did in each op, from its own sums** (`ProfileOptions::totals`, `waits.tsv`): every op of
//!   a windowed trace is told on every unit that ran it, the window's first op too; each row,
//!   less how far its two clocks stand from the stamps of its own barriers in the same replay, is
//!   to the cycle the stamped work of its op on its unit, and that distance is no more than the
//!   code between them can take (`ROW_CLOCKS_APART`); and no unit's parts exceed its time. Its control: with the
//!   sums off, no op is told.
//! * **The windows stitch to the whole.** On a trace short enough to stamp whole, the per-op spans
//!   stitched from windows sum to what whole-trace profiles measure, within the spread of those.
//! * **A measured block choice times what an unprofiled build runs.** A captured product's
//!   candidates (`TT_MATMUL_BLOCK=measured`) are timed with the profile mode suspended
//!   (`Session::unprofiled`): `Auto`'s block times within 1.5x of the same measurement with the
//!   mode off. Its negative control (`session::probe_profiled_measurement`) times them stamped, as
//!   before 2026-10-31, and must miss by more than 3x (it chose 8 units for a 64-row product
//!   that unprofiled ran on 64, `1793473164`).
//! * **A streamed pair's batches, unit by unit** (`Detail::Pipeline`,
//!   `docs/learnings/profiling.md`). Two one-row products over every tile, each its own
//!   trace: `down`'s shape with `K` streamed (a ring of two batches) and `gate|up`'s with `K`
//!   whole (a ring of one). Every batch on every unit is told (B's credits joined with T0's and T2's
//!   tables, none dropped), and its times show the credit protocol's own order: B reserves, is
//!   granted, issues and lands in turn; T0 sees a batch only after it landed and T2 pushes it after;
//!   and with a ring of `c` batches, batch `i + c`'s grant comes after T0 popped batch `i` (each
//!   comparison across cores within the stamps' own resolution, `CROSS_CORE_SLACK`). The
//!   detail costs a product's span at most 1.5x `Ops`'s. Its control: the same traces under `Ops`
//!   tell no batches.
//! * **A barrier's release taken apart** (`Detail::Release`, `docs/learnings/profiling.md`):
//!   on a captured chain over every tile, each op's release is taken apart in every replay that
//!   stamps it, on the last unit to arrive and on unit 0 (`ReleaseSample`): the last unit's parts
//!   (its moves landing, its arrival's round trip, its sight of the release, the tail after it)
//!   sum to its wait exactly, which holds only if every phase is stamped inside its barrier and in
//!   order; and unit 0's phases are in order. Its control: the same trace under `Ops` takes no
//!   release apart.
//! * **An op too big for any window is timed whole, by its barriers.** With windows shrunk until
//!   every op of a chain outruns one (`profile_mode::probe_window_events`), each replay stamps one
//!   op's barriers and nothing else; every op is timed so, no replay overflows, their spans cover
//!   a replay's time on the card as the stamped ops' do (`COVERED_SHARE`), and the summary says so
//!   first. Shrunk so that each op fits only with the op before it bare, every op is stamped in
//!   parts and the op before none. The control: the same windows sent without their flags
//!   (`probe_window_unflagged`) stamp the entries the flags leave out.
//! * **Negative control:** with the window off, the long trace overflows the stamp buffer. The run
//!   goes on (profiling never fails one), and the trace is reported as overflowed and uncovered. That
//!   is what the window exists to avoid.

// Firmware that can stamp: `--features tt-tests/profile` (`cargo xtask silicon --profile`).
#![cfg(all(feature = "silicon", feature = "profile"))]

use burn::tensor::{Tensor, TensorData, TensorPrimitive};
use burn_tt::profile::{profile_mode, profile_report, Profile, ProfileOptions};
use burn_tt::{TracedInference, TtBackend, TtDevice, TtTensor};
use tt_tests::burn_device::{with_device, Config};

fn every_tile() -> Config {
    Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    }
}

fn float(t: Tensor<TtBackend, 2>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        TensorPrimitive::QFloat(_) => unreachable!(),
    }
}

fn input(d: &TtDevice) -> Tensor<TtBackend, 2> {
    let v: Vec<f32> = (0..128 * 256).map(|i| (i % 97) as f32 / 97.0).collect();
    Tensor::from_data(TensorData::new(v, [128, 256]), d)
}

/// `n` pairs of a multiply and an add by scalars: `2 n` ops, each on several units, each ending in a
/// barrier.
fn chain(x: Tensor<TtBackend, 2>, n: usize) -> Tensor<TtBackend, 2> {
    let mut y = x;
    for _ in 0..n {
        y = y.mul_scalar(1.0001).add_scalar(0.5);
    }
    y
}

/// Keep a captured chain's barriers. Its ops run on the same units and read only what their own
/// unit wrote, so a capture would drop every barrier between them (`Session::set_barrier_prune`,
/// on by default since 2026-10-26) and store the chain as one op; these gates are about a trace of
/// many ops. Set before the device opens, which reads it; `cargo xtask silicon` runs each gate in
/// a process of its own.
fn keep_barriers() {
    std::env::set_var("TT_BARRIER_PRUNE", "0");
}

/// A captured chain of `2 n` ops over `x`.
fn traced_chain(d: &TtDevice, n: usize) -> TracedInference {
    let x = input(d);
    let xp = float(x.clone());
    xp.ensure_resident();
    let (trace, _) = TracedInference::capture(&[&xp], || vec![float(chain(x.clone(), n))]).unwrap();
    trace.set_name(format!("chain of {}", 2 * n));
    trace
}

fn inputs() -> Vec<burn_tt::InputPayload> {
    vec![burn_tt::InputPayload::F32(
        (0..128 * 256).map(|i| (i % 89) as f32 / 89.0).collect(),
    )]
}

fn report(d: &TtDevice) -> Profile {
    profile_report(*d).unwrap().expect("the mode is on")
}

#[test]
fn eager_ops_are_attributed_to_their_burn_ops() {
    with_device(every_tile(), |d| {
        profile_mode(d, Some(ProfileOptions::default())).unwrap();
        let x = input(&d);
        let y = x.clone() + x.clone();
        let z = y.matmul(x.transpose());
        let q = z.reshape([1, 2, 64, 128]);
        let a = burn::tensor::module::attention(
            q.clone(),
            q.clone(),
            q,
            None,
            None,
            Default::default(),
        );
        let _ = a.into_data();
        let p = profile_mode(d, None)
            .unwrap()
            .expect("what the mode recorded");
        let labels: Vec<&str> = p.device.eager.iter().map(|s| s.label).collect();
        eprintln!("{}", p.summary());
        for want in ["float_add", "float_matmul", "attention/qk", "attention/pv"] {
            assert!(labels.contains(&want), "no `{want}` among {labels:?}");
        }
        assert!(p.device.eager.iter().all(|s| s.time.span > 0));
        assert!(p.device.ticks_per_us > 100.0, "{}", p.device.ticks_per_us);
        // The files the environment switch writes.
        let dir = std::env::temp_dir().join(format!("tt-profile-{}", std::process::id()));
        p.write(&dir).unwrap();
        for f in [
            "summary.md",
            "ops.tsv",
            "skew.tsv",
            "tails.tsv",
            "replays.tsv",
            "trace.json",
        ] {
            assert!(dir.join(f).metadata().unwrap().len() > 0, "{f}");
        }
        let _ = std::fs::remove_dir_all(dir);
    });
}

#[test]
fn a_long_trace_is_covered_window_by_window() {
    keep_barriers();
    with_device(every_tile(), |d| {
        // 600 ops: their launches' and waits' stamps alone (two an op) outrun one buffer, so every
        // stamp the mover makes must obey the window, not only the entries'.
        // On before the capture: a trace stored in the profile mode keeps each unit's barriers,
        // which its units' own stamps are told apart by.
        profile_mode(d, Some(ProfileOptions::default())).unwrap();
        let trace = traced_chain(&d, 300);
        let ops = trace.ops().unwrap().len();
        assert!(ops >= 600, "{ops}");
        let mut replays = 0;
        loop {
            trace.run(inputs()).unwrap();
            replays += 1;
            let p = report(&d);
            let (_, t) = p.device.traces.iter().next().expect("the trace is known");
            assert_eq!(t.ops.len(), ops);
            assert_eq!(t.overflowed, 0, "a window outran the buffer");
            if t.covered() == ops {
                // No op is stamped twice before every op has been once.
                assert!(t.by_op.iter().all(|op| op.times.len() <= replays));
                eprintln!("{}", p.summary());
                assert!(p.summary().contains("chain of 600"), "named");
                // B's fetches of the trace and its waits for its writer are stamped too, inside
                // each op's span.
                let medians: Vec<_> = t.medians().into_iter().flatten().collect();
                let sum = |f: fn(&burn_tt::profile::OpTime) -> u64| -> u64 {
                    medians.iter().map(f).sum()
                };
                eprintln!(
                    "fetch {} writer {} span {} cycles",
                    sum(|m| m.fetch),
                    sum(|m| m.writer),
                    sum(|m| m.span)
                );
                assert!(sum(|m| m.fetch) > 0, "the replay's fetches are stamped");
                assert!(sum(|m| m.writer) > 0, "B's waits for NC are stamped");
                assert_eq!(sum(|m| m.prefetch), 0, "a plain `WAIT` is no prefetch's");
                // The per-op floor: a pair's start and the reads issued ahead are stamped apart
                // from the data, and `control` is its three parts.
                eprintln!(
                    "pair start {} patch {} read ahead {} poke {} launch {} cb {} cycles",
                    sum(|m| m.pair_start),
                    sum(|m| m.patch),
                    sum(|m| m.read_ahead),
                    sum(|m| m.poke),
                    sum(|m| m.launch),
                    sum(|m| m.cb)
                );
                assert!(sum(|m| m.pair_start) > 0, "a pair's start is stamped");
                // No chunk is patched: the mover adds a replay's bases to each entry as it runs it,
                // and the patch pass and its stamp are gone (`trace_mode::PATCH` is kept only so
                // older dumps still read).
                assert_eq!(sum(|m| m.patch), 0, "no firmware stamps a chunk's patch");
                assert!(sum(|m| m.read_ahead) > 0, "reads issued ahead are stamped");
                assert!(p.summary().contains("The per-op floor"), "the floor table");
                for m in &medians {
                    assert_eq!(m.control, m.poke + m.launch + m.cb);
                    // No two phases overlap: what is stamped fits the span.
                    assert!(
                        m.barrier
                            + m.kernels
                            + m.control
                            + m.fetch
                            + m.writer
                            + m.prefetch
                            + m.pair_start
                            + m.patch
                            + m.read_ahead
                            + m.credit
                            <= m.span
                    );
                }
                // Each unit's own stamps, op by op.
                assert_eq!(t.unit_mismatches, 0, "a unit's stamps did not line up");
                for (k, op) in t.by_op.iter().enumerate() {
                    let unit0: Vec<u64> = op
                        .units
                        .iter()
                        .filter(|u| u.unit == 0)
                        .map(|u| u.work + u.wait)
                        .collect();
                    assert!(op.units.len() > unit0.len(), "op {k}: only unit 0's times");
                    assert_eq!(
                        unit0,
                        op.times.iter().map(|s| s.span).collect::<Vec<_>>(),
                        "op {k}: unit 0's work and wait against its span"
                    );
                }
                let skew = p.device.skew_tsv(&|id| id.to_string());
                assert!(skew.lines().count() > ops, "a line a unit an op");
                break;
            }
            assert!(
                replays < 64,
                "{} of {ops} covered after {replays} replays",
                t.covered()
            );
        }
        assert!(replays > 1, "a 600-op trace needs more than one window");
        profile_mode(d, None).unwrap();
    });
}

/// The most a row's two clocks can stand from its barriers' stamps, in cycles, with L1 free:
/// counted along the profile image's code, 145 instructions from the arrival's stamp to its clock
/// and 48 from the release's clock to its stamp. No fence and no wait lies on either path. At the
/// latencies of `BabyRISCV/README.md`:
/// - a cycle an instruction;
/// - 41 loads: 10 from L1, 7 cycles more each, the two clocks, 6 more, the others 1 more;
/// - 33 branches, calls and returns, 4 more each if all are mispredicted;
/// - 62 lines of 16 bytes of code, 8 cycles each if every one is fetched from L1.
const ROW_CLOCKS_APART: u32 = (145 + 48) + (10 * 7 + 2 * 6 + 30) + 33 * 4 + 62 * 8;

/// Replays of every op the check of identical ops needs. An op that is like its twins has all of
/// them beyond the twins' 90% (or 10%) point with a chance of 0.1^8: 1 in 10^6 for the chain.
const TWIN_REPLAYS: usize = 8;

/// Why op `k`'s stamped replays tell its launching fewer times than they stamped it
/// ([`TraceSamples::launching`]): `(stamped, unit 0's rows, rows without both clocks or stamps,
/// told)`. The rest of the rows were dropped because two replays of the same work fetched for
/// different lengths.
fn told_of(t: &tt_kernels::profile_mode::TraceSamples, k: usize) -> (usize, usize, usize, usize) {
    let rows = &t.by_op[k].waits.unit0;
    let unclocked = rows
        .iter()
        .filter(|u| u.clocks.apart().is_none() || u.stamped.is_none())
        .count();
    (
        t.by_op[k].times.len(),
        rows.len(),
        unclocked,
        t.launching(k).len(),
    )
}

#[test]
fn the_movers_own_sums_fit_what_its_stamps_say() {
    keep_barriers();
    with_device(every_tile(), |d| {
        let told = |totals: bool| {
            let options = ProfileOptions {
                totals,
                ..ProfileOptions::default()
            };
            profile_mode(d, Some(options)).unwrap();
            let trace = traced_chain(&d, 100);
            let ops = trace.ops().unwrap().len();
            loop {
                trace.run(inputs()).unwrap();
                let p = report(&d);
                let (_, t) = p.device.traces.iter().next().expect("the trace is known");
                let told = (0..ops).map(|k| t.launching(k).len()).min();
                if t.covered() == ops && (!totals || told >= Some(TWIN_REPLAYS)) {
                    break;
                }
                // The window passes every op once in `windows` replays, so TWIN_REPLAYS tellings
                // take TWIN_REPLAYS passes when no replay is lost. An op may lose as many of its
                // replays as it keeps (a replay is lost where unit 0's row has no clocks, or where
                // two replays of the same work fetched for different lengths); losing more is a
                // fault to explain, so the failure says where each short op's replays went.
                let windows = t.windows();
                let cap = (windows * 2 * TWIN_REPLAYS) as u32;
                if t.replays >= cap {
                    let mut histogram = std::collections::BTreeMap::<usize, usize>::new();
                    for k in 0..ops {
                        *histogram.entry(t.launching(k).len()).or_default() += 1;
                    }
                    let short: Vec<_> = (0..ops)
                        .map(|k| (k, told_of(t, k)))
                        .filter(|(_, (.., told))| *told < TWIN_REPLAYS)
                        .collect();
                    panic!(
                        "{} of {ops} covered after {} replays ({windows} a pass), the least told \
                         {told:?} times; ops by times told: {histogram:?}; short ops as (op, \
                         (stamped, unit 0 rows, rows without clocks, told)): {short:?}",
                        t.covered(),
                        t.replays
                    );
                }
            }
            (ops, profile_mode(d, None).unwrap().unwrap())
        };
        let (ops, p) = told(true);
        let (_, t) = p.device.traces.iter().next().unwrap();
        eprintln!("{}", p.device.waits_summary(&|id| id.to_string()));
        assert_eq!((t.rows_lost, t.rows_unmatched), (0, 0));
        assert!(t.replays > 1, "one window: no window's first op to tell");
        // Each row's clocks against the stamps of the same barriers: one unit, one replay.
        let (mut released, mut arrived, mut apart) = (Vec::new(), Vec::new(), Vec::new());
        let mut first_of_window = 0;
        for (k, op) in t.by_op.iter().enumerate() {
            let m = op
                .waits
                .middle()
                .unwrap_or_else(|| panic!("op {k} of {ops} is not told"));
            assert!(m.busy > 0 && m.stamped.is_some(), "op {k}: {m:?}");
            for s in &op.waits.slowest {
                assert!(
                    s.rest() >= Some(0),
                    "op {k}: more in its parts than in all: {s:?}"
                );
                arrived.extend(s.clocks.arrived_after);
                released.extend(s.clocks.released_before);
                first_of_window += usize::from(s.clocks.released_before.is_none());
                let Some(d) = s.clocks.apart() else { continue };
                apart.push(d);
                // Less its distance, a row is the stamps' own time of that op on that unit.
                let work = s.busy - u64::from(d);
                assert!(
                    op.units.iter().any(|u| u.unit == s.unit && u.work == work),
                    "op {k}: no stamped work of {work} cycles on unit {}: {s:?}",
                    s.unit
                );
            }
        }
        for (what, v) in [
            ("the release's clock before its stamp", &mut released),
            ("the arrival's clock after its stamp", &mut arrived),
            ("both", &mut apart),
        ] {
            v.sort_unstable();
            let at = |q: usize| v[(v.len() - 1) * q / 100];
            eprintln!(
                "{what}: {} rows, least {} median {} 99% {} worst {} cycles",
                v.len(),
                at(0),
                at(50),
                at(99),
                at(100)
            );
        }
        eprintln!("{first_of_window} rows of a window's first op, whose release is not stamped");
        // Over every unit, not only the slowest.
        let (k, far) = t
            .by_op
            .iter()
            .enumerate()
            .filter_map(|(k, op)| Some((k, op.waits.furthest?)))
            .max_by_key(|(_, w)| w.clocks.apart())
            .expect("a row between two stamps");
        eprintln!("the furthest of all units: op {k}, {far:?}");
        assert!(first_of_window > 0, "no window's first op to tell");
        assert!(
            far.clocks.apart() <= Some(ROW_CLOCKS_APART),
            "op {k}: {far:?} beyond {ROW_CLOCKS_APART} cycles"
        );

        // The stamps read by the reader of the ops' own times say the same, to the cycle: no
        // stamped entry lies in another, so neither counts a cycle the other leaves out.
        let check = t.cross_check();
        eprintln!("{check:?}");
        assert!(check.compared > 0, "no op both readers told");
        assert_eq!(check.differ, 0, "{check:?}");

        // Under split barriers an op's work begins under the barrier before it: its row holds that
        // part (`hidden`) with the rest, and never more of it than its work.
        let rows = t.by_op.iter().flat_map(|op| &op.waits.slowest);
        let hidden = rows.clone().filter(|u| u.hidden > 0).count();
        eprintln!(
            "{hidden} of {} rows ran work hidden behind a barrier",
            rows.clone().count()
        );
        assert!(hidden > 0, "no row ran under a barrier");
        assert!(rows.into_iter().all(|u| u.hidden <= u.busy));

        // Ops that do the same split alike. Launching is the part that waits least; a lost stamp
        // left open charges it with the rest of its op. Every op fetches a piece of the trace, so
        // the fetch is taken out of its launching. Left out: the trace's ends.
        for twin in 0..2 {
            let launching: Vec<(usize, Vec<u64>)> = (2..ops - 2)
                .filter(|k| k % 2 == twin)
                .map(|k| (k, t.launching(k)))
                .collect();
            assert!(launching.len() >= 20, "{} ops alike", launching.len());
            let twins = Twins::of(&launching).expect("replays to compare");
            let [least, low, median, high, worst] = twins.at;
            eprintln!(
                "launching in {} ops alike: least {least} 10% {low} median {median} 90% {high} \
                 worst {worst} cycles",
                launching.len()
            );
            let unlike: Vec<_> = launching
                .iter()
                .filter(|(k, _)| twins.unlike.contains(k))
                .collect();
            assert!(
                unlike.is_empty(),
                "ops that launch unlike their twins in every replay: {unlike:?}"
            );
        }

        // The negative control.
        let (_, p) = told(false);
        assert!(!p.device.has_waits(), "the sums are off");
    });
}

#[test]
fn windows_stitch_to_the_whole_trace() {
    keep_barriers();
    with_device(every_tile(), |d| {
        // 24 ops: short enough to stamp whole.
        let trace = traced_chain(&d, 12);
        let whole = |options: ProfileOptions, replays: usize| -> Vec<u64> {
            profile_mode(d, Some(options)).unwrap();
            let mut sums = Vec::new();
            for _ in 0..replays {
                trace.run(inputs()).unwrap();
            }
            let p = profile_mode(d, None).unwrap().unwrap();
            let (_, t) = p.device.traces.iter().next().unwrap();
            // Each replay's wall on the card holds its covered spans, and the host's time around
            // it holds the wall.
            assert_eq!(t.replay_records.len(), replays);
            for r in &t.replay_records {
                let wall = r.wall.expect("unit 0's replay list is stamped");
                assert!(r.overflowed.is_empty(), "{r:?}");
                assert!(r.spans <= wall, "spans {} beyond the wall {wall}", r.spans);
                assert!(
                    wall as f64 / p.device.ticks_per_us <= r.host_us,
                    "the wall {wall} cycles beyond the host's {} us",
                    r.host_us
                );
                assert!(r.wall_max.is_some_and(|(_, w)| w >= wall), "{r:?}");
            }
            for r in 0..replays {
                sums.push(
                    t.by_op
                        .iter()
                        .map(|op| op.times.get(r).map_or(0, |o| o.span))
                        .sum(),
                );
            }
            sums
        };
        // Whole replays: every op in each (no window needed).
        let mut all = whole(
            ProfileOptions {
                window: false,
                ..ProfileOptions::default()
            },
            9,
        );
        all.sort_unstable();
        let (lo, hi) = (all[0], all[all.len() - 1]);
        let spread = hi - lo;
        // Windowed: the medians of each op, stitched.
        profile_mode(d, Some(ProfileOptions::default())).unwrap();
        for _ in 0..9 {
            trace.run(inputs()).unwrap();
        }
        let p = profile_mode(d, None).unwrap().unwrap();
        let (_, t) = p.device.traces.iter().next().unwrap();
        assert_eq!(t.covered(), t.ops.len());
        let stitched: u64 = t.medians().iter().flatten().map(|m| m.span).sum();
        eprintln!("whole replays {all:?} cycles; stitched medians {stitched}");
        assert!(
            stitched + spread >= lo && stitched <= hi + spread,
            "stitched {stitched} against whole {lo}..{hi}"
        );
    });
}

/// An op whose stamps outrun a window by themselves is timed whole, by its barriers; one that fits
/// only beside a bare lead is stamped in parts. Control: the windows sent without their flags.
#[test]
fn an_op_too_big_for_a_window_is_timed_whole() {
    use tt_kernels::profile_mode::{probe_window_events, probe_window_unflagged, spans_past_walls};
    keep_barriers();
    with_device(every_tile(), |d| {
        // Windows of `events`, flagged or not, over a fresh chain of 24 ops (its stamps counted as
        // it is stored), replayed `passes` times over.
        let run = |events: u32, unflagged: bool, passes: usize| {
            probe_window_events(events);
            probe_window_unflagged(unflagged);
            profile_mode(d, Some(ProfileOptions::default())).unwrap();
            let trace = traced_chain(&d, 12);
            let ops = trace.ops().unwrap().len();
            for _ in 0..passes * ops {
                trace.run(inputs()).unwrap();
            }
            let p = profile_mode(d, None).unwrap().unwrap();
            probe_window_events(0);
            probe_window_unflagged(false);
            p
        };
        // Every op too big for a window: each replay times one whole.
        let p = run(9, false, 2);
        let (_, t) = p.device.traces.iter().next().unwrap();
        let ops = t.ops.len();
        let summary = p.summary();
        assert_eq!(t.overflowed, 0, "{summary}");
        assert_eq!(t.bare_strays, 0, "only barriers stamped: {summary}");
        assert!(t.ops.iter().all(|o| o.units_over > 0), "every op too big");
        assert!(
            t.by_op.iter().all(|op| op.times.is_empty()),
            "none stamped in parts"
        );
        let whole: Vec<_> = t.by_op.iter().map(|op| &op.whole).collect();
        assert!(whole.iter().all(|w| w.len() == 2), "{whole:?}");
        // Within each replay, what it attributed lies within its wall: the op timed whole, and a
        // lead from the replay's start before it, one after the other. Each op was timed in a
        // replay of its own, with its own stamps in its span, so the spans of all the ops summed
        // are reported beside one replay's wall, not held to it.
        let records = &t.replay_records;
        assert!(
            records.iter().filter(|r| r.ops == 2).count() > 0,
            "no lead timed"
        );
        assert_eq!(
            spans_past_walls(records),
            Vec::<usize>::new(),
            "{records:?}"
        );
        let mut walls: Vec<u64> = records.iter().filter_map(|r| r.wall).collect();
        walls.sort_unstable();
        let wall = walls[walls.len() / 2];
        eprintln!(
            "ops timed whole: {} cycles summed over their replays, beside a {wall}-cycle replay",
            t.covered_spans()
        );
        assert!(summary.contains("their spans summed can pass one replay's time"));
        // The negative control: a replay's spans one cycle past its wall are told.
        let mut forged = records.clone();
        forged[3].spans = forged[3].wall.unwrap() + 1;
        assert_eq!(spans_past_walls(&forged), [3]);
        assert!(p.device.thin_coverage().is_empty(), "{summary}");
        assert!(
            summary.contains(&format!(
                "**Covered: {ops} of {ops} ops ({ops} of them whole"
            )),
            "{summary}"
        );
        // Each op fits beside a bare lead, not beside a whole one: stamped in parts.
        let largest = t.stamps().iter().copied().max().unwrap();
        let p = run(largest + 8, false, 1);
        let (_, t) = p.device.traces.iter().next().unwrap();
        assert_eq!((t.overflowed, t.bare_strays), (0, 0), "{}", p.summary());
        assert_eq!(t.covered(), ops, "every op in parts");
        assert!(t.by_op.iter().all(|op| op.whole.is_empty()));
        // The control: the same windows without their flags stamp what the flags leave out.
        let p = run(9, true, 1);
        let (_, t) = p.device.traces.iter().next().unwrap();
        assert!(
            t.bare_strays as usize >= ops,
            "{} entries stamped where only barriers should be",
            t.bare_strays
        );
    });
}

/// Negative control: the window off, a 120-op replay's stamps overflow the buffer. The profile mode
/// never fails a run: the replay runs, and the trace is reported as overflowed and uncovered.
#[test]
fn without_the_window_a_long_trace_overflows() {
    keep_barriers();
    with_device(every_tile(), |d| {
        let trace = traced_chain(&d, 60);
        profile_mode(
            d,
            Some(ProfileOptions {
                window: false,
                ..ProfileOptions::default()
            }),
        )
        .unwrap();
        for _ in 0..3 {
            trace.run(inputs()).expect("profiling never fails a run");
        }
        let p = profile_mode(d, None).unwrap().unwrap();
        let (_, t) = p.device.traces.iter().next().unwrap();
        assert_eq!((t.replays, t.overflowed), (3, 3), "every replay overflowed");
        assert_eq!(t.covered(), 0, "and none was attributed");
        // Unit 0 overflowed too, so no replay's spans were timed from it alone (that would have
        // covered its ops).
        assert_eq!(t.spans_only, 0, "unit 0's stamps outran the buffer as well");
        assert!(
            p.summary().contains(
                "3 replays (3 overflowed, 0 of them timed on unit 0 alone), 0 ops covered"
            ),
            "{}",
            p.summary()
        );
        // Each is still recorded, with the units that overflowed, and its ops are named as never
        // stamped (a trace stored unwindowed is still segmented).
        assert_eq!(t.replay_records.len(), 3);
        assert!(
            t.replay_records.iter().all(|r| !r.overflowed.is_empty()),
            "{:?}",
            t.replay_records
        );
        assert!(
            p.summary()
                .contains(&format!("Ops no replay stamped ({})", t.ops.len())),
            "{}",
            p.summary()
        );
    });
}

/// `Auto`'s block's measured time, us, for a 64-row product (two tile rows, as a short prefill
/// chunk's) captured alone, with the profile mode on or off around the capture.
fn measured_auto_us(
    s: &mut tt_kernels::session::Session<tt_kmd::Kmd>,
    a: &tt_kernels::tensor::DramTensor,
    b: &tt_kernels::tensor::DramTensor,
    profiled: bool,
) -> f64 {
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    use tt_kernels::tensor::{self, BlockStream, Reuse};
    tensor::forget_measured();
    s.set_block_stream(BlockStream::Measured);
    s.set_operand_reuse(Reuse::Auto).unwrap();
    if profiled {
        s.profile_mode(Some(tt_kernels::profile_mode::ProfileOptions::default()))
            .unwrap();
    }
    s.begin_trace().unwrap();
    let out = s
        .matmul_dram(
            a,
            b,
            (SrcRoute::Tf32FromFp32, Fidelity::HiFi4),
            tt_tests::harness::BUDGET * 40,
        )
        .unwrap();
    let id = s.end_trace().unwrap();
    if profiled {
        s.profile_mode(None).unwrap();
    }
    s.release_trace(id).unwrap();
    s.free(out).unwrap();
    let measured = tensor::measured();
    assert_eq!(measured.len(), 1, "one question: {measured:?}");
    let (q, choice, times) = measured[0];
    let [auto, chosen] = times.unwrap_or_else(|| panic!("{q:?}: not measured"));
    eprintln!(
        "profiled {profiled}: {q:?} chose {choice:?}, Auto {auto:.1} us, chosen {chosen:.1} us"
    );
    auto
}

#[test]
fn a_measured_block_choice_times_what_an_unprofiled_build_runs() {
    use tt_kernels::session::{probe_profiled_measurement, Session, TileChoice};
    let mut s = Session::open_card(
        tt_tests::backend::device_index(),
        tt_firmware_images::ROLES,
        TileChoice::All,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
        .unwrap();
    let [m, k, n] = [64, 2048, 2048];
    let a: Vec<f32> = (0..m * k).map(|i| (i % 89) as f32 / 89.0).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 97) as f32 / 97.0).collect();
    let (a, b) = (s.upload(&a, m, k).unwrap(), s.upload(&b, k, n).unwrap());
    let plain = measured_auto_us(&mut s, &a, &b, false);
    let profiled = measured_auto_us(&mut s, &a, &b, true);
    let ratio = profiled / plain;
    assert!(
        (1.0 / 1.5..=1.5).contains(&ratio),
        "Auto's block: {profiled:.1} us profiled against {plain:.1} unprofiled ({ratio:.2}x)"
    );
    probe_profiled_measurement(true);
    let stamped = measured_auto_us(&mut s, &a, &b, true);
    probe_profiled_measurement(false);
    assert!(
        stamped / plain > 3.0,
        "the control: timed stamped, {stamped:.1} us against {plain:.1} unprofiled"
    );
}

/// How far a role's time and one of B's may stand out of the protocol's order though the events
/// were in order (B stamps a credit's end after publishing it).
use tt_kernels::profile_mode::waits::Twins;
use tt_kernels::profile_mode::{UnitBatches, CROSS_CORE_SLACK};

/// A streamed pair's batches on every unit, against the credit protocol's own order.
#[test]
fn a_streamed_pairs_batches_keep_the_credit_protocols_order() {
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    use tt_kernels::profile_mode::{Detail, ProfileOptions as Options, TraceSamples};
    use tt_kernels::session::{Session, TileChoice};
    let mut s = Session::open_card(
        tt_tests::backend::device_index(),
        tt_firmware_images::ROLES,
        TileChoice::All,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
        .unwrap();
    let floats =
        |n: usize, m: usize| -> Vec<f32> { (0..n).map(|i| (i % m) as f32 / m as f32).collect() };
    // `down`'s shape (`K` streamed, two batches a ring), then `gate|up`'s (`K` whole, one).
    let shapes = [(8192usize, 2048usize, 2usize), (2048, 8192, 1)];
    let pipeline = Options {
        detail: Detail::Pipeline,
        ..Options::default()
    };
    // On before the captures: a trace stored in the profile mode keeps each unit's barriers.
    s.profile_mode(Some(pipeline)).unwrap();
    let mut traces = Vec::new();
    for &(k, n, _) in &shapes {
        let a = s.upload(&floats(k, 89), 1, k).unwrap();
        let b = s.upload(&floats(k * n, 97), k, n).unwrap();
        s.begin_trace().unwrap();
        let out = s
            .matmul_dram(
                &a,
                &b,
                (SrcRoute::Tf32FromFp32, Fidelity::HiFi4),
                tt_tests::harness::BUDGET * 40,
            )
            .unwrap();
        let id = s.end_trace().unwrap();
        traces.push((id, [a, b, out]));
    }
    let replays = 5;
    let run = |s: &mut Session<tt_kmd::Kmd>, options| {
        s.profile_mode(Some(options)).unwrap();
        for _ in 0..replays {
            for (id, _) in &traces {
                s.replay(*id).unwrap();
            }
        }
        s.sync().unwrap();
        s.profile_mode(None).unwrap().expect("the mode was on")
    };
    // The capture's own profile is dropped: its replays are the ones measured.
    s.profile_mode(None).unwrap();
    let report = run(&mut s, pipeline);
    let ops_report = run(&mut s, Options::default());
    let product_span = |t: &TraceSamples| -> u64 {
        t.medians()
            .into_iter()
            .flatten()
            .map(|m| m.span)
            .max()
            .unwrap_or(0)
    };
    assert_eq!(report.traces.len(), shapes.len());
    for ((t, o), &(k, n, ring)) in report
        .traces
        .values()
        .zip(ops_report.traces.values())
        .zip(&shapes)
    {
        let what = format!("[1, {k}] @ [{k}, {n}], a ring of {ring}");
        assert_eq!((t.overflowed, t.unit_mismatches), (0, 0), "{what}");
        assert_eq!(t.pipe_dropped, [0; 7], "{what}: a pair's batches not told");
        // The units that streamed the product's batches (NC's log also keeps the trace's other
        // ops, its plain transfers).
        let units: Vec<_> = t
            .by_op
            .iter()
            .flat_map(|op| &op.streams.first)
            .filter(|u| !u.batches.is_empty())
            .collect();
        assert!(units.len() > 8, "{what}: {} units told", units.len());
        let (mut batches, mut ahead) = (0, 0);
        for UnitBatches {
            unit: u,
            since,
            arrive,
            batches: b,
            nc,
        } in &units
        {
            let at = |i: usize| format!("{what}: unit {u} batch {i} of {}", b.len());
            // NC's entry log: kept whole, its output batches taken, no strips sent on (no
            // multicast here), its lists inside the unit's work on the op.
            assert!(
                nc.records > 0 && nc.lost == 0,
                "{what}: unit {u}'s NC log {nc:?}"
            );
            assert!(nc.outputs > 0 && nc.strips == 0, "{what}: unit {u} {nc:?}");
            assert!(
                nc.busy() + nc.idle <= arrive - since,
                "{what}: unit {u}'s NC log outlasts its work {nc:?}"
            );
            for (i, x) in b.iter().enumerate() {
                assert!(
                    since <= &x.reserve
                        && x.reserve <= x.granted
                        && x.granted <= x.issued
                        && x.issued <= x.landed,
                    "{}: B {x:?}",
                    at(i)
                );
                assert!(
                    x.t0[0] <= x.t0[1] && x.t0[1] <= x.t0[2],
                    "{}: T0 {x:?}",
                    at(i)
                );
                assert!(
                    x.t2[0] <= x.t2[1] && x.t2[1] <= x.t2[2],
                    "{}: T2 {x:?}",
                    at(i)
                );
                assert!(
                    x.landed <= x.t0[1] + CROSS_CORE_SLACK,
                    "{}: T0 saw it before it landed {x:?}",
                    at(i)
                );
                assert!(x.t0[1] <= x.t2[2] && x.t2[2] <= *arrive, "{}: {x:?}", at(i));
                if let Some(later) = b.get(i + ring) {
                    assert!(
                        later.granted + CROSS_CORE_SLACK >= x.t0[2],
                        "{}: batch {}'s slot granted before T0 popped this one",
                        at(i),
                        i + ring
                    );
                }
                if b.get(i + 1)
                    .is_some_and(|next| next.granted + CROSS_CORE_SLACK < x.t0[2])
                {
                    ahead += 1;
                }
            }
            batches += b.len();
        }
        let samples: usize = t.by_op.iter().map(|op| op.streams.samples.len()).sum();
        assert!(samples > 0, "{what}: no op sampled");
        let (with, without) = (product_span(t), product_span(o));
        eprintln!(
            "{what}: {} units, {batches} batches, {ahead} granted before the batch ahead was \
             popped; product span {:.1} us under the pipeline detail, {:.1} under Ops",
            units.len(),
            with as f64 / 1350.0,
            without as f64 / 1350.0,
        );
        if ring == 1 {
            assert_eq!(ahead, 0, "{what}: a ring of one grants nothing ahead");
        }
        assert!(
            (with as f64) <= 1.5 * without as f64,
            "{what}: the detail's cost, {with} cycles against {without}"
        );
        // The control: under `Ops`, no batches are told.
        assert!(
            o.by_op.iter().all(|op| op.streams.samples.is_empty()),
            "{what}: Ops told batches"
        );
        assert!(o.by_op.iter().all(|op| op.streams.first.is_empty()));
    }
    eprintln!("{}", report.summary(&|id| id.to_string()));
    for (id, tensors) in traces {
        s.release_trace(id).unwrap();
        for t in tensors {
            s.free(t).unwrap();
        }
    }
}

#[test]
fn a_barriers_release_is_taken_apart() {
    use burn_tt::profile::Detail;
    keep_barriers();
    with_device(every_tile(), |d| {
        for detail in [Detail::Release, Detail::Ops] {
            profile_mode(
                d,
                Some(ProfileOptions {
                    detail,
                    ..ProfileOptions::default()
                }),
            )
            .unwrap();
            let trace = traced_chain(&d, 50);
            let ops = trace.ops().unwrap().len();
            let mut replays = 0;
            let p = loop {
                trace.run(inputs()).unwrap();
                replays += 1;
                let p = report(&d);
                let (_, t) = p.device.traces.iter().next().expect("the trace is known");
                assert_eq!(t.overflowed, 0, "a window outran the buffer");
                if t.covered() == ops {
                    break p;
                }
                assert!(replays < 64, "{} of {ops} covered", t.covered());
            };
            let (_, t) = p.device.traces.iter().next().unwrap();
            assert_eq!(t.unit_mismatches, 0, "a unit's stamps did not line up");
            let samples: Vec<_> = t.by_op.iter().flat_map(|op| &op.releases).collect();
            if detail == Detail::Ops {
                assert!(samples.is_empty(), "the ops detail takes no release apart");
                profile_mode(d, None).unwrap();
                continue;
            }
            eprintln!("{}", p.summary());
            // Every unit of the chain has B entries in every op, so each arrives in its op.
            assert_eq!(
                t.release_incomplete, 0,
                "an op's units did not all arrive in it"
            );
            let taken = t.by_op.iter().filter(|op| !op.releases.is_empty()).count();
            assert!(
                taken * 10 >= ops * 9,
                "{taken} of {ops} ops' releases taken apart"
            );
            for r in &samples {
                assert!(r.units > 1, "{r:?}");
                // The last unit's parts are what it waited of each phase, so they are its wait,
                // stamp for stamp; under split barriers what it ran of the next op meanwhile is
                // `hidden`, the next op's (0 with whole barriers).
                let end = if r.coordinator_last {
                    r.drain + r.arrival + r.sight + r.acks + r.multicast + r.tail
                } else {
                    r.drain + r.arrival + r.sight + r.tail
                };
                assert_eq!(end, r.wait, "{r:?}");
            }
            let tsv = p.device.release_tsv(&|id| id.to_string());
            assert!(tsv.lines().count() > taken, "a line an op");
            profile_mode(d, None).unwrap();
        }
    });
}
