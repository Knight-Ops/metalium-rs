//! A trace whose programs outgrow a unit's program cache (`docs/plans/compute-bound-prefill.md`
//! Q2, `Session::set_program_segments`): the capture begins a program segment where its own
//! programs fill the unit, instead of being refused, and the trace's stream copies back, by the
//! unit's B mover from the trace's program store in GDDR, each program it runs from there on that
//! a replay will not have left in the cache.
//!
//! The claims, on one unit whose cache is cut (`Session::limit_program_cache`) to two thirds of a
//! chain of distinct SFPU and FPU ops' programs:
//! - **It captures segmented**: its stream copies programs (`UnitFootprint::stream_restores`),
//!   where with segments off (`Session::set_program_segments(false)`) the same capture is refused
//!   as crowded (`TraceError::ProgramsCrowded`).
//! - **Its replays are the ops run eagerly**, bit for bit, every output, with new inputs each
//!   time, a second trace that fits the cut cache (and copies nothing) replayed between two of
//!   its replays each time, and the ops run eagerly again after the last: the host's model of the
//!   cache after each replay is what the cache holds, or the trace between, its restores or the
//!   eager ops run whatever the model wrongly took to be there.
//! - **With the host restoring** the first segment's programs (`Session::set_mover_restore(false)`)
//!   the same holds: the copies in the stream read the program store either way.
//!
//! Watched failing (the simulator only: on silicon a wrong program can hang a core): with the
//! copies left out of the stream (`probe_skip_stream_restore`), a replay runs what the first
//! segment left at the later segments' addresses, and its outputs are not the eager ones, or the
//! simulator refuses it.

use tt_kernels::kind;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::tensor::{DramTensor, Eltwise, TensorError};
use tt_kernels::trace::TraceError;
use tt_ttsim::fork_scope;

const N: usize = 2048;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Away from zero: `LOG`, `DIV` and `RECIP` are taken of them.
            let x = ((s >> 40) as f32 / (1u64 << 24) as f32) * 3.0 + 0.25;
            if s & 1 == 0 {
                x
            } else {
                -x
            }
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn op(kind: u32) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

#[cfg(not(feature = "silicon"))]
fn open<R>(f: impl FnOnce(&mut Session<Transport<'_>>) -> R) -> Result<(), String> {
    fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, TileChoice::First, |_, _| {
            Ok(None)
        })
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .map_err(|e| e.to_string())
}

#[cfg(feature = "silicon")]
fn open<R>(f: impl FnOnce(&mut Session<Transport<'_>>) -> R) -> Result<(), String> {
    fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::First,
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .map_err(|e| e.to_string())
}

/// The segmented trace's ops: a chain of distinct SFPU and FPU ops, each its own programs, four
/// outputs (one from early in the chain, three from its end).
fn ops_a<T: tt_device::Transport>(s: &mut Session<T>, x: &DramTensor) -> Vec<DramTensor> {
    let mut un = |k: u32, a: &DramTensor| s.eltwise(op(k), a, None).unwrap();
    let a = un(kind_sfpu::ABS, x);
    let l = un(kind_sfpu::LOG, &a);
    let r = un(kind_sfpu::SQRT, &a);
    let e = un(kind_sfpu::EXP, &l);
    let t = un(kind_sfpu::TANH, x);
    let g = un(kind_sfpu::SIGMOID, x);
    let n = un(kind_sfpu::SIN, x);
    let c = un(kind_sfpu::COS, x);
    let at = un(kind_sfpu::ATAN, x);
    let mut bin = |k: u32, a: &DramTensor, b: &DramTensor| s.eltwise(op(k), a, Some(b)).unwrap();
    let m1 = bin(kind::MUL, &t, &g);
    let m2 = bin(kind::ADD, &n, &c);
    let m3 = bin(kind_sfpu::DIV, &l, x);
    let o1 = bin(kind::ADD, &m1, &m2);
    let o2 = bin(kind::MUL, &m3, &at);
    let o3 = bin(kind::SUB, &r, &e);
    vec![l, o1, o2, o3]
}

/// The trace that fits: `recip(-x) * x`.
fn ops_b<T: tt_device::Transport>(s: &mut Session<T>, x: &DramTensor) -> Vec<DramTensor> {
    let n = s.eltwise(op(kind_sfpu::NEG), x, None).unwrap();
    let r = s.eltwise(op(kind_sfpu::RECIP), &n, None).unwrap();
    vec![s.eltwise(op(kind::MUL), &r, Some(x)).unwrap()]
}

type Ops<T> = fn(&mut Session<T>, &DramTensor) -> Vec<DramTensor>;

fn outputs<T: tt_device::Transport>(s: &mut Session<T>, ys: &[DramTensor]) -> Vec<Vec<u32>> {
    ys.iter().map(|y| bits(&s.download(y).unwrap())).collect()
}

/// What a trace's programs take of unit 0's cache, captured alone in the whole cache.
fn program_bytes<T: tt_device::Transport>(s: &mut Session<T>, ops: Ops<T>) -> u64 {
    let x = s.upload(&values(1, N), 1, N).unwrap();
    s.begin_trace().unwrap();
    let _ = ops(s, &x);
    let id = s.end_trace().unwrap();
    let f = s.trace_footprint(id).unwrap()[0].clone().unwrap();
    assert_eq!(
        f.stream_restores, 0,
        "a trace in the whole cache copies nothing"
    );
    s.release_trace(id).unwrap();
    f.program_bytes
}

/// What a run of [`segmented`] saw: each replay's outputs against the eager ones, in order
/// (segmented, fitting, segmented, per input), the eager ops' again after the last, and the
/// segmented trace's copies and their bytes.
struct Run {
    same: Vec<bool>,
    eager_after: bool,
    copies: u32,
    copy_bytes: u64,
}

/// The cache cut to two thirds of the segmented trace's programs; both traces captured; each
/// input replayed through the segmented one, the fitting one, and the segmented one again.
fn segmented<T: tt_device::Transport>(s: &mut Session<T>) -> Run {
    let (pa, pb) = (program_bytes(s, ops_a), program_bytes(s, ops_b));
    let cache = (2 * pa / 3).next_multiple_of(16);
    assert!(pb < cache, "b's {pb} program bytes fit {cache}");
    eprintln!("a {pa} and b {pb} program bytes in a cache of {cache}");
    s.limit_program_cache(cache).unwrap();
    let seeds = [2u64, 3, 4];
    let mut want = Vec::new();
    for &seed in &seeds {
        let x = s.upload(&values(seed, N), 1, N).unwrap();
        let ya = ops_a(s, &x);
        let yb = ops_b(s, &x);
        want.push((outputs(s, &ya), outputs(s, &yb)));
    }
    let (xa, xb) = (
        s.upload(&values(1, N), 1, N).unwrap(),
        s.upload(&values(1, N), 1, N).unwrap(),
    );
    s.begin_trace().unwrap();
    let ya = ops_a(s, &xa);
    let a = s.end_trace().unwrap();
    s.begin_trace().unwrap();
    let yb = ops_b(s, &xb);
    let b = s.end_trace().unwrap();
    let fa = s.trace_footprint(a).unwrap()[0].clone().unwrap();
    let (calls, stores) = s.probe_trace_calls(a).unwrap()[0].clone().unwrap();
    eprintln!(
        "a: {} CALLs, its program store in {stores} pieces",
        calls.len()
    );
    let fb = s.trace_footprint(b).unwrap()[0].clone().unwrap();
    eprintln!(
        "a: {} programs, {} bytes, {} copies of {} bytes in its stream; b: {} programs, {} copies",
        fa.programs,
        fa.program_bytes,
        fa.stream_restores,
        fa.stream_restore_bytes,
        fb.programs,
        fb.stream_restores
    );
    assert_eq!(fb.stream_restores, 0, "the trace that fits copies nothing");
    let mut same = Vec::new();
    for (i, &seed) in seeds.iter().enumerate() {
        let x = s.upload(&values(seed, N), 1, N).unwrap();
        s.copy_into(&x, &xa).unwrap();
        s.copy_into(&x, &xb).unwrap();
        s.replay(a).unwrap();
        same.push(outputs(s, &ya) == want[i].0);
        s.replay(b).unwrap();
        same.push(outputs(s, &yb) == want[i].1);
        s.replay(a).unwrap();
        same.push(outputs(s, &ya) == want[i].0);
    }
    // The eager ops after the last replay place their programs by the model the replays left.
    let x = s.upload(&values(seeds[0], N), 1, N).unwrap();
    let y = ops_a(s, &x);
    let eager_after = outputs(s, &y) == want[0].0;
    s.release_trace(a).unwrap();
    s.release_trace(b).unwrap();
    Run {
        same,
        eager_after,
        copies: fa.stream_restores,
        copy_bytes: fa.stream_restore_bytes,
    }
}

#[test]
fn a_trace_whose_programs_outgrow_the_cache_replays_as_the_eager_ops() {
    open(|s| {
        assert!(s.program_segments(), "program segments are the default");
        let run = segmented(s);
        assert!(run.copies > 0, "the trace copied no program");
        assert!(
            run.same.iter().all(|&x| x),
            "replays against eager: {:?}",
            run.same
        );
        assert!(run.eager_after, "the eager ops after the replays");
        eprintln!(
            "{} copies of {} bytes a replay; replays against eager: {:?}",
            run.copies, run.copy_bytes, run.same
        );
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn the_host_restores_the_first_segment_with_mover_restores_off() {
    open(|s| {
        s.set_mover_restore(false);
        let run = segmented(s);
        assert!(run.copies > 0, "the trace copied no program");
        assert!(
            run.same.iter().all(|&x| x),
            "replays against eager: {:?}",
            run.same
        );
        assert!(run.eager_after, "the eager ops after the replays");
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn with_segments_off_the_capture_is_refused_as_crowded() {
    open(|s| {
        let pa = program_bytes(s, ops_a);
        s.limit_program_cache((2 * pa / 3).next_multiple_of(16))
            .unwrap();
        s.set_program_segments(false);
        let x = s.upload(&values(1, N), 1, N).unwrap();
        s.begin_trace().unwrap();
        // The op refused is recorded, and the capture's end refuses it all.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ops_a(s, &x)));
        match s.end_trace() {
            Err(TensorError::Trace(TraceError::ProgramsCrowded(why))) => {
                eprintln!("refused: {why}")
            }
            other => panic!("not refused as crowded: {:?}", other.map(|id| id.raw())),
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// The child panics only if the control passes (a panic's exit code); a wrong output or a failed
/// replay ends it normally, and the simulator refusing a wrong program kills it with another
/// code. Either of those is the control failing, as it must.
#[cfg(not(feature = "silicon"))]
#[test]
fn without_the_copies_a_replay_runs_an_earlier_segment_s_programs() {
    let r = open(|s| {
        tt_kernels::session::probe_skip_stream_restore(true);
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| segmented(s)));
        if let Ok(run) = run {
            if run.same.iter().all(|&x| x) {
                panic!("the control passed: {:?}", run.same);
            }
            eprintln!("replays against eager without the copies: {:?}", run.same);
        }
    });
    if let Err(e) = r {
        assert!(!e.contains("panicked"), "the control passed: {e}");
        eprintln!("the simulator refused the wrong programs: {e}");
    }
}

/// The program store and the stream in pieces (`Session::set_trace_piece_bytes`, trace-records.md
/// T-S): each copy's `READ` names its program's piece, each piece of the stream its own `CALL`.
/// The replays are still the eager ops, bit for bit.
#[test]
fn in_pieces_the_trace_still_replays_as_the_eager_ops() {
    open(|s| {
        s.set_trace_piece_bytes(Some(4096));
        let run = segmented(s);
        assert!(run.copies > 0, "the trace copied no program");
        assert!(
            run.same.iter().all(|&x| x),
            "replays against eager: {:?}",
            run.same
        );
        assert!(run.eager_after, "the eager ops after the replays");
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// [`SPREAD`]'s ops on `x`, each its own programs, `filler` words no trace names placed after
/// each one's; the last op's output, or the first refusal.
fn spread<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    kinds: &[u32],
    filler: usize,
) -> Result<DramTensor, TensorError> {
    let mut y = s.eltwise(op(kind_sfpu::ABS), x, None)?;
    for (i, &k) in kinds.iter().enumerate() {
        if filler > 0 {
            s.probe_place_filler(0, 0xf111_0000 + i as u32, filler)?;
        }
        let next = s.eltwise(op(k), &y, None)?;
        s.free(std::mem::replace(&mut y, next))?;
    }
    Ok(y)
}

const SPREAD: [u32; 7] = [
    kind_sfpu::SQRT,
    kind_sfpu::TANH,
    kind_sfpu::SIGMOID,
    kind_sfpu::SIN,
    kind_sfpu::COS,
    kind_sfpu::ATAN,
    kind_sfpu::EXP,
];

/// A capture whose programs lie apart (evictable words between them) with room for the next op's
/// in all but in no one place is refused as scattered, so that it is taken again in cleared
/// caches. Scattered there too, another clear would not pack it: it begins a program segment
/// (`Session::clear_unprotected_programs`), and its replays are the eager ops. The control: without
/// that, it is refused for good, as a Qwen4 chunk was (`1797782485`).
#[test]
fn a_capture_scattered_in_a_cleared_cache_begins_a_segment() {
    use tt_kernels::session::{probe_unrepaired, UNREPAIRED_SCATTERED};
    const FILLER: usize = 128;
    open(|s| {
        let want: Vec<Vec<u32>> = [2u64, 3]
            .iter()
            .map(|&seed| {
                let x = s.upload(&values(seed, N), 1, N).unwrap();
                let y = spread(s, &x, &SPREAD, 0).unwrap();
                bits(&s.download(&y).unwrap())
            })
            .collect();
        // What all but the last op's programs take, and a filler after each.
        let x = s.upload(&values(1, N), 1, N).unwrap();
        let bytes = |s: &mut Session<_>, kinds: &[u32]| {
            s.begin_trace().unwrap();
            spread(s, &x, kinds, 0).unwrap();
            let id = s.end_trace().unwrap();
            let f = s.trace_footprint(id).unwrap()[0].clone().unwrap();
            s.release_trace(id).unwrap();
            f.program_bytes
        };
        let most = bytes(s, &SPREAD[..SPREAD.len() - 1]);
        let all = bytes(s, &SPREAD);
        let room = (4 * FILLER * SPREAD.len()) as u64;
        eprintln!("{most} bytes but for the last op, {all} with it, {room} between them");
        assert!(
            all - most <= room,
            "the last op's programs have no room at all"
        );
        s.limit_program_cache((most + room).next_multiple_of(16))
            .unwrap();
        let capture = |s: &mut Session<_>| {
            s.begin_trace().unwrap();
            let y = spread(s, &x, &SPREAD, FILLER);
            (y, s.end_trace())
        };
        let scattered = |r: &Result<_, TensorError>| {
            matches!(r, Err(TensorError::Trace(TraceError::ProgramsScattered(_))))
        };
        let (_, first) = capture(s);
        assert!(
            scattered(&first),
            "not scattered: {:?}",
            first.map(|id| id.raw())
        );

        probe_unrepaired(UNREPAIRED_SCATTERED);
        s.clear_unprotected_programs().unwrap();
        let (_, again) = capture(s);
        assert!(
            scattered(&again),
            "the control passed: {:?}",
            again.map(|id| id.raw())
        );
        probe_unrepaired(0);

        s.clear_unprotected_programs().unwrap();
        let (y, id) = capture(s);
        let (y, id) = (y.unwrap(), id.unwrap());
        let f = s.trace_footprint(id).unwrap()[0].clone().unwrap();
        assert!(f.stream_restores > 0, "no segment was begun");
        for (seed, want) in [2u64, 3].iter().zip(&want) {
            let new = s.upload(&values(*seed, N), 1, N).unwrap();
            s.copy_into(&new, &x).unwrap();
            for i in 0..2 {
                s.replay(id).unwrap();
                assert_eq!(
                    &bits(&s.download(&y).unwrap()),
                    want,
                    "seed {seed}, replay {i}"
                );
            }
        }
        s.release_trace(id).unwrap();

        // Only for the capture after the clear.
        let (_, next) = capture(s);
        eprintln!(
            "a capture after that one: {}",
            if scattered(&next) {
                "scattered"
            } else {
                "kept"
            }
        );
    })
    .unwrap_or_else(|e| panic!("{e}"));
}
