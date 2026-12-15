//! Split barriers (`Session::set_split_barriers`, `dm::SPLIT_BARRIERS`, on by default since 2026-12-09;
//! `docs/plans/inkling-loop.md`, P0 per-entry barrier and control): RISCV B arrives at a barrier at
//! once and waits for it only before the first later entry that is not its own control
//! (`dm::split_early`: a pair's start, its reader chunk's fetch and patch, the roles' pokes and
//! launch), so the next op's start runs under the barrier's release; unit 0 checks its counter
//! between those entries and releases as soon as every unit has arrived.
//!
//! The claims, on eight units:
//! - **Order.** The case that needs a barrier (`step208`'s: a slow op on unit 0 alone, then an op
//!   on every unit that reads its output) gives the host's products exactly, every round, eager
//!   and in a replayed trace, with split barriers on.
//! - **Entries run under the barrier.** With split barriers on, a replay runs entries between its
//!   units' arrivals and waits (`dm::SPLIT_EARLY` grows); off, none.
//! - **Bit for bit with it off.** Toy traced steps -- a residual stream and a product into the
//!   residual add, planned for L1 residency (resident tensors read and written across units), and
//!   the same steps unplanned -- are captured once and replayed with split barriers off and on:
//!   the same bits, which are the ops run fresh.
//! - **The wait is what orders the units** (negative control, ttsim): split barriers on with the
//!   release forged early (unit 0 releases nothing and every other unit's word is far past any
//!   target), the reader reads the slow op's output before it is written, in some round.
//!
//! No new entry: split barriers are a mailbox word read at each list's start, so there is no
//! hand-made entry to refuse.

use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

const UNITS: usize = 8;

#[cfg(not(feature = "silicon"))]
fn with_tiles(test: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut session = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut session);
    })
    .unwrap();
}

#[cfg(feature = "silicon")]
fn with_tiles(test: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    fork_scope(|| {
        let mut session = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut session);
    })
    .unwrap();
}

/// 0 or 1 by a hash: every product and sum below is an integer under 2^15, exact.
fn ones(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((i.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(40_503)) >> 7 & 1) as f32)
        .collect()
}

fn host_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += a[i * k + kk] as f64 * b[kk * n + j] as f64;
            }
            c[i * n + j] = acc as f32;
        }
    }
    c
}

fn mm<T: tt_device::Transport>(s: &mut Session<T>, a: &DramTensor, b: &DramTensor) -> DramTensor {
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
}

/// The slow op (one output tile: one job, on unit 0) then the reader (eight output tiles, a job on
/// each unit, each reading the slow op's whole output as its `B`).
const SLOW: (usize, usize, usize) = (32, 1024, 32);
const READER: (usize, usize) = (256, 32);
/// The negative control's slow op's `K`: slow enough on ttsim for the readers to overtake it.
const SLOW_K: usize = 8192;

fn same(got: &[f32], want: &[f32]) -> bool {
    got.iter()
        .map(|v| v.to_bits())
        .eq(want.iter().map(|v| v.to_bits()))
}

/// One round on fresh operands, the slow op's `K` at `k1`: whether the reader gave the host's
/// products.
fn round<T: tt_device::Transport>(s: &mut Session<T>, seed: usize, k1: usize) -> bool {
    let ((m1, _, n1), (m2, k2)) = (SLOW, READER);
    let (a1, b1, a2) = (
        ones(m1 * k1, 10 + seed),
        ones(k1 * n1, 20 + seed),
        ones(m2 * k2, 30 + seed),
    );
    let x = s.upload(&a1, m1, k1).unwrap();
    let w = s.upload(&b1, k1, n1).unwrap();
    let z = s.upload(&a2, m2, k2).unwrap();
    s.sync().unwrap();
    let slow = mm(s, &x, &w);
    let out = mm(s, &z, &slow);
    let want = host_matmul(&a2, &host_matmul(&a1, &b1, m1, k1, n1), m2, k2, n1);
    let got = s.download(&out).unwrap();
    for t in [x, w, z, slow, out] {
        s.free(t).unwrap();
    }
    same(&got, &want)
}

/// The units' `dm::SPLIT_EARLY` counts summed (wrapping).
fn early<T: tt_device::Transport>(s: &mut Session<T>) -> u32 {
    s.split_early_counts()
        .unwrap()
        .into_iter()
        .flatten()
        .fold(0, u32::wrapping_add)
}

/// Claim one, eager: every round, at both slow ops' `K`.
#[test]
fn split_barriers_order_the_units_eagerly() {
    with_tiles(|s| {
        s.set_split_barriers(true).unwrap();
        for seed in 0..4 {
            let k1 = if seed % 2 == 1 { SLOW_K } else { SLOW.1 };
            assert!(
                round(s, seed, k1),
                "round {seed}: the reader saw another output"
            );
        }
    });
}

/// Claims one and two in a trace: the pair captured, replayed over fresh operands written in, with
/// split barriers off (no entry under a barrier) and on (entries under them), each replay the
/// host's products.
#[test]
fn a_replayed_trace_s_split_barriers_order_the_units() {
    with_tiles(|s| {
        let ((m1, k1, n1), (m2, k2)) = (SLOW, READER);
        let x = s.upload(&ones(m1 * k1, 10), m1, k1).unwrap();
        let w = s.upload(&ones(k1 * n1, 20), k1, n1).unwrap();
        let z = s.upload(&ones(m2 * k2, 30), m2, k2).unwrap();
        s.sync().unwrap();
        s.begin_trace().unwrap();
        let slow = mm(s, &x, &w);
        let out = mm(s, &z, &slow);
        let id = s.end_trace().unwrap();
        for split in [false, true] {
            s.set_split_barriers(split).unwrap();
            let before = early(s);
            for seed in 1..4 {
                let (a1, b1, a2) = (
                    ones(m1 * k1, 10 + seed),
                    ones(k1 * n1, 20 + seed),
                    ones(m2 * k2, 30 + seed),
                );
                s.write(&x, &a1).unwrap();
                s.write(&w, &b1).unwrap();
                s.write(&z, &a2).unwrap();
                s.replay(id).unwrap();
                let want = host_matmul(&a2, &host_matmul(&a1, &b1, m1, k1, n1), m2, k2, n1);
                let got = s.download(&out).unwrap();
                assert!(
                    same(&got, &want),
                    "split {split}, replay {seed}: the reader saw another output"
                );
            }
            let ran = early(s).wrapping_sub(before);
            eprintln!("split {split}: {ran} entries ran under a barrier");
            match split {
                false => assert_eq!(ran, 0, "no entry runs under a barrier with it off"),
                true => assert!(ran > 0, "no entry ran under a barrier"),
            }
        }
        s.release_trace(id).unwrap();
        for t in [x, w, z, slow, out] {
            s.free(t).unwrap();
        }
    });
}

const K: usize = 2048;
const EPS: f32 = 1e-5;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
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

/// A toy decode step on one row: two layers of `y = x + a`, its RMS norm times `gamma`, the
/// product with `w`, plus `y` (a residual stream, a product and the residual add after it).
/// Frees what it made but the result.
fn toy_step<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    a: &DramTensor,
    gamma: &DramTensor,
    w: &DramTensor,
) -> DramTensor {
    use tt_kernels::kind;
    let mut h = s.eltwise(op(kind::ADD), x, Some(a)).unwrap();
    for _ in 0..2 {
        let n = s.rms_norm(&h, None, EPS).unwrap();
        let g = s.eltwise(op(kind::MUL), &n, Some(gamma)).unwrap();
        let p = mm(s, &g, w);
        let next = s.eltwise(op(kind::ADD), &p, Some(&h)).unwrap();
        for t in [n, g, p, std::mem::replace(&mut h, next)] {
            s.free(t).unwrap();
        }
    }
    h
}

/// Replays of `id` over each seed, `out` downloaded after each.
fn replays<T: tt_device::Transport>(
    s: &mut Session<T>,
    id: tt_kernels::trace::TraceId,
    x: &DramTensor,
    out: &DramTensor,
    seeds: &[u64],
) -> Vec<Vec<u32>> {
    seeds
        .iter()
        .map(|&seed| {
            s.write(x, &values(seed, K)).unwrap();
            s.replay(id).unwrap();
            s.sync().unwrap();
            bits(&s.download(out).unwrap())
        })
        .collect()
}

/// Claim three: the toy step's plain and planned traces, each captured once, replay the same bits
/// with split barriers off and on, the bits of the step run fresh; on, entries ran under barriers.
#[test]
fn toy_traced_steps_are_bit_for_bit_with_split_barriers() {
    with_tiles(|s| {
        let seeds = [70u64, 71, 72];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let w = s.upload(&values(4, K * K), K, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = toy_step(s, &x, &a, &gamma, &w);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        // The plain capture (which plans), then the planned one.
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let plain_out = toy_step(s, &x, &a, &gamma, &w);
        let plain = s.end_trace().unwrap();
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(
            s.begin_trace_planned().unwrap(),
            "a plan with something resident"
        );
        let planned_out = toy_step(s, &x, &a, &gamma, &w);
        let planned = s.end_trace().unwrap();
        for (what, id, out) in [
            ("plain", plain, &plain_out),
            ("planned", planned, &planned_out),
        ] {
            s.set_split_barriers(false).unwrap();
            let off = replays(s, id, &x, out, &seeds);
            assert_eq!(off, fresh, "the {what} trace, split barriers off");
            s.set_split_barriers(true).unwrap();
            let before = early(s);
            let on = replays(s, id, &x, out, &seeds);
            let ran = early(s).wrapping_sub(before);
            eprintln!("{what}: {ran} entries ran under a barrier");
            assert!(ran > 0, "the {what} trace ran no entry under a barrier");
            assert_eq!(on, off, "the {what} trace, split barriers on against off");
            // And off again after on: nothing it left behind changes a replay.
            s.set_split_barriers(false).unwrap();
            assert_eq!(
                replays(s, id, &x, out, &seeds[..1]),
                off[..1],
                "the {what} trace, off again"
            );
        }
        for id in [plain, planned] {
            s.release_trace(id).unwrap();
        }
        for t in [plain_out, planned_out, x, a, gamma, w] {
            s.free(t).unwrap();
        }
    });
}

/// Claim four, the negative control: split barriers on, the release forged early. ttsim only, as
/// `step208`'s: on card 0 the host queues the reader more slowly than unit 0 finishes.
#[test]
#[cfg_attr(feature = "silicon", ignore)]
fn with_the_release_forged_early_the_reader_runs_ahead() {
    with_tiles(|s| {
        s.set_split_barriers(true).unwrap();
        assert!(round(s, 0, SLOW.1), "the case holds before the control");
        s.break_barrier_release().unwrap();
        let wrong = (1..9).filter(|&seed| !round(s, seed, SLOW_K)).count();
        assert!(
            wrong > 0,
            "with the release forged, every reader still saw the slow op's output"
        );
    });
}
