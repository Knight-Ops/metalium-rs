//! L1 dataflow 1B: what a residency plan's region leaves out, for room, kept below the region in
//! the ops' own room (`Session::set_residency_below`, `tt_kernels::residency::Plan::place_below`).
//!
//! A unit's ops lay their buffers out from the bottom of the arena to their `l1_top`; above that,
//! up to the region, the unit's L1 is idle while the op runs. A tensor whose every reader is on the
//! unit that wrote it (owner-local) can wait there, between its writer and its last reader, where
//! every op it lives across stays below it.
//!
//! The claims, on a session with a fixed region too small for any tensor (both passes keep it, so
//! the planned capture lays its ops out as the plan pass did):
//! - **Bit for bit, through L1.** A chain whose intermediate waits across an op that does not read
//!   it gives the bits of the ops run fresh, its capture and its replays, with tensors kept below
//!   the region, and moves fewer GDDR bytes than the same chain traced plain.
//! - **The negative control:** the plan with a kept tensor moved down into the scratch of the op it
//!   waits across is refused by `Plan::check` (`OverlapsOpScratch`, at its writer, the first op whose
//!   buffers reach it); applied anyway, its capture is
//!   refused by name (`TraceError::Planned`); captured anyway (`probe_below_unguarded`), it gives
//!   other bits than the ops run fresh.

use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_ttsim::fork_scope;

const K: usize = 2048;
/// The region both passes keep: smaller than any tensor's slot, so nothing is kept in it.
const REGION: u64 = 4096;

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

#[cfg(not(feature = "silicon"))]
fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn with_session(f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

fn op(kind: u32) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

/// `y = x + a`, `z = x * gamma`, `z + y`: `y` waits across `z`'s op, which does not read it, and
/// whose buffers lie below it.
fn chain<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    a: &DramTensor,
    gamma: &DramTensor,
) -> DramTensor {
    use tt_kernels::kind;
    let y = s.eltwise(op(kind::ADD), x, Some(a)).unwrap();
    let z = s.eltwise(op(kind::MUL), x, Some(gamma)).unwrap();
    let out = s.eltwise(op(kind::ADD), &z, Some(&y)).unwrap();
    for t in [y, z] {
        s.free(t).unwrap();
    }
    out
}

/// The capture's own result and its replays' over each seed after the first, and the GDDR bytes
/// its ops move.
fn run_trace<T: tt_device::Transport>(
    s: &mut Session<T>,
    id: tt_kernels::trace::TraceId,
    x: &DramTensor,
    out: &DramTensor,
    seeds: &[u64],
) -> (Vec<Vec<u32>>, u64) {
    let mut got = vec![bits(&s.download(out).unwrap())];
    for &seed in &seeds[1..] {
        s.write(x, &values(seed, K)).unwrap();
        s.replay(id).unwrap();
        s.sync().unwrap();
        got.push(bits(&s.download(out).unwrap()));
    }
    let bytes = s
        .trace_ops(id)
        .unwrap()
        .iter()
        .map(|o| o.bytes.read + o.bytes.write)
        .sum();
    (got, bytes)
}

/// A fixed region of [`REGION`] bytes, tensors kept below it.
fn below<T: tt_device::Transport>(s: &mut Session<T>) {
    s.set_trace_arena(false);
    s.set_residency_fixed(true);
    s.set_residency(REGION);
    s.set_residency_below(true);
}

#[test]
fn what_the_region_leaves_out_waits_below_it_bit_for_bit() {
    with_session(|s| {
        s.set_count_trace_bytes(true);
        let seeds = [10u64, 20, 21];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = chain(s, &x, &a, &gamma);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        below(s);
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let plain_out = chain(s, &x, &a, &gamma);
        let plain = s.end_trace().unwrap();
        let applied = s.probe_last_plan().expect("a plan");
        eprintln!(
            "region base {:#x}, below {:?} under {:#x}, floor {:#x}",
            applied.region_base,
            applied.plan.below,
            applied.plan.below_top,
            applied.floor()
        );
        assert!(
            !applied.plan.below.is_empty(),
            "nothing kept below a region too small for any tensor"
        );
        assert_eq!(applied.plan.below_top, applied.region_base);
        applied.plan.check(&applied.graph).unwrap();
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(s.begin_trace_planned().unwrap());
        let planned_out = chain(s, &x, &a, &gamma);
        let planned = s.end_trace().unwrap();
        let (plain_got, plain_bytes) = run_trace(s, plain, &x, &plain_out, &seeds);
        let (got, bytes) = run_trace(s, planned, &x, &planned_out, &seeds);
        eprintln!("GDDR bytes: plain {plain_bytes}, kept below {bytes}");
        assert_eq!(plain_got, fresh, "the plain trace");
        assert_eq!(
            got, fresh,
            "the planned trace, tensors kept below its region"
        );
        assert!(bytes < plain_bytes, "kept below, yet as many GDDR bytes");
        for id in [plain, planned] {
            s.release_trace(id).unwrap();
        }
        for t in [plain_out, planned_out, x, a, gamma] {
            s.free(t).unwrap();
        }
    });
}

#[test]
fn a_tensor_kept_in_an_op_s_scratch_is_refused_and_gives_other_bits() {
    use tt_kernels::residency::{Hazard, Place};
    with_session(|s| {
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let x = s.upload(&values(10, K), 1, K).unwrap();
        let out = chain(s, &x, &a, &gamma);
        let fresh = bits(&s.download(&out).unwrap());
        s.free(out).unwrap();
        below(s);
        // A plan pass, its plan's `y` (written by op 0, read by op 2) moved down to the bottom of
        // the arena, into op 1's buffers; then the planned capture's result, or why it was refused.
        let capture = |s: &mut Session<_>| {
            s.begin_trace_plan_pass().unwrap();
            let plain_out = chain(s, &x, &a, &gamma);
            let plain = s.end_trace().unwrap();
            let mut moved = None;
            assert!(s.probe_mutate_plan(|g, plan| {
                let y = *plan
                    .below
                    .keys()
                    .find(|&&t| g.tensors[t].lifetime() == Some((0, 2)))
                    .expect("y kept below its region");
                let Place::Resident { bytes, .. } = plan.place[y] else {
                    unreachable!()
                };
                let depth = plan.below_top - bytes - tt_isa::l1::DATA.base;
                plan.below.insert(y, depth);
                if let Place::Resident { offset, .. } = &mut plan.place[y] {
                    *offset = depth;
                }
                match plan.check(g) {
                    // Its writer's buffers lie there first, then op 1's.
                    Err(Hazard::OverlapsOpScratch { tensor, op }) => {
                        assert_eq!((tensor, op), (y, 0), "the first op y lives across")
                    }
                    other => panic!("the check took y in op 1's scratch: {other:?}"),
                }
                moved = Some(y);
            }));
            eprintln!("tensor {moved:?} moved to the arena's bottom");
            assert!(s.begin_trace_planned().unwrap());
            let planned_out = chain(s, &x, &a, &gamma);
            let result = s.end_trace().map(|planned| {
                let got = bits(&s.download(&planned_out).unwrap());
                s.release_trace(planned).unwrap();
                got
            });
            s.release_trace(plain).unwrap();
            for t in [plain_out, planned_out] {
                s.free(t).unwrap();
            }
            result
        };
        let why = capture(s).expect_err("y in op 1's scratch").to_string();
        eprintln!("refused: {why}");
        assert!(why.contains("captured op 0"), "{why}");
        // The session runs on, bit for bit.
        let out = chain(s, &x, &a, &gamma);
        assert_eq!(bits(&s.download(&out).unwrap()), fresh, "after the refusal");
        s.free(out).unwrap();
        // Captured anyway, op 1's buffers overwrite y before op 2 reads it.
        s.probe_below_unguarded(true);
        let got = capture(s).expect("unguarded");
        s.probe_below_unguarded(false);
        assert_ne!(
            got, fresh,
            "y overwritten by op 1's buffers changed nothing"
        );
        for t in [x, a, gamma] {
            s.free(t).unwrap();
        }
    });
}
