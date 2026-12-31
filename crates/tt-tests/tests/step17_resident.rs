//! Phase 9 gate: resident role firmware computes what reset-per-run does.
//!
//! `reset_product::matmul_reset_per_run` resets the tile and loads three images
//! before every chunk. `Session::matmul` resets
//! once, when the session opens, and leaves the images running
//! (`runtime::Resident`, `mailbox::GENERATION`). The claim is that nothing a
//! kernel reads is inherited from the one before, so the two are bit-identical:
//! across shapes, with a different kind of kernel in between, and after a
//! kernel that fails. Random floats in `[-1, 1)`, not small integers, so the
//! comparison sees every rounding.

use tt_device::Transport;
use tt_kernels::matmul::{Fidelity, HostProduct, SrcRoute};
use tt_kernels::runtime::{Kernel, Schedule};
use tt_kernels::session::{Session, TileChoice};
use tt_tests::backend::GATE_TILE;
use tt_tests::harness::BUDGET;
use tt_tests::reset_product::matmul_reset_per_run;
use tt_ttsim::fork_scope;

fn floats(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[cfg(not(feature = "silicon"))]
fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Exactly(GATE_TILE.0, GATE_TILE.1),
            |_, _| Ok(None),
        )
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
            TileChoice::Exactly(GATE_TILE.0, GATE_TILE.1),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

const ROUTE: SrcRoute = SrcRoute::Tf32FromFp32;

/// The reference: reset before every chunk.
fn reference<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &[f32],
    b: &[f32],
    mkn: [usize; 3],
    fid: Fidelity,
) -> Vec<f32> {
    let tile = s.tile();
    let images = *s.images();
    let how = (ROUTE, fid).into();
    let product = HostProduct { a, b, mkn, how };
    let c = matmul_reset_per_run(s.device(), tile, &images, product, BUDGET)
        .unwrap_or_else(|e| panic!("{e}"));
    // That leaves every core held; bring the resident roles back.
    s.prepare().unwrap_or_else(|e| panic!("{e}"));
    c
}

fn assert_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}: element {i}: {g} vs {w}");
    }
}

/// MNIST's shapes, forward and backward, one after another on the resident
/// roles, against the reset-per-chunk path.
#[test]
fn resident_matmuls_are_bit_identical_to_reset_per_run() {
    with_session(|s| {
        let shapes = [
            ([64, 784, 128], Fidelity::HiFi4),
            ([64, 128, 10], Fidelity::HiFi4),
            ([128, 64, 10], Fidelity::Lo),
            ([64, 10, 128], Fidelity::HiFi2),
        ];
        let mut want = Vec::new();
        for (i, &(mkn, fid)) in shapes.iter().enumerate() {
            let [m, k, n] = mkn;
            let (a, b) = (floats(i as u64, m * k), floats(100 + i as u64, k * n));
            want.push((a.clone(), b.clone(), reference(s, &a, &b, mkn, fid)));
        }
        // Twice round, so every shape also follows a different one.
        for round in 0..2 {
            for (i, &(mkn, fid)) in shapes.iter().enumerate() {
                let (a, b, c) = &want[i];
                let before = s.device().traffic();
                let got = s
                    .matmul(a, b, mkn, ROUTE, fid, BUDGET)
                    .unwrap_or_else(|e| panic!("{e}"));
                let t = s.device().traffic() - before;
                assert_bits(&got, c, &format!("round {round}, {mkn:?} {fid:?}"));
                println!(
                    "MEASURE resident {mkn:?} {fid:?}: {} B written, {} B read",
                    t.bytes_written, t.bytes_read
                );
            }
        }
    });
}

/// A kernel of another kind -- the whole per-thread state reset, in order --
/// between two matmuls changes neither.
#[test]
fn a_different_kernel_in_between_changes_nothing() {
    with_session(|s| {
        let mkn = [64, 96, 64];
        let (a, b) = (floats(7, 64 * 96), floats(8, 96 * 64));
        let want = reference(s, &a, &b, mkn, Fidelity::HiFi4);
        let first = s
            .matmul(&a, &b, mkn, ROUTE, Fidelity::HiFi4, BUDGET)
            .unwrap();
        let reset = tt_kernels::datapath::thread_state_reset();
        let k = Kernel {
            dump_rows: 0,
            ..Kernel::new([&reset, &reset, &reset], Schedule::InOrder)
        };
        // Not on ttsim, which refuses parts of the reset program (rows 36, 49).
        if !s.device().transport().is_simulated() {
            s.run(&k, BUDGET).unwrap_or_else(|e| panic!("{e}"));
        }
        let second = s
            .matmul(&a, &b, mkn, ROUTE, Fidelity::HiFi4, BUDGET)
            .unwrap();
        assert_bits(&first, &want, "before");
        assert_bits(&second, &want, "after");
    });
}

/// A kernel that never finishes -- math waits on a semaphore nothing posts --
/// fails as an error, and (on silicon) the session recovers and computes
/// correctly after.
#[test]
fn a_failed_kernel_leaves_the_session_usable() {
    with_session(|s| {
        let mkn = [32, 64, 32];
        let (a, b) = (floats(9, 32 * 64), floats(10, 64 * 32));
        let want = reference(s, &a, &b, mkn, Fidelity::HiFi4);
        // Any semaphore will do: math waits on one that starts at zero and
        // that nothing posts.
        let never = tt_isa::sync::Semaphore::new(0).unwrap();
        let stuck = tt_isa::sync::take(never, tt_isa::backend::Before::EVERYTHING).to_vec();
        let nothing: Vec<tt_isa::isa::Instruction> = Vec::new();
        let sems = [(never, 0, 1)];
        let k = Kernel {
            dump_rows: 0,
            ..Kernel::new([&nothing, &stuck, &nothing], Schedule::Concurrent(&sems))
        };
        assert!(s.run(&k, 50_000).is_err(), "the stuck kernel must fail");
        // Recovery is the backend pulse (`session::reset_tile`), which ttsim
        // refuses (divergence row 16): there, T1's `SEMWAIT` outlives the
        // reload and nothing can clear it. Silicon only.
        if s.device().transport().is_simulated() {
            return;
        }
        s.prepare().unwrap_or_else(|e| panic!("recovery: {e}"));
        let got = s
            .matmul(&a, &b, mkn, ROUTE, Fidelity::HiFi4, BUDGET)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_bits(&got, &want, "after recovery");
    });
}

/// Tiles enough that the unpack role's tile loop is a block repeat longer than the setup run's
/// whole program.
const LOOPED_TILES: usize = 16;

/// The block repeats of a kernel's roles are theirs alone: the setup run ahead of them, which starts
/// their semaphores on the unpack role's thread, runs its own program once. One kernel, its images
/// loaded for it ([`runtime::run`]) and on the resident roles, gives one answer.
#[test]
fn a_looped_unpack_role_runs_behind_its_setup() {
    use tt_isa::dm::{TILE_DATA, TILE_SLOT};
    use tt_kernels::runtime;
    use tt_kernels::sfpu::{kernel, ops};
    with_session(|s| {
        let layout = kernel::plan_layout(LOOPED_TILES, kernel::Operands::Unary).unwrap();
        let (_, neg) = ops::code_for(ops::kind_sfpu::NEG, [0.0; 2], ops::Broadcast::None).unwrap();
        let (roles, loops) = kernel::roles_code(&layout, kernel::Operands::Unary, &neg);
        let reach = loops[0].iter().map(|l| l.start + l.len).max();
        assert!(
            reach.is_some_and(|r| r as usize > layout.init.len()),
            "control: the unpack role has no repeat past the setup's {} words: {:?}",
            layout.init.len(),
            loops[0]
        );
        let input: Vec<u8> = (floats(17, LOOPED_TILES * 1024).iter())
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let bytes = 4096usize;
        let at = |tiles: u32, n: usize| u64::from(tiles) + n as u64 * TILE_SLOT + TILE_DATA;
        let stage: Vec<(u64, &[u8])> = (input.chunks_exact(bytes).enumerate())
            .map(|(n, t)| (at(layout.a_at, n), t))
            .collect();
        let read_back: Vec<_> = (0..LOOPED_TILES)
            .map(|n| (at(layout.out_at, n), bytes))
            .collect();
        let k = Kernel {
            stage: &stage,
            read_back: &read_back,
            loops: [&loops[0], &loops[1], &loops[2]],
            ..Kernel::new(
                [&roles[0], &roles[1], &roles[2]],
                Schedule::Concurrent(&layout.init),
            )
        };
        let (tile, images) = (s.tile(), *s.images());
        let resident = s.run(&k, BUDGET).unwrap_or_else(|e| panic!("{e}"));
        let loaded =
            runtime::run(s.device(), tile, &images, &k, BUDGET).unwrap_or_else(|e| panic!("{e}"));
        let out: Vec<u8> = loaded.l1.concat();
        let negated = input
            .chunks_exact(4)
            .flat_map(|x| [x[0], x[1], x[2], x[3] ^ 0x80]);
        assert!(out.iter().copied().eq(negated), "not the inputs, negated");
        assert!(loaded.l1 == resident.l1, "the two paths' tiles differ");
        // `run` leaves every core held; the session's roles are to be started again.
        s.prepare().unwrap_or_else(|e| panic!("{e}"));
    });
}
