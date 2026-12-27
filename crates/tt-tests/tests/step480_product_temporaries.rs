//! Step 480: an op that runs out of GDDR gives back what it made for itself.
//!
//! `Session::matmul_dram` makes tensors of its own before its result: operands with their padding repaired, a
//! one-row `A` packed, the result's packed twin. A `DramTensor` frees nothing when it is dropped, so each has to
//! be freed on every way out (`ProductTemps`, `crates/tt-kernels/src/session.rs`). `Session::rms_norm` of a decode row does the same with its
//! packed row and its result's twin.
//!
//! The method: GDDR is filled but for `room` slots a channel, from none up, and the op run at each until it
//! fits. Each `room` refuses a different allocation of the op, whichever comes after what still fits. The
//! claims, at every `room`:
//! - **Refused by name:** `TensorError::OutOfMemory`, nothing else.
//! - **Nothing kept:** with the filler freed, as many bytes are free as before.
//! - **The session goes on:** the first run that fits has the bits of the one run with GDDR empty.
//!
//! The control is the count of refusals with some of the op's tensors already made: were the operands' and the
//! result's the only allocations, there would be nothing to leak and the claims would hold of any code.

use tt_isa::dm::TILE_SLOT;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Pad, TensorError};
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

const UNITS: usize = 4;

#[cfg(not(feature = "silicon"))]
fn with_session(test: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    fork_scope(|| {
        let mut simulator = tt_ttsim::Simulator::open().unwrap();
        let device = tt_device::Device::open(simulator.transport()).unwrap();
        let mut s = Session::open(
            device,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut s);
    })
    .unwrap();
}

#[cfg(feature = "silicon")]
fn with_session(test: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut s);
    })
    .unwrap();
}

/// Small integers by a hash: every sum below is exact in F32.
fn values(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((i.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(40_503)) >> 7 & 3) as f32)
        .collect()
}

/// Free bytes on the fullest channel and on all, with nothing queued.
fn free<T: tt_device::Transport>(s: &mut Session<T>) -> (u64, u64) {
    s.sync().unwrap();
    s.dram_free_bytes_by_channel().unwrap()
}

/// `op` at every room from none until it fits: how many rooms refused it.
fn refused_at_each_room<T: tt_device::Transport>(
    s: &mut Session<T>,
    what: &str,
    op: impl Fn(&mut Session<T>) -> Result<DramTensor, TensorError>,
) -> u64 {
    // The first run also makes what the session keeps for good.
    let y = op(s).unwrap();
    let want = s.download(&y).unwrap();
    s.free(y).unwrap();
    let before = free(s);
    let channels = before.1 / before.0;
    for room in 0..64 {
        let tiles = (before.0 / TILE_SLOT - room) * channels;
        let filler = s.empty(32 * tiles as usize, 32, Elem::F32).unwrap();
        let made = op(s);
        s.free(filler).unwrap();
        match made {
            Ok(y) => {
                let got = s.download(&y).unwrap();
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(g, w)| g.to_bits() == w.to_bits()),
                    "{what}, room {room}: other bits than with GDDR empty"
                );
                s.free(y).unwrap();
                assert_eq!(free(s), before, "{what}, room {room}: it fit");
                return room;
            }
            Err(TensorError::OutOfMemory { .. }) => {
                assert_eq!(
                    free(s),
                    before,
                    "{what}, room {room}: refused, and kept some"
                );
            }
            Err(e) => panic!("{what}, room {room}: {e}"),
        }
    }
    panic!("{what}: 64 slots a channel did not fit it");
}

fn mm<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
) -> Result<DramTensor, TensorError> {
    s.matmul_dram(
        a,
        false,
        b,
        false,
        SrcRoute::Tf32FromFp32,
        Fidelity::HiFi4,
        BUDGET,
    )
}

/// Slots a channel that `tiles` tiles take.
fn slots<T: tt_device::Transport>(s: &mut Session<T>, tiles: usize) -> u64 {
    let (fullest, all) = free(s);
    (tiles as u64).div_ceil(all / fullest)
}

/// One row over a long `K`: `A` packed, and a twin of the one-row result.
#[test]
fn a_one_row_product_that_does_not_fit_keeps_nothing() {
    with_session(|s| {
        let k = 1024;
        let x = s.upload(&values(k, 1), 1, k).unwrap();
        let w = s.upload(&values(k * k, 2), k, k).unwrap();
        let refused = refused_at_each_room(s, "one row", |s| mm(s, &x, &w));
        let result = slots(s, k / 32);
        println!("one row: refused at {refused} rooms, its result {result} slots a channel");
        assert!(
            refused >= result + 2,
            "a packed `A` and a twin beside the result"
        );
    });
}

/// Views that claim nothing of their padding: each repaired in a copy (what the session owns whole
/// it repairs in place).
#[test]
fn a_product_of_dirty_views_that_does_not_fit_keeps_nothing() {
    with_session(|s| {
        let a = s.upload(&values(40 * 40, 3), 40, 40).unwrap();
        let b = s.upload(&values(40 * 40, 4), 40, 40).unwrap();
        let dirty = [&a, &b].map(|t| {
            t.set_pad(Pad::Undefined);
            t.rows_view(0, 40).unwrap()
        });
        let refused = refused_at_each_room(s, "dirty views", |s| mm(s, &dirty[0], &dirty[1]));
        println!("dirty views: refused at {refused} rooms");
        assert!(refused >= 3, "two repaired copies beside the result");
    });
}

/// A decode row's norm: the row packed, and a twin of the result.
#[test]
fn a_norm_that_does_not_fit_keeps_nothing() {
    with_session(|s| {
        let k = 1024;
        let x = s.upload(&values(k, 5), 1, k).unwrap();
        let refused = refused_at_each_room(s, "norm", |s| s.rms_norm(&x, None, 1e-5));
        let result = slots(s, k / 32);
        println!("norm: refused at {refused} rooms, its result {result} slots a channel");
        assert!(
            refused >= result + 2,
            "a packed row and a twin beside the result"
        );
    });
}
