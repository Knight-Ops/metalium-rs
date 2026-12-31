//! Tiles moved to host memory and back as they lie (`Session::slots_to_host`, `slots_from_host`): what a
//! past conversation is kept as in the host's memory (`tt_models::saved`).
//!
//! The claims, on four units:
//! - **What comes to the host is what GDDR holds**: every slot of FP32 and BF16 tensors, of views that
//!   begin on another channel than their tensor, and of several groups in one trip, is byte for byte
//!   what the BAR reads there.
//! - **What goes back is what came**, into tensors that lie elsewhere, and only there: the rows of the
//!   target around a view keep their bytes.
//! - A group of other sizes is refused, and so is a capture.

use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::Placement;
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

fn with_tiles(count: usize, test: impl FnOnce(&mut Session<Transport<'_>>)) {
    fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut simulator = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let device = tt_device::Device::open(simulator.transport()).unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut session = Session::open(
            device,
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut session = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut session);
    })
    .unwrap();
}

/// Distinct bits for each datum, whole FP32 words.
fn words(seed: u32, n: usize) -> Vec<f32> {
    let bits = (0..n as u32).map(|i| 0x3f00_0000 | (seed << 18) | i);
    bits.map(f32::from_bits).collect()
}

fn halves(seed: u16, n: usize) -> Vec<u16> {
    (0..n)
        .map(|i| 0x3c00 ^ (i as u16).wrapping_mul(7).wrapping_add(seed))
        .collect()
}

#[test]
fn tiles_go_to_the_host_and_back_as_they_lie() {
    with_tiles(4, |s| {
        // 40 tile rows of 5 tiles: a row's first tile is on another channel than the last row's, and
        // 200 tiles are more than a unit's two batches of 64 would hold of the first alone.
        let (rows, cols) = (40 * 32, 5 * 32);
        let n = rows * cols;
        let wide = [1, 2].map(|k| s.upload(&words(k, n), rows, cols).unwrap());
        // A tensor between them, so that the second lies at another offset.
        let _between = s.upload(&words(9, 32 * 32), 32, 32).unwrap();
        let narrow = [3, 4].map(|k| s.upload_bf16(&halves(k, n), rows, cols).unwrap());
        let view = |t: usize, at: usize, rows: usize| -> [Placement; 2] {
            [
                wide[t].rows_view(at, rows).unwrap().placement.clone(),
                narrow[t].rows_view(at, rows).unwrap().placement().clone(),
            ]
        };
        let raw = |s: &mut Session<Transport<'_>>, of: &[Placement]| -> Vec<u8> {
            let slots = of.iter().flat_map(|p| (0..p.tiles()).map(|t| p.slot(t)));
            slots.flat_map(|slot| s.probe_dram(slot).unwrap()).collect()
        };
        // Two groups of both formats, the second from another row.
        let from = [view(0, 0, 37 * 32).to_vec(), view(0, 3 * 32, 64).to_vec()];
        let got = s.slots_to_host(&from).unwrap();
        for (g, (got, of)) in got.iter().zip(&from).enumerate() {
            assert!(*got == raw(s, of), "group {g} is what GDDR holds");
        }
        assert_ne!(got[1][..], got[0][..got[1].len()], "views from two rows");

        // Into the others' rows, from another tile row on: other channels than they came from.
        let to = [view(1, 32, 37 * 32).to_vec(), view(1, 38 * 32, 64).to_vec()];
        let around = view(1, 0, 32);
        let before = raw(s, &around);
        let bytes: Vec<&[u8]> = got.iter().map(|b| &b[..]).collect();
        s.slots_from_host(&to, &bytes).unwrap();
        s.sync().unwrap();
        for (g, (got, of)) in got.iter().zip(&to).enumerate() {
            assert!(*got == raw(s, of), "group {g} is back as it came");
        }
        assert!(raw(s, &around) == before, "the row before is as it was");
        // As values: the second tensor's rows from 32 on are the first's from 0 on.
        let values = |v: Vec<f32>| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        let there = values(s.download(&wide[1]).unwrap());
        let first = values(words(1, n));
        assert!(there[32 * cols..][..37 * 32 * cols] == first[..37 * 32 * cols]);
        let there = s.download_bf16(&narrow[1]).unwrap();
        assert!(there[32 * cols..][..37 * 32 * cols] == halves(3, n)[..37 * 32 * cols]);

        let short = s.slots_from_host(&to, &[bytes[0], &bytes[1][64..]]);
        assert!(short.is_err(), "slots of other sizes");
        s.begin_trace().unwrap();
        assert!(s.slots_to_host(&from).is_err(), "in a capture");
        assert!(s.end_trace().is_err(), "which then holds nothing");
    });
}

/// What a trip costs, a card's 1 GiB of BF16 tiles each way: not a pass or a failure of its own.
#[cfg(feature = "silicon")]
#[test]
fn what_tiles_to_the_host_and_back_cost() {
    fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::All,
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        // 32 groups of 16 tensors of 1,024 rows of 1,024: 32 MiB of datums a group.
        let bits = halves(1, 1024 * 1024);
        let groups: Vec<Vec<Placement>> = (0..32)
            .map(|_| {
                let of = (0..16).map(|_| s.upload_bf16(&bits, 1024, 1024).unwrap());
                of.map(|t| t.placement().clone()).collect()
            })
            .collect();
        s.sync().unwrap();
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let got = s.slots_to_host(&groups).unwrap();
            let to = t.elapsed().as_secs_f64();
            let bytes: Vec<&[u8]> = got.iter().map(|b| &b[..]).collect();
            let t = std::time::Instant::now();
            s.slots_from_host(&groups, &bytes).unwrap();
            s.sync().unwrap();
            let back = t.elapsed().as_secs_f64();
            let gb = bytes.iter().map(|b| b.len()).sum::<usize>() as f64 / 1e9;
            println!(
                "MEASURE host slots: {gb:.2} GB to the host at {:.1} GB/s, back at {:.1} GB/s",
                gb / to,
                gb / back
            );
        }
    })
    .unwrap();
}
