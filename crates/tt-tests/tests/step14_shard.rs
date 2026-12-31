//! Phase 8 gates, simulator: a matmul sharded across chips is bit-identical to
//! the single-chip one, with operands and results moving between chips over
//! Ethernet only.
//!
//! `bh_x2` has chip 1 adjacent to chip 0; `bh_x4` is a ring, so chip 2 is two
//! links from chip 0 and its data is relayed through chip 1. The link tables are
//! measured (`probe_eth::host_driven_tt_link_l1_write`, `bh_x4_link_map`): ttsim
//! does not model the chip-info exchange the silicon path reads (row 58).

#![cfg(not(feature = "silicon"))]

use std::path::PathBuf;

use tt_device::Device;
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::link::{Link, Mover};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::shard::{Chip, Fabric};
use tt_kernels::tensor::Product;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

const BUDGET: u64 = 4_000_000;

fn at(x: u8, y: u8) -> NocCoord<Noc0> {
    assert!(tt_isa::noc::grid::is_tensix_geometry(x, y));
    NocCoord::new(x, y).unwrap()
}

fn x2_links() -> Vec<(usize, usize, Link)> {
    tt_tests::topology::links(&tt_tests::topology::BH_X2)
}

fn x4_links() -> Vec<(usize, usize, Link)> {
    tt_tests::topology::links(&tt_tests::topology::BH_X4)
}

/// Values in `[-1, 1)` from a fixed seed, with enough mantissa to make TF32
/// truncation and the accumulation order matter.
fn floats(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[track_caller]
fn sharded_equals_single(
    lib: PathBuf,
    chips: usize,
    links: Vec<(usize, usize, Link)>,
    mkn: [usize; 3],
) {
    let r = fork_scope(|| {
        let mut sim = Simulator::open_path(lib).unwrap();
        assert_eq!(usize::from(sim.chip_count()), chips);
        let devs: Vec<_> = sim
            .transports()
            .into_iter()
            .map(|t| Device::open(t).unwrap())
            .collect();
        let chips: Vec<_> = devs
            .into_iter()
            .map(|d| Chip::new(d, at(3, 4), at(6, 7)).unwrap())
            .collect();
        let mut fab = Fabric::new(
            chips,
            &links,
            tt_firmware_images::ROLES,
            tt_firmware_images::ETH_E1,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let [m, k, n] = mkn;
        fab.enable_resident(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap_or_else(|e| panic!("{e}"));
        let (a, b) = (floats(m * k, 11), floats(k * n, 23));
        let how = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
        let first = fab.chips[0].session();
        let (a, b) = (
            first.upload(&a, m, k).unwrap(),
            first.upload(&b, k, n).unwrap(),
        );
        let single = first.matmul_dram(&a, &b, how, BUDGET).unwrap();
        let single = first.download(&single).unwrap();
        let sharded = fab
            .matmul_resident(Product::new(&a, &b, how), BUDGET)
            .unwrap_or_else(|e| panic!("{e}"));
        let sharded = fab.chips[0].session().download(&sharded).unwrap();
        let (s, o) = (bits(&sharded), bits(&single));
        let diff = s.iter().zip(&o).filter(|(x, y)| x != y).count();
        assert_eq!(
            diff,
            0,
            "{diff} of {} elements differ from the single-chip product",
            s.len()
        );
        // Not vacuous: the product is not all zeros, and every chip computed a share of it.
        assert!(single.iter().any(|&v| v != 0.0));
        let done = fab.execution();
        assert_eq!(done.completed_matmuls, vec![1; fab.len()]);
        assert!(done.acknowledged_ethernet_bytes > 0);
    });
    if let Err(e) = r {
        panic!("{e}");
    }
}

#[test]
fn a_small_matmul_sharded_over_two_chips_is_bit_identical() {
    sharded_equals_single(tt_ttsim::x2_lib_path(), 2, x2_links(), [40, 96, 70]);
}

#[test]
fn the_first_mnist_layer_sharded_over_two_chips_is_bit_identical() {
    sharded_equals_single(tt_ttsim::x2_lib_path(), 2, x2_links(), [64, 784, 128]);
}

#[test]
fn a_matmul_sharded_round_a_four_chip_ring_is_bit_identical() {
    // n = 128 is four 32-column tiles: one per chip, so chip 2's share is
    // relayed through chip 1 both ways.
    sharded_equals_single(tt_ttsim::x4_lib_path(), 4, x4_links(), [64, 256, 128]);
}

#[test]
fn the_four_chip_ring_routes_chip_2_through_a_neighbour() {
    let r = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x4_lib_path()).unwrap();
        let chips: Vec<_> = sim
            .transports()
            .into_iter()
            .map(|t| Chip::new(Device::open(t).unwrap(), at(3, 4), at(6, 7)).unwrap())
            .collect();
        let fab = Fabric::new(
            chips,
            &x4_links(),
            tt_firmware_images::ROLES,
            tt_firmware_images::ETH_E1,
        )
        .unwrap();
        assert_eq!(fab.route(1), Some(&[0, 1][..]));
        assert_eq!(fab.route(3), Some(&[0, 3][..]));
        assert_eq!(fab.route(2).map(<[usize]>::len), Some(3));
    });
    if let Err(e) = r {
        panic!("{e}");
    }
}

/// A fabric one of whose sessions does not open parks the E1s of every chip when it is dropped, that
/// chip's too: only the device given to the session reaches them.
#[test]
fn a_fabric_whose_session_does_not_open_parks_its_e1s() {
    use tt_device::tlb::WindowKind;
    // An Ethernet tile: a session computes on none.
    let no_tensix = NocCoord::new(1, 1).unwrap();
    let r = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let link = x2_links()[0].2;
        // How far an E1's loop gets in a while: nowhere once it is parked.
        let beats = |d: &mut Device<LibTtsim<'_>>, end| {
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let before = Mover::state(d, &w, end).unwrap().heartbeat;
            d.tick(100_000);
            before.abs_diff(Mover::state(d, &w, end).unwrap().heartbeat)
        };
        let ends = [link.a, link.b];
        for failing in 0..2 {
            let chips = (sim.transports().into_iter().enumerate())
                .map(|(c, t)| {
                    let compute = if c == failing { no_tensix } else { at(3, 4) };
                    Chip::new(Device::open(t).unwrap(), compute, at(6, 7)).unwrap()
                })
                .collect();
            let mut fabric = Fabric::new(
                chips,
                &x2_links(),
                tt_firmware_images::ROLES,
                tt_firmware_images::ETH_E1,
            )
            .unwrap();
            let (b, nc) = (tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1);
            let opened = fabric.enable_resident(b, nc);
            assert!(opened.is_err(), "chip {failing} computes on no Tensix tile");
            // The control: both E1s run until the fabric goes.
            for (chip, end) in fabric.chips.iter_mut().zip(ends) {
                assert!(beats(chip.device(), end) > 0, "chip {failing} fails");
            }
            drop(fabric);
            for (t, end) in sim.transports().into_iter().zip(ends) {
                let left = beats(&mut Device::open(t).unwrap(), end);
                assert_eq!(left, 0, "{end:?} runs on: chip {failing} failed");
            }
        }
    });
    if let Err(e) = r {
        panic!("{e}");
    }
}
