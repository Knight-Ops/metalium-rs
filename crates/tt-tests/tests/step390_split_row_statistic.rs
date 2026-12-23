//! RMSNorm's statistic over rows wider than one job takes (`sfpu::norm::splits`,
//! `tensor::row_statistic_parts` and `row_statistic_of_parts`): each 16 tiles of a tile row summed
//! by a job of its own, then the parts. Muse Glimmer 1.5's 6,656 columns are 208 tiles; one job
//! takes 128.
//!
//! - `Session::rms` of such rows is bit for bit its programs run by the interpreter
//!   (`sfpu::norm::reference_split`), at one tile row's rows (2, 8, 32) and at a ragged two (37).
//!   That those programs give the statistic within a derived bound is
//!   `sfpu::norm`'s own test.
//! - One such row, read packed, is bit for bit the unsplit programs (`sfpu::norm::reference`).
//! - Negative control: one datum of the last part moved changes its row's bits and no other's.

use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::norm::{reference, reference_split, Statistic};
use tt_ttsim::fork_scope;

const COLS: usize = 6656;
const EPS: f32 = 1e-5;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            match i % 61 {
                3 => -0.0,
                13 => f32::from_bits(0x0000_0042),
                29 => 3.0e3,
                _ => ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0,
            }
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn check<T: tt_device::Transport>(s: &mut Session<T>) {
    let stat = Statistic::Rms { eps: EPS };
    let mut run = |x: &[f32], rows: usize| {
        let a = s.upload(x, rows, COLS).unwrap();
        let y = s.rms(&a, EPS).unwrap();
        let got = bits(&s.download(&y).unwrap());
        s.free(y).unwrap();
        s.free(a).unwrap();
        got
    };
    for rows in [2, 8, 32, 37] {
        let mut x = values(rows as u64, rows * COLS);
        let got = run(&x, rows);
        assert_eq!(
            got,
            bits(&reference_split(&x, rows, COLS, stat)),
            "{rows} rows"
        );
        x[2 * COLS - 1] = 900.0;
        let moved = run(&x, rows);
        let differ: Vec<usize> = (0..rows).filter(|&r| moved[r] != got[r]).collect();
        assert_eq!(differ, [1], "{rows} rows, a datum of row 1 moved");
    }
    let x = values(1, COLS);
    assert_eq!(
        run(&x, 1),
        bits(&reference(&x, 1, COLS, EPS)),
        "one row, packed"
    );
}

#[cfg(not(feature = "silicon"))]
#[test]
fn a_wide_row_s_statistic_is_its_programs_bit_for_bit() {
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
        check(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
#[test]
fn a_wide_row_s_statistic_is_its_programs_bit_for_bit() {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::All,
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        check(&mut s);
    }) {
        panic!("{e}");
    }
}
