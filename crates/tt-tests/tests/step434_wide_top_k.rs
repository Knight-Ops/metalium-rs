//! The ids of each row's `k` largest scores, `k` up to 2,047, over rows of any length
//! (`Session::wide_top_k_ids`, `tt_kernels::wide_top_k`): what a sparse attention reads of a long
//! cache.
//!
//! The claims, on one unit and on several:
//! - each row's ids are one stable sort's first `k`, ascending (`choose_ids::reference`): scores of
//!   both signs, ties across the cut and across segments, both zeros, infinities, NaNs;
//! - over one level, two and three, with a last segment shorter than the rest;
//! - each row by its own limit: all its columns, a segment's edge, fewer than `k`, none; the places
//!   past a short row's ids hold the fill;
//! - through Burn (`burn_tt::wide_top_k_ids`) eagerly and fused, scores and limits computed on the
//!   card.
//!
//! Negative control: the same rows, each by its neighbour's limit, give other ids.

use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::choose_ids::{reference, SEGMENT};
use tt_kernels::tensor::{DramTensor, Elem};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

#[cfg(not(feature = "silicon"))]
fn open(tiles: TileChoice, f: impl FnOnce(&mut Session<Transport<'_>>)) {
    fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, tiles, |_, _| Ok(None)).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .unwrap();
}

#[cfg(feature = "silicon")]
fn open(tiles: TileChoice, f: impl FnOnce(&mut Session<Transport<'_>>)) {
    fork_scope(|| {
        let index = tt_tests::backend::device_index();
        let mut s = Session::open_card(index, tt_firmware_images::ROLES, tiles).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .unwrap();
}

const FILL: u32 = 9;

fn scores(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 22) as f32 - 2.0
        })
        .collect()
}

/// Rows of `n` scores with their limits, `k` kept.
fn cases(n: usize, k: usize) -> Vec<(&'static str, Vec<f32>, usize)> {
    let few = scores(5, n).iter().map(|x| (x * 8.0).floor()).collect();
    let mut extremes = scores(11, n);
    for (i, x) in [
        (0, -0.0),
        (1, 0.0),
        (n / 5, f32::NEG_INFINITY),
        (n / 3, f32::INFINITY),
        (n / 2, f32::NAN),
        (n - 1, -f32::NAN),
        (n - 2, -f32::from_bits(1)),
    ] {
        extremes[i] = x;
    }
    let edge = SEGMENT.min(n - 1);
    vec![
        ("distinct", scores(1, n), n),
        ("ties across the cut", few, n - 3),
        ("extremes", extremes, n),
        ("all equal", vec![-1.5; n], n),
        ("a segment's edge", scores(7, n), edge),
        ("fewer than are kept", scores(9, n), k.min(n) - 1),
        ("none", scores(13, n), 0),
    ]
}

/// Each row's ids and its fill, as `reference` has them.
fn want(rows: &[(&'static str, Vec<f32>, usize)], limits: &[usize], k: usize) -> Vec<Vec<u32>> {
    rows.iter()
        .zip(limits)
        .map(|((_, row, _), &limit)| {
            let mut ids = reference(row, limit, k);
            ids.resize(k, FILL);
            ids
        })
        .collect()
}

fn check(tiles: TileChoice, n: usize, k: usize) {
    open(tiles, |s| {
        let rows = cases(n, k);
        let flat: Vec<f32> = rows.iter().flat_map(|r| r.1.clone()).collect();
        let own: Vec<usize> = rows.iter().map(|r| r.2).collect();
        let mut other = own.clone();
        other.rotate_left(1);
        let x = s.upload(&flat, rows.len(), n).unwrap();
        let mut run = |limits: &[usize]| {
            let bits: Vec<u32> = limits.iter().map(|&l| l as u32).collect();
            let l = s.upload_bits(&bits, rows.len(), 1, Elem::I32).unwrap();
            let out = s.wide_top_k_ids(&x, &l, k, FILL).unwrap();
            assert_eq!((out.rows, out.cols, out.elem), (rows.len(), k, Elem::I32));
            let got = s.download_bits(&out).unwrap();
            for t in [l, out] {
                s.free(t).unwrap();
            }
            got.chunks(k).map(<[u32]>::to_vec).collect::<Vec<_>>()
        };
        let got = run(&own);
        let expected = want(&rows, &own, k);
        for (r, (what, ..)) in rows.iter().enumerate() {
            let at = (0..k).find(|&q| got[r][q] != expected[r][q]);
            let at = at.map(|q| (q, got[r][q], expected[r][q]));
            assert_eq!(at, None, "{n} columns, {k} kept, row {r}: {what}");
        }
        let shifted = run(&other);
        assert_ne!(shifted, expected, "the control");
        assert_eq!(shifted, want(&rows, &other, k));
        s.free(x).unwrap();
    });
}

#[test]
fn one_level_is_a_sort_on_one_unit() {
    check(TileChoice::First, 2176, 512);
}

#[test]
fn a_short_choice_and_one_longer_than_its_row() {
    check(TileChoice::Count(4), 64, 5);
    check(TileChoice::Count(4), 96, 512);
}

#[test]
fn two_levels_are_a_sort_on_one_unit() {
    check(TileChoice::First, SEGMENT + 96, 512);
}

#[test]
fn two_levels_are_a_sort_on_four_units() {
    check(TileChoice::Count(4), 2 * SEGMENT + 1056, 100);
}

/// A fan-in of three: four segments, two, one.
#[test]
fn three_levels_are_a_sort_on_four_units() {
    check(TileChoice::Count(4), 3 * SEGMENT + 32, 2047);
}

/// Through Burn, eagerly and in `Tt`'s fusion stream; what it does not take is the caller's.
#[test]
fn burn_s_op_is_the_same_ids_eagerly_and_fused() {
    use burn::tensor::{backend::Backend, Int, Tensor, TensorData};
    fn run<B: Backend>(d: &B::Device, flat: &[f32], limits: &[usize], k: usize) -> Vec<u32> {
        let (rows, n) = (limits.len(), flat.len() / limits.len());
        let limits: Vec<i32> = limits.iter().map(|&l| l as i32).collect();
        let x = Tensor::<B, 2>::from_data(TensorData::new(flat.to_vec(), [rows, n]), d);
        let l = Tensor::<B, 2, Int>::from_data(TensorData::new(limits, [rows, 1]), d);
        let ids = burn_tt::wide_top_k_ids(&x.mul_scalar(0.5), &l.mul_scalar(4).div_scalar(4), k)
            .expect("a choice the card takes");
        // Added to on the card, so its places are read as a tensor's and not only downloaded.
        let ids = ids.add_scalar(1).into_data().to_vec::<i32>().unwrap();
        ids.into_iter().map(|i| i as u32 - 1).collect()
    }
    tt_tests::burn_device::with_device(Default::default(), |d| {
        let (n, k) = (SEGMENT + 96, 512);
        let mut rows = cases(n, k);
        rows.truncate(2);
        let flat: Vec<f32> = rows.iter().flat_map(|r| r.1.clone()).collect();
        let limits: Vec<usize> = rows.iter().map(|r| r.2).collect();
        let halved: Vec<Vec<f32>> = (rows.iter())
            .map(|r| r.1.iter().map(|x| x * 0.5).collect())
            .collect();
        let want: Vec<u32> = (halved.iter().zip(&limits))
            .flat_map(|(row, &limit)| reference(row, limit, k))
            .collect();
        assert!(run::<burn_tt::TtBackend>(&d, &flat, &limits, k) == want);
        assert!(run::<burn_tt::Tt>(&d, &flat, &limits, k) == want);
        let none = |n: usize, k: usize| {
            let x = Tensor::<burn_tt::TtBackend, 2>::zeros([1, n], &d);
            let l = Tensor::<burn_tt::TtBackend, 2, Int>::zeros([1, 1], &d);
            burn_tt::wide_top_k_ids(&x, &l, k).is_none()
        };
        assert!(none(40, 8) && none(64, 0) && none(64, 2048));
    });
}

/// `copies` calls' traced replays: the fastest of nine synced ones, us. Not the median: some replays
/// of any short trace, plain sums' too, take 2 to 3 ms more, often every other one (`1798042740`).
fn traced_us<T: tt_device::Transport>(
    s: &mut Session<T>,
    copies: usize,
    call: &mut dyn FnMut(&mut Session<T>) -> DramTensor,
) -> f64 {
    s.begin_trace().unwrap();
    let outs: Vec<_> = (0..copies).map(|_| call(s)).collect();
    let id = s.end_trace().unwrap();
    let us: Vec<f64> = (0..12)
        .map(|_| {
            let start = std::time::Instant::now();
            s.replay(id).unwrap();
            s.sync().unwrap();
            start.elapsed().as_secs_f64() * 1e6
        })
        .skip(3)
        .collect();
    s.release_trace(id).unwrap();
    for t in outs {
        s.free(t).unwrap();
    }
    us.into_iter().fold(f64::INFINITY, f64::min)
}

/// One row's choice of 512, us, by its length: eight calls in a trace against four, over four. The
/// last is a million positions in groups of four.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing: the simulator's clock says nothing"
)]
fn how_long_a_choice_takes() {
    open(TileChoice::Count(110), |s| {
        for n in [2304, 6144, 8192, 32_768, 65_536, 262_144] {
            let row = scores(3, n);
            let x = s.upload(&row, 1, n).unwrap();
            let l = s.upload_bits(&[n as u32], 1, 1, Elem::I32).unwrap();
            let ids = s.wide_top_k_ids(&x, &l, 512, 0).unwrap();
            assert_eq!(s.download_bits(&ids).unwrap(), reference(&row, n, 512));
            s.free(ids).unwrap();
            let mut call = |s: &mut Session<_>| s.wide_top_k_ids(&x, &l, 512, 0).unwrap();
            let (four, eight) = (traced_us(s, 4, &mut call), traced_us(s, 8, &mut call));
            println!(
                "MEASURE [host] the 512 best of {n}: {:.1} us (4 in {four:.1}, 8 in {eight:.1})",
                (eight - four) / 4.0
            );
            for t in [x, l] {
                s.free(t).unwrap();
            }
        }
    });
}

/// A prompt chunk's choice, 512 of each of 1,024 rows, us, by the rows' length.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing: the simulator's clock says nothing"
)]
fn how_long_a_chunk_s_choice_takes() {
    open(TileChoice::Count(110), |s| {
        for n in [9216 / 4, 32_768 / 4, 131_072 / 4] {
            let rows = 1024;
            let x: Vec<f32> = (0..rows as u64).flat_map(|r| scores(r, n)).collect();
            let limits: Vec<u32> = (0..rows).map(|r| (n - rows + r + 1) as u32).collect();
            let x = s.upload(&x, rows, n).unwrap();
            let l = s.upload_bits(&limits, rows, 1, Elem::I32).unwrap();
            let mut call = |s: &mut Session<_>| s.wide_top_k_ids(&x, &l, 512, 0).unwrap();
            let us = traced_us(s, 1, &mut call);
            println!("MEASURE [host] the 512 best of {n} in each of {rows} rows: {us:.1} us");
            for t in [x, l] {
                s.free(t).unwrap();
            }
        }
    });
}
