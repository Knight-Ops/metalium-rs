//! Which of a row's scores a choice of the `k` best leaves out, as one kernel without a sort
//! (`Session::leave_out_rows`, `tt_kernels::sfpu::choose`): Qwen4's QSA indexer chooses 512 of a long
//! context's key groups for every query row.
//!
//! The claims, on one unit and on four:
//! - each row's result is `choose::reference`'s, the sort-and-compare composition the model runs
//!   today, bit for bit: distinct scores, ties across the cut, all equal, both zeros at the
//!   threshold, infinities, subnormals and NaNs;
//! - each row has its own limit: more complete columns than are kept, exactly as many, fewer, none;
//! - 2,176 columns (an 8,704-position cache) and a width of one tile.
//!
//! Negative control: keeping one more gives another result on every row that leaves any out.

use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::choose;
use tt_kernels::tensor::Elem;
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

fn scores(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 22) as f32
        })
        .collect()
}

/// Rows of `n` scores with their limits, `k` kept.
fn rows(n: usize, k: usize) -> Vec<(&'static str, Vec<f32>, usize)> {
    let few = |seed| {
        scores(seed, n)
            .iter()
            .map(|x| x.floor())
            .collect::<Vec<_>>()
    };
    let zeros = (0..n)
        .map(|i| match i % 5 {
            1 => -0.0,
            2 if i < k => 2.0,
            _ => 0.0,
        })
        .collect();
    let mut extremes = scores(11, n);
    extremes[n / 2] = f32::INFINITY;
    extremes[n / 3] = f32::INFINITY;
    extremes[0] = f32::from_bits(1);
    extremes[n / 5] = f32::MIN_POSITIVE;
    extremes[n - 1] = f32::MAX;
    let mut nans = scores(13, n);
    for i in [2, n / 4, n - 2] {
        nans[i] = f32::NAN;
    }
    vec![
        ("distinct", scores(1, n), n),
        ("ties across the cut", few(5), n),
        ("ties, not all complete", few(7), n - 3),
        ("all equal", vec![1.5; n], n),
        ("both zeros at the threshold", zeros, n),
        ("infinities and subnormals", extremes, n),
        ("NaNs", nans, n - 1),
        ("one more than is kept", scores(17, n), k + 1),
        ("as many as are kept", scores(19, n), k),
        ("fewer than are kept", scores(23, n), k - 1),
        ("none complete", scores(29, n), 0),
        ("all zero", vec![0.0; n], n),
    ]
}

/// Row-major values of a dense result's `rows` rows.
fn left_out(
    s: &mut Session<Transport<'_>>,
    t: &tt_kernels::tensor::DramTensor,
    rows: usize,
    n: usize,
) -> Vec<Vec<u32>> {
    // `[rows tiles 32, 32]`: each tile's 1,024 values in row-major order are 1,024 columns.
    let bits = s.download_bits(t).unwrap();
    bits.chunks(bits.len() / rows)
        .map(|r| r[..n].to_vec())
        .collect()
}

fn check(tiles: TileChoice) {
    open(tiles, |s| {
        for (n, k) in [(2176, 512), (1024, 100)] {
            let cases = rows(n, k);
            let flat: Vec<f32> = cases.iter().flat_map(|c| c.1.clone()).collect();
            let limits: Vec<u32> = cases.iter().map(|c| c.2 as u32).collect();
            let x = s.upload(&flat, cases.len(), n).unwrap();
            let limits = s.upload_bits(&limits, cases.len(), 1, Elem::I32).unwrap();
            let out = s.leave_out_rows(&x, &limits, k).unwrap();
            let got = left_out(s, &out, cases.len(), n);
            let more = s.leave_out_rows(&x, &limits, k + 1).unwrap();
            let wrong = left_out(s, &more, cases.len(), n);
            for (r, (what, row, limit)) in cases.iter().enumerate() {
                let want: Vec<u32> = choose::reference(row, *limit, k)
                    .into_iter()
                    .map(u32::from)
                    .collect();
                assert_eq!(got[r], want, "{n} columns, {k} kept, row {r}: {what}");
                if want.contains(&1) {
                    assert_ne!(wrong[r], want, "the control, row {r}: {what}");
                }
            }
            for t in [out, more, x, limits] {
                s.free(t).unwrap();
            }
        }
    });
}

#[test]
fn each_row_leaves_out_what_a_sort_does_on_one_unit() {
    check(TileChoice::First);
}

#[test]
fn each_row_leaves_out_what_a_sort_does_on_four_units() {
    check(TileChoice::Count(4));
}

/// One dense choice's time, us, for `rows` query rows on one unit: a trace of 16 against one of 8,
/// the difference over 8, each the median of nine synced replays. And the packing before it.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing: the simulator's clock says nothing"
)]
fn how_long_a_choice_takes() {
    let (n, k) = (2176, 512);
    for (units, rows) in [(1, 1), (1, 3), (120, 1), (120, 32)] {
        open(TileChoice::Count(units), |s| {
            let flat: Vec<f32> = (0..rows).flat_map(|r| scores(r as u64 + 1, n)).collect();
            let x = s.upload(&flat, rows, n).unwrap();
            let limits = vec![n as u32; rows];
            let limits = s.upload_bits(&limits, rows, 1, Elem::I32).unwrap();
            for packed in [true, false] {
                let mut time = |copies: usize| {
                    let dense = s.leave_out_packed(&x).unwrap();
                    s.begin_trace().unwrap();
                    let outs: Vec<_> = (0..copies)
                        .map(|_| match packed {
                            true => s.leave_out_dense(&dense, n, &limits, k).unwrap(),
                            false => s.leave_out_rows(&x, &limits, k).unwrap(),
                        })
                        .collect();
                    let id = s.end_trace().unwrap();
                    let mut us: Vec<f64> = (0..12)
                        .map(|_| {
                            let start = std::time::Instant::now();
                            s.replay(id).unwrap();
                            s.sync().unwrap();
                            start.elapsed().as_secs_f64() * 1e6
                        })
                        .skip(3)
                        .collect();
                    us.sort_by(f64::total_cmp);
                    for (r, row) in left_out(s, &outs[copies - 1], rows, n).iter().enumerate() {
                        let want = choose::reference(&flat[r * n..(r + 1) * n], n, k);
                        assert!(row.iter().zip(&want).all(|(&g, &w)| g == u32::from(w)));
                    }
                    s.release_trace(id).unwrap();
                    for t in outs.into_iter().chain([dense]) {
                        s.free(t).unwrap();
                    }
                    us[us.len() / 2]
                };
                let (few, many) = (time(8), time(16));
                println!(
                    "MEASURE [host] leave out, {rows} rows on {units} units, {}: {:.2} us (8 in {few:.1}, 16 in {many:.1})",
                    if packed { "the choice alone" } else { "packed first" },
                    (many - few) / 8.0
                );
            }
            for t in [x, limits] {
                s.free(t).unwrap();
            }
        });
    }
}
