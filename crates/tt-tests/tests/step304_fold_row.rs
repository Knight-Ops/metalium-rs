//! A wide row folded into dense rows on the card as one op (`burn_tt::fold_row`,
//! `Session::fold_row`, `tt_kernels::tensor::fold_row`; `docs/plans/serving.md`: a sampled token's
//! logits, whose `[1, vocab]` row holds one row of 32 a tile, laid out for its cut-offs).
//!
//! The claims, bit for bit against the host's row-major layout of the same values (signed zeros,
//! infinities, NaNs, subnormals), with nothing downloaded:
//! - rows that fill the last row exactly, rows with a ragged tail, a tail that starts a new tile
//!   row, rows past one tile row of output, and one row narrower than `cols`;
//! - **the tail is the fill's bits** (`-inf`, and a NaN pattern, so a fill that did not land shows);
//! - on `TtBackend` and inside `Tt`'s fusion stream (one custom op);
//! - what it does not take is `None` (columns not a multiple of 32, a matrix that is not a row), for
//!   the caller to compose.
//!
//! Negative control: the fold's bits against the row shifted by one position differ.

use burn::tensor::{Tensor, TensorData};
use burn_tt::TtBackend;
use tt_tests::burn_device::{with_device, Config};

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            match i % 11 {
                0 => -0.0,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => f32::from_bits(0x7fc0_1234),
                4 => f32::MIN_POSITIVE / 8.0,
                _ => ((s >> 40) as f32 / (1u64 << 24) as f32) * 64.0 - 32.0,
            }
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The host's layout: `v` row-major in rows of `cols`, the tail `fill`.
fn want(v: &[f32], cols: usize, fill: f32) -> Vec<u32> {
    let mut out = v.to_vec();
    out.resize(v.len().div_ceil(cols) * cols, fill);
    bits(&out)
}

fn check<B: burn::tensor::backend::Backend>(n: usize, cols: usize, fill: f32, d: &B::Device) {
    let v = values(n as u64, n);
    let x = Tensor::<B, 2>::from_data(TensorData::new(v.clone(), [1, n]), d);
    let before = burn_tt::tensor_traffic();
    let folded = burn_tt::fold_row(&x, cols, fill).unwrap_or_else(|| panic!("[1, {n}] by {cols}"));
    assert_eq!(
        folded.dims(),
        [n.div_ceil(cols), cols],
        "[1, {n}] by {cols}"
    );
    let moved = burn_tt::tensor_traffic() - before;
    assert_eq!(moved.downloads, 0, "[1, {n}] by {cols}: {moved:?}");
    let got = bits(&folded.into_data().to_vec::<f32>().unwrap());
    let w = want(&v, cols, fill);
    assert_eq!(got, w, "[1, {n}] by {cols}, fill {fill}");
    // The negative control: the same row shifted by one is another layout.
    let mut shifted = v.clone();
    shifted.rotate_left(1);
    assert_ne!(got, want(&shifted, cols, fill));
}

#[test]
fn a_row_folds_into_dense_rows_bit_for_bit() {
    with_device(Config::default(), |d| {
        for (n, cols) in [
            (49_152usize, 1024usize), // SmolLM2's vocabulary: whole rows
            (5_000, 1024),            // a ragged tail
            (33, 32),                 // a tail of one, a new tile row
            (32 * 1024 + 7, 1024),    // a tail starting the 33rd row: a second tile row
            (100, 128),               // one row, narrower than `cols`
            (200_058, 1024),          // Inkling 2 Mini's vocabulary
        ] {
            check::<TtBackend>(n, cols, f32::NEG_INFINITY, &d);
        }
        // A NaN fill: every tail datum the fill's bits, not left as it was.
        check::<TtBackend>(5_000, 1024, f32::from_bits(0x7fc0_beef), &d);
    });
}

#[test]
fn a_fold_in_tt_s_fusion_stream_is_the_same() {
    with_device(Config::default(), |d| {
        check::<burn_tt::Tt>(5_000, 1024, f32::NEG_INFINITY, &d);
        check::<burn_tt::Tt>(49_152, 1024, f32::NEG_INFINITY, &d);
    });
}

#[test]
fn what_it_does_not_take_is_none() {
    with_device(Config::default(), |d| {
        let row = Tensor::<TtBackend, 2>::from_data(TensorData::new(values(1, 100), [1, 100]), &d);
        assert!(burn_tt::fold_row(&row, 48, 0.0).is_none(), "48 columns");
        assert!(burn_tt::fold_row(&row, 0, 0.0).is_none(), "0 columns");
        let m = Tensor::<TtBackend, 2>::from_data(TensorData::new(values(2, 200), [2, 100]), &d);
        assert!(burn_tt::fold_row(&m, 32, 0.0).is_none(), "two rows");
        let flex = Tensor::<burn_flex::Flex, 2>::from_data(
            TensorData::new(values(3, 100), [1, 100]),
            &burn_flex::FlexDevice,
        );
        assert!(
            burn_tt::fold_row(&flex, 32, 0.0).is_none(),
            "another backend"
        );
    });
}
