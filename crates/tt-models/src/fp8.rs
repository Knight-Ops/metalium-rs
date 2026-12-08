//! FP8 checkpoint decoding: E4M3 (`float8_e4m3fn`) values with their scales, as `transformers`
//! dequantises them.
//!
//! Two layouts appear in the checkpoints the ladder pins:
//! - **Block scales** ([`dequantize_blocks`]): one F32 `weight_scale_inv` per `[128, 128]` block of a
//!   `[rows, cols]` matrix (Qwen4-35B-A3B's routed experts). The dequantised value is
//!   `e4m3(v) * scale`, one F32 rounding (`transformers`' `_dequantize_fp8_weight`).
//! - **A per-tensor BF16 scale** ([`scaled_bf16`]): Qwen4's n-gram table (`FP8Embedding`), whose
//!   rows are rescaled in BF16, `rows.to(bf16) * weight_scale`: an E4M3 value is exact in BF16, the
//!   product of a 4-bit and an 8-bit significand is exact in F32, and torch rounds it once to BF16,
//!   to nearest, ties to even.
//!
//! Inkling's MXFP8 and NVFP4 experts use [`e4m3`] too.

use tt_isa::tile::fp32_to_bf16_round;

/// An E4M3 (`float8_e4m3fn`) byte's value: bias 7, no infinities, `S.1111.111` NaN.
pub fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = (b >> 3) & 0xf;
    let m = (b & 7) as f32;
    if e == 15 && b & 7 == 7 {
        return f32::NAN;
    }
    if e == 0 {
        sign * m / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e as i32 - 7)
    }
}

/// [`e4m3`] of every byte: the same values, looked up rather than computed.
fn e4m3_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|b| e4m3(b as u8)))
}

/// [`e4m3`] looked up: the same value, for loops over a checkpoint's bytes.
pub fn e4m3_looked_up(b: u8) -> f32 {
    e4m3_table()[b as usize]
}

/// A `[rows, cols]` E4M3 matrix with block scales, as [`dequantize_blocks`] reads it, dequantised
/// and transposed into rows `cs` of its transpose: column `c` of the matrix (for `c` in `cs`) is
/// written as `out[(c - cs.start) * stride + col0..][..rows]`. The values are
/// [`dequantize_blocks`]' bit for bit (`e4m3(v) * scale`, one F32 rounding); only where they land
/// differs, so a caller assembles a transposed matrix, or several side by side, without an
/// intermediate copy. Shapes are checked, never guessed.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_blocks_transposed(
    values: &[u8],
    [rows, cols]: [usize; 2],
    scales: &[f32],
    [br, bc]: [usize; 2],
    cs: std::ops::Range<usize>,
    out: &mut [f32],
    stride: usize,
    col0: usize,
) {
    assert_eq!(values.len(), rows * cols, "an E4M3 [{rows}, {cols}] matrix");
    let (sr, sc) = (rows.div_ceil(br), cols.div_ceil(bc));
    assert_eq!(
        scales.len(),
        sr * sc,
        "[{sr}, {sc}] scales for [{rows}, {cols}] in [{br}, {bc}] blocks"
    );
    assert!(cs.end <= cols, "columns {cs:?} of {cols}");
    assert!(
        col0 + rows <= stride,
        "a transposed row of {rows} at {col0} in rows of {stride}"
    );
    assert!(out.len() >= cs.len().saturating_sub(1) * stride + col0 + rows || cs.is_empty());
    let table = e4m3_table();
    for r in 0..rows {
        let srow = &scales[(r / br) * sc..][..sc];
        let row = &values[r * cols..][..cols];
        for c in cs.clone() {
            out[(c - cs.start) * stride + col0 + r] = table[row[c] as usize] * srow[c / bc];
        }
    }
}

/// A BF16 bit pattern's value.
pub fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// `e4m3(b) * bf16(scale)` rounded to BF16 (to nearest, ties to even), as torch computes a BF16
/// product: the F32 product is exact (4 + 8 significand bits), so this is its one rounding.
pub fn scaled_bf16(b: u8, scale: u16) -> u16 {
    fp32_to_bf16_round((e4m3(b) * bf16(scale)).to_bits())
}

/// A `[rows, cols]` E4M3 matrix (row-major) dequantised with one F32 scale per `block` (`[block
/// rows, block cols]`; `scales` row-major over `[ceil(rows / br), ceil(cols / bc)]`): `e4m3(v) *
/// scale`, one F32 rounding. Shapes are checked, never guessed.
pub fn dequantize_blocks(
    values: &[u8],
    [rows, cols]: [usize; 2],
    scales: &[f32],
    [br, bc]: [usize; 2],
) -> Vec<f32> {
    assert_eq!(values.len(), rows * cols, "an E4M3 [{rows}, {cols}] matrix");
    let (sr, sc) = (rows.div_ceil(br), cols.div_ceil(bc));
    assert_eq!(
        scales.len(),
        sr * sc,
        "[{sr}, {sc}] scales for [{rows}, {cols}] in [{br}, {bc}] blocks"
    );
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let srow = &scales[(r / br) * sc..][..sc];
        out.extend(
            values[r * cols..][..cols]
                .iter()
                .enumerate()
                .map(|(c, &v)| e4m3(v) * srow[c / bc]),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_codes() {
        assert_eq!(e4m3(0x00), 0.0);
        assert!(e4m3(0x80).is_sign_negative() && e4m3(0x80) == 0.0); // -0
        assert_eq!(e4m3(0x38), 1.0); // e 7, m 0
        assert_eq!(e4m3(0x7e), 448.0); // the largest
        assert_eq!(e4m3(0x01), 2f32.powi(-9)); // the smallest subnormal
        assert_eq!(e4m3(0x07), 7.0 / 8.0 * 2f32.powi(-6)); // the largest subnormal
        assert_eq!(e4m3(0x08), 2f32.powi(-6)); // the smallest normal
        assert_eq!(e4m3(0xb8), -1.0);
        assert!(e4m3(0x7f).is_nan() && e4m3(0xff).is_nan());
        // Every other code is finite, and the 126 positive finite codes are strictly increasing.
        let positive: Vec<f32> = (0u8..0x7f).map(e4m3).collect();
        assert!(positive.windows(2).all(|w| w[0] < w[1]));
        assert!((0u8..=255)
            .filter(|&b| b & 0x7f != 0x7f)
            .all(|b| e4m3(b).is_finite()));
    }

    #[test]
    fn a_bf16_product_rounds_once_to_nearest_even() {
        let s = 0x3f81; // 1 + 2^-7
                        // 1.125 * (1 + 2^-7) = 1.1337890625: 17.125 eighths of 2^-7, rounded down.
        assert_eq!(scaled_bf16(0x39, s), 0x3f91);
        // 1.5 * (1 + 2^-7) = 1.51171875: 65.5 of 2^-7, a tie, to the even 66 (truncation gives 65).
        assert_eq!(scaled_bf16(0x3c, s), 0x3fc2);
        // Signs and zeros carry; NaN stays NaN.
        assert_eq!(scaled_bf16(0xb8, 0x3f80), 0xbf80);
        assert_eq!(scaled_bf16(0x80, 0x3f80), 0x8000);
        assert!(bf16(scaled_bf16(0x7f, 0x3f80)).is_nan());
        // The smallest subnormal E4M3 times a small scale stays a BF16 normal.
        assert_eq!(
            bf16(scaled_bf16(0x01, 0x3c00)),
            2f32.powi(-9) * 2f32.powi(-7)
        );
    }

    #[test]
    fn block_scales_follow_their_block() {
        // [3, 5] in [2, 2] blocks: scales [2, 3].
        let values = [0x38u8; 15]; // all 1.0
        let scales = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let out = dequantize_blocks(&values, [3, 5], &scales, [2, 2]);
        assert_eq!(&out[..5], &[1.0, 1.0, 2.0, 2.0, 3.0]);
        assert_eq!(&out[5..10], &[1.0, 1.0, 2.0, 2.0, 3.0]);
        assert_eq!(&out[10..], &[4.0, 4.0, 5.0, 5.0, 6.0]);
    }

    #[test]
    fn the_transposed_dequantisation_is_the_dequantisation_transposed() {
        // Every byte, under scales with low bits set (each product rounds), on a ragged shape.
        let (rows, cols, block) = (300, 260, [128, 128]);
        let values: Vec<u8> = (0..rows * cols).map(|i| (i * 37 + i / 7) as u8).collect();
        let scales: Vec<f32> = (0..3 * 3)
            .map(|i| f32::from_bits(0x3c00_0001 + i as u32 * 0x0012_3457))
            .collect();
        let want = dequantize_blocks(&values, [rows, cols], &scales, block);
        // Into the middle of wider rows, in two calls of column ranges.
        let (stride, col0) = (rows + 50, 30);
        let mut out = vec![f32::NAN; cols * stride];
        let (a, b) = out.split_at_mut(100 * stride);
        dequantize_blocks_transposed(
            &values,
            [rows, cols],
            &scales,
            block,
            0..100,
            a,
            stride,
            col0,
        );
        dequantize_blocks_transposed(
            &values,
            [rows, cols],
            &scales,
            block,
            100..cols,
            b,
            stride,
            col0,
        );
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(
                    out[c * stride + col0 + r].to_bits(),
                    want[r * cols + c].to_bits(),
                    "({r}, {c})"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "scales for")]
    fn a_scale_grid_of_the_wrong_shape_is_refused() {
        dequantize_blocks(&[0x38; 4], [2, 2], &[1.0, 2.0], [1, 1]);
    }
}
