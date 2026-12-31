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

use std::ops::Range;

use tt_isa::tile::fp32_to_bf16_round;

/// The whole matrix `source` gives, row-major, filled in parallel: for a store that takes no source.
pub fn whole(source: &dyn burn_tt::storage::RowSource) -> Vec<f32> {
    use rayon::prelude::*;
    // A tile's rows: what a transposed source reads a run of its file's columns once for.
    const ROWS: usize = 32;
    let [rows, cols] = source.shape();
    let mut out = vec![0f32; rows * cols];
    if out.is_empty() {
        return out;
    }
    out.par_chunks_mut(ROWS * cols)
        .enumerate()
        .for_each(|(k, part)| {
            let first = k * ROWS;
            source.fill(first..first + part.len() / cols, 0..cols, part, cols);
        });
    out
}

/// An E4M3 (`float8_e4m3fn`) byte's value: bias 7, no infinities, `S.1111.111` NaN.
pub fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = (b >> 3) & 0xf;
    let m = f32::from(b & 7);
    if e == 15 && b & 7 == 7 {
        return f32::NAN;
    }
    if e == 0 {
        sign * m / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(i32::from(e) - 7)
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

/// An E4M3 matrix with one F32 scale a block of it.
#[derive(Clone, Copy)]
pub struct BlockScaled<'a> {
    /// `size`'s `[rows, cols]`, row-major.
    pub values: &'a [u8],
    pub size: [usize; 2],
    /// Row-major over `[ceil(rows / block rows), ceil(cols / block cols)]`.
    pub scales: &'a [f32],
    pub block: [usize; 2],
}

impl BlockScaled<'_> {
    /// The scales a row of blocks has. Shapes are checked, never guessed.
    fn scales_a_row(&self) -> usize {
        let ([rows, cols], [br, bc]) = (self.size, self.block);
        assert_eq!(
            self.values.len(),
            rows * cols,
            "an E4M3 [{rows}, {cols}] matrix"
        );
        let (sr, sc) = (rows.div_ceil(br), cols.div_ceil(bc));
        assert_eq!(
            self.scales.len(),
            sr * sc,
            "[{sr}, {sc}] scales for [{rows}, {cols}] in [{br}, {bc}] blocks"
        );
        sc
    }

    /// The matrix, row-major: `e4m3(v) * scale`, one F32 rounding.
    pub fn dequantized(&self) -> Vec<f32> {
        let sc = self.scales_a_row();
        let ([rows, cols], [br, bc]) = (self.size, self.block);
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let srow = &self.scales[(r / br) * sc..][..sc];
            out.extend(
                self.values[r * cols..][..cols]
                    .iter()
                    .enumerate()
                    .map(|(c, &v)| e4m3(v) * srow[c / bc]),
            );
        }
        out
    }

    /// The block of its transpose that is its columns `cs` by its rows `rs`, column `c` written as
    /// `out[(c - cs.start) * stride..][..rs.len()]`: [`Self::dequantized`]'s values bit for bit. A
    /// caller so assembles a transposed matrix, or several side by side, without an intermediate
    /// copy.
    pub fn dequantize_transposed(
        &self,
        cs: Range<usize>,
        rs: Range<usize>,
        out: &mut [f32],
        stride: usize,
    ) {
        let sc = self.scales_a_row();
        let ([rows, cols], [br, bc]) = (self.size, self.block);
        assert!(cs.end <= cols, "columns {cs:?} of {cols}");
        assert!(rs.end <= rows, "rows {rs:?} of {rows}");
        let taken = rs.len();
        assert!(
            taken <= stride,
            "a transposed row of {taken} in rows of {stride}"
        );
        assert!(out.len() >= cs.len().saturating_sub(1) * stride + taken || cs.is_empty());
        // A square at a time: decoded and scaled by the row, which vectorises, then transposed.
        let mut square = [[0f32; SQUARE]; SQUARE];
        for r0 in rs.clone().step_by(SQUARE) {
            let height = SQUARE.min(rs.end - r0);
            for c0 in cs.clone().step_by(SQUARE) {
                let width = SQUARE.min(cs.end - c0);
                for (r, line) in (r0..).zip(&mut square[..height]) {
                    let srow = &self.scales[(r / br) * sc..][..sc];
                    let bytes = &self.values[r * cols + c0..][..width];
                    for (v, &b) in line.iter_mut().zip(bytes) {
                        *v = e4m3_branchless(b);
                    }
                    let mut c = c0;
                    while c < c0 + width {
                        let end = ((c / bc + 1) * bc).min(c0 + width);
                        let scale = srow[c / bc];
                        line[c - c0..end - c0].iter_mut().for_each(|v| *v *= scale);
                        c = end;
                    }
                }
                for k in 0..width {
                    let to = &mut out[(c0 + k - cs.start) * stride + r0 - rs.start..][..height];
                    for (v, line) in to.iter_mut().zip(&square) {
                        *v = line[k];
                    }
                }
            }
        }
    }
}

/// Side of the squares [`BlockScaled::dequantize_transposed`] works in.
const SQUARE: usize = 32;

/// [`e4m3`], bit for bit, without a branch or a table, so a loop over bytes vectorises.
#[inline(always)]
fn e4m3_branchless(b: u8) -> f32 {
    let m = i32::from(b & 0x7f);
    // Exponent and mantissa in F32's places, the exponent rebased from 7 to 127; under a zero
    // exponent, the mantissa times 2^-9; and NaN, without a sign as `e4m3` gives it.
    let normal = ((m << 20) + (120 << 23)) as u32;
    let subnormal = (m as f32 * (1.0 / 512.0)).to_bits();
    let sign = u32::from(b & 0x80) << 24;
    let finite = if m < 8 { subnormal } else { normal } | sign;
    f32::from_bits(if m == 0x7f {
        f32::NAN.to_bits()
    } else {
        finite
    })
}

/// A BF16 bit pattern's value.
pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// `e4m3(b) * bf16(scale)` rounded to BF16 (to nearest, ties to even), as torch computes a BF16
/// product: the F32 product is exact (4 + 8 significand bits), so this is its one rounding.
pub fn scaled_bf16(b: u8, scale: u16) -> u16 {
    fp32_to_bf16_round((e4m3(b) * bf16(scale)).to_bits())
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
    fn every_code_is_the_same_without_a_branch() {
        for b in 0..=255 {
            let (got, want) = (e4m3_branchless(b).to_bits(), e4m3(b).to_bits());
            assert_eq!(got, want, "{b:#04x}");
        }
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
        let out = BlockScaled {
            values: &values,
            size: [3, 5],
            scales: &scales,
            block: [2, 2],
        }
        .dequantized();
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
        let matrix = BlockScaled {
            values: &values,
            size: [rows, cols],
            scales: &scales,
            block,
        };
        let want = matrix.dequantized();
        // Into the middle of wider rows, in two calls of column ranges.
        let (stride, col0) = (rows + 50, 30);
        let mut out = vec![f32::NAN; cols * stride];
        let (a, b) = out.split_at_mut(100 * stride);
        matrix.dequantize_transposed(0..100, 0..rows, &mut a[col0..], stride);
        matrix.dequantize_transposed(100..cols, 0..rows, &mut b[col0..], stride);
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(
                    out[c * stride + col0 + r].to_bits(),
                    want[r * cols + c].to_bits(),
                    "({r}, {c})"
                );
            }
        }
        // A block that starts inside a scale's both ways.
        let (cs, rs) = (90..200, 117..290);
        let mut block_out = vec![f32::NAN; cs.len() * rs.len()];
        matrix.dequantize_transposed(cs.clone(), rs.clone(), &mut block_out, rs.len());
        for (i, c) in cs.enumerate() {
            for (j, r) in rs.clone().enumerate() {
                let got = block_out[i * rs.len() + j].to_bits();
                assert_eq!(got, want[r * cols + c].to_bits(), "({r}, {c})");
            }
        }
    }

    #[test]
    #[should_panic(expected = "scales for")]
    fn a_scale_grid_of_the_wrong_shape_is_refused() {
        BlockScaled {
            values: &[0x38; 4],
            size: [2, 2],
            scales: &[1.0, 2.0],
            block: [1, 1],
        }
        .dequantized();
    }
}
