//! Deterministic test data and small helpers the gates share.
//!
//! The generators that step an LCG or a xorshift force their seed odd, so seeds `2k` and `2k + 1` give the
//! same values.

use burn::tensor::{Tensor, TensorData};

/// The state after `s` of a 64-bit LCG (Knuth's MMIX constants).
fn next(s: u64) -> u64 {
    s.wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407)
}

/// The top 24 bits of `s` as a fraction in `[0, 1)`, exact in F32.
fn fraction(s: u64) -> f32 {
    (s >> 40) as f32 / (1u64 << 24) as f32
}

/// A step of a 64-bit LCG; the value is its top 31 bits.
pub fn lcg(s: &mut u64) -> u64 {
    *s = next(*s);
    *s >> 33
}

/// The same generator as [`lcg`], returning its top 32 bits.
pub fn lcg_word(seed: &mut u64) -> u32 {
    *seed = next(*seed);
    (*seed >> 32) as u32
}

/// A xorshift64 stream from `seed` (forced odd, so never the zero state).
pub fn xorshift(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// `n` reproducible values spread evenly over `range`, with all the bits an F32 holds of them.
pub fn floats_in(seed: u64, n: usize, range: std::ops::Range<f32>) -> Vec<f32> {
    let mut s = seed | 1;
    let width = range.end - range.start;
    (0..n)
        .map(|_| {
            s = next(s);
            fraction(s) * width + range.start
        })
        .collect()
}

/// [`floats_in`] `[-1, 1)`.
pub fn unit_floats(seed: u64, n: usize) -> Vec<f32> {
    floats_in(seed, n, -1.0..1.0)
}

/// `n` reproducible values of both signs and a magnitude in `[0.25, 3.25)`: none near zero, for an op
/// that takes their logarithm or reciprocal.
pub fn floats_off_zero(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = next(s);
            let x = fraction(s) * 3.0 + 0.25;
            if s & 1 == 0 {
                x
            } else {
                -x
            }
        })
        .collect()
}

/// Values in about `[-2, 2)`, with a few signed zeros and subnormals, and with `extremes` a few large
/// ones. An attention's queries and keys take none of those: one makes the softmax one-hot, and zeros
/// and ones sum to the same in any order.
pub fn attention_floats(seed: u64, n: usize, extremes: bool) -> Vec<f32> {
    let mut stream = xorshift(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    (0..n)
        .map(|i| {
            let x = stream();
            match i % 97 {
                5 => -0.0,
                11 => 0.0,
                23 => f32::from_bits(0x0000_1234),
                41 if extremes => 37.5,
                67 if extremes => -52.25,
                _ => fraction(x) * 4.0 - 2.0,
            }
        })
        .collect()
}

/// `n` words: every fifth one a pattern that a copy must not touch, the rest anything at all.
pub fn raw_words(seed: u64, n: usize) -> Vec<u32> {
    const SPECIAL: [u32; 8] = [
        0x8000_0000, // -0.0
        0x0000_0001, // the least subnormal
        0x7fc1_2345, // a quiet NaN with a payload
        0xff81_0000, // a negative signalling NaN
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7f7f_ffff, // f32::MAX
        0x007f_ffff, // the greatest subnormal
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            let word = lcg_word(&mut s);
            if i % 5 == 0 {
                SPECIAL[(i / 5) % SPECIAL.len()]
            } else {
                word
            }
        })
        .collect()
}

/// `n` values whose sums round, so that a product's terms and their order show in its bits.
pub fn rounding_floats(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 73 + seed) % 257) as f32 / 131.0 - 1.0 + ((i * 7 + seed) % 5) as f32 * 1e-3)
        .collect()
}

/// [`rounding_floats`] with signed zeros, subnormals, infinities, a NaN and the extremes among them,
/// each in a row and a column of its own so that most results stay finite.
pub fn special_floats(n: usize, seed: usize) -> Vec<f32> {
    let mut v = rounding_floats(n, seed);
    let special = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(0x007f_ffff),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
    ];
    for (i, s) in special.into_iter().enumerate() {
        v[(i * 977 + seed * 31) % n] = s;
    }
    v
}

/// `n` small integers, so that sums and products of them are exact in any order.
pub fn small_integers(seed: u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as u64 * seed + 3) % 9) as f32 - 4.0)
        .collect()
}

/// `count` zeros and ones, by a hash of the index and `seed`: a sum of their products is exact while it is
/// below 2^15, in the TF32 of the source registers as in FP32.
pub fn zeros_and_ones(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((i.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(40_503)) >> 7 & 1) as f32)
        .collect()
}

/// A reproducible, non-repeating byte pattern. A constant would survive a write that went to the
/// wrong place.
pub fn pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as u8
        })
        .collect()
}

/// `bytes` as little-endian words.
pub fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// The `f32` values whose raw bits are `bits`.
pub fn float_data(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|&b| f32::from_bits(b)).collect()
}

/// The message of the panic `f` raises; fails if `f` does not panic.
pub fn panic_message(f: impl FnOnce()) -> String {
    let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .expect_err("the operation must refuse");
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            e.downcast_ref::<&str>()
                .map(std::string::ToString::to_string)
        })
        .unwrap_or_default()
}

/// [`raw_words`] as the floats they are.
pub fn raw_floats(seed: u64, n: usize) -> Vec<f32> {
    float_data(&raw_words(seed, n))
}

/// `n` datums of raw bits, NaN payloads and all: a copy must not touch any of them.
pub fn any_words(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = next(s);
            (s >> 32) as u32
        })
        .collect()
}

/// Every special value, then a spread of ordinary ones, in a varying order.
pub fn floats_with_specials(seed: u32, n: usize) -> Vec<f32> {
    const SPECIAL: [u32; 16] = [
        0x0000_0000, // +0
        0x8000_0000, // -0
        0x0000_0001, // smallest subnormal
        0x807f_ffff, // largest negative subnormal
        0x0080_0000, // smallest normal
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7fc0_0000, // quiet NaN
        0x7fc1_2345, // NaN with a payload
        0xffc0_0001, // negative NaN with a payload
        0x7f7f_ffff, // f32::MAX
        0xff7f_ffff, // -f32::MAX
        0x42b0_0000, // 88: exp's overflow edge
        0xc2b0_0000, // -88
        0x41a0_0000, // 20
        0xc1a0_0000, // -20
    ];
    (0..n as u32)
        .map(|i| {
            let k = i.wrapping_mul(2_654_435_761).wrapping_add(seed);
            if i % 5 == 0 {
                f32::from_bits(SPECIAL[(k >> 7) as usize % SPECIAL.len()])
            } else {
                // Uniform in [-12, 12): sigmoid's interesting range.
                ((k >> 8) as f32 / (1u32 << 24) as f32) * 24.0 - 12.0
            }
        })
        .collect()
}

/// `n` values, each of one of three scales, with `specials` a signed zero, a subnormal, an infinity or a
/// NaN among each hundred.
pub fn floats_of_three_scales(n: usize, seed: u32, specials: bool) -> Vec<f32> {
    const SPECIAL: [u32; 6] = [
        0x8000_0000, // -0
        0x0000_0001, // a subnormal
        0x807f_ffff, // a negative subnormal
        0x7f80_0000, // +inf
        0x7fc1_2345, // a NaN
        0x0000_0000, // +0
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if specials && i % 97 == 13 {
                return f32::from_bits(SPECIAL[(i / 97) % SPECIAL.len()]);
            }
            let scale = [1.0e-3f32, 1.0, 37.0][(s >> 3) as usize % 3];
            ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

/// Every special value, and between them normal values whose reciprocals and quotients stay normal.
pub fn divisible_floats(seed: u64, n: usize) -> Vec<f32> {
    let specials = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1.0,
        -1.0,
        3.0,
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = next(s);
            if i % 13 == 0 {
                return specials[(i / 13) % specials.len()];
            }
            // Normal operands whose reciprocals and quotients stay normal.
            let e = ((s >> 33) % 80) as u32 + 87;
            f32::from_bits(((s >> 63) as u32) << 31 | e << 23 | (s >> 40) as u32 & 0x7f_ffff)
        })
        .collect()
}

/// `n` ordinary normals, both signs, magnitudes 1e-3 to ~30, from a fixed generator.
pub fn normals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s = next(s);
            let u = fraction(s); // [0, 1)
            let mag = 1e-3 * 30_000f32.powf(u);
            if (s >> 20) & 1 == 1 {
                -mag
            } else {
                mag
            }
        })
        .collect()
}

/// `n` floats in `[-scale, scale)`, integers if `whole`.
pub fn floats_within(seed: u64, n: usize, scale: f32, whole: bool) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = next(s);
            let x = (fraction(s) * 2.0 - 1.0) * scale;
            if whole {
                x.round()
            } else {
                x
            }
        })
        .collect()
}

/// `rows * cols` values no two of which are the same but the special ones, every eleventh.
pub fn numbered_floats(rows: usize, cols: usize) -> Vec<f32> {
    let specials = [
        0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff, 0x7f800000, 0xff800000, 0x7fc12345,
        0xffc54321, 0x7f812345, 0xff812345, 0x7f7fffff, 0xff7fffff,
    ];
    (0..rows * cols)
        .map(|i| {
            f32::from_bits(if i % 11 == 0 {
                specials[i / 11 % specials.len()]
            } else {
                0x3f000000 + i as u32
            })
        })
        .collect()
}

/// `n` values by a hash of the index and `seed`, none twice.
pub fn hashed_floats(seed: u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as u32).wrapping_mul(2654435761) ^ seed) as f32 / 4096.0)
        .collect()
}

/// `n` values in about `[-1, 1)`, 257 different ones.
pub fn coarse_floats(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 73 + seed) % 257) as f32 / 131.0 - 1.0)
        .collect()
}

/// `n` values in `[-amplitude, amplitude]`, each a BF16 number.
pub fn bf16_floats(seed: u64, n: usize, amplitude: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s = next(s);
            let x = (fraction(s) - 0.5) * 2.0 * amplitude;
            f32::from_bits(x.to_bits() & 0xffff_0000)
        })
        .collect()
}

/// A row of `cols` values of one of eight patterns: ordinary values (0, 6, 7 at three scales),
/// an all-zero row of both signs (1), a NaN among ordinary values (2), both infinities (3),
/// subnormals and signed zeros (4), and values whose squares overflow (5).
pub fn row_of_class(pattern: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..cols)
        .map(|c| {
            s = next(s);
            let u = fraction(s) * 2.0 - 1.0;
            match pattern % 8 {
                1 => {
                    if c % 2 == 0 {
                        0.0
                    } else {
                        -0.0
                    }
                }
                2 if c == cols / 3 => f32::from_bits(0x7fc1_2345),
                3 if c == 1 => f32::INFINITY,
                3 if c == cols - 1 => f32::NEG_INFINITY,
                4 => match c % 4 {
                    0 => f32::from_bits(0x0000_0042),
                    1 => -f32::from_bits(0x0070_0000),
                    2 => -0.0,
                    _ => u * 1e-3,
                },
                5 => u.signum() * 3.0e38,
                6 => u * 1.0e-30,
                7 => u * 4.0e3,
                _ => u * 2.0,
            }
        })
        .collect()
}

/// A scale of every class: ordinary values near one, signed zeros, a subnormal, both
/// infinities and a NaN.
pub fn scales_of_every_class(cols: usize, seed: u64) -> Vec<f32> {
    let mut g = row_of_class(0, cols, seed);
    for (i, v) in g.iter_mut().enumerate() {
        *v = match i % 23 {
            3 => -0.0,
            5 => 0.0,
            7 => f32::from_bits(0x0000_0101),
            11 => f32::INFINITY,
            13 => f32::NAN,
            17 => f32::NEG_INFINITY,
            _ => 1.0 + *v * 0.25,
        };
    }
    g
}

/// Integers in -2..=2: a product over a `K` of up to 2,048 sums to less than 2^13, exact in FP32, and BF16
/// and BFP8 keep them.
pub fn integers(seed: u64, n: usize) -> Vec<f32> {
    unit_floats(seed, n)
        .into_iter()
        .map(|v| (v * 2.0).round())
        .collect()
}

/// Columns `c0..c0 + w` of a row-major `[rows, cols]` matrix.
pub fn cols(v: &[f32], cols: usize, c0: usize, w: usize) -> Vec<f32> {
    v.chunks(cols)
        .flat_map(|r| r[c0..c0 + w].iter().copied())
        .collect()
}

/// `a @ b` on the host, summed in F64 and rounded once.
pub fn host_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f64;
            for kk in 0..k {
                s += f64::from(a[i * k + kk]) * f64::from(b[kk * n + j]);
            }
            c[i * n + j] = s as f32;
        }
    }
    c
}

/// The index of the greatest value; of equal ones the first, as the card and the models' samplers choose.
pub fn argmax(v: &[f32]) -> usize {
    (0..v.len())
        .rev()
        .max_by(|&a, &b| v[a].total_cmp(&v[b]))
        .expect("a value at least")
}

/// [`unit_floats`] as a tensor.
pub fn fractions<B: burn::tensor::backend::Backend, const D: usize>(
    seed: u64,
    shape: [usize; D],
    d: &B::Device,
) -> Tensor<B, D> {
    let n = shape.iter().product();
    Tensor::from_data(TensorData::new(unit_floats(seed, n), shape), d)
}
