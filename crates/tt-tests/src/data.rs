//! Deterministic test data and small helpers the gates share.
//!
//! The generators that step an LCG or a xorshift force their seed odd, so seeds `2k` and `2k + 1` give the
//! same values.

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
