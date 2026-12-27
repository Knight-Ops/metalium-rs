//! Operands for the multiply-add gates: `fma_oracle` runs them against the specification's
//! C, `step8_eltwise` against a device.

/// A deterministic generator, so that the sample is the same on every run and a failure is
/// reproducible from the seed alone.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u32(&mut self) -> u32 {
        // SplitMix64, which is short enough to carry rather than depend on.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 16) as u32
    }

    /// A value biased towards the interesting parts of the FP32 space: exponents
    /// near zero, near the denormal boundary, and near infinity.
    pub fn float_bits(&mut self) -> u32 {
        let r = self.next_u32();
        match r % 8 {
            // Fully random bit patterns, which land mostly in ordinary exponents.
            0..=3 => self.next_u32(),
            // Small exponents, so denormals and underflow get exercised.
            4 => (r & 0x8000_0000) | ((self.next_u32() % 8) << 23) | (self.next_u32() & 0x7f_ffff),
            // Large exponents, so overflow and infinity get exercised.
            5 => {
                (r & 0x8000_0000)
                    | ((248 + self.next_u32() % 8) << 23)
                    | (self.next_u32() & 0x7f_ffff)
            }
            // Exact small integers, where the arithmetic is easy to reason about.
            6 => ((self.next_u32() % 64) as f32 - 32.0).to_bits(),
            // Named edge cases.
            _ => {
                const EDGES: [u32; 10] = [
                    0x0000_0000, // +0
                    0x8000_0000, // -0
                    0x3f80_0000, // 1.0
                    0xbf80_0000, // -1.0
                    0x7f80_0000, // +inf
                    0xff80_0000, // -inf
                    0x7fc0_0000, // canonical NaN
                    0x7f80_0001, // signalling NaN
                    0x0000_0001, // smallest denormal
                    0x007f_ffff, // largest denormal
                ];
                EDGES[(self.next_u32() as usize) % EDGES.len()]
            }
        }
    }

    /// `(x, y)` whose product has the biased exponent `exponent`, before normalization.
    fn factors(&mut self, exponent: u32) -> (u32, u32) {
        let x_e = 40 + self.next_u32() % 50;
        let y_e = exponent + 127 - x_e;
        let x = (self.next_u32() & 0x807f_ffff) | (x_e << 23);
        let y = (self.next_u32() & 0x807f_ffff) | (y_e << 23);
        (x, y)
    }
}

/// `(x, y, z)` whose sum `x * y + z` is within a few units of the last place kept of 2^-127
/// from below: the one place where a result under the normal range could be taken for one
/// that rounds up to 2^-126.
///
/// The product's exponent is 1, so that it is kept to 2^-152 and a sticky bit, and `z` is
/// chosen to leave twenty-five ones: 2^-127 - 2^-152, or that and a part the sticky bit holds.
pub fn below_half_the_smallest_normal(count: usize) -> Vec<(u32, u32, u32)> {
    let mut rng = Rng(0x2_0127);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let (x, y) = rng.factors(1);
        // The product in units of 2^-152 (exponent 1, a mantissa of 46 fraction bits), with
        // the bits below in the last one.
        let exact = u64::from(x & 0x7f_ffff | 0x80_0000) * u64::from(y & 0x7f_ffff | 0x80_0000);
        let cut = (exact >> 20) | u64::from(exact & 0xf_ffff != 0);
        // |z| = |x * y| -+ (2^25 - 1) units, which has to be a multiple of 2^-149 and to have
        // the exponent 1 itself.
        let gap = (1u64 << 25) - 1;
        let Some(z) = (if rng.next_u32() & 1 == 0 {
            cut.checked_sub(gap)
        } else {
            Some(cut + gap)
        }) else {
            continue;
        };
        if z % 8 != 0 || !(1 << 26..1 << 27).contains(&z) {
            continue;
        }
        let sign = !(x ^ y) & 0x8000_0000;
        out.push((x, y, sign | (1 << 23) | ((z >> 3) as u32 & 0x7f_ffff)));
    }
    out
}

/// `(x, y, z)` whose terms have exponents of 0 to 3 and mostly cancel, so that the sum falls
/// on either side of 2^-126, 2^-127 and below.
pub fn near_the_smallest_normal(count: usize) -> Vec<(u32, u32, u32)> {
    let mut rng = Rng(0x2_0126);
    (0..count)
        .map(|_| {
            let exponent = rng.next_u32() % 4;
            let (x, y) = rng.factors(exponent);
            let z = (!(x ^ y) & 0x8000_0000)
                | ((rng.next_u32() % 4) << 23)
                | (rng.next_u32() & 0x7f_ffff);
            (x, y, z)
        })
        .collect()
}
