//! Ports of the Vector Unit's documented functional models, beyond `SFPMAD`'s
//! (which is [`super::fma_bh`]).
//!
//! Each is a function of one lane's bits, transcribed from its instruction
//! page, and held to the page's own C -- extracted from the pinned tree and
//! compiled by `tt-tests/build.rs` -- by `sfpu_models_oracle`.
//! The lookup tables were copied out of the page by script, not by hand, and
//! the oracle compares every input that reaches them.

/// `SFPARECIP.md`'s `ApproxRecip`: a reciprocal good to `0.9944 < r·x <
/// 1.0054` for `2^-126 <= x < 2^126` (a positive FP32), infinity below that
/// range and zero above it. The seed for a Newton refinement.
pub const fn approx_recip(x: u32) -> u32 {
    if x < 0x0080_0000 {
        0x7f80_0000
    } else if x < 0x7e80_0000 {
        ((253 - (x >> 23)) << 23) | ((RECIP_LUT[((x >> 16) & 0x7f) as usize] as u32) << 16)
    } else {
        0
    }
}

/// `SFPARECIP.md`'s `ApproxExp`: `e^x` to `0.9922 < r/e^x < 1.016` for
/// `0 <= x < 2` (a positive FP32), and nothing useful from 2 up.
pub const fn approx_exp(x: u32) -> u32 {
    if x < 0x0080_0000 {
        0x3f80_0000
    } else if x < 0x3c80_0000 {
        0x3f81_0000 | (x & 0xffff)
    } else if x < 0x3f32_0000 {
        0x3f80_0000 | ((EXP_LUT[((x >> 16) - 0x3c80) as usize] as u32) << 16) | (x & 0xffff)
    } else if x < 0x4000_0000 {
        0x4000_0000 | ((EXP_LUT[((x >> 16) - 0x3c80) as usize] as u32) << 16) | (x & 0xffff)
    } else {
        0x4080_0000 | (x & 0xffff)
    }
}

/// `SFPARECIP`'s modes (`SFPARECIP_MOD1_*`).
pub mod arecip_mod1 {
    pub const RECIP: u32 = 0;
    pub const COND_RECIP: u32 = 1;
    pub const EXP: u32 = 2;
}

/// One lane of `SFPARECIP`: `c` is `LReg[VC]`, `b` is `LReg[VB]` (read only by
/// `COND_RECIP`, which gives `c` itself where `b` is not negative). Any `mod1`
/// past `EXP` acts as `EXP`.
pub const fn arecip(mod1: u32, b: u32, c: u32) -> u32 {
    let sign = c & 0x8000_0000;
    match mod1 {
        arecip_mod1::RECIP => sign + approx_recip(c - sign),
        arecip_mod1::COND_RECIP => {
            if (b as i32) < 0 {
                approx_recip(c - sign)
            } else {
                c
            }
        }
        _ => sign + approx_exp(c - sign),
    }
}

/// `SFPLE.md`'s (and `SFPGT`'s, `SFPSWAP`'s) `SignMagIsSmaller`: `c < d`, each
/// read as a sign-magnitude integer -- for FP32, the total order `-NaN < -inf
/// < ... < -0 < +0 < ... < +inf < +NaN`, which is not IEEE's: `-0 < +0`, and
/// NaNs are ordered.
pub const fn sign_mag_is_smaller(c: u32, d: u32) -> bool {
    let c = c ^ (((c as i32) >> 30) as u32 >> 1);
    let d = d ^ (((d as i32) >> 30) as u32 >> 1);
    (c as i32) < (d as i32)
}

/// `SFPLUT.md`'s `Lut8ToFp32`: one sign bit, a three-bit exponent `2^-e`, four
/// mantissa bits; `0xff` is zero.
pub const fn lut8_to_fp32(x: u8) -> u32 {
    if x == 0xff {
        return 0;
    }
    let (sign, exp, man) = ((x >> 7) as u32, ((x >> 4) & 7) as u32, (x & 0xf) as u32);
    (sign << 31) | ((127 - exp) << 23) | (man << 19)
}

/// `SFPLUTFP32.md`'s `Lut16ToFp32`: FP16's fields, but exponent 0 is a normal
/// binade (no denormals, no zero) and exponent 31 is a signed zero (no
/// infinity, no NaN).
pub const fn lut16_to_fp32(x: u16) -> u32 {
    let (sign, exp, man) = (
        (x >> 15) as u32,
        ((x >> 10) & 0x1f) as u32,
        (x & 0x3ff) as u32,
    );
    (sign << 31) | ((if exp == 0x1f { 0 } else { 112 + exp }) << 23) | (man << 13)
}

/// One lane of `SFPLUT` (`SFPLUT.md`): `l3` is `LReg[3]`, `coeffs` the
/// register its magnitude picks (`LReg[0]` below 1.0, `LReg[1]` below 2.0,
/// `LReg[2]` otherwise -- chosen by the caller, which holds the three), the
/// product-sum `Lut8ToFp32(coeffs >> 8) * |l3| + Lut8ToFp32(coeffs)` by
/// `SFPMAD`'s arithmetic, and `l3`'s sign if `retain_sign`.
pub const fn lut(coeffs: u32, l3: u32, retain_sign: bool) -> u32 {
    let b = l3 & 0x7fff_ffff;
    let a = lut8_to_fp32(((coeffs >> 8) & 0xff) as u8);
    let c = lut8_to_fp32((coeffs & 0xff) as u8);
    let d = super::fma_bh(a, b, c);
    if retain_sign {
        (d & 0x7fff_ffff) | (l3 & 0x8000_0000)
    } else {
        d
    }
}

/// Which of `LReg[0..3]` `SFPLUT` and `SFPLUTFP32` read for `|l3|`: 0 below
/// 1.0, 1 below 2.0, 2 otherwise (a NaN magnitude compares above both).
pub const fn lut_index(l3: u32) -> usize {
    let b = l3 & 0x7fff_ffff;
    if b < 0x3f80_0000 {
        0
    } else if b < 0x4000_0000 {
        1
    } else {
        2
    }
}

/// `SFPLUTFP32`'s table formats (`SFPLUTFP32_MOD1_*`, without the sign bit).
pub mod lutfp32_mod1 {
    pub const FP32_3ENTRY_TABLE: u32 = 0;
    pub const FP16_6ENTRY_TABLE1: u32 = 2;
    pub const FP16_6ENTRY_TABLE2: u32 = 3;
    /// Overlaps `INDIRECT_VD` (8): the result goes to `LReg[LReg[7] & 15]`.
    pub const FP16_3ENTRY_TABLE: u32 = 10;
    pub const SGN_RETAIN: u32 = 4;
    pub const INDIRECT_VD: u32 = 8;
}

/// One lane of `SFPLUTFP32` (`SFPLUTFP32.md`): `l` holds the lane's
/// `LReg[0..8]`, `mod1` the instruction's. The value only; where it goes
/// (`VD`, or `LReg[LReg[7] & 15]` when `mod1` has `INDIRECT_VD`) is the
/// caller's.
pub const fn lutfp32(mod1: u32, l: &[u32; 8]) -> u32 {
    use lutfp32_mod1::*;
    let l3 = l[3];
    let b = l3 & 0x7fff_ffff;
    let i = lut_index(l3);
    let (a, c) = if mod1 & FP16_6ENTRY_TABLE1 != 0 {
        if mod1 & FP16_3ENTRY_TABLE == FP16_3ENTRY_TABLE {
            (
                lut16_to_fp32((l[i] >> 16) as u16),
                lut16_to_fp32((l[i] & 0xffff) as u16),
            )
        } else {
            let cut = if mod1 & FP16_6ENTRY_TABLE2 == FP16_6ENTRY_TABLE2 {
                0x4080_0000 // 4.0
            } else {
                0x4040_0000 // 3.0
            };
            let j = if b < 0x3f00_0000 {
                0
            } else if b < 0x3f80_0000 {
                16
            } else if b < 0x3fc0_0000 {
                0
            } else if b < 0x4000_0000 {
                16
            } else if b < cut {
                0
            } else {
                16
            };
            (
                lut16_to_fp32(((l[i] >> j) & 0xffff) as u16),
                lut16_to_fp32(((l[4 + i] >> j) & 0xffff) as u16),
            )
        }
    } else {
        (l[i], l[4 + i])
    };
    let d = super::fma_bh(a, b, c);
    if mod1 & SGN_RETAIN != 0 {
        (d & 0x7fff_ffff) | (l3 & 0x8000_0000)
    } else {
        d
    }
}

/// One lane of `SFPMUL24` (`SFPMUL24.md`, Blackhole only) with `VC` the zero
/// constant -- the only form offered: a non-zero `c` adds the page's
/// `NonContractualBehavior` shift-add. The low 23 bits of the product of `a`
/// and `b`'s low 23 bits, or its high bits above them if `upper`.
pub const fn mul24(a: u32, b: u32, upper: bool) -> u32 {
    if upper {
        (((a & 0x7f_ffff) as u64 * (b & 0x7f_ffff) as u64) >> 23) as u32
    } else {
        a.wrapping_mul(b) & 0x7f_ffff
    }
}

/// One lane of `SFPCAST` from a sign-magnitude integer to FP32, rounding to
/// nearest, ties to even (`SFPCAST_IntFloat.md`, `SFPCAST_MOD1_SM32_TO_FP32_RNE`).
pub const fn cast_sm32_to_fp32_rne(c: u32) -> u32 {
    let sign = c & 0x8000_0000;
    let mag = c & 0x7fff_ffff;
    let lz = if mag != 0 { mag.leading_zeros() } else { 157 };
    let norm = mag << (lz & 31);
    let mut d = sign.wrapping_add((157 - lz) << 23).wrapping_add(norm >> 8);
    if norm & 0x80 != 0 && norm & 0x17f != 0 {
        d = d.wrapping_add(1);
    }
    d
}

const RECIP_LUT: [u8; 128] = [
    127, 125, 123, 121, 119, 117, 116, 114, 112, 110, 109, 107, 105, 104, 102, 100, 99, 97, 96, 94,
    93, 91, 90, 88, 87, 85, 84, 83, 81, 80, 79, 77, 76, 75, 74, 72, 71, 70, 69, 68, 66, 65, 64, 63,
    62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 40,
    39, 38, 37, 36, 35, 35, 34, 33, 32, 31, 31, 30, 29, 28, 28, 27, 26, 25, 25, 24, 23, 23, 22, 21,
    21, 20, 19, 19, 18, 17, 17, 16, 15, 15, 14, 14, 13, 12, 12, 11, 11, 10, 9, 9, 8, 8, 7, 7, 6, 5,
    5, 4, 4, 3, 3, 2, 2, 1, 1, 0,
];

const EXP_LUT: [u8; 896] = [
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
    11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 20,
    20, 20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23,
    23, 23, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 26, 26, 26, 26, 26, 26, 27, 27,
    27, 27, 27, 27, 27, 28, 28, 28, 28, 28, 28, 28, 29, 29, 29, 29, 29, 29, 30, 30, 30, 30, 30, 30,
    30, 31, 31, 31, 31, 31, 31, 32, 32, 32, 32, 32, 32, 33, 33, 33, 33, 33, 33, 33, 34, 34, 34, 34,
    34, 34, 35, 35, 35, 35, 35, 35, 36, 36, 36, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 40, 40,
    40, 41, 41, 41, 42, 42, 42, 43, 43, 43, 44, 44, 44, 45, 45, 45, 46, 46, 46, 47, 47, 47, 48, 48,
    49, 49, 49, 50, 50, 50, 51, 51, 51, 52, 52, 52, 53, 53, 53, 54, 54, 54, 55, 55, 56, 56, 56, 57,
    57, 57, 58, 58, 58, 59, 59, 60, 60, 60, 61, 61, 61, 62, 62, 63, 63, 63, 64, 64, 64, 65, 65, 66,
    66, 66, 67, 67, 67, 68, 68, 69, 69, 69, 70, 70, 71, 71, 71, 72, 72, 72, 73, 73, 74, 74, 74, 75,
    75, 76, 76, 76, 77, 77, 78, 78, 78, 79, 79, 80, 80, 80, 81, 81, 82, 82, 83, 83, 84, 85, 86, 87,
    88, 88, 89, 90, 91, 92, 93, 94, 94, 95, 96, 97, 98, 99, 100, 101, 101, 102, 103, 104, 105, 106,
    107, 108, 109, 110, 111, 112, 113, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124,
    125, 126, 127, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13, 14, 15, 15, 16, 16, 17, 17, 18, 19, 19, 20, 20, 21, 21, 22, 23, 23, 24, 24, 25, 26, 26,
    27, 27, 28, 29, 29, 30, 31, 31, 32, 32, 33, 34, 34, 35, 36, 36, 37, 38, 38, 39, 39, 40, 41, 41,
    42, 43, 43, 44, 45, 45, 47, 48, 50, 51, 52, 54, 55, 57, 58, 60, 61, 63, 64, 66, 67, 69, 70, 72,
    73, 75, 76, 78, 80, 81, 83, 85, 86, 88, 90, 91, 93, 95, 97, 98, 100, 102, 104, 106, 107, 109,
    111, 113, 115, 117, 119, 121, 123, 125, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137,
    139, 140, 141, 142, 143, 144, 145, 146, 147, 149, 150, 151, 152, 153, 155, 156, 157, 158, 159,
    161, 162, 163, 165, 166, 167, 168, 170, 171, 172, 174, 175, 177, 178, 179, 181, 182, 184, 185,
    187, 188, 189, 191, 192, 194, 196, 197, 199, 200, 202, 203, 205, 207, 208, 210, 211, 213, 215,
    216, 218, 220, 222, 223, 225, 227, 229, 230, 232, 234,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The page's own spot values.
    #[test]
    fn the_page_s_examples() {
        assert_eq!(approx_recip(1.0f32.to_bits()), 0.996_093_75f32.to_bits());
        assert_eq!(approx_exp(1.0f32.to_bits()), 2.703_125f32.to_bits());
        assert_eq!(
            arecip(arecip_mod1::RECIP, 0, (-1.0f32).to_bits()),
            (-0.996_093_75f32).to_bits()
        );
        let conditional = |b: f32| {
            let c = (-1.0f32).to_bits();
            f32::from_bits(arecip(arecip_mod1::COND_RECIP, b.to_bits(), c))
        };
        assert_eq!(conditional(-3.0), 0.996_093_75, "the reciprocal of |c|");
        assert_eq!(conditional(3.0), -1.0, "c itself");
    }

    /// `SFPCAST`'s conversion is the correctly rounded one: the host's `as
    /// f32` on the magnitude, with the sign put back (so `-0` stays one).
    #[test]
    fn the_cast_rounds_as_the_host_does() {
        let check = |c: u32| {
            let mag = (c & 0x7fff_ffff) as f32;
            let want = (c & 0x8000_0000) | mag.to_bits();
            assert_eq!(cast_sm32_to_fp32_rne(c), want, "{c:#x}");
        };
        for c in [
            0,
            1,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0001,
            0x00ff_ffff,
            0x0100_0001,
        ] {
            check(c);
        }
        let mut x = 0x1234_5678u32;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            check(x);
            check(x >> (x % 31));
        }
    }

    /// The sign-magnitude order, against the comparison it stands for on the
    /// finite non-zero values and at the points where it differs from IEEE.
    #[test]
    fn the_sign_magnitude_order_is_the_float_order_where_ieee_has_one() {
        let v = [
            -3.5f32,
            -1.0,
            -1e-30,
            1e-30,
            1.0,
            2.0,
            f32::MAX,
            f32::INFINITY,
        ];
        for &a in &v {
            for &b in &v {
                assert_eq!(
                    sign_mag_is_smaller(a.to_bits(), b.to_bits()),
                    a < b,
                    "{a} {b}"
                );
            }
        }
        assert!(sign_mag_is_smaller((-0.0f32).to_bits(), 0.0f32.to_bits()));
        assert!(sign_mag_is_smaller(f32::INFINITY.to_bits(), 0x7fc0_0000));
        assert!(sign_mag_is_smaller(
            0xffc0_0000,
            f32::NEG_INFINITY.to_bits()
        ));
    }

    /// The page's accuracy claims, over every input the tables reach.
    #[test]
    fn the_page_s_bounds_hold() {
        for hi in 0x0080u32..0x7e80 {
            for lo in [0u32, 0x8000, 0xffff] {
                let x = (hi << 16) | lo;
                let r = f64::from(f32::from_bits(approx_recip(x))) * f64::from(f32::from_bits(x));
                assert!(0.9944 < r && r < 1.0054, "{x:#x}: {r}");
            }
        }
        for hi in 0x0080u32..0x4000 {
            let x = (hi << 16) | 0x1234;
            let e = f64::from(f32::from_bits(x)).exp();
            let r = f64::from(f32::from_bits(approx_exp(x))) / e;
            assert!(0.9922 < r && r < 1.016, "{x:#x}: {r}");
        }
    }
}
