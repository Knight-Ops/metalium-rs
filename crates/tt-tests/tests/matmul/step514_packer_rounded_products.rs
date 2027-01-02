//! A product's BF16 result rounded by the packer (`Bf16Rounding::TiesAway`, the performance contract's).
//!
//! The Matrix Unit leaves each sum in `Dst` as FP32, and the packer rounds it as it reads `Dst`. The
//! specification gives the result for every sum the unit can leave (`Packers/FormatConversion.md`,
//! `RoundExp8`; `MatrixUnitArithmetic.md`, `LanePairResult`: no NaN, no subnormal and no `-0`), so the gates
//! hold it bit for bit, and apart from that model to the error that any rounding to nearest has: half a unit
//! in the last place of a BF16 value.
//!
//! - **Every BF16 value** (`every_bf16_value_is_rounded_to_the_nearest`): all 65,536 patterns times factors
//!   of a few bits, whose exact products F64 holds. That has every tie, both signs, sums past the largest
//!   BF16 value, infinities, NaNs, subnormals and zeros.
//! - **Every schedule** (`every_schedule_rounds_its_sums_once`): the F32 product of the same operands is the
//!   sum that each result must be the nearest value of, whether `K` is whole or carried over chunks, which a
//!   rounding of a partial would break.
//!
//! On silicon alone: ttsim wants `ALU_FORMAT_SPEC_REG2_Dstacc` to name the format, in a word that the unpack
//! role writes too (divergence row 131). `step513_packer_rounding` holds the pack by itself on both.
//!
//! The controls are the two other ways to make a BF16 result: ties to even, which must differ at ties and
//! only there, and no rounding, which the packer cuts and which must break the bound.
//!
//! `rates` times the products under both roundings.

use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::kernel::Out;
use tt_kernels::tensor::{self, Bf16Rounding, BlockStream, DramTensor, Elem, Pad, ResultAs};
use tt_tests::backend::{with_session, with_tiles, Sess};
use tt_tests::data::lcg_word;

const PACKER: ResultAs = ResultAs {
    elem: Elem::BF16,
    rounding: Bf16Rounding::TiesAway,
    sums: tt_kernels::tensor::SumOrder::Ascending,
};

const BUDGET: u64 = 1 << 40;

/// The packer's rounding of a sum that is normal, zero or infinite: to nearest, ties away from zero.
fn ties_away(x: u32) -> u16 {
    (x.wrapping_add(0x8000) >> 16) as u16
}

fn ties_even(x: u32) -> u16 {
    (x.wrapping_add(0x7fff + (x >> 16 & 1)) >> 16) as u16
}

fn value(x: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(x) << 16))
}

/// Half a unit in the last place of the BF16 values about `x`, a finite normal value.
fn half_ulp(x: f64) -> f64 {
    let exponent = (x.abs().to_bits() >> 52) as i32 - 1023;
    2f64.powi(exponent - 8)
}

/// Whether `got` is as near `exact` as a BF16 value can be. Past the largest one the nearest is infinity,
/// from half a unit above it on.
fn is_nearest(got: u16, exact: f64) -> bool {
    let largest = value(0x7f7f);
    match value(got).is_infinite() {
        true => exact.abs() >= largest + half_ulp(largest) && exact.signum() == value(got).signum(),
        false => (value(got) - exact).abs() <= half_ulp(exact),
    }
}

fn product(s: &mut Sess<'_>, a: &DramTensor, b: &DramTensor, out: ResultAs) -> DramTensor {
    let how = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
    s.matmul_dram_as(a, b, how, BUDGET, out).unwrap()
}

/// A product's sums: the F32 result's bits.
fn sums(s: &mut Sess<'_>, a: &DramTensor, b: &DramTensor) -> Vec<u32> {
    let c = product(s, a, b, Elem::F32.into());
    let bits = s.download_bits(&c).unwrap();
    s.free(c).unwrap();
    bits
}

fn rounded(s: &mut Sess<'_>, a: &DramTensor, b: &DramTensor) -> Vec<u16> {
    let c = product(s, a, b, PACKER);
    assert_eq!(c.elem, Elem::BF16);
    let bits = s.download_bf16(&c.as_bf16().unwrap()).unwrap();
    s.free(c).unwrap();
    bits
}

/// The F32 product rounded by an op of its own, as a schedule that makes no BF16 result has it.
fn rounded_after(s: &mut Sess<'_>, a: &DramTensor, b: &DramTensor) -> Vec<u16> {
    let wide = product(s, a, b, Elem::F32.into());
    let c = s.bf16_from_sums(&wide, PACKER.rounding).unwrap();
    let bits = s.download_bf16(&c.as_bf16().unwrap()).unwrap();
    for t in [wide, c] {
        s.free(t).unwrap();
    }
    bits
}

/// The same product cut by the packer, not rounded.
fn cut(s: &mut Sess<'_>, a: &DramTensor, b: &DramTensor) -> Vec<u16> {
    tensor::probe_bf16_result(Out::Bf16Unrounded);
    let bits = rounded(s, a, b);
    tensor::probe_bf16_result(Out::Bf16);
    bits
}

fn first_wrong<T: PartialEq + std::fmt::LowerHex>(
    got: &[T],
    want: &[T],
    of: &[u32],
) -> Option<String> {
    assert_eq!(got.len(), want.len());
    let wrong: Vec<_> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
    let &i = wrong.first()?;
    Some(format!(
        "{} of {} wrong, the first {i}: {:#06x} for {:#06x}, the sum {:#010x}",
        wrong.len(),
        got.len(),
        got[i],
        want[i],
        of[i]
    ))
}

/// Few-bit factors: 1, one more bit (a tie for every odd mantissa), a product just under a power of two that
/// rounds up to it (`181 * 181 = 2^15 - 7`), both signs, and scales that reach past both ends of the range.
const FACTORS: [f32; 8] = [
    1.0,
    1.5,
    -1.0078125,
    1.4140625,
    -1.9921875,
    1.1640625,
    -65536.0,
    1.0 / 65536.0,
];

#[test]
fn every_bf16_value_is_rounded_to_the_nearest() {
    with_tiles(2, |s| {
        let patterns: Vec<u16> = (0..=u16::MAX).collect();
        let (rows, cols) = (patterns.len(), FACTORS.len());
        let a = s.upload_bf16(&patterns, rows, 1).unwrap();
        let a = DramTensor::from_bf16(a, Pad::Zero);
        let b = s.upload(&FACTORS, 1, cols).unwrap();
        let sums = sums(s, &a, &b);
        let got = rounded(s, &a, &b);

        // What makes the packer's NaNs, subnormals and zeros no matter: the unit leaves none of them.
        for (i, &x) in sums.iter().enumerate() {
            let (exponent, mantissa) = (x >> 23 & 0xff, x & 0x7f_ffff);
            let left = match exponent {
                0 => x == 0,
                0xff => mantissa == 0,
                _ => true,
            };
            assert!(
                left,
                "{:#06x} times {}: {x:#010x}",
                i / cols,
                FACTORS[i % cols]
            );
        }
        let want: Vec<u16> = sums.iter().map(|&x| ties_away(x)).collect();
        assert_eq!(first_wrong(&got, &want, &sums), None);
        let after = rounded_after(s, &a, &b);
        assert_eq!(
            first_wrong(&after, &want, &sums),
            None,
            "by an op of its own"
        );

        // Apart from the F32 product, where the unit holds the whole of the exact one
        // (`LaneSumOfProducts`): it reads a subnormal operand as zero, and a fidelity phase's exponent is up
        // to 12 under its product's, so below 2^-114 a phase may be lost to underflow.
        let exact = |i: usize| {
            let a = value(patterns[i / cols]);
            let exact = a * f64::from(FACTORS[i % cols]);
            let whole = a.abs() >= f64::from(f32::MIN_POSITIVE) && exact.abs() >= 2f64.powi(-114);
            (exact.is_finite() && whole).then_some(exact)
        };
        let (mut held, mut ties, mut overflowed) = (0, 0, 0);
        for (i, &x) in got.iter().enumerate() {
            let Some(exact) = exact(i) else { continue };
            assert!(is_nearest(x, exact), "{x:#06x} for {exact:e}");
            held += 1;
            ties += usize::from((value(x) - exact).abs() == half_ulp(exact));
            overflowed += usize::from(value(x).is_infinite() && exact.abs() < 2f64.powi(128));
        }
        assert!(held > got.len() / 2 && ties > 10_000 && overflowed > 0);

        let even: Vec<u16> = sums.iter().map(|&x| ties_even(x)).collect();
        let differ = |i: &usize| got[*i] != even[*i];
        let apart: Vec<usize> = (0..got.len()).filter(differ).collect();
        assert!(!apart.is_empty(), "ties to even gives the same");
        assert!(apart.iter().all(|&i| sums[i] & 0xffff == 0x8000));
        let cut = cut(s, &a, &b);
        let far = |i: &usize| exact(*i).is_some_and(|exact| !is_nearest(cut[*i], exact));
        let far = (0..cut.len()).filter(far).count();
        assert!(far > 10_000, "{far} of a cut result past the bound");
        println!("MEASURE packer rounding: {held} held to the exact product, {ties} ties, {overflowed} rounded to infinity");
        for t in [a, b] {
            s.free(t).unwrap();
        }
    });
}

/// A schedule a product takes ([`set`]).
#[derive(Clone, Copy, Debug)]
enum Schedule {
    Blocks,
    Stream,
    Subblocked,
    Looped,
    WrittenOut,
}

fn set<T: tt_device::Transport>(s: &mut Session<T>, schedule: Schedule) {
    use tt_kernels::matmul::{set_block_loops, set_dst_subblocks};
    s.set_block_stream(match schedule {
        Schedule::Subblocked | Schedule::Looped | Schedule::WrittenOut => {
            BlockStream::Fixed([4, 4, 4])
        }
        Schedule::Blocks | Schedule::Stream => BlockStream::Off,
    });
    set_dst_subblocks(matches!(schedule, Schedule::Subblocked));
    set_block_loops(matches!(schedule, Schedule::Looped));
    let streams = matches!(schedule, Schedule::Stream);
    s.set_matmul_k_block_limit(std::num::NonZeroUsize::new(16).filter(|_| streams));
    s.set_streamed_k(streams);
}

/// What `B` is stored in.
#[derive(Clone, Copy, Debug)]
enum Stored {
    F32,
    Bf16,
    Bfp8,
}

/// Values of every mantissa bit and a few exponents, so that sums round.
fn floats(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let value = |_| {
        let h = lcg_word(&mut state);
        f32::from_bits((h & 0x807f_ffff) | (0x7b + (h >> 23 & 7)) << 23)
    };
    (0..n).map(value).collect()
}

fn bf16s(n: usize, seed: u64) -> Vec<u16> {
    let high = |v: f32| (v.to_bits() >> 16) as u16;
    floats(n, seed).into_iter().map(high).collect()
}

fn upload(s: &mut Sess<'_>, stored: Stored, [k, n]: [usize; 2], seed: u64) -> DramTensor {
    match stored {
        Stored::F32 => s.upload(&floats(k * n, seed), k, n).unwrap(),
        Stored::Bf16 => s.upload_bf16_weight(&bf16s(k * n, seed), k, n).unwrap(),
        Stored::Bfp8 => {
            let format = tt_kernels::bfp::BfpFormat::Bfp8;
            s.upload_bfp(&floats(k * n, seed), k, n, format).unwrap()
        }
    }
}

#[test]
fn every_schedule_rounds_its_sums_once() {
    use Schedule::*;
    let cases: &[(Schedule, [usize; 3], Elem, Stored)] = &[
        (Blocks, [67, 300, 200], Elem::F32, Stored::F32),
        (Blocks, [67, 300, 200], Elem::BF16, Stored::Bf16),
        (Blocks, [1, 1024, 384], Elem::BF16, Stored::Bf16),
        (Stream, [1, 2048, 96], Elem::BF16, Stored::Bf16),
        (Subblocked, [128, 512, 128], Elem::BF16, Stored::Bf16),
        (Subblocked, [96, 256, 100], Elem::F32, Stored::F32),
        (Looped, [128, 512, 128], Elem::BF16, Stored::Bf16),
        (WrittenOut, [128, 512, 128], Elem::BF16, Stored::Bf16),
        (Blocks, [1, 2048, 512], Elem::BF16, Stored::Bfp8),
        (Subblocked, [256, 1024, 256], Elem::BF16, Stored::Bfp8),
    ];
    with_tiles(2, |s| {
        let [mut away, mut far] = [0; 2];
        for (case, &(schedule, [m, k, n], a_elem, stored)) in cases.iter().enumerate() {
            let what = format!("{schedule:?} [{m}, {k}] {a_elem:?} @ [{k}, {n}] {stored:?}");
            set(s, schedule);
            let seed = 2 * case as u64 + 1;
            let a = match a_elem {
                Elem::BF16 => {
                    let a = s.upload_bf16(&bf16s(m * k, seed), m, k).unwrap();
                    DramTensor::from_bf16(a, Pad::Zero)
                }
                _ => s.upload(&floats(m * k, seed), m, k).unwrap(),
            };
            let seed = seed + 100;
            let b = upload(s, stored, [k, n], seed);
            let sums = sums(s, &a, &b);
            let want: Vec<u16> = sums.iter().map(|&x| ties_away(x)).collect();
            let got = rounded(s, &a, &b);
            if let Some(wrong) = first_wrong(&got, &want, &sums) {
                panic!("{what}: {wrong}");
            }
            let of = |i: usize| f64::from(f32::from_bits(sums[i]));
            assert!((0..got.len()).all(|i| is_nearest(got[i], of(i))), "{what}");
            away += (0..got.len())
                .filter(|&i| got[i] != ties_even(sums[i]))
                .count();
            let cut = cut(s, &a, &b);
            far += (0..cut.len())
                .filter(|&i| !is_nearest(cut[i], of(i)))
                .count();
            // Again, after the other forms of the same product: each has programs of its own.
            assert_eq!(rounded(s, &a, &b), got, "{what}: again");
            assert_eq!(rounded_after(s, &a, &b), got, "{what}: by an op of its own");
            for t in [a, b] {
                s.free(t).unwrap();
            }
        }
        assert!(far > 0, "no cut result past the bound");
        println!("MEASURE packer rounding of schedules: {away} unlike ties to even, {far} cut ones past the bound");
    });
}

/// A product's time on every unit under each rounding and with none, in a trace, each arm twice.
#[test]
#[ignore = "a bench: cargo xtask bench --filter step514_packer_rounded_products::rates"]
fn rates() {
    use Fidelity::{HiFi2, HiFi4, Lo};
    let cases = [
        ([2240, 8192, 2304], Stored::Bfp8, Lo),
        ([2240, 8192, 2304], Stored::Bfp8, HiFi2),
        ([2048, 8192, 2048], Stored::Bf16, HiFi2),
        ([2048, 8192, 2048], Stored::Bf16, HiFi4),
        ([512, 1024, 2048], Stored::Bfp8, HiFi2),
        ([512, 1024, 2048], Stored::Bfp8, HiFi4),
        ([32, 2048, 6144], Stored::Bfp8, HiFi4),
    ];
    with_session(TileChoice::All, |s| {
        s.set_batching(true).unwrap();
        // The copies timed do not depend on each other: a model's product follows what made its operands.
        s.set_barrier_prune(false);
        for ([m, k, n], stored, fidelity) in cases {
            let a = s.upload_bf16(&bf16s(m * k, 11), m, k).unwrap();
            let a = DramTensor::from_bf16(a, Pad::Zero);
            let b = upload(s, stored, [k, n], 13);
            // What no rounding at all would take: the packer cuts.
            const CUT: Out = Out::Bf16Unrounded;
            let arms = [
                (Out::Bf16, Elem::BF16.into()),
                (Out::Bf16, PACKER),
                (CUT, PACKER),
            ];
            for (packed, out) in arms.into_iter().cycle().take(2 * arms.len()) {
                tensor::probe_bf16_result(packed);
                let us = tt_tests::bench::trace_slope_us(s, 3, 2, 7, |s| {
                    let how = (SrcRoute::Tf32FromFp32, fidelity);
                    let c = s.matmul_dram_as(&a, &b, how, BUDGET, out).unwrap();
                    s.free(c).unwrap();
                });
                let tflops = 2.0 * (m * k * n) as f64 / us / 1e6;
                let how = match packed {
                    CUT => "cut".into(),
                    _ => format!("{:?}", out.rounding),
                };
                println!("MEASURE [{m}, {k}] BF16 @ [{k}, {n}] {stored:?} {fidelity:?}, {how}: {us:.1} us, {tflops:.1} TFLOPS");
            }
            tensor::probe_bf16_result(Out::Bf16);
            for t in [a, b] {
                s.free(t).unwrap();
            }
        }
    });
}
