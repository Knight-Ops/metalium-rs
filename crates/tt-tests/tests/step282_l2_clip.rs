//! An L2 clip as one op on `Tt` (`docs/plans/inkling-speed.md` phase 4b): burn-fusion's chain
//! fuser recognises `x * min(t / (|x| + eps), 1)`, `|x|` the L2 norm over the last dimension
//! (Inkling's `Inkling2LoopL2Clip`, a QK-clip) as Burn composes it -- `x * x`, the sum, `sqrt`,
//! `+ eps`, `recip`, `* t`, and `clamp_max(1)`, which reaches burn-fusion as Burn's default
//! composition, `greater_elem` and `mask_fill` -- and runs the factor as one kernel (`tt_kernels::sfpu::norm::Statistic::L2Clip`),
//! then the product: two ops where there were nine.
//!
//! The claims:
//! - **Bit for bit `TtBackend`'s ops** for the lowered composition: a decode step's query and key
//!   heads (`[1, 1, 16, 64]`, `[1, 1, 4, 128]`), several positions, a ragged width, several tile
//!   rows; Inkling's thresholds (`22.63`, `8`, `4`, `2`) and others, factors clamped and not; over
//!   signed zeros, subnormals, and a NaN or an infinity in one element of a row (its factor a NaN
//!   or zero). The kernel's unit gate (`sfpu::norm`) holds its programs to the composed ops'
//!   programs on the specification's model, with negative controls.
//! - **One op:** the factor runs as `tt_l2_clip`, with no `float_sum_dim`, `float_sqrt`,
//!   `float_recip`, `float_greater_elem` or `float_mask_fill`.
//! - **Negative controls**, each correct and not fused: a sum over another dimension, and a clip
//!   whose factor is read again afterwards. And `TtBackend`'s own `clamp_max` (`CLAMP_MAX`, a NaN
//!   clamped to the bound) gives other bits on the rows with a NaN: the gate tells the two
//!   clamps apart.

use std::collections::HashMap;

use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use burn_tt::{Tt, TtBackend, TtDevice};
use tt_tests::burn_device::{with_device, Config};

fn values(n: usize, seed: u32, specials: bool) -> Vec<f32> {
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

fn tensor<B: Backend<Device = TtDevice>>(
    v: &[f32],
    shape: [usize; 4],
    d: &TtDevice,
) -> Tensor<B, 4> {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), d)
}

fn bits<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// The factor up to its clamp, as Inkling writes it.
fn unclamped<B: Backend, const D: usize>(x: Tensor<B, D>, t: f64) -> Tensor<B, D> {
    let norm = (x.clone() * x).sum_dim(D - 1).sqrt();
    norm.add_scalar(1e-6).recip().mul_scalar(t)
}

/// Inkling's `l2_clip`, as written there.
fn l2_clip<B: Backend, const D: usize>(x: Tensor<B, D>, t: f64) -> Tensor<B, D> {
    x.clone() * unclamped(x, t).clamp_max(1.0)
}

/// [`l2_clip`] with its `clamp_max` as Burn's default composes it (burn-fusion has no `clamp_max`).
fn lowered<B: Backend, const D: usize>(x: Tensor<B, D>, t: f64) -> Tensor<B, D> {
    let factor = unclamped(x.clone(), t);
    let over = factor.clone().greater_elem(1.0);
    x * factor.mask_fill(over, 1.0)
}

/// `(calls, jobs)` of each Burn op `f` ran, on every thread.
fn reported<R>(f: impl FnOnce() -> R) -> (R, HashMap<&'static str, (u64, u64)>) {
    burn_tt::report_reset();
    let r = f();
    let ops = burn_tt::report()
        .0
        .iter()
        .map(|s| (s.op, (s.calls, s.jobs)))
        .collect();
    (r, ops)
}

fn assert_bits(what: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        panic!(
            "{what}: {differ} of {} differ; first at {i}: {:#010x} for {:#010x}",
            got.len(),
            got[i],
            want[i]
        );
    }
}

const SHAPES: [([usize; 4], bool); 6] = [
    ([1, 1, 16, 64], false),
    ([1, 1, 16, 64], true),
    ([1, 1, 4, 128], true),
    ([1, 3, 8, 64], true),
    ([1, 1, 5, 37], true),
    ([1, 2, 33, 96], true),
];

#[test]
fn an_l2_clip_is_tt_backends_ops_bit_for_bit() {
    with_device(Config::default(), |d| {
        for (shape, specials) in SHAPES {
            let n: usize = shape.iter().product();
            let v = values(n, n as u32 + specials as u32, specials);
            for t in [22.627416997969522, 8.0, 4.0, 2.0, 0.03, 150.0] {
                let what = format!("{shape:?}, t {t}, specials {specials}");
                let want = bits(lowered(tensor::<TtBackend>(&v, shape, &d), t));
                burn_tt::reset_fusion_counters();
                let (got, ops) = reported(|| bits(l2_clip(tensor::<Tt>(&v, shape, &d), t)));
                assert_bits(&what, &got, &want);
                assert_eq!(burn_tt::fused_count("tt_l2_clip"), 1, "{what}: fused");
                let calls = |op: &str| ops.get(op).map_or(0, |s| s.0);
                assert_eq!(calls("tt_l2_clip"), 1, "{what}: one op");
                for op in [
                    "float_sum_dim",
                    "float_sqrt",
                    "float_recip",
                    "float_greater_elem",
                    "float_mask_fill",
                ] {
                    assert_eq!(calls(op), 0, "{what}: ran {op}");
                }
            }
        }
    });
}

/// Not an L2 clip, and correct: a sum over another dimension, and a factor read again after the
/// product (it has no handle outside the fused op). And the clamp told apart: `TtBackend`'s
/// `clamp_max` gives the bound where the factor is a NaN, the lowered one keeps the NaN.
#[test]
fn near_misses_run_as_their_ops_and_the_clamps_differ() {
    with_device(Config::default(), |d| {
        let shape = [1, 2, 33, 96];
        let v = values(shape.iter().product(), 5, true);
        let t = 8.0;

        let across = |x: Tensor<Tt, 4>| {
            let factor = (x.clone() * x.clone())
                .sum_dim(2)
                .sqrt()
                .add_scalar(1e-6)
                .recip()
                .mul_scalar(t)
                .clamp_max(1.0);
            x * factor
        };
        let want = {
            let x = tensor::<TtBackend>(&v, shape, &d);
            let factor = (x.clone() * x.clone())
                .sum_dim(2)
                .sqrt()
                .add_scalar(1e-6)
                .recip()
                .mul_scalar(t);
            let over = factor.clone().greater_elem(1.0);
            bits(x * factor.mask_fill(over, 1.0))
        };
        burn_tt::reset_fusion_counters();
        assert_bits("across", &bits(across(tensor::<Tt>(&v, shape, &d))), &want);
        assert_eq!(
            burn_tt::fused_count("tt_l2_clip"),
            0,
            "a sum over rows fused"
        );

        burn_tt::reset_fusion_counters();
        let x = tensor::<Tt>(&v, shape, &d);
        let factor = unclamped(x.clone(), t).clamp_max(1.0);
        let clipped = x * factor.clone();
        let (got, kept) = (bits(clipped), bits(factor));
        assert_eq!(burn_tt::fused_count("tt_l2_clip"), 0, "a kept factor fused");
        let want = bits(lowered(tensor::<TtBackend>(&v, shape, &d), t));
        assert_bits("kept factor", &got, &want);
        assert_eq!(kept.len(), shape[..3].iter().product::<usize>());

        let fused = bits(l2_clip(tensor::<Tt>(&v, shape, &d), t));
        let clamped = bits(l2_clip(tensor::<TtBackend>(&v, shape, &d), t));
        let differ = fused.iter().zip(&clamped).filter(|(a, b)| a != b).count();
        assert!(
            differ > 0,
            "`CLAMP_MAX` and the lowered clamp agree on every row with a NaN"
        );
        assert!(fused
            .iter()
            .zip(&clamped)
            .filter(|(a, b)| a != b)
            .all(|(a, _)| f32::from_bits(*a).is_nan()));
    });
}
