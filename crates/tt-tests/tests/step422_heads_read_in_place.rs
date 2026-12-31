//! R1-general step 1 (`restores/r1-general-spec.md`): an RMSNorm over heads read **where they lie**
//! (`burn_tt::rms_norm_heads`, `Session::rms_norm_grouped_blocks_as`,
//! `tt_kernels::tensor::RowSource::Blocks`). Two views reached a norm as copies: attention's q / k
//! heads, a slice of the joined projection (`[t, heads 2d]` sliced to `d` columns a head, then
//! normed per head), and the delta rule's head-major output read token-major (`[heads t, w]`
//! swapped, then the gated norm). Each head is a tile-aligned block of one buffer, so the norm now
//! reads each head's block in place, with no copy made first.
//!
//! The claims, on ttsim (`TtBackend`):
//! - **Bit for bit the copy's norm.** For a sliced view (shared `gamma` `[d]`) and a head-major view
//!   (`gamma` `[heads w]`), the result equals the grouped norm of the materialized copy, bit for bit,
//!   with signed zeros among the values.
//! - **Within the derived bound of burn-flex** (step370's: the device's grouped norm and an IEEE
//!   composition, each within its bound of the exact norm).
//! - **The copy is gone:** `rms_norm_heads_count` moves by one, and no `float_reshape` copy runs.
//! - **What it does not take stays a copy:** a ragged parent (rows not whole tiles) and heads not
//!   whole tiles (`d = 48`): `None`, and the caller's copy path (the composition) runs as before.
//! - **Negative control:** a mis-addressed view (each head's other half, `d..2d`) differs from the
//!   expected norm.
//!
//! And on `Tt` (burn-fusion over `TtBackend`), where a stream runs before anyone can ask how a view
//! lies ([`on_tt_the_heads_are_normed_in_place_and_then_rotated_as_one_op`]): the same two views are
//! normed where they lie, the same bits, and the q heads' `rope` after it is its native op, which it
//! is not on a norm that lays every head's row by itself. Heads whose shapes qualify and which are
//! not blocks (a slice that starts inside a tile) are normed by the operation itself, bit for bit
//! as `TtBackend`'s caller norms them.

#![cfg(not(feature = "silicon"))]

use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData, TensorPrimitive};
use burn_tt::TtBackend;
use tt_tests::burn_device::{with_device, Config};

const EPS: f32 = 1e-6;

/// `u`, F32's unit roundoff.
const U: f64 = 1.0 / (1u64 << 24) as f64;

fn gamma_n(n: usize) -> f64 {
    let nu = n as f64 * U;
    nu / (1.0 - nu)
}

/// step370's bounds: the device's grouped norm of `n` columns, and an IEEE composition's.
fn device_bound(n: usize) -> f64 {
    (0.5 * gamma_n(2 * n + 3) + 3.0 * U + 3.0 * U + U) * (1.0 + 1e-3)
}
fn host_bound(n: usize) -> f64 {
    (0.5 * gamma_n(2 * n + 3) + U + U + 2.0 * U) * (1.0 + 1e-3)
}

/// Values of every finite class but those whose squares leave the normal range.
fn values(seed: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i * 7 + seed).wrapping_mul(2_654_435_761) % 100_003;
            match h % 41 {
                0 => -0.0,
                1 => 0.0,
                _ => ((h % 2001) as f32 / 500.0 - 2.0) * if h % 3 == 0 { -1.0 } else { 1.0 },
            }
        })
        .collect()
}

/// `t` resident on the card, as a model's activations are (a host tensor's slices are host ops).
fn resident<const D: usize>(t: Tensor<TtBackend, D>) -> Tensor<TtBackend, D> {
    let TensorPrimitive::Float(p) = t.into_primitive() else {
        unreachable!()
    };
    p.ensure_resident();
    Tensor::from_primitive(TensorPrimitive::Float(p))
}

fn bits<const D: usize>(t: Tensor<TtBackend, D>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// The grouped norm of the materialized copy: `x` `[1, t, heads, w]` made `[1, t, heads w]`, then
/// `burn_tt::rms_norm_grouped` with `gamma` over every column.
fn copied_norm(x: Tensor<TtBackend, 4>, gamma_full: &Tensor<TtBackend, 1>) -> Vec<u32> {
    let [n, t, heads, w] = x.dims();
    let copy = x.reshape([n, t, heads * w]);
    let y =
        burn_tt::rms_norm_grouped(&copy, gamma_full, w, f64::from(EPS)).expect("the copy's norm");
    bits(y)
}

/// burn-flex's composition of the norm of `x` (`[rows, heads, w]` as values) by head.
fn flex_norm(x: &[f32], heads: usize, w: usize, gamma: &[f32]) -> Vec<f32> {
    use burn_flex::{Flex, FlexDevice};
    let rows = x.len() / (heads * w);
    let t =
        Tensor::<Flex, 3>::from_data(TensorData::new(x.to_vec(), [rows, heads, w]), &FlexDevice);
    let g =
        Tensor::<Flex, 1>::from_data(TensorData::new(gamma.to_vec(), [gamma.len()]), &FlexDevice);
    let g = if gamma.len() == w {
        g.reshape([1, 1, w])
    } else {
        g.reshape([1, heads, w])
    };
    let rms = (t.clone() * t.clone()).mean_dim(2).add_scalar(EPS).sqrt();
    (t / rms * g).into_data().to_vec::<f32>().unwrap()
}

fn within(got: &[u32], flex: &[f32], w: usize, what: &str) {
    let (dev, host) = (device_bound(w), host_bound(w));
    for (i, (&g, &f)) in got.iter().zip(flex).enumerate() {
        let g = f64::from(f32::from_bits(g));
        let limit = (dev + host) * f64::from(f).abs() / (1.0 - host);
        assert!(
            (g - f64::from(f)).abs() <= limit,
            "{what}: {i}: {g} against burn-flex's {f}"
        );
    }
}

#[test]
fn heads_are_normed_where_they_lie_bit_for_bit_the_copys_norm() {
    with_device(Config::default(), |d| {
        // Attention's q heads: a slice of the joined projection, `d` of each head's `2 d` columns.
        let (t, heads, dd) = (64, 3, 64);
        let qg_v = values(1, t * heads * 2 * dd);
        let qg = resident(Tensor::<TtBackend, 3>::from_data(
            TensorData::new(qg_v.clone(), [1, t, heads * 2 * dd]),
            &d,
        ))
        .reshape([1, t, heads, 2 * dd]);
        let gamma_v = values(2, dd);
        let gamma = Tensor::<TtBackend, 1>::from_data(TensorData::new(gamma_v.clone(), [dd]), &d);
        let q = qg.clone().slice([0..1, 0..t, 0..heads, 0..dd]);
        let before = burn_tt::rms_norm_heads_count();
        let (y, report) =
            burn_tt::with_report(|| burn_tt::rms_norm_heads(&q, &gamma, f64::from(EPS)));
        let y = y.expect("the q heads are tile-aligned blocks");
        assert_eq!(
            burn_tt::rms_norm_heads_count() - before,
            1,
            "one call in place"
        );
        assert!(report.op("float_reshape").is_none(), "a reshape's copy ran");
        let got = bits(y);
        let full: Vec<f32> = (0..heads).flat_map(|_| gamma_v.iter().copied()).collect();
        let gamma_full =
            Tensor::<TtBackend, 1>::from_data(TensorData::new(full.clone(), [heads * dd]), &d);
        assert_eq!(
            got,
            copied_norm(q.clone(), &gamma_full),
            "q heads: the copy's norm"
        );
        // And the path it replaces at the model's site (`CenteredNorm::forward`): the copy's
        // `burn_tt::rms_norm`, else its composition `rms(x) * scale`.
        let old = burn_tt::rms_norm(&q, &gamma, f64::from(EPS)).unwrap_or_else(|| {
            let rms = (q.clone() * q.clone()).mean_dim(3).add_scalar(EPS).sqrt();
            q.clone() / rms * gamma.clone().reshape([1, 1, 1, dd])
        });
        assert_eq!(got, bits(old), "q heads: the model's previous path");
        let q_host: Vec<f32> = (0..t)
            .flat_map(|r| {
                let row = &qg_v[r * heads * 2 * dd..(r + 1) * heads * 2 * dd];
                (0..heads).flat_map(move |h| row[h * 2 * dd..h * 2 * dd + dd].to_vec())
            })
            .collect();
        within(
            &got,
            &flex_norm(&q_host, heads, dd, &gamma_v),
            dd,
            "q heads",
        );
        // Negative control: each head's other half, `d..2 d` (a mis-addressed view), differs.
        let other = qg.clone().slice([0..1, 0..t, 0..heads, dd..2 * dd]);
        let wrong =
            bits(burn_tt::rms_norm_heads(&other, &gamma, f64::from(EPS)).expect("also blocks"));
        assert_ne!(wrong, got, "a mis-addressed view gave the same norm");

        // The delta rule's head-major output read token-major: `[1, heads, t, w]` swapped.
        let (heads, w) = (4, 96);
        let hm_v = values(3, heads * t * w);
        let hm = resident(Tensor::<TtBackend, 4>::from_data(
            TensorData::new(hm_v.clone(), [1, heads, t, w]),
            &d,
        ));
        let x = hm.swap_dims(1, 2);
        let gfull_v = values(4, heads * w);
        let gfull =
            Tensor::<TtBackend, 1>::from_data(TensorData::new(gfull_v.clone(), [heads * w]), &d);
        let before = burn_tt::rms_norm_heads_count();
        let y = burn_tt::rms_norm_heads(&x, &gfull, f64::from(EPS))
            .expect("head-major heads are blocks");
        assert_eq!(burn_tt::rms_norm_heads_count() - before, 1);
        let got = bits(y);
        assert_eq!(
            got,
            copied_norm(x.clone(), &gfull),
            "head-major: the copy's norm"
        );
        let tm_host: Vec<f32> = (0..t)
            .flat_map(|r| (0..heads).flat_map(move |h| (0..w).map(move |c| (h, r, c))))
            .map(|(h, r, c)| hm_v[(h * t + r) * w + c])
            .collect();
        within(
            &got,
            &flex_norm(&tm_host, heads, w, &gfull_v),
            w,
            "head-major",
        );

        // What it does not take stays the caller's copy: a ragged parent, and heads of 48 columns.
        let ragged = resident(Tensor::<TtBackend, 3>::from_data(
            TensorData::new(values(5, 40 * 3 * 128), [1, 40, 3 * 128]),
            &d,
        ))
        .reshape([1, 40, 3, 128])
        .slice([0..1, 0..40, 0..3, 0..64]);
        assert!(
            burn_tt::rms_norm_heads(&ragged, &gamma, f64::from(EPS)).is_none(),
            "ragged rows"
        );
        let narrow = resident(Tensor::<TtBackend, 3>::from_data(
            TensorData::new(values(6, 64 * 3 * 96), [1, 64, 3 * 96]),
            &d,
        ))
        .reshape([1, 64, 3, 96])
        .slice([0..1, 0..64, 0..3, 0..48]);
        let g48 = Tensor::<TtBackend, 1>::from_data(TensorData::new(values(7, 48), [48]), &d);
        assert!(
            burn_tt::rms_norm_heads(&narrow, &g48, f64::from(EPS)).is_none(),
            "heads of 48 columns"
        );
    });
}

/// `t` positions' rotary tables for heads of `d` (any values do: `cos` and `sin` differ).
fn tables<B: Backend>(t: usize, d: usize, device: &B::Device) -> [Tensor<B, 4>; 2] {
    [8, 9].map(|seed| {
        Tensor::<B, 4>::from_data(TensorData::new(values(seed, t * d), [1, 1, t, d]), device)
    })
}

/// What a backend made of the heads, its bits by case, with how many norms and ropes ran as their
/// native ops: q heads normed then rotated, the same with each head's other half (the negative
/// control), head-major heads normed token-major with a scale a column, and heads that start 16
/// columns into a tile, with one scale a head and with a scale a column.
fn on_heads<B: Backend>(device: &B::Device) -> Vec<(&'static str, Vec<u32>, [u64; 2])> {
    let (t, heads, d) = (64, 3, 64);
    let make = |seed: usize, shape: [usize; 4]| {
        let x = Tensor::<B, 4>::from_data(
            TensorData::new(values(seed, shape.iter().product()), shape),
            device,
        );
        // On the card before it is viewed, as a projection's output is.
        x.mul_scalar(1.0)
    };
    let row = |seed: usize, n: usize| {
        Tensor::<B, 1>::from_data(TensorData::new(values(seed, n), [n]), device)
    };
    let (one, all) = (row(2, d), row(4, heads * d));
    // The caller's norm: in place, else as `CenteredNorm::forward` and `GatedNorm::forward_grouped`
    // go on.
    let norm = |x: Tensor<B, 4>, gamma: &Tensor<B, 1>| {
        burn_tt::rms_norm_heads(&x, gamma, f64::from(EPS)).unwrap_or_else(|| {
            if gamma.dims()[0] == d {
                return burn_tt::rms_norm(&x, gamma, f64::from(EPS)).expect("a norm of rows");
            }
            let rows = x.reshape([1, t, heads * d]);
            burn_tt::rms_norm_grouped(&rows, gamma, d, f64::from(EPS))
                .expect("a grouped norm")
                .reshape([1, t, heads, d])
        })
    };
    let qg = make(1, [1, t, 1, heads * 2 * d]).reshape([1, t, heads, 2 * d]);
    let part = |at: usize| qg.clone().slice([0..1, 0..t, 0..heads, at..at + d]);
    let [cos, sin] = tables::<B>(t, d, device);
    let rotated = |x: Tensor<B, 4>| {
        burn_tt::rope(&norm(x, &one).swap_dims(1, 2), &cos, &sin).expect("rope on the card")
    };
    let major = make(3, [1, heads, t, d]).swap_dims(1, 2);
    type Case<'a, B> = (&'static str, Box<dyn Fn() -> Tensor<B, 4> + 'a>);
    let cases: Vec<Case<'_, B>> = vec![
        ("q heads", Box::new(|| rotated(part(0)))),
        ("the other half", Box::new(|| rotated(part(d)))),
        ("head-major", Box::new(|| norm(major.clone(), &all))),
        ("inside a tile", Box::new(|| norm(part(16), &one))),
        ("inside a tile, grouped", Box::new(|| norm(part(16), &all))),
    ];
    let counts = || [burn_tt::rms_norm_heads_count(), burn_tt::rope_count()];
    cases
        .into_iter()
        .map(|(what, run)| {
            let before = counts();
            let bits = run()
                .into_data()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let after = counts();
            (what, bits, [after[0] - before[0], after[1] - before[1]])
        })
        .collect()
}

#[test]
fn on_tt_the_heads_are_normed_in_place_and_then_rotated_as_one_op() {
    with_device(Config::default(), |d| {
        let want = on_heads::<TtBackend>(&d);
        let got = on_heads::<burn_tt::Tt>(&d);
        let native = [[1, 1], [1, 1], [1, 0], [0, 0], [0, 0]];
        for (((what, want, a), (_, got, b)), native) in want.iter().zip(&got).zip(native) {
            assert_eq!(*a, native, "{what}: native [norms, ropes] on TtBackend");
            assert_eq!(*b, native, "{what}: native [norms, ropes] on Tt");
            assert!(got == want, "{what}: Tt's bits are not TtBackend's");
        }
        assert!(got[0].1 != got[1].1, "a mis-addressed view gave the same");

        // Shapes that cannot be blocks stay the caller's on `Tt` too: a decode step's one row of
        // tokens, and heads of 48 columns.
        for (t, w) in [(1, 64), (64, 48)] {
            let x = Tensor::<burn_tt::Tt, 4>::ones([1, t, 3, w], &d);
            let g = Tensor::<burn_tt::Tt, 1>::ones([w], &d);
            assert!(
                burn_tt::rms_norm_heads(&x, &g, f64::from(EPS)).is_none(),
                "{t} rows of {w} columns a head"
            );
        }
    });
}
