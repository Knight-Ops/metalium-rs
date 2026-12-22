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

#![cfg(not(feature = "silicon"))]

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
    let y = burn_tt::rms_norm_grouped(&copy, gamma_full, w, EPS as f64).expect("the copy's norm");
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
        let g = f32::from_bits(g) as f64;
        let limit = (dev + host) * (f as f64).abs() / (1.0 - host);
        assert!(
            (g - f as f64).abs() <= limit,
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
        let (y, report) = burn_tt::with_report(|| burn_tt::rms_norm_heads(&q, &gamma, EPS as f64));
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
        let old = burn_tt::rms_norm(&q, &gamma, EPS as f64).unwrap_or_else(|| {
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
        let wrong = bits(burn_tt::rms_norm_heads(&other, &gamma, EPS as f64).expect("also blocks"));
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
        let y =
            burn_tt::rms_norm_heads(&x, &gfull, EPS as f64).expect("head-major heads are blocks");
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
            burn_tt::rms_norm_heads(&ragged, &gamma, EPS as f64).is_none(),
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
            burn_tt::rms_norm_heads(&narrow, &g48, EPS as f64).is_none(),
            "heads of 48 columns"
        );
    });
}

/// The WY op (`burn_tt::delta_wy`) reading `Kd` untransposed where it lies (R1-general step 1:
/// each block's `Kd^T` read as its transpose, `READ_RUN` bit 3) against the same op over the
/// transposed copy `Kd^T`: the same outputs and state, bit for bit (the op's agreement with its
/// oracle is step401's). Negative control: `Kd` with two blocks swapped differs.
#[test]
fn the_wy_op_reads_kd_where_it_lies_bit_for_bit_the_copys() {
    use tt_models::qwen35::delta_wy_wide;
    with_device(Config::default(), |d| {
        let (vh, kh, kd, vd, t) = (2usize, 1usize, 64usize, 64usize, 64usize);
        let up = |v: Vec<f32>, shape: [usize; 4]| {
            resident(Tensor::<TtBackend, 4>::from_data(
                TensorData::new(v, shape),
                &d,
            ))
        };
        let up3 = |v: Vec<f32>, shape: [usize; 3]| {
            resident(Tensor::<TtBackend, 3>::from_data(
                TensorData::new(v, shape),
                &d,
            ))
        };
        let scale = |v: Vec<f32>, k: f32| v.into_iter().map(|x| x * k).collect::<Vec<_>>();
        let s = up(scale(values(11, vh * kd * vd), 0.1), [1, vh, kd, vd]);
        let q = up(scale(values(12, t * kh * kd), 0.05), [1, t, kh, kd]);
        let k = up(scale(values(13, t * kh * kd), 0.05), [1, t, kh, kd]);
        let v = up(scale(values(14, t * vh * vd), 0.5), [1, t, vh, vd]);
        let g = up3(
            values(15, t * vh)
                .into_iter()
                .map(|x| -x.abs() * 0.05)
                .collect(),
            [1, t, vh],
        );
        let beta = up3(
            values(16, t * vh)
                .into_iter()
                .map(|x| 0.5 + x * 0.1)
                .collect(),
            [1, t, vh],
        );
        let w = delta_wy_wide(q, k, v, g, beta);
        let [_, _, rows_kdt, c] = w.kdt.dims();
        let nb = rows_kdt / kd;
        // `Kd` from `Kd^T`: each block's `[kd, 32]` transposed back to `[32, kd]` (a copy, the
        // operand as the model now hands it over).
        let kd_rows = w
            .kdt
            .clone()
            .reshape([1, vh * nb, kd, c])
            .swap_dims(2, 3)
            .reshape([1, vh, nb * c, kd]);
        let run = |kdt: &Tensor<TtBackend, 4>| {
            let (o, st) = burn_tt::delta_wy(&s, &w.a, &w.rw, &w.ru, &w.qg, &w.p, kdt, &w.gamma)
                .expect("the fused op takes it");
            (bits(o), bits(st))
        };
        let (copy_o, copy_s) = run(&w.kdt);
        let (o, st) = run(&kd_rows);
        assert_eq!(
            o, copy_o,
            "the outputs: Kd read where it lies against Kd^T's copy"
        );
        assert_eq!(st, copy_s, "the state");
        // Negative control: blocks 0 and 1 of head 0 swapped in `Kd`.
        let swapped = {
            let head0 = kd_rows.clone().slice([0..1, 0..1, 0..nb * c, 0..kd]);
            let (b0, b1) = (
                head0.clone().slice([0..1, 0..1, 0..c, 0..kd]),
                head0.clone().slice([0..1, 0..1, c..2 * c, 0..kd]),
            );
            let mut parts = vec![b1, b0];
            if nb > 2 {
                parts.push(head0.slice([0..1, 0..1, 2 * c..nb * c, 0..kd]));
            }
            let head0 = Tensor::cat(parts, 2);
            Tensor::cat(
                vec![
                    head0,
                    kd_rows.clone().slice([0..1, 1..vh, 0..nb * c, 0..kd]),
                ],
                1,
            )
        };
        let (bad, _) = run(&swapped);
        assert_ne!(bad, copy_o, "a mis-addressed Kd gave the same outputs");
        // The model's rule hands `Kd` over untransposed: the WY op reads it in place.
        let before = burn_tt::delta_wy_kd_count();
        let mut s2 = s.clone();
        let q = up(scale(values(12, t * kh * kd), 0.05), [1, t, kh, kd]);
        let k = up(scale(values(13, t * kh * kd), 0.05), [1, t, kh, kd]);
        let v = up(scale(values(14, t * vh * vd), 0.5), [1, t, vh, vd]);
        let g = up3(
            values(15, t * vh)
                .into_iter()
                .map(|x| -x.abs() * 0.05)
                .collect(),
            [1, t, vh],
        );
        let beta = up3(
            values(16, t * vh)
                .into_iter()
                .map(|x| 0.5 + x * 0.1)
                .collect(),
            [1, t, vh],
        );
        let _ = bits(tt_models::qwen35::delta_rule_blocks(
            &mut s2, q, k, v, g, beta,
        ));
        assert_eq!(
            burn_tt::delta_wy_kd_count() - before,
            1,
            "the model's WY op read Kd in place"
        );
    });
}
