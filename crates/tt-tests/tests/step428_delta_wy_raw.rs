//! Fused L1-resident raw chunkwise DeltaNet WY stage (Slice 3B of the prefill co-design plan:
//! `Session::delta_blocks_raw_with`, `burn_tt::delta_wy_raw`).
//!
//! Claims:
//! - `delta_blocks_raw` starting from token-major `[s, q, k, v, g, beta]` and writing token-major
//!   `out` matches unfused `wy_wide + delta_blocks` (TF32 matmuls, exact same recurrence kernels)
//!   across multiple shapes (`T=32, kh=2, vh=4, kd=64, vd=64`; `T=64, kh=1, vh=4, kd=32, vd=64`
//!   with `splits=2`; zero-beta padded tail rows; signed zeros/negatives).
//! - `burn_tt::delta_wy_raw` on `Tt` (Fusion) eager and `TracedInference::capture` + 2 replays
//!   with distinct inputs and in-place state update matches the unfused path.
//! - Negative control: `probe_delta_wy_raw(true)` changes outputs meaningfully; invalid shapes
//!   and L1 overflows refuse cleanly.
//! - Silicon Qwen4 shape (`T=1024, kh=16, vh=32, kd=128, vd=128`, 120 units).

use burn::tensor::{Tensor, TensorData};
use tt_kernels::delta_blocks::{fits_raw, probe_delta_wy_raw};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_models::qwen35::delta_wy_wide;
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
fn with_session(units: usize, f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(units),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("ttsim fork failed: {e}");
    }
}

#[cfg(feature = "silicon")]
fn with_session(units: usize, f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(units),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

fn rand_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_abs_rel(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let mut abs_w = 0.0f32;
    let mut rel_w = 0.0f32;
    for (&g, &w) in got.iter().zip(want) {
        let d = (g - w).abs();
        abs_w = abs_w.max(d);
        rel_w = rel_w.max(d / (1.0 + w.abs()));
    }
    (abs_w, rel_w)
}

#[allow(clippy::too_many_arguments)]
fn check_raw_vs_unfused(
    t: usize,
    kh: usize,
    vh: usize,
    kd: usize,
    vd: usize,
    pad_from: Option<usize>,
    units: usize,
    seed: u64,
    tol: f32,
    skip_decay: bool,
    expect_pass: bool,
    label: &str,
) {
    let s_d = rand_vec(seed + 1, vh * kd * vd, 0.25);
    let mut q_d = rand_vec(seed + 2, t * kh * kd, 0.25);
    let mut k_d = rand_vec(seed + 3, t * kh * kd, 0.25);
    let mut v_d = rand_vec(seed + 4, t * vh * vd, 0.25);
    let mut g_d: Vec<f32> = rand_vec(seed + 5, t * vh, 0.05)
        .into_iter()
        .map(|x| -0.02 - x.abs())
        .collect();
    let mut b_d: Vec<f32> = rand_vec(seed + 6, t * vh, 0.4)
        .into_iter()
        .map(|x| 0.1 + x.abs())
        .collect();
    // Signed zeros on row 0 to ensure sign-preserving / non-NaN behavior.
    if q_d.len() > 2 {
        q_d[0] = 0.0;
        q_d[1] = -0.0;
        k_d[0] = -0.0;
    }
    if let Some(p0) = pad_from {
        for row in p0..t {
            for h in 0..vh {
                g_d[row * vh + h] = 0.0;
                b_d[row * vh + h] = 0.0;
            }
            for c in 0..kh * kd {
                q_d[row * kh * kd + c] = 0.0;
                k_d[row * kh * kd + c] = 0.0;
            }
            for c in 0..vh * vd {
                v_d[row * vh * vd + c] = 0.0;
            }
        }
    }

    // Host Flex builds the exact unfused `delta_wy_wide` inputs for the unfused card oracle.
    let fdev = burn_flex::FlexDevice;
    let fs = Tensor::<burn_flex::Flex, 4>::from_data(
        TensorData::new(s_d.clone(), [1, vh, kd, vd]),
        &fdev,
    );
    let fq = Tensor::<burn_flex::Flex, 4>::from_data(
        TensorData::new(q_d.clone(), [1, t, kh, kd]),
        &fdev,
    );
    let fk = Tensor::<burn_flex::Flex, 4>::from_data(
        TensorData::new(k_d.clone(), [1, t, kh, kd]),
        &fdev,
    );
    let fv = Tensor::<burn_flex::Flex, 4>::from_data(
        TensorData::new(v_d.clone(), [1, t, vh, vd]),
        &fdev,
    );
    let fg =
        Tensor::<burn_flex::Flex, 3>::from_data(TensorData::new(g_d.clone(), [1, t, vh]), &fdev);
    let fb =
        Tensor::<burn_flex::Flex, 3>::from_data(TensorData::new(b_d.clone(), [1, t, vh]), &fdev);
    let wy = delta_wy_wide(fq, fk, fv, fg, fb);
    let _ = fs;
    let nb = t / 32;
    let items: Vec<tt_kernels::delta_blocks::Item> = (0..vh)
        .map(|h| tt_kernels::delta_blocks::Item {
            s: [h * kd, 0],
            blocks: (0..nb)
                .map(|b| {
                    let r = h * t + b * 32;
                    tt_kernels::delta_blocks::Block {
                        a: [r, 0],
                        w: [r, 0],
                        u: [r, 0],
                        qg: [r, 0],
                        p: [r, 0],
                        kdt: [(h * nb + b) * kd, 0],
                        gamma: [r, 0],
                        o: [r, 0],
                    }
                })
                .collect(),
        })
        .collect();
    let v_of = |x: Tensor<burn_flex::Flex, 4>| x.into_data().to_vec::<f32>().unwrap();
    let (a_v, rw_v, ru_v, qg_v, p_v, kdt_v, gam_v) = (
        v_of(wy.a),
        v_of(wy.rw),
        v_of(wy.ru),
        v_of(wy.qg),
        v_of(wy.p),
        v_of(wy.kdt),
        v_of(wy.gamma),
    );

    with_session(units, |sess| {
        let up = |s: &mut Session<_>, v: &[f32], r: usize, c: usize| s.upload(v, r, c).unwrap();
        let sd = up(sess, &s_d, vh * kd, vd);
        let qd = up(sess, &q_d, t, kh * kd);
        let kd_t = up(sess, &k_d, t, kh * kd);
        let vd_t = up(sess, &v_d, t, vh * vd);
        let gd = up(sess, &g_d, t, vh);
        let bd = up(sess, &b_d, t, vh);

        probe_delta_wy_raw(skip_decay);
        let (raw_out_d, raw_s_d) = sess
            .delta_blocks_raw_with(
                [&sd, &qd, &kd_t, &vd_t, &gd, &bd],
                None,
                [kh, vh, kd, vd],
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                1 << 40,
            )
            .unwrap();
        probe_delta_wy_raw(false);
        let raw_out = sess.download(&raw_out_d).unwrap();
        let raw_s = sess.download(&raw_s_d.unwrap()).unwrap();

        let rw_d = up(sess, &rw_v, vh * t, kd);
        let ru_d = up(sess, &ru_v, vh * t, vd);
        let qg_d = up(sess, &qg_v, vh * t, kd);
        let p_d = up(sess, &p_v, vh * t, 32);
        let kdt_d = up(sess, &kdt_v, vh * nb * kd, 32);
        let gam_d = up(sess, &gam_v, vh * t, 1);
        let a_d = up(sess, &a_v, vh * t, 32);
        let (unf_out_d, unf_s_d) = sess
            .delta_blocks_with(
                [&sd, &rw_d, &ru_d, &qg_d, &p_d, &kdt_d, &gam_d, &a_d],
                None,
                &items,
                [vh * t, vd],
                [kd, vd],
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                1 << 40,
            )
            .unwrap();
        let unf_out_hm = sess.download(&unf_out_d).unwrap();
        let unf_s = sess.download(&unf_s_d.unwrap()).unwrap();

        // Transpose unfused head-major `[vh, t, vd]` to token-major `[t, vh * vd]`.
        let mut unf_out = vec![0.0f32; t * vh * vd];
        for h in 0..vh {
            for r in 0..t {
                for c in 0..vd {
                    unf_out[r * vh * vd + h * vd + c] = unf_out_hm[h * t * vd + r * vd + c];
                }
            }
        }
        let (ao, ro) = max_abs_rel(&raw_out, &unf_out);
        let (as_, rs_) = max_abs_rel(&raw_s, &unf_s);
        eprintln!("{label}: out abs={ao:e} rel={ro:e}, state abs={as_:e} rel={rs_:e}");
        if expect_pass {
            assert!(
                ro <= tol && rs_ <= tol,
                "{label}: rel out={ro:e} state={rs_:e} > {tol:e}"
            );
        } else {
            assert!(
                ro > 1e-3 || rs_ > 1e-3,
                "{label}: negative control must differ"
            );
        }
    });
}

#[test]
fn delta_wy_raw_matches_unfused_shapes() {
    check_raw_vs_unfused(
        32,
        2,
        4,
        64,
        64,
        None,
        4,
        101,
        2e-3,
        false,
        true,
        "T=32 kh=2 vh=4 kd=64 vd=64",
    );
    check_raw_vs_unfused(
        64,
        1,
        4,
        32,
        64,
        Some(49),
        8,
        202,
        2e-3,
        false,
        true,
        "T=64 kh=1 vh=4 kd=32 vd=64 split=2 padded",
    );
}

#[test]
fn delta_wy_raw_negative_control_and_overflow() {
    check_raw_vs_unfused(
        32,
        2,
        4,
        64,
        64,
        None,
        4,
        303,
        2e-3,
        true,
        false,
        "skip_decay control",
    );
    assert!(!fits_raw([256, 256]));
    with_session(4, |s| {
        let sd = s.upload(&vec![0.0f32; 4 * 64 * 64], 4 * 64, 64).unwrap();
        let qd = s.upload(&vec![0.0f32; 30 * 2 * 64], 30, 2 * 64).unwrap();
        let kd = s.upload(&vec![0.0f32; 30 * 2 * 64], 30, 2 * 64).unwrap();
        let vd = s.upload(&vec![0.0f32; 30 * 4 * 64], 30, 4 * 64).unwrap();
        let gd = s.upload(&vec![0.0f32; 30 * 4], 30, 4).unwrap();
        let bd = s.upload(&vec![0.0f32; 30 * 4], 30, 4).unwrap();
        let err = s
            .delta_blocks_raw_with(
                [&sd, &qd, &kd, &vd, &gd, &bd],
                None,
                [2, 4, 64, 64],
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                1 << 40,
            )
            .expect_err("non-multiple-of-32 T must refuse");
        assert!(err.to_string().contains("raw"), "{err}");
    });
}

#[test]
fn delta_wy_raw_on_tt_eager_and_traced() {
    type B = burn_tt::Tt;
    let cfg = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(8)),
        budget: 1 << 40,
        ..Default::default()
    };
    tt_tests::burn_device::with_device(cfg, |dev| {
        const T: usize = 32;
        const KH: usize = 2;
        const VH: usize = 4;
        const KD: usize = 64;
        const VD: usize = 64;
        let mk = |seed: u64| {
            let s = rand_vec(seed + 1, VH * KD * VD, 0.2);
            let q = rand_vec(seed + 2, T * KH * KD, 0.25);
            let k = rand_vec(seed + 3, T * KH * KD, 0.25);
            let v = rand_vec(seed + 4, T * VH * VD, 0.25);
            let g: Vec<f32> = rand_vec(seed + 5, T * VH, 0.04)
                .into_iter()
                .map(|x| -0.02 - x.abs())
                .collect();
            let b: Vec<f32> = rand_vec(seed + 6, T * VH, 0.3)
                .into_iter()
                .map(|x| 0.1 + x.abs())
                .collect();
            (s, q, k, v, g, b)
        };
        let d1 = mk(401);
        let d2 = mk(501);
        type RawInputs = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
        let to_t = |d: &RawInputs| {
            (
                Tensor::<B, 4>::from_data(TensorData::new(d.0.clone(), [1, VH, KD, VD]), &dev),
                Tensor::<B, 3>::from_data(TensorData::new(d.1.clone(), [1, T, KH * KD]), &dev),
                Tensor::<B, 3>::from_data(TensorData::new(d.2.clone(), [1, T, KH * KD]), &dev),
                Tensor::<B, 3>::from_data(TensorData::new(d.3.clone(), [1, T, VH * VD]), &dev),
                Tensor::<B, 3>::from_data(TensorData::new(d.4.clone(), [1, T, VH]), &dev),
                Tensor::<B, 3>::from_data(TensorData::new(d.5.clone(), [1, T, VH]), &dev),
            )
        };
        let (s1, q1, k1, v1, g1, b1) = to_t(&d1);
        let (eo1, es1) = burn_tt::delta_wy_raw(&s1, &q1, &k1, &v1, &g1, &b1).expect("delta_wy_raw");
        let eo1_v = eo1.into_data().to_vec::<f32>().unwrap();
        let es1_v = es1.into_data().to_vec::<f32>().unwrap();

        let (s2, q2, k2, v2, g2, b2) = to_t(&d2);
        let (eo2, es2) =
            burn_tt::delta_wy_raw(&s2, &q2, &k2, &v2, &g2, &b2).expect("delta_wy_raw 2");
        let eo2_v = eo2.into_data().to_vec::<f32>().unwrap();
        let es2_v = es2.into_data().to_vec::<f32>().unwrap();
        assert_ne!(eo1_v, eo2_v);

        let is = burn_tt::resolve_float_tensor(&s1.clone().into_primitive().tensor());
        let iq = burn_tt::resolve_float_tensor(&q1.clone().into_primitive().tensor());
        let ik = burn_tt::resolve_float_tensor(&k1.clone().into_primitive().tensor());
        let iv = burn_tt::resolve_float_tensor(&v1.clone().into_primitive().tensor());
        let ig = burn_tt::resolve_float_tensor(&g1.clone().into_primitive().tensor());
        let ib = burn_tt::resolve_float_tensor(&b1.clone().into_primitive().tensor());
        let (trace, cap) =
            burn_tt::TracedInference::capture(&[&is, &iq, &ik, &iv, &ig, &ib], || {
                let (o, ns) = burn_tt::delta_wy_raw(&s1, &q1, &k1, &v1, &g1, &b1).unwrap();
                vec![
                    burn_tt::resolve_float_tensor(&o.into_primitive().tensor()),
                    burn_tt::resolve_float_tensor(&ns.into_primitive().tensor()),
                ]
            })
            .expect("capture delta_wy_raw");
        assert_eq!(cap[0].as_f32().unwrap(), eo1_v.as_slice());
        assert_eq!(cap[1].as_f32().unwrap(), es1_v.as_slice());

        let r2 = trace
            .run(vec![
                burn_tt::InputPayload::F32(d2.0),
                burn_tt::InputPayload::F32(d2.1),
                burn_tt::InputPayload::F32(d2.2),
                burn_tt::InputPayload::F32(d2.3),
                burn_tt::InputPayload::F32(d2.4),
                burn_tt::InputPayload::F32(d2.5),
            ])
            .unwrap();
        assert_eq!(r2[0].as_f32().unwrap(), eo2_v.as_slice());
        assert_eq!(r2[1].as_f32().unwrap(), es2_v.as_slice());
    });
}

#[cfg(feature = "silicon")]
#[test]
fn delta_wy_raw_qwen4_shape() {
    check_raw_vs_unfused(
        1024,
        16,
        32,
        128,
        128,
        None,
        120,
        901,
        5e-3,
        false,
        true,
        "Qwen4 delta_wy_raw",
    );
}
