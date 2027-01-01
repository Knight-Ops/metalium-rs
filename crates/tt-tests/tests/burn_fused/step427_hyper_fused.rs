//! Fused L1-resident hyper-connection residual boundary ops (Slice 2 of the prefill co-design
//! plan: `Session::hyper_write_norm`, `Session::hyper_read_mix`, `burn_tt::hyper_write_norm`,
//! `burn_tt::hyper_read_mix`, `HyperConnection::write_and_read`).
//!
//! Claims:
//! - `hyper_write_norm` matches unfused `write + rms_norm_grouped` bit for bit across ragged
//!   rows (`T=37, S=4, H=256` and `T=65, S=3, H=128`), signed zeros and negative values.
//! - `hyper_read_mix` matches unfused `mean_s(sigmoid(m_low @ W_up_s) * xn_s)` bit for bit across
//!   BFP8 `ByColumn`, BFP8 `Interleaved`, and F32 `Interleaved` weights on both shapes.
//! - `HyperConnection::write_and_read` on `Tt` (Fusion) eager and traced replay with two distinct
//!   inputs matches unfused `write` + `read` bit for bit.
//! - A captured norm reads its scale's packed twin, bit for bit the whole tiles', and follows the scale's writes.
//! - Negative controls: each `WriteNormFault` (`probe_hyper_write_norm`), each `ReadMixFault`
//!   (`probe_hyper_read_mix`), and L1-overflow refusal.
//! - Silicon Qwen4 shape (`T=1024, S=4, H=2048, R=256`, BFP8 `ByColumn`, 120 units).

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Tensor, TensorData};
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::hyper_fused::{
    norm_tails, probe_grouped_streamed, probe_hyper_read_mix, probe_hyper_write_norm,
    probe_norm_tail, probe_norm_tail_wrong_statistic, read_mix_fits, write_norm_fits, ReadMixFault,
    WriteNormFault,
};
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::tensor::{DramTensor, Elem, Eltwise, Layout, TensorError};
use tt_models::qwen4::hyper::{write, HyperConnection};
use tt_tests::backend::{with_tiles, Sess};
use tt_tests::compare::bits;
use tt_tests::kept::runs_again;

fn with_session(units: usize, f: impl FnOnce(&mut Sess<'_>)) {
    with_tiles(units, |s| {
        s.set_batching(true).unwrap();
        f(s);
    });
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            if i == 0 {
                return -0.0;
            }
            if i == 1 {
                return 0.0;
            }
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn store_weight<T: tt_device::Transport>(
    s: &mut Session<T>,
    data: &[f32],
    [rows, cols]: [usize; 2],
    format: TileFormat,
    layout: Layout,
) -> DramTensor {
    let f = s.upload(data, rows, cols).unwrap();
    if format == TileFormat::FP32 {
        assert_eq!(layout, Layout::Interleaved);
        return f;
    }
    s.set_column_weights(layout == Layout::ByColumn).unwrap();
    let b = s
        .store_bfp(&f, BfpFormat::of(format).expect("BFP format"))
        .unwrap();
    s.free(f).unwrap();
    b
}

/// Unfused oracle for `hyper_write_norm` matching `hyper::write` + `rms_norm_grouped`.
fn write_norm_oracle<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    y: &DramTensor,
    w: &DramTensor,
    scale: &DramTensor,
    streams: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let t = x.rows;
    let h = x.cols / streams;
    let x_host = s.download(x).unwrap();
    let y_host = s.download(y).unwrap();
    let w_host = s.download(w).unwrap();
    let mut parts = Vec::with_capacity(streams);
    for st in 0..streams {
        let xs: Vec<f32> = (0..t)
            .flat_map(|r| x_host[r * x.cols + st * h..][..h].iter().copied())
            .collect();
        let ws: Vec<f32> = (0..t).map(|r| w_host[r * streams + st]).collect();
        let xt = s.upload(&xs, t, h).unwrap();
        let wt = s.upload(&ws, t, 1).unwrap();
        let prod = s
            .eltwise(
                Eltwise {
                    kind: tt_kernels::kind::MUL,
                    scalar: 0.0,
                    scalar2: 0.0,
                },
                y,
                Some(&wt),
            )
            .unwrap();
        let sum = s
            .eltwise(
                Eltwise {
                    kind: tt_kernels::kind::ADD,
                    scalar: 0.0,
                    scalar2: 0.0,
                },
                &xt,
                Some(&prod),
            )
            .unwrap();
        parts.push(s.download(&sum).unwrap());
        let _ = s.free(xt);
        let _ = s.free(wt);
        let _ = s.free(prod);
        let _ = s.free(sum);
    }
    let _ = y_host;
    let mut x_next = vec![0.0f32; t * x.cols];
    for r in 0..t {
        for st in 0..streams {
            x_next[r * x.cols + st * h..][..h].copy_from_slice(&parts[st][r * h..][..h]);
        }
    }
    let xnt = s.upload(&x_next, t, x.cols).unwrap();
    // The op of whole jobs, not the streamed form this file gates.
    probe_grouped_streamed(Some(false));
    let xn = s
        .rms_norm_grouped_as(&xnt, Some(scale), h, eps, Elem::F32)
        .unwrap();
    probe_grouped_streamed(None);
    let xn_host = s.download(&xn).unwrap();
    let _ = s.free(xnt);
    let _ = s.free(xn);
    (x_next, xn_host)
}

/// `[x, y, w, scale]` of `hyper_write_norm` at `T = tokens`, `S = streams`, `H = h`.
fn write_norm_operands<T: tt_device::Transport>(
    s: &mut Session<T>,
    tokens: usize,
    streams: usize,
    h: usize,
    seed: u64,
) -> [DramTensor; 4] {
    let width = streams * h;
    let x = s
        .upload(&values(seed + 1, tokens * width), tokens, width)
        .unwrap();
    let y = s.upload(&values(seed + 2, tokens * h), tokens, h).unwrap();
    let w = s
        .upload(
            &values(seed + 3, tokens * streams)
                .into_iter()
                .map(|v| v * 1.5 + 0.25)
                .collect::<Vec<_>>(),
            tokens,
            streams,
        )
        .unwrap();
    let scale = s
        .upload(
            &values(seed + 4, width)
                .into_iter()
                .map(|v| v * 0.5 + 1.0)
                .collect::<Vec<_>>(),
            1,
            width,
        )
        .unwrap();
    [x, y, w, scale]
}

#[allow(clippy::too_many_arguments)]
fn check_write_norm(
    tokens: usize,
    streams: usize,
    h: usize,
    seed: u64,
    units: usize,
    fault: Option<WriteNormFault>,
    expect_equal: bool,
    label: &str,
) {
    with_session(units, |s| {
        let eps = 1e-6f32;
        let [x, y, w, scale] = write_norm_operands(s, tokens, streams, h, seed);

        probe_hyper_write_norm(fault);
        let (x_next_d, xn_d) = runs_again(s, label, |s| {
            s.hyper_write_norm(&x, &y, &w, &scale, streams, eps)
                .unwrap()
        });
        probe_hyper_write_norm(None);
        let got_next = s.download(&x_next_d).unwrap();
        let got_xn = s.download(&xn_d).unwrap();
        let (want_next, want_xn) = write_norm_oracle(s, &x, &y, &w, &scale, streams, eps);

        if expect_equal {
            assert_eq!(
                bits(&got_next),
                bits(&want_next),
                "{label}: x_next mismatch"
            );
            assert_eq!(bits(&got_xn), bits(&want_xn), "{label}: xn mismatch");
        } else {
            assert!(
                bits(&got_next) != bits(&want_next) || bits(&got_xn) != bits(&want_xn),
                "{label}: negative control must differ"
            );
        }
        for t in [x, y, w, scale, x_next_d, xn_d] {
            let _ = s.free(t);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn check_read_mix(
    tokens: usize,
    streams: usize,
    h: usize,
    r: usize,
    fmt: TileFormat,
    layout: Layout,
    seed: u64,
    units: usize,
    fault: Option<ReadMixFault>,
    expect_equal: bool,
    label: &str,
) {
    with_session(units, |s| {
        let width = streams * h;
        let m_low = s.upload(&values(seed + 1, tokens * r), tokens, r).unwrap();
        let w_up = store_weight(s, &values(seed + 2, r * width), [r, width], fmt, layout);
        let xn = s
            .upload(&values(seed + 3, tokens * width), tokens, width)
            .unwrap();

        probe_hyper_read_mix(fault);
        let out = runs_again(s, label, |s| {
            s.hyper_read_mix(&m_low, &w_up, &xn, streams, Fidelity::HiFi4)
                .unwrap()
        });
        probe_hyper_read_mix(None);
        let got = s.download(&out).unwrap();

        // Unfused oracle: matmul(m_low, w_up) -> sigmoid -> mul(xn) -> sum_s -> mul(1/S).
        let route = tt_kernels::matmul::SrcRoute::edges(TileFormat::FP32, fmt).unwrap();
        let logits = s
            .matmul_dram(&m_low, &w_up, (route, Fidelity::HiFi4), 1 << 30)
            .unwrap();
        let gate = s
            .eltwise(
                Eltwise {
                    kind: kind_sfpu::SIGMOID,
                    scalar: 0.0,
                    scalar2: 0.0,
                },
                &logits,
                None,
            )
            .unwrap();
        let gated = s
            .eltwise(
                Eltwise {
                    kind: tt_kernels::kind::MUL,
                    scalar: 0.0,
                    scalar2: 0.0,
                },
                &gate,
                Some(&xn),
            )
            .unwrap();
        let gated_host = s.download(&gated).unwrap();
        let mut acc = {
            let s0: Vec<f32> = (0..tokens)
                .flat_map(|row| gated_host[row * width..][..h].iter().copied())
                .collect();
            s.upload(&s0, tokens, h).unwrap()
        };
        for st in 1..streams {
            let ss: Vec<f32> = (0..tokens)
                .flat_map(|row| gated_host[row * width + st * h..][..h].iter().copied())
                .collect();
            let sst = s.upload(&ss, tokens, h).unwrap();
            let next = s
                .eltwise(
                    Eltwise {
                        kind: tt_kernels::kind::ADD,
                        scalar: 0.0,
                        scalar2: 0.0,
                    },
                    &acc,
                    Some(&sst),
                )
                .unwrap();
            let _ = s.free(acc);
            let _ = s.free(sst);
            acc = next;
        }
        let inv = 1.0f32 / streams as f32;
        let scaled = s
            .eltwise(
                Eltwise {
                    kind: tt_kernels::kind::MUL_SCALAR,
                    scalar: inv,
                    scalar2: 0.0,
                },
                &acc,
                None,
            )
            .unwrap();
        let want = s.download(&scaled).unwrap();

        if expect_equal {
            assert_eq!(bits(&got), bits(&want), "{label}: mixed mismatch");
        } else {
            assert_ne!(
                bits(&got),
                bits(&want),
                "{label}: negative control must differ"
            );
        }
        for t in [m_low, w_up, xn, out, logits, gate, gated, acc, scaled] {
            let _ = s.free(t);
        }
    });
}

#[test]
fn hyper_write_norm_matches_unfused_bits() {
    check_write_norm(37, 4, 256, 101, 8, None, true, "T=37 S=4 H=256");
    check_write_norm(65, 3, 128, 202, 8, None, true, "T=65 S=3 H=128");
}

/// [`check_write_norm`] with the uneven jobs' ends left to the tail as `strips` says, on a number
/// of units its jobs do not divide evenly over.
fn check_tail(shape: [usize; 3], units: usize, strips: Option<usize>, wrong: bool, label: &str) {
    let [tokens, streams, h] = shape;
    with_session(units, |s| {
        let [x, y, w, scale] = write_norm_operands(s, tokens, streams, h, 707);
        let before = norm_tails();
        probe_norm_tail(strips);
        probe_norm_tail_wrong_statistic(wrong);
        let (x_next, xn) = s
            .hyper_write_norm(&x, &y, &w, &scale, streams, 1e-6)
            .unwrap();
        probe_norm_tail(None);
        probe_norm_tail_wrong_statistic(false);
        let tails = norm_tails() - before;
        assert_eq!(tails, u64::from(strips != Some(0)), "{label}: tails built");
        let got = [&x_next, &xn].map(|t| bits(&s.download(t).unwrap()));
        let (want_next, want_xn) = write_norm_oracle(s, &x, &y, &w, &scale, streams, 1e-6);
        assert_eq!(got[0], bits(&want_next), "{label}: x_next");
        assert_eq!(
            got[1] == bits(&want_xn),
            !wrong,
            "{label}: xn, wrong statistic {wrong}"
        );
        // The grouped norm alone, its jobs dealt the same way, against the op without a tail.
        let mut alone = |streamed: bool, strips: Option<usize>, wrong: bool| {
            let before = norm_tails();
            probe_grouped_streamed(Some(streamed));
            probe_norm_tail(strips);
            probe_norm_tail_wrong_statistic(wrong);
            let t = s
                .rms_norm_grouped_as(&x_next, Some(&scale), h, 1e-6, Elem::F32)
                .unwrap();
            probe_grouped_streamed(None);
            probe_norm_tail(None);
            probe_norm_tail_wrong_statistic(false);
            let made = bits(&s.download(&t).unwrap());
            s.free(t).unwrap();
            (made, norm_tails() - before)
        };
        let (old, none) = alone(false, None, false);
        let (new, one) = alone(true, strips, wrong);
        assert_eq!(none, 0, "{label}: no tail");
        assert_eq!(
            one,
            u64::from(strips != Some(0)),
            "{label}: the grouped norm's tail"
        );
        assert_eq!(old, bits(&want_xn), "{label}: the grouped norm's oracle");
        assert_eq!(
            new == old,
            !wrong,
            "{label}: the grouped norm, wrong statistic {wrong}"
        );
        for t in [x, y, w, scale, x_next, xn] {
            let _ = s.free(t);
        }
    });
}

#[test]
fn a_norms_uneven_jobs_end_on_every_unit_bit_for_bit() {
    // 8 jobs of 8 tiles (strips of 4) on 7 units, one with two jobs: some or all of its four
    // Phase 1 strips left; a ragged last tile row.
    for strips in [0, 1, 3, 4] {
        check_tail(
            [37, 4, 256],
            7,
            Some(strips),
            false,
            &format!("8 on 7, {strips} strips"),
        );
    }
    // 9 jobs of three one-tile strips on 4 units; one-tile jobs, whose strips are not
    // double-buffered; fewer jobs than units.
    check_tail([65, 3, 96], 4, Some(2), false, "9 on 4, H=96");
    check_tail([65, 3, 32], 4, Some(2), false, "9 on 4, H=32");
    check_tail([37, 3, 256], 8, Some(1), false, "6 on 8");
}

#[test]
fn a_norms_tail_with_the_wrong_statistic_is_caught() {
    check_tail([37, 4, 256], 7, Some(3), true, "wrong statistic");
}

#[test]
fn hyper_read_mix_matches_unfused_bits() {
    check_read_mix(
        37,
        4,
        256,
        64,
        TileFormat::BFP8,
        Layout::ByColumn,
        303,
        8,
        None,
        true,
        "BFP8 ByColumn T=37 S=4 H=256 R=64",
    );
    check_read_mix(
        37,
        4,
        256,
        64,
        TileFormat::BFP8,
        Layout::Interleaved,
        404,
        8,
        None,
        true,
        "BFP8 Interleaved T=37 S=4 H=256 R=64",
    );
    check_read_mix(
        65,
        3,
        128,
        32,
        TileFormat::FP32,
        Layout::Interleaved,
        505,
        8,
        None,
        true,
        "FP32 Interleaved T=65 S=3 H=128 R=32",
    );
}

#[test]
fn hyper_fused_negative_controls_and_overflow() {
    check_write_norm(
        37,
        4,
        256,
        606,
        8,
        Some(WriteNormFault::SkipWeight),
        false,
        "skip_w",
    );
    check_write_norm(
        37,
        4,
        256,
        607,
        8,
        Some(WriteNormFault::SkipScale),
        false,
        "skip_scale",
    );
    check_read_mix(
        37,
        4,
        256,
        64,
        TileFormat::BFP8,
        Layout::ByColumn,
        608,
        8,
        Some(ReadMixFault::SkipSigmoid),
        false,
        "skip_sigmoid",
    );
    check_read_mix(
        37,
        4,
        256,
        64,
        TileFormat::BFP8,
        Layout::ByColumn,
        609,
        8,
        Some(ReadMixFault::DropLastStream),
        false,
        "drop_last_stream",
    );
    assert!(!write_norm_fits(16384, 4));
    assert!(!read_mix_fits(2048, 2048, 4, TileFormat::FP32));
    with_session(4, |s| {
        let x = s.upload(&vec![0.0f32; 32 * 4 * 128], 32, 4 * 128).unwrap();
        let bad_y = s.upload(&vec![0.0f32; 32 * 64], 32, 64).unwrap();
        let w = s.upload(&vec![0.0f32; 32 * 4], 32, 4).unwrap();
        let sc = s.upload(&vec![1.0f32; 4 * 128], 1, 4 * 128).unwrap();
        let err = s
            .hyper_write_norm(&x, &bad_y, &w, &sc, 4, 1e-6)
            .expect_err("bad shape must refuse");
        assert!(matches!(err, TensorError::Shape(_)));
        for t in [x, bad_y, w, sc] {
            let _ = s.free(t);
        }
    });
}

#[test]
fn hyper_write_and_read_on_tt_eager_and_traced() {
    type B = burn_tt::Tt;
    let cfg = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(8)),
        budget: 1 << 40,
        ..Default::default()
    };
    tt_tests::burn_device::with_device(cfg, |dev| {
        const T: usize = 37;
        const S: usize = 4;
        const H: usize = 128;
        const R: usize = 64;
        struct Seed<'a, B: burn::tensor::backend::Backend> {
            dev: &'a B::Device,
            step: usize,
        }
        impl<B: burn::tensor::backend::Backend> ModuleMapper<B> for Seed<'_, B> {
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<B, D>>,
            ) -> Param<Tensor<B, D>> {
                let shape = param.val().shape();
                let n: usize = shape.dims::<D>().iter().product();
                let seed = 701 + self.step as u64;
                self.step += 1;
                Param::from_tensor(Tensor::from_data(
                    TensorData::new(values(seed, n), shape),
                    self.dev,
                ))
            }
        }
        let hc = HyperConnection::<B>::new(S, H, R, 1e-6, true, &dev)
            .map(&mut Seed { dev: &dev, step: 0 });

        let x1_d = values(711, T * S * H);
        let y1_d = values(712, T * H);
        let w1_d = values(713, T * S);
        let x2_d = values(721, T * S * H);
        let y2_d = values(722, T * H);
        let w2_d = values(723, T * S);

        let mk = |xv: Vec<f32>, yv: Vec<f32>, wv: Vec<f32>| {
            (
                Tensor::<B, 3>::from_data(TensorData::new(xv, [1, T, S * H]), &dev),
                Tensor::<B, 3>::from_data(TensorData::new(yv, [1, T, H]), &dev),
                Tensor::<B, 3>::from_data(TensorData::new(wv, [1, T, S]), &dev),
            )
        };
        let (x1, y1, w1) = mk(x1_d, y1_d, w1_d);
        let (x2, y2, w2) = mk(x2_d.clone(), y2_d.clone(), w2_d.clone());

        // Compare `write_and_read` eager against separate `write` + `read`.
        let (ux1, um1, uw1) = {
            let xn = write(x1.clone(), y1.clone(), w1.clone());
            let (m, w) = hc.read(xn.clone());
            (
                xn.into_data().to_vec::<f32>().unwrap(),
                m.into_data().to_vec::<f32>().unwrap(),
                w.unwrap().into_data().to_vec::<f32>().unwrap(),
            )
        };
        let (fx1, fm1, fw1) = hc.write_and_read(x1.clone(), y1.clone(), w1.clone());
        assert_eq!(
            bits(&fx1.into_data().to_vec::<f32>().unwrap()),
            bits(&ux1),
            "x_next eager"
        );
        assert_eq!(
            bits(&fm1.into_data().to_vec::<f32>().unwrap()),
            bits(&um1),
            "mixed eager"
        );
        assert_eq!(
            bits(&fw1.unwrap().into_data().to_vec::<f32>().unwrap()),
            bits(&uw1),
            "w eager"
        );

        let (fx2, fm2, fw2) = hc.write_and_read(x2, y2, w2);
        let (ex2, em2, ew2) = (
            fx2.into_data().to_vec::<f32>().unwrap(),
            fm2.into_data().to_vec::<f32>().unwrap(),
            fw2.unwrap().into_data().to_vec::<f32>().unwrap(),
        );
        assert_ne!(bits(&ux1), bits(&ex2), "distinct replay inputs");

        // Trace capture + 2 replays.
        let ix = burn_tt::resolve_float_tensor(&x1.clone().into_primitive().tensor());
        let iy = burn_tt::resolve_float_tensor(&y1.clone().into_primitive().tensor());
        let iw = burn_tt::resolve_float_tensor(&w1.clone().into_primitive().tensor());
        let (trace, cap) = burn_tt::TracedInference::capture(&[&ix, &iy, &iw], || {
            let (xo, mo, wo) = hc.write_and_read(x1.clone(), y1.clone(), w1.clone());
            vec![
                burn_tt::resolve_float_tensor(&xo.into_primitive().tensor()),
                burn_tt::resolve_float_tensor(&mo.into_primitive().tensor()),
                burn_tt::resolve_float_tensor(&wo.unwrap().into_primitive().tensor()),
            ]
        })
        .expect("capture hyper trace");
        assert_eq!(bits(cap[0].as_f32().unwrap()), bits(&ux1));
        assert_eq!(bits(cap[1].as_f32().unwrap()), bits(&um1));
        assert_eq!(bits(cap[2].as_f32().unwrap()), bits(&uw1));

        let r2 = trace
            .run(vec![
                burn_tt::InputPayload::F32(x2_d),
                burn_tt::InputPayload::F32(y2_d),
                burn_tt::InputPayload::F32(w2_d),
            ])
            .unwrap();
        assert_eq!(bits(r2[0].as_f32().unwrap()), bits(&ex2));
        assert_eq!(bits(r2[1].as_f32().unwrap()), bits(&em2));
        assert_eq!(bits(r2[2].as_f32().unwrap()), bits(&ew2));
    });
}

#[cfg(feature = "silicon")]
#[test]
fn hyper_fused_qwen4_shape_bit_exact() {
    check_write_norm(1024, 4, 2048, 901, 120, None, true, "Qwen4 write_norm");
    check_read_mix(
        1024,
        4,
        2048,
        256,
        TileFormat::BFP8,
        Layout::ByColumn,
        902,
        120,
        None,
        true,
        "Qwen4 read_mix BFP8 ByColumn",
    );
}

/// Prints the time of the grouped norm alone, as the op of whole jobs and streamed, at the shapes
/// Qwen4's 1,024-row chunk runs it at: what `STREAMED_TILES` and the tail's constants are read
/// from. `--include-ignored`.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "a timing probe: prints, asserts nothing"]
fn probe_grouped_norm_times() {
    for [rows, cols, group] in [
        [1024usize, 8192usize, 2048usize],
        [512, 8192, 2048],
        [1024, 8192, 512],
        [1024, 4096, 128],
        [1024, 2048, 128],
    ] {
        with_session(120, |s| {
            let x = s.upload(&values(11, rows * cols), rows, cols).unwrap();
            let scale = s.upload(&values(12, cols), 1, cols).unwrap();
            let mut time = |streamed: bool, tail: Option<usize>| {
                const COPIES: usize = 8;
                probe_grouped_streamed(Some(streamed));
                probe_norm_tail(tail);
                s.begin_trace().unwrap();
                let mut last: Option<DramTensor> = None;
                for _ in 0..COPIES {
                    let from = last.as_ref().unwrap_or(&x);
                    let next = s
                        .rms_norm_grouped_as(from, Some(&scale), group, 1e-6, Elem::F32)
                        .unwrap();
                    if let Some(t) = last.replace(next) {
                        s.free(t).unwrap();
                    }
                }
                s.free(last.expect("a copy")).unwrap();
                let id = s.end_trace().unwrap();
                probe_grouped_streamed(None);
                probe_norm_tail(None);
                let mut times: Vec<f64> = (0..9)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        s.replay(id).unwrap();
                        s.sync().unwrap();
                        start.elapsed().as_secs_f64() * 1e6 / COPIES as f64
                    })
                    .skip(2)
                    .collect();
                s.release_trace(id).unwrap();
                times.sort_by(f64::total_cmp);
                times[times.len() / 2]
            };
            println!(
                "[{rows}, {cols}] by {group}: whole jobs {:.1} us, streamed {:.1}, with its tail {:.1}",
                time(false, None),
                time(true, Some(0)),
                time(true, None)
            );
        });
    }
}

/// Both of a streamed norm's ops say what L1 they plan: captured below a persistent region
/// (`Session::set_l1_region`), neither is refused as an op that "did not plan its L1 layout while
/// captured" (`TraceError::IntoRegion`; the tail was, in Qwen4's `Chunk` trace, 1798055056), and
/// the replay gives the eager bits.
#[test]
fn a_norm_with_a_tail_is_captured_below_a_region() {
    with_session(7, |s| {
        let [x, y, w, scale] = write_norm_operands(s, 64, 4, 256, 707);
        probe_norm_tail(Some(3));
        let (a, b) = s.hyper_write_norm(&x, &y, &w, &scale, 4, 1e-6).unwrap();
        let want = [&a, &b].map(|t| bits(&s.download(t).unwrap()));
        s.set_l1_region(64 << 10);
        let before = norm_tails();
        s.begin_trace().unwrap();
        let (c, d) = s.hyper_write_norm(&x, &y, &w, &scale, 4, 1e-6).unwrap();
        let id = s.end_trace().expect("captured below a region");
        probe_norm_tail(None);
        assert_eq!(norm_tails() - before, 1, "a tail captured");
        s.replay(id).unwrap();
        s.sync().unwrap();
        let got = [&c, &d].map(|t| bits(&s.download(t).unwrap()));
        assert!(got == want, "replayed below a region");
        s.release_trace(id).unwrap();
        for t in [x, y, w, scale, a, b, c, d] {
            s.free(t).unwrap();
        }
    });
}

/// In a capture a streamed norm takes its scale from the scale's packed twin, a tile for the rows of 32: the replay
/// gives the eager bits (the scale's tiles whole), fused with its write and alone, with a tail, and for groups of 20
/// tiles, some of whose strips cross from one packed tile to the next. Once the host has written other scales, the
/// next replay's are theirs.
#[test]
fn a_captured_norm_reads_its_scale_packed() {
    const ROWS: usize = 64;
    const GROUP: usize = 640;
    const COLS: usize = 3 * GROUP;
    fn norms(s: &mut Sess<'_>, of: [&DramTensor; 6]) -> [DramTensor; 3] {
        let [x, y, w, scale, z, gamma] = of;
        let (a, b) = s.hyper_write_norm(x, y, w, scale, 4, 1e-6).unwrap();
        let c = s.rms_norm_grouped_as(z, Some(gamma), GROUP, 1e-6, Elem::F32);
        [a, b, c.unwrap()]
    }
    fn read(s: &mut Sess<'_>, made: &[DramTensor; 3]) -> [Vec<u32>; 3] {
        s.sync().unwrap();
        made.each_ref().map(|t| bits(&s.download(t).unwrap()))
    }
    with_session(7, |s| {
        probe_grouped_streamed(Some(true));
        probe_norm_tail(Some(3));
        let [x, y, w, scale] = write_norm_operands(s, ROWS, 4, 256, 907);
        let z = s.upload(&values(911, ROWS * COLS), ROWS, COLS).unwrap();
        let gamma = s.upload(&values(912, COLS), 1, COLS).unwrap();
        let others = [values(913, 1024), values(914, COLS)];
        let other_scale = s.upload(&others[0], 1, 1024).unwrap();
        let other_gamma = s.upload(&others[1], 1, COLS).unwrap();

        let mut want = Vec::new();
        for [scale, gamma] in [[&scale, &gamma], [&other_scale, &other_gamma]] {
            let made = norms(s, [&x, &y, &w, scale, &z, gamma]);
            want.push(read(s, &made));
            for t in [scale, gamma] {
                assert!(s.packed_twin(t).is_none(), "run fresh, whole tiles");
            }
        }
        assert!(want[0][1] != want[1][1] && want[0][2] != want[1][2]);

        s.begin_trace().unwrap();
        let made = norms(s, [&x, &y, &w, &scale, &z, &gamma]);
        let id = s.end_trace().unwrap();
        for t in [&scale, &gamma] {
            assert!(s.packed_twin(t).is_some(), "captured, a packed row");
        }
        s.replay(id).unwrap();
        assert!(read(s, &made) == want[0], "the replay");
        s.write(&scale, &others[0]).unwrap();
        s.write(&gamma, &others[1]).unwrap();
        s.replay(id).unwrap();
        assert!(
            read(s, &made) == want[1],
            "the replay after other scales were written"
        );
        s.release_trace(id).unwrap();
        probe_grouped_streamed(None);
        probe_norm_tail(None);
    });
}
