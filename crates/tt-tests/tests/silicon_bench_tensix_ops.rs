//! Validated release Burn operation baselines, including final result readback.
#![cfg(feature = "silicon")]
use burn::tensor::{
    module,
    ops::{AttentionModuleOptions, ConvOptions},
    Int, Tensor, TensorData, TensorPrimitive,
};
use burn_tt::TtBackend;
use std::time::Instant;
use tt_tests::backend::{with_tiles, Sess};
use tt_tests::{
    bench::{report, Stats},
    burn_device::{with_device, Config},
};

fn measure(key: &str, mut run: impl FnMut() -> TensorData, expected: &[f32]) {
    let mut samples = Vec::new();
    for repetition in 0..9 {
        let start = Instant::now();
        let output = run();
        let elapsed = start.elapsed().as_secs_f64() * 1e6;
        assert_eq!(output.convert::<f32>().to_vec::<f32>().unwrap(), expected);
        if repetition >= 2 {
            samples.push(elapsed);
        }
    }
    report(key, "us", "host", Stats::of(samples));
}

#[test]
#[ignore = "benchmark"]
fn resident_operation_baselines() {
    with_device(
        Config {
            tiles: Some(burn_tt::TileChoice::Count(2)),
            ..Config::default()
        },
        |d| {
            println!("BENCH {{\"kind\":\"conditions\",\"git\":\"{}\",\"release\":{},\"tiles\":2,\"warmups\":2,\"samples\":7,\"inputs\":\"resident\",\"timing\":\"host dispatch through final output readback; validation outside timing\",\"dtype\":\"F32 unless key says I32\"}}", tt_tests::bench::git_sha(), !cfg!(debug_assertions));
            let ints = Tensor::<TtBackend, 2, Int>::from_data(
                TensorData::new(vec![12345; 37 * 70], [37, 70]),
                &d,
            )
            .add_scalar(0);
            measure(
                "I32 division [37,70] / 3",
                || ints.clone().div_scalar(3).into_data(),
                &vec![4115.0; 37 * 70],
            );
            let x = Tensor::<TtBackend, 4>::ones([1, 1, 9, 10], &d).to_device(&d);
            measure(
                "average pool [1,1,9,10] kernel4x8",
                || module::avg_pool2d(x.clone(), [4, 8], [1, 1], [0, 0], false, false).into_data(),
                &[1.0; 18],
            );
            let w = Tensor::<TtBackend, 4>::ones([2, 1, 2, 2], &d).to_device(&d);
            measure(
                "conv2d [1,1,9,10] weight[2,1,2,2]",
                || {
                    module::conv2d(
                        x.clone(),
                        w.clone(),
                        None,
                        ConvOptions::new([1, 1], [0, 0], [1, 1], 1),
                    )
                    .into_data()
                },
                &[4.0; 144],
            );
            let q = Tensor::<TtBackend, 4>::zeros([1, 1, 3, 32], &d).to_device(&d);
            let k = Tensor::<TtBackend, 4>::zeros([1, 1, 64, 32], &d).to_device(&d);
            let v = Tensor::<TtBackend, 4>::ones([1, 1, 64, 32], &d).to_device(&d);
            measure(
                "attention Q[1,1,3,32] KVseq64",
                || {
                    module::attention(
                        q.clone(),
                        k.clone(),
                        v.clone(),
                        None,
                        None,
                        AttentionModuleOptions {
                            scale: None,
                            softcap: None,
                            is_causal: false,
                        },
                    )
                    .into_data()
                },
                &[1.0; 96],
            );
        },
    );
}

#[test]
#[ignore = "benchmark"]
fn bf16_and_mesh_operation_baselines() {
    use burn::tensor::FloatDType;
    let run = |d: burn_tt::TtDevice, mesh: bool| {
        println!("BENCH {{\"kind\":\"conditions\",\"git\":\"{}\",\"release\":{},\"cards\":{},\"warmups\":2,\"samples\":7,\"timing\":\"host dispatch through final readback; validation outside timing\"}}",tt_tests::bench::git_sha(),!cfg!(debug_assertions),if mesh {2} else {1});
        for dtype in [FloatDType::F32, FloatDType::BF16] {
            if !mesh && dtype == FloatDType::F32 {
                continue;
            }
            let x = Tensor::<TtBackend, 4>::ones([1, 64, 2, 3], &d)
                .cast(dtype)
                .to_device(&d);
            let w = Tensor::<TtBackend, 4>::ones([64, 64, 1, 1], &d)
                .cast(dtype)
                .to_device(&d);
            let execution = burn_tt::mesh_execution(d);
            measure(
                &format!("{dtype:?} mesh={mesh} conv2d x[1,64,2,3] w[64,64,1,1]"),
                || {
                    module::conv2d(
                        x.clone(),
                        w.clone(),
                        None,
                        ConvOptions::new([1, 1], [0, 0], [1, 1], 1),
                    )
                    .into_data()
                },
                &[64.0; 384],
            );
            let q = Tensor::<TtBackend, 4>::zeros([1, 1, 3, 64], &d)
                .cast(dtype)
                .to_device(&d);
            let k = Tensor::<TtBackend, 4>::zeros([1, 1, 64, 64], &d)
                .cast(dtype)
                .to_device(&d);
            let v = Tensor::<TtBackend, 4>::ones([1, 1, 64, 64], &d)
                .cast(dtype)
                .to_device(&d);
            measure(
                &format!("{dtype:?} mesh={mesh} attention Q[1,1,3,64] KVseq64"),
                || {
                    module::attention(
                        q.clone(),
                        k.clone(),
                        v.clone(),
                        None,
                        None,
                        AttentionModuleOptions {
                            scale: None,
                            softcap: None,
                            is_causal: false,
                        },
                    )
                    .into_data()
                },
                &[1.0; 192],
            );
            if let Some(before) = execution {
                let after = burn_tt::mesh_execution(d).unwrap();
                for card in 0..2 {
                    assert!(after.completed_matmuls[card] > before.completed_matmuls[card]);
                }
                assert!(after.acknowledged_ethernet_bytes > before.acknowledged_ethernet_bytes);
            }
        }
    };
    with_device(Config::default(), |d| run(d, false));
    tt_tests::burn_device::with_mesh_device(Config::default(), 2, |d| run(d, true));
}

// ---------------------------------------------------------------------------
// P2: K-blocked matmul, forced block lengths against the planner's own choice.
// ---------------------------------------------------------------------------

fn k_block_session(f: impl FnOnce(&mut Sess<'_>)) {
    with_tiles(2, f);
}

fn same_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{what}: element {i}: {a} vs {b}");
    }
}

/// `matmul/k_block/<shape>/<limit>`: `[64,8192] @ [8192,64]` and a ragged dense
/// `[37,4097] @ [4097,35]`, TF32 Src, F32 storage, HiFi4, two tiles.
///
/// Every sample is validated outside the timing: bit for bit against the
/// planner-chosen ("unsplit") product of the same operands, and for the
/// `[64,8192]` shape also against an independent exact prediction (B is
/// sparse identity-like, so every product and sum is exact and A's leading
/// columns are the answer in any accumulation order). Forced limits are K
/// tiles per block; `unsplit` is `set_matmul_k_block_limit(None)`.
#[test]
#[ignore = "benchmark"]
fn k_block_matmul_baselines() {
    use std::num::NonZeroUsize;
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    use tt_tests::bench::Conditions;
    k_block_session(|s| {
        let tile = s.tile();
        Conditions::measure(s.device(), tt_tests::backend::device_index(), tile).print();
        println!("BENCH {{\"kind\":\"conditions\",\"git\":\"{}\",\"release\":{},\"tiles\":2,\"warmups\":2,\"samples\":7,\"route\":\"Tf32FromFp32\",\"fidelity\":\"HiFi4\",\"inputs\":\"resident GDDR tensors\",\"timing\":\"host dispatch through sync; validation outside timing\"}}", tt_tests::bench::git_sha(), !cfg!(debug_assertions));
        for (m, k, n, identity) in [(64usize, 8192usize, 64usize, true), (37, 4097, 35, false)] {
            let av: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 - 6.0).collect();
            let bv: Vec<f32> = if identity {
                (0..k * n)
                    .map(|i| if i / n == i % n { 1.0 } else { 0.0 })
                    .collect()
            } else {
                (0..k * n)
                    .map(|i| ((i * 73 + 11) % 257) as f32 / 131.0 - 1.0)
                    .collect()
            };
            let a = s.upload(&av, m, k).unwrap();
            let b = s.upload(&bv, k, n).unwrap();
            let product = |s: &mut tt_kernels::session::Session<tt_kmd::Kmd>| {
                s.matmul_dram(
                    &a,
                    &b,
                    (SrcRoute::Tf32FromFp32, Fidelity::HiFi4),
                    tt_tests::harness::BUDGET * 80,
                )
                .unwrap()
            };
            s.set_matmul_k_block_limit(None);
            let baseline = product(s);
            let want = s.download(&baseline).unwrap();
            s.free(baseline).unwrap();
            if identity {
                let exact: Vec<f32> = (0..m)
                    .flat_map(|r| av[r * k..r * k + n].iter().copied())
                    .collect();
                same_bits(&want, &exact, "unsplit vs exact");
            }
            let k_tiles = k.div_ceil(32);
            for limit in [None, Some(1usize), Some(4), Some(16), Some(64)] {
                if limit.is_some_and(|l| l >= k_tiles) {
                    continue;
                }
                s.set_matmul_k_block_limit(limit.and_then(NonZeroUsize::new));
                let label = limit.map_or_else(|| "unsplit".to_string(), |l| format!("k_block={l}"));
                let before = s.dataflow_stats().clone();
                let mut samples = Vec::new();
                for repetition in 0..9 {
                    s.sync().unwrap();
                    let start = Instant::now();
                    let out = product(s);
                    s.sync().unwrap();
                    let elapsed = start.elapsed().as_secs_f64() * 1e6;
                    same_bits(&s.download(&out).unwrap(), &want, &label);
                    s.free(out).unwrap();
                    if repetition >= 2 {
                        samples.push(elapsed);
                    }
                }
                let after = s.dataflow_stats();
                let key = format!("matmul/k_block/[{m},{k}]@[{k},{n}]/{label}");
                report(&key, "us", "host", Stats::of(samples));
                println!(
                    "MEASURE {key}: regions={} batches={} release_waits={} transfer_packets={} (9 runs)",
                    after.regions - before.regions,
                    after.batches - before.batches,
                    after.release_waits - before.release_waits,
                    after.transfer_packets - before.transfer_packets
                );
            }
            s.set_matmul_k_block_limit(None);
            s.free(a).unwrap();
            s.free(b).unwrap();
        }
    });
}

// ---------------------------------------------------------------------------
// R3: Burn LayerNorm / RMSNorm compositions, forward and backward.
// ---------------------------------------------------------------------------

mod norm_bench {
    use super::*;
    use burn::{
        backend::Autodiff,
        module::Param,
        nn::{LayerNormConfig, RmsNormConfig},
        tensor::{
            backend::{AutodiffBackend, Backend},
            DType, TensorCreationOptions,
        },
    };
    use burn_flex::{Flex, FlexDevice};
    use burn_tt::tensor_traffic;
    use tt_kernels::{
        kind,
        sfpu::{
            ops::{kind_sfpu, pow_bound, reference},
            reduce::{reference as reduce_reference, Axis, ReduceOp},
        },
    };
    use tt_tests::burn_device::assert_native_model;

    type Ad = Autodiff<TtBackend>;
    type FlexAd = Autodiff<Flex>;
    const EPS: f32 = 1.0;
    const U32: f64 = 1.0 / 16_777_216.0;
    const UBF: f64 = 1.0 / 256.0;

    fn read(data: TensorData) -> Vec<f32> {
        data.convert::<f32>().to_vec::<f32>().unwrap()
    }

    /// `x`: row 0 constant, the rest multiples of 1/16 in [-1, 1] (exact in
    /// BF16); `g`: multiples of 1/8 in [-1, 1].
    fn inputs(rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
        let x = (0..rows * cols)
            .map(|i| {
                if i / cols == 0 {
                    1.0
                } else {
                    ((i * 13) % 31) as f32 / 16.0 - 1.0
                }
            })
            .collect();
        let g = (0..rows * cols)
            .map(|i| ((i * 7) % 17) as f32 / 8.0 - 1.0)
            .collect();
        (x, g)
    }

    /// Independent exact oracle: f64, no rounding. Returns y, dx, dgamma, dbeta for
    /// `loss = sum(g * norm(x))` with gamma = 1, beta = 0:
    /// `dx = (h - mean h)/d - c mean(h c)/d^3` (LayerNorm; RMS has `c = x` and no
    /// `mean h` term), `dgamma_j = sum_r g x_hat`, `dbeta_j = sum_r g`.
    fn exact(x: &[f32], g: &[f32], rows: usize, cols: usize, rms: bool) -> [Vec<f64>; 4] {
        let (mut y, mut dx) = (vec![0.0; rows * cols], vec![0.0; rows * cols]);
        let (mut dgamma, mut dbeta) = (vec![0.0; cols], vec![0.0; cols]);
        let n = cols as f64;
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let h = &g[r * cols..(r + 1) * cols];
            let mean = if rms {
                0.0
            } else {
                row.iter().map(|v| f64::from(*v)).sum::<f64>() / n
            };
            let c: Vec<f64> = row.iter().map(|v| f64::from(*v) - mean).collect();
            let var = c.iter().map(|c| c * c).sum::<f64>() / n;
            let d = (var + f64::from(EPS)).sqrt();
            let mean_h = if rms {
                0.0
            } else {
                h.iter().map(|v| f64::from(*v)).sum::<f64>() / n
            };
            let mean_hc = h
                .iter()
                .zip(&c)
                .map(|(h, c)| f64::from(*h) * c)
                .sum::<f64>()
                / n;
            for j in 0..cols {
                y[r * cols + j] = c[j] / d;
                dx[r * cols + j] = (f64::from(h[j]) - mean_h) / d - c[j] * mean_hc / (d * d * d);
                dgamma[j] += f64::from(h[j]) * c[j] / d;
                dbeta[j] += f64::from(h[j]);
            }
        }
        [y, dx, dgamma, dbeta]
    }

    /// Relative factor for an error accumulated along a path of `f32_depth`
    /// F32 roundings (any summation order: `gamma_k` of the abs-sum) and, for
    /// BF16 storage, `bf16_depth` BF16 roundings of op results (the adapter
    /// contract: BF16 operands widen to F32, each Burn op rounds its result once,
    /// reductions accumulate in F32).
    fn relative(f32_depth: usize, bf16_depth: usize, bf16: bool) -> f64 {
        let gamma = |k: usize, u: f64| {
            let ku = k as f64 * u;
            assert!(ku < 1.0, "depth {k} too large for the model");
            ku / (1.0 - ku)
        };
        gamma(f32_depth, U32) + if bf16 { gamma(bf16_depth, UBF) } else { 0.0 }
    }

    /// Derived absolute bounds against the exact oracle: `[y, dx, dgamma, dbeta]`.
    ///
    /// Inputs satisfy `|x| <= 1`, `|g| <= 1 = G`, `epsilon = 1`, so `d >= 1`.
    /// For an expression of additions, subtractions, products and divisions
    /// whose every operation rounds with relative error `<= u`, the result is
    /// within `gamma_N * A` of exact, `N` the longest operation chain and `A`
    /// the same expression evaluated on absolute values (so cancellation in
    /// `x - mean` is covered). SFPU `sqrt` and `/` are within 1.5 ulp (<= 3u),
    /// counted as three roundings; `epsilon > 0` keeps `d` away from zero.
    /// Forward chain: sum (n-1), mean (2), sub, square, sum (n-1), mean (2),
    /// +eps, sqrt (3), divide (3), gamma, beta: `2n + 13 <= 2n + 16`. The
    /// quotient's numerator and denominator both carry it: factor 2, with
    /// `A_c = |x| + |mean| <= 2` (1 for RMS). Backward adds the sums over `n`
    /// (d's gradient and the mean's) and over rows, `N <= 4 max(n, rows) + 64`;
    /// the absolute-value gradient `|h|/d + A_c^2 G/d^3 + means` is
    /// `<= 10G` (LayerNorm) / `2G` (RMS). Sqrt's backward evaluates
    /// `pow(w, -0.5)` with `w = var + eps <= 5`: `4 pow_bound` of that term
    /// (step70's allowance). BF16 chains: 16 forward, 64 backward.
    fn bounds(rows: usize, cols: usize, rms: bool, bf16: bool) -> [f64; 4] {
        let a_c = if rms { 1.0 } else { 2.0 };
        let fwd = relative(2 * cols + 16, 16, bf16);
        let back = relative(4 * cols.max(rows) + 64, 64, bf16);
        let a_dx = if rms { 2.0 } else { 10.0 };
        let pow = 4.0 * pow_bound(5.0, -0.5);
        [
            1.01 * 2.0 * fwd * a_c,
            1.01 * (2.0 * back + pow) * a_dx,
            1.01 * 2.0 * back * rows as f64 * a_c,
            1.01 * 2.0 * back * rows as f64,
        ]
    }

    /// Step70's specification model of the forward composition: bit-exact for
    /// F32 (programs run through the SFPU interpreter).
    fn model(x: &[f32], rows: usize, cols: usize, rms: bool) -> Vec<f32> {
        let mean = |x: &[f32]| {
            let sum = reduce_reference(ReduceOp::Sum, Axis::Cols, x, rows, cols);
            reference(kind::MUL_SCALAR, 1.0 / cols as f32, &sum, None, rows, 1)
        };
        let centered = if rms {
            x.to_vec()
        } else {
            reference(kind::SUB, 0.0, x, Some(&mean(x)), rows, cols)
        };
        let squared = reference(kind::MUL, 0.0, &centered, Some(&centered), rows, cols);
        let var = reference(kind::ADD_SCALAR, EPS, &mean(&squared), None, rows, 1);
        let denom = reference(kind_sfpu::SQRT, 0.0, &var, None, rows, 1);
        reference(kind_sfpu::DIV, 0.0, &centered, Some(&denom), rows, cols)
    }

    fn norm<B: Backend>(
        x: Tensor<B, 2>,
        gamma: Tensor<B, 1>,
        beta: Tensor<B, 1>,
        rms: bool,
    ) -> Tensor<B, 2> {
        let cols = x.dims()[1];
        let device = x.device();
        if rms {
            let mut m = RmsNormConfig::new(cols)
                .with_epsilon(f64::from(EPS))
                .init::<B>(&device);
            m.gamma = Param::from_tensor(gamma);
            m.forward(x)
        } else {
            let mut m = LayerNormConfig::new(cols)
                .with_epsilon(f64::from(EPS))
                .init::<B>(&device);
            m.gamma = Param::from_tensor(gamma);
            m.beta = Some(Param::from_tensor(beta));
            m.forward(x)
        }
    }

    /// `[dx, dgamma, dbeta]` of `sum(g * norm(x))`.
    fn gradients<B: AutodiffBackend>(
        x: &Tensor<B, 2>,
        gamma: &Tensor<B, 1>,
        beta: &Tensor<B, 1>,
        g: &Tensor<B, 2>,
        rms: bool,
    ) -> Vec<Vec<f32>> {
        let out = norm(x.clone(), gamma.clone(), beta.clone(), rms);
        let grads = (out * g.clone()).sum().backward();
        // RmsNorm has no beta: two gradients.
        let mut out = vec![
            read(x.grad(&grads).unwrap().into_data()),
            read(gamma.grad(&grads).unwrap().into_data()),
        ];
        if !rms {
            out.push(read(beta.grad(&grads).unwrap().into_data()));
        }
        out
    }

    fn within(got: &[f32], want: &[f32], bound: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (f64::from(*g) - f64::from(*w)).abs() <= bound,
                "{what}[{i}]: {g} vs {w} (bound {bound:e})"
            );
        }
    }

    fn within_exact(got: &[f32], want: &[f64], bound: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (f64::from(*g) - *w).abs() <= bound,
                "{what}[{i}]: {g} vs exact {w} (bound {bound:e})"
            );
        }
    }

    fn time(key: &str, mut run: impl FnMut() -> Vec<Vec<f32>>, first: &[Vec<f32>]) {
        let mut samples = Vec::new();
        let mut downloads = 0;
        for repetition in 0..9 {
            let before = tensor_traffic();
            let start = Instant::now();
            let out = run();
            let elapsed = start.elapsed().as_secs_f64() * 1e6;
            downloads = (tensor_traffic() - before).downloads;
            // The device is deterministic: every repetition repeats the validated bits.
            for (o, f) in out.iter().zip(first) {
                same_bits(o, f, key);
            }
            if repetition >= 2 {
                samples.push(elapsed);
            }
        }
        report(key, "us", "host", Stats::of(samples));
        println!("MEASURE {key}: downloads_per_run={downloads}");
    }

    /// A shape's inputs, and what its results are held to.
    struct Case<'a> {
        shape: [usize; 2],
        rms: bool,
        x: &'a [f32],
        g: &'a [f32],
        /// `y`, `dx`, `dgamma` and `dbeta` in f64.
        want: [Vec<f64>; 4],
        /// How far F32 may be from each of `want`.
        flex_bounds: [f64; 4],
        /// burn-flex's F32 `y`, or its gradients.
        flex: Vec<Vec<f32>>,
    }

    impl Case<'_> {
        /// `values` of the case's shape.
        fn tensor<B: Backend>(
            &self,
            values: &[f32],
            to: impl Into<TensorCreationOptions<B>>,
        ) -> Tensor<B, 2> {
            Tensor::from_data(TensorData::new(values.to_vec(), self.shape), to)
        }

        /// `gamma` or `beta`: `value` in every column.
        fn columns<B: Backend>(
            &self,
            value: f32,
            to: impl Into<TensorCreationOptions<B>>,
        ) -> Tensor<B, 1> {
            let cols = self.shape[1];
            Tensor::from_data(TensorData::new(vec![value; cols], [cols]), to)
        }

        /// burn-flex's F32 results, held to the exact ones.
        fn on_flex(&self, forward: bool) -> Vec<Vec<f32>> {
            let d = &FlexDevice;
            if forward {
                let x = self.tensor::<Flex>(self.x, d);
                let y = norm(x, self.columns(1.0, d), self.columns(0.0, d), self.rms);
                let y = read(y.into_data());
                within_exact(&y, &self.want[0], self.flex_bounds[0], "flex y vs exact");
                return vec![y];
            }
            let grads = gradients::<FlexAd>(
                &self.tensor(self.x, d).require_grad(),
                &self.columns(1.0, d).require_grad(),
                &self.columns(0.0, d).require_grad(),
                &self.tensor(self.g, d),
                self.rms,
            );
            for (i, grad) in grads.iter().enumerate() {
                let bound = self.flex_bounds[i + 1];
                within_exact(grad, &self.want[i + 1], bound, "flex grad vs exact");
            }
            grads
        }

        fn forward(&self, tag: &str, d: burn_tt::TtDevice, dtype: DType) {
            let ([rows, cols], rms) = (self.shape, self.rms);
            let bound = bounds(rows, cols, rms, dtype == DType::BF16)[0];
            let tx = self.tensor::<TtBackend>(self.x, (&d, dtype)).to_device(&d);
            let gamma = self.columns::<TtBackend>(1.0, (&d, dtype)).to_device(&d);
            let beta = self.columns::<TtBackend>(0.0, (&d, dtype)).to_device(&d);
            let (out, report_) = burn_tt::with_report(|| {
                let before = tensor_traffic();
                let out = norm(tx.clone(), gamma.clone(), beta.clone(), rms);
                assert_eq!(
                    tensor_traffic().downloads,
                    before.downloads,
                    "{tag}: a download before readback"
                );
                out
            });
            assert_native_model(&report_);
            let got = read(out.into_data());
            within_exact(&got, &self.want[0], bound, &format!("{tag} vs exact"));
            within(
                &got,
                &self.flex[0],
                bound + self.flex_bounds[0],
                &format!("{tag} vs flex"),
            );
            if dtype != DType::BF16 {
                same_bits(
                    &got,
                    &model(self.x, rows, cols, rms),
                    &format!("{tag} vs spec model"),
                );
            }
            time(
                tag,
                || {
                    vec![read(
                        norm(tx.clone(), gamma.clone(), beta.clone(), rms).into_data(),
                    )]
                },
                &[got],
            );
        }

        fn backward(&self, tag: &str, d: burn_tt::TtDevice, dtype: DType) {
            let ([rows, cols], rms) = (self.shape, self.rms);
            let tt_bounds = bounds(rows, cols, rms, dtype == DType::BF16);
            let tx = self.tensor::<Ad>(self.x, (&d, dtype)).require_grad();
            let tg = self.tensor::<Ad>(self.g, (&d, dtype));
            let gamma = self.columns::<Ad>(1.0, (&d, dtype)).require_grad();
            let beta = self.columns::<Ad>(0.0, (&d, dtype)).require_grad();
            let (got, report_) =
                burn_tt::with_report(|| gradients::<Ad>(&tx, &gamma, &beta, &tg, rms));
            assert_native_model(&report_);
            assert_eq!(got.len(), self.flex.len());
            for (i, name) in ["dx", "dgamma", "dbeta"].iter().enumerate().take(got.len()) {
                within_exact(
                    &got[i],
                    &self.want[i + 1],
                    tt_bounds[i + 1],
                    &format!("{tag} {name} vs exact"),
                );
                within(
                    &got[i],
                    &self.flex[i],
                    tt_bounds[i + 1] + self.flex_bounds[i + 1],
                    &format!("{tag} {name} vs flex"),
                );
            }
            time(tag, || gradients::<Ad>(&tx, &gamma, &beta, &tg, rms), &got);
        }
    }

    pub fn run(forward: bool) {
        println!("BENCH {{\"kind\":\"conditions\",\"git\":\"{}\",\"release\":{},\"tiles\":\"default\",\"warmups\":2,\"samples\":7,\"epsilon\":1.0,\"gamma\":1,\"beta\":0,\"timing\":\"host dispatch through final readback; validation outside timing\",\"validation\":\"exact f64 oracle and burn-flex within the derived bound; F32 forward also bit-exact against the SFPU specification model\"}}", tt_tests::bench::git_sha(), !cfg!(debug_assertions));
        with_device(Config::default(), |d| {
            for (rows, cols) in [(37usize, 8193usize), (65, 70)] {
                let (x, g) = inputs(rows, cols);
                for rms in [false, true] {
                    // Flex's F32 result, once per shape, is the reference for every dtype.
                    let mut case = Case {
                        shape: [rows, cols],
                        rms,
                        x: &x,
                        g: &g,
                        want: exact(&x, &g, rows, cols, rms),
                        flex_bounds: bounds(rows, cols, rms, false),
                        flex: Vec::new(),
                    };
                    case.flex = case.on_flex(forward);
                    for dtype in [DType::F32, DType::BF16] {
                        let tag = format!(
                            "norm/{}/{dtype:?}/{}/[{rows},{cols}]",
                            if rms { "RmsNorm" } else { "LayerNorm" },
                            if forward {
                                "forward"
                            } else {
                                "forward+backward"
                            }
                        );
                        if forward {
                            case.forward(&tag, d, dtype);
                        } else {
                            case.backward(&tag, d, dtype);
                        }
                    }
                }
            }
        });
    }
}

/// `norm/<LayerNorm|RmsNorm>/<F32|BF16>/forward/[rows,cols]` on `[37,8193]`
/// (wide, ragged rows) and `[65,70]`; epsilon 1, gamma 1, beta 0.
/// Validated every run (outside timing) against an f64 oracle and burn-flex
/// within a derived bound (see `norm_bench::bounds`), plus the F32 forward bit
/// for bit against step70's SFPU specification model, with no download before
/// the final readback.
#[test]
#[ignore = "benchmark"]
fn norm_forward_baselines() {
    norm_bench::run(true);
}

/// The same shapes through Autodiff: `sum(g * norm(x)).backward()` and the
/// readback of dx, dgamma and dbeta. Validated as above (no spec model: the
/// graph's sqrt backward is an approximation, bounded with `pow_bound`).
#[test]
#[ignore = "benchmark"]
fn norm_backward_baselines() {
    norm_bench::run(false);
}

// ---------------------------------------------------------------------------
// The Matrix Unit's rate at a prefill's product shapes, traced.
// ---------------------------------------------------------------------------

/// `matmul/throughput/[m,k]@[k,n]`: one product's rate on every tile at a prefill's shapes
/// (SmolLM2-1.7B: `K` = 2048, `N` = 2048 and 8192, `m` a chunk's tokens), TF32 Src, F32 storage,
/// HiFi4: what a prefill's products reach against the Matrix Unit's peak
/// (`docs/learnings/performance-scoreboard.md`, "Roofline").
///
/// The product is captured as a trace (`TracedInference`) with `A` its input, so a replay's time is
/// the card's: the input's write and the output's read are timed apart and left out. Reported: the
/// eager product (host dispatch through sync), the replay, and `2 m k n` over each replay in
/// TFLOPS. The capture counts what the product moves through GDDR (`set_count_trace_bytes`, host
/// work at store time only): its read bytes (`A`'s and `B`'s apart) and read entries, the units it
/// ran on, and the read rate over the replay, which say whether the mover or the Matrix Unit binds.
///
/// Validated outside the timing: the eager product's elements on a grid equal exact integer
/// arithmetic, and every replay equals the eager product bit for bit. The operands are integers in
/// [-3, 3], so every term of a group of eight is a multiple of its quantum
/// (`silicon-operating-notes.md`, "Matmul accumulation") and every sum (at most 6 x 2048) is exact
/// in F32. `TT_MATMUL_SHAPES` (`m,k,n;...`) measures other shapes.
#[test]
#[ignore = "benchmark"]
fn matmul_throughput() {
    use burn::tensor::backend::Backend;
    use burn_tt::{InputPayload, OutputPayload, TracedInference};
    with_device(
        Config {
            tiles: Some(burn_tt::TileChoice::All),
            ..Config::default()
        },
        |d| {
            println!("BENCH {{\"kind\":\"conditions\",\"git\":\"{}\",\"release\":{},\"tiles\":\"all\",\"warmups\":2,\"samples\":7,\"route\":\"Tf32FromFp32\",\"fidelity\":\"HiFi4\",\"inputs\":\"resident GDDR tensors\",\"timing\":\"eager: host dispatch through sync; replay: the card's side of a trace replay, input write and output read excluded; validation outside timing\"}}", tt_tests::bench::git_sha(), !cfg!(debug_assertions));
            burn_tt::set_count_trace_bytes(d, true).unwrap();
            // `TT_MATMUL_SHAPES` (`m,k,n;m,k,n;...`) replaces the default shapes: a prefill chunk's
            // own products, say.
            let shapes: Vec<(usize, usize, usize)> = std::env::var("TT_MATMUL_SHAPES").map_or_else(
                |_| {
                    vec![
                        (256, 2048, 2048),
                        (256, 2048, 8192),
                        (1024, 2048, 2048),
                        (1024, 2048, 8192),
                    ]
                },
                |v| {
                    v.split(';')
                        .map(|s| {
                            let d: Vec<usize> =
                                s.split(',').map(|x| x.trim().parse().unwrap()).collect();
                            (d[0], d[1], d[2])
                        })
                        .collect()
                },
            );
            for (m, k, n) in shapes {
                let av: Vec<f32> = (0..m * k)
                    .map(|i| ((i / k * 7 + i % k * 3) % 5) as f32 - 2.0)
                    .collect();
                let bv: Vec<f32> = (0..k * n)
                    .map(|i| ((i / n * 5 + i % n * 11) % 7) as f32 - 3.0)
                    .collect();
                let a = Tensor::<TtBackend, 2>::from_data(TensorData::new(av.clone(), [m, k]), &d);
                let b = Tensor::<TtBackend, 2>::from_data(TensorData::new(bv.clone(), [k, n]), &d);
                let key = format!("matmul/throughput/[{m},{k}]@[{k},{n}]");
                let flops = (2 * m * k * n) as f64;
                // Eager, and the reference every replay is held to.
                let mut want = Vec::new();
                let mut eager = Vec::new();
                for repetition in 0..9 {
                    let start = Instant::now();
                    let c = a.clone().matmul(b.clone());
                    TtBackend::sync(&d).unwrap();
                    let elapsed = start.elapsed().as_secs_f64() * 1e6;
                    let got = c.into_data().to_vec::<f32>().unwrap();
                    if repetition == 0 {
                        want = got;
                    } else {
                        assert_eq!(bits(&got), bits(&want), "{key}: eager run {repetition}");
                    }
                    if repetition >= 2 {
                        eager.push(elapsed);
                    }
                }
                exact_on_a_grid(&key, &want, (&av, &bv), [m, k, n]);
                report(&format!("{key}/eager"), "us", "host", Stats::of(eager));
                let eager_again = |label: String| time_again(d, (&a, &b), &want, &key, &label);
                // The control of the rounds after the capture (below): as many rounds before it.
                let rounds: usize = std::env::var("TT_MATMUL_EAGER_AFTER")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                for round in 0..rounds {
                    eager_again(format!("eager before capture, round {round}"));
                }
                // Traced: `A` is the input, `B` stays resident.
                let TensorPrimitive::Float(ap) = a.clone().into_primitive() else {
                    unreachable!()
                };
                ap.ensure_resident();
                let capture = || {
                    TracedInference::capture(&[&ap], || {
                        let TensorPrimitive::Float(c) =
                            a.clone().matmul(b.clone()).into_primitive()
                        else {
                            unreachable!()
                        };
                        vec![c]
                    })
                };
                let (trace, first) = capture().unwrap_or_else(|e| panic!("{key}: capture: {e}"));
                let out = |o: &[OutputPayload]| match &o[0] {
                    OutputPayload::F32(v) => v.clone(),
                    other @ OutputPayload::Bits(_) => panic!("{key}: output as {other:?}"),
                };
                assert_eq!(bits(&out(&first)), bits(&want), "{key}: the capture's run");
                let mut replay = Vec::new();
                for repetition in 0..9 {
                    let run = trace
                        .run_timed(vec![InputPayload::F32(av.clone())])
                        .unwrap();
                    assert_eq!(
                        bits(&out(&run.outputs)),
                        bits(&want),
                        "{key}: replay {repetition}"
                    );
                    if repetition >= 2 {
                        replay.push(run.replay.as_secs_f64() * 1e6);
                    }
                }
                report_replays(&key, &trace, &replay, flops);
                // The eager product again after its own shape's capture, `TT_MATMUL_EAGER_AFTER`
                // rounds of it, each round capturing once more after it (roadmap, "F4b's
                // leftovers": 3-10% more host time once a measured, pulled capture ran).
                // `TT_MATMUL_DROP_TRACE=1`: the first capture freed before the rounds, a toggle
                // of the diagnosis.
                let trace =
                    (std::env::var("TT_MATMUL_DROP_TRACE").as_deref() != Ok("1")).then_some(trace);
                // `TT_MATMUL_TRIM=1`: the heap the capture freed handed back to the system first
                // (glibc's `malloc_trim`), a toggle of the diagnosis: freed memory against live.
                if std::env::var("TT_MATMUL_TRIM").as_deref() == Ok("1") {
                    extern "C" {
                        fn malloc_trim(pad: usize) -> i32;
                    }
                    // SAFETY: glibc's `malloc_trim` takes a byte count and touches only free
                    // heap.
                    unsafe { malloc_trim(0) };
                }
                for round in 0..rounds {
                    eager_again(format!("eager after capture, round {round}"));
                    let (again, first) =
                        capture().unwrap_or_else(|e| panic!("{key}: capture again: {e}"));
                    assert_eq!(bits(&out(&first)), bits(&want), "{key}: capture {round}");
                    drop(again);
                }
                drop(trace);
            }
        },
    );
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A product's elements on a grid equal exact integer arithmetic.
fn exact_on_a_grid(key: &str, want: &[f32], (av, bv): (&[f32], &[f32]), [m, k, n]: [usize; 3]) {
    for i in (0..m).step_by(37).chain([m - 1]) {
        for j in (0..n).step_by(61).chain([n - 1]) {
            let exact: i64 = (0..k)
                .map(|kk| av[i * k + kk] as i64 * bv[kk * n + j] as i64)
                .sum();
            assert_eq!(want[i * n + j], exact as f32, "{key}: element ({i}, {j})");
        }
    }
}

/// The eager product timed again, 7 samples after 2 warmups, each held to `want`; with the session's host stages over
/// the timed runs, ms an op (a diagnosis's split).
fn time_again(
    d: burn_tt::TtDevice,
    (a, b): (&Tensor<TtBackend, 2>, &Tensor<TtBackend, 2>),
    want: &[f32],
    key: &str,
    label: &str,
) {
    use burn::tensor::backend::Backend;
    let stages = || burn_tt::host_stage_times(d).unwrap();
    let mut times = Vec::new();
    let mut before = Vec::new();
    for repetition in 0..9 {
        if repetition == 2 {
            before = stages();
        }
        let start = Instant::now();
        let c = a.clone().matmul(b.clone());
        TtBackend::sync(&d).unwrap();
        let elapsed = start.elapsed().as_secs_f64() * 1e6;
        let got = c.into_data().to_vec::<f32>().unwrap();
        assert_eq!(bits(&got), bits(want), "{key}: {label}, {repetition}");
        if repetition >= 2 {
            times.push(elapsed);
        }
    }
    let split: Vec<String> = stages()
        .iter()
        .zip(&before)
        .filter(|(after, before)| after.2 > before.2)
        .map(|(after, before)| {
            format!(
                "{} {:.3} ms x{} w{}",
                after.0,
                (after.1 - before.1) / 7.0,
                (after.2 - before.2) / 7,
                (after.3 - before.3) / 7
            )
        })
        .collect();
    // The process's resident memory, a footprint the capture may leave.
    let rss = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|st| {
            st.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .map(|l| l.split_whitespace().nth(1).unwrap_or("?").to_string())
        })
        .unwrap_or_default();
    eprintln!("STAGES {key}/{label}: RSS {rss} kB, {}", split.join(", "));
    report(&format!("{key}/{label}"), "us", "host", Stats::of(times));
}

/// A product's replays (us), their rate, and what its trace moves through GDDR.
fn report_replays(key: &str, trace: &burn_tt::TracedInference, replay: &[f64], flops: f64) {
    report(
        &format!("{key}/replay"),
        "us",
        "host",
        Stats::of(replay.iter().copied()),
    );
    report(
        &format!("{key}/replay TFLOPS"),
        "TFLOPS",
        "host",
        Stats::of(replay.iter().map(|us| flops / us / 1e6)),
    );
    let ops = trace.ops().unwrap();
    let mut moved = tt_kernels::profile_mode::OpBytes::default();
    for op in &ops {
        moved.add(&op.bytes);
    }
    let units = (0..ops.first().map_or(0, |op| op.entries.len()))
        .filter(|&u| ops.iter().any(|op| !op.entries[u].is_empty()))
        .count();
    eprintln!(
        "MEASURE {key}: {} ops on {units} units; GDDR read {:.1} MB (A {:.1}, B {:.1}) \
                     in {} entries, written {:.1} MB",
        ops.len(),
        moved.read as f64 / 1e6,
        moved.a as f64 / 1e6,
        moved.b as f64 / 1e6,
        moved.reads,
        moved.write as f64 / 1e6,
    );
    report(
        &format!("{key}/replay GDDR read"),
        "GB/s",
        "host",
        Stats::of(replay.iter().map(|us| moved.read as f64 / us / 1e3)),
    );
    report(
        &format!("{key}/read entries"),
        "entries",
        "count",
        Stats::of([moved.reads as f64]),
    );
}

/// Screen: Qwen4's masked attention of a 1,024-row chunk as one op (`burn_tt::attention_online`) by
/// the cache's length, us a replay: what a chunk pays for keys it does not choose.
#[test]
#[ignore = "benchmark"]
fn qwen4_masked_attention_by_length() {
    use burn::tensor::{Bool, DType, Distribution, TensorPrimitive};
    use burn_tt::{InputPayload, TracedInference};
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let (kv, m, t, dd) = (2usize, 8192usize, 1024usize, 256usize);
            let random = |shape: [usize; 4]| {
                Tensor::<TtBackend, 4>::random(shape, Distribution::Uniform(-0.5, 0.5), &d)
            };
            let q = random([1, kv, m, dd]);
            let qv = q.into_data().to_vec::<f32>().unwrap();
            let q =
                Tensor::<TtBackend, 4>::from_data(TensorData::new(qv.clone(), [1, kv, m, dd]), &d);
            let prim = |x: Tensor<TtBackend, 4>| match x.into_primitive() {
                TensorPrimitive::Float(x) => x,
                TensorPrimitive::QFloat(_) => unreachable!("a float tensor"),
            };
            let qp = prim(q.clone());
            qp.ensure_resident();
            for l in [9216usize, 32_768, 131_072] {
                let [k, v] = [(); 2].map(|_| random([1, kv, l, dd]).cast(DType::BF16));
                let own = Tensor::<TtBackend, 1, Int>::arange((l - t) as i64..l as i64, &d);
                let later: Tensor<TtBackend, 4, Bool> =
                    Tensor::<TtBackend, 1, Int>::arange(0..l as i64, &d)
                        .reshape([1, l])
                        .expand([t, l])
                        .greater(own.reshape([t, 1]).expand([t, l]))
                        .reshape([1, 1, t, l]);
                let (trace, _) = TracedInference::capture(&[&qp], || {
                    let scale = 1.0 / (dd as f64).sqrt();
                    let y = burn_tt::attention_online(&q, &k, &v, &later, scale, 256, t);
                    vec![prim(y.expect("one op").slice([0..1, 0..1, 0..32, 0..32]))]
                })
                .unwrap();
                let us = (0..6).map(|_| {
                    let run = trace
                        .run_timed(vec![InputPayload::F32(qv.clone())])
                        .unwrap();
                    run.replay.as_secs_f64() * 1e6
                });
                let us: Vec<f64> = us.skip(1).collect();
                report(
                    &format!("qwen4/attention/online[2,8192,256]x{l}"),
                    "us",
                    "host",
                    Stats::of(us),
                );
            }
        });
    });
}

/// Screen (docs/guide/attention.md): Qwen4's full-attention core at a 1,024-row
/// chunk of an 8,192-token prompt, cache 9,216 (36 key blocks of 256), as the flash op's block part
/// (`burn_tt::attention_partials`) against today's composition (Burn's `attention` with the mask
/// repeated over the query groups). Each form captured as a trace and timed by its replay (the
/// card's side: the input's write and the output's read excluded; eager dispatch paces a job a
/// time from the host, ~0.1 ms a job, which measured the host, run `1797870618`). The combine is
/// not in it. The flash op over every block, and over the 20 a chunk at position 4,096 can see
/// (through the op's block index: what a live-block count would leave), each with a zero bias the
/// op requires today (its bytes reported beside). Validated outside the timing: the op ran as one
/// op (no refusal named), every replay's output equals its capture's, and the live blocks'
/// partials are the same bits in both forms.
#[test]
#[ignore = "benchmark"]
fn qwen4_attention_core_at_a_chunk() {
    use burn::tensor::{Bool, DType};
    // The model bench's set-up (`silicon_bench_models::bench_config`): every unit unless `TT_TILES`
    // says otherwise, and the inference default, the performance contract. The gate's default (one
    // unit, HiFi4) measured 46x the model's own spans (run `1797871726`).
    let config = Config {
        tiles: std::env::var("TT_TILES")
            .is_err()
            .then_some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let (kv, groups, t, dd, l, lb, at) = (
                2usize, 8usize, 1024usize, 256usize, 9216usize, 256usize, 4096usize,
            );
            let m = groups * t;
            let qv = uniform(kv * m * dd, 1);
            let q =
                Tensor::<TtBackend, 4>::from_data(TensorData::new(qv.clone(), [1, kv, m, dd]), &d);
            let k = Tensor::<TtBackend, 4>::from_data(
                TensorData::new(uniform(kv * l * dd, 2), [1, kv, l, dd]),
                &d,
            )
            .cast(DType::BF16);
            let v = Tensor::<TtBackend, 4>::from_data(
                TensorData::new(uniform(kv * l * dd, 3), [1, kv, l, dd]),
                &d,
            )
            .cast(DType::BF16);
            // Row `r` (position `at + r`) sees keys `0..=at + r`.
            let pos = Tensor::<TtBackend, 1, Int>::arange(0..l as i64, &d);
            let own = Tensor::<TtBackend, 1, Int>::arange(at as i64..(at + t) as i64, &d);
            let later: Tensor<TtBackend, 4, Bool> = pos
                .reshape([1, l])
                .expand([t, l])
                .greater(own.reshape([t, 1]).expand([t, l]))
                .reshape([1, 1, t, l]);
            let scale = 1.0 / (dd as f64).sqrt();
            let qp = prim(q.clone());
            qp.ensure_resident();
            let traced =
                |key: &str, f: &dyn Fn(Tensor<TtBackend, 4>) -> Vec<Tensor<TtBackend, 4>>| {
                    corners_replayed(key, (&q, &qp, &qv), f)
                };
            // Today's composition: the mask repeated over the groups, then `attention`, the cache read
            // as it lies where the backend's attention takes it (`GatedAttention::forward_fixed`).
            let (kf, vf) = match burn_tt::attention_wide::<TtBackend>() {
                true => (k.clone(), v.clone()),
                false => (k.clone().cast(DType::F32), v.clone().cast(DType::F32)),
            };
            let repeated = later.clone().repeat_dim(2, groups);
            let composed = traced("qwen4/attention/composed[2,8192,256]x9216", &|q| {
                vec![module::attention(
                    q,
                    kf.clone(),
                    vf.clone(),
                    Some(repeated.clone()),
                    None,
                    AttentionModuleOptions::default(),
                )]
            });
            let flash = |q, mask: &Tensor<_, 4, _>, bias: &Tensor<_, 4>, blocks: Option<&_>| {
                burn_tt::attention_partials(&burn_tt::PartialAttention::<TtBackend> {
                    q,
                    k: k.clone(),
                    v: v.clone(),
                    mask: mask.clone(),
                    bias: bias.clone(),
                    blocks: blocks.cloned(),
                    scale,
                    lb,
                    t,
                })
            };
            // The flash op over every block.
            let bias = Tensor::<TtBackend, 4>::zeros([1, kv, m, l], (&d, DType::F32));
            let all = traced("qwen4/attention/partials[2,8192,256]x36x256", &|q| {
                flash(q, &later, &bias, None).expect("one op").into()
            });
            // The live blocks alone: the chunk's last row is at `at + t - 1`.
            let live = (at + t).div_ceil(lb);
            let blocks = Tensor::<TtBackend, 1, Int>::arange(0..live as i64, &d).reshape([1, live]);
            let narrow_mask = later.clone().slice([0..1, 0..1, 0..t, 0..live * lb]);
            let narrow_bias =
                Tensor::<TtBackend, 4>::zeros([1, kv, m, live * lb], (&d, DType::F32));
            let some = traced(
                &format!("qwen4/attention/partials[2,8192,256]x{live}x256 (live blocks)"),
                &|q| {
                    flash(q, &narrow_mask, &narrow_bias, Some(&blocks))
                        .expect("one op")
                        .into()
                },
            );
            // The live blocks and their combine with no sink, as `forward_fixed` would take them
            // (`tt_models::attention_sinks`' fold over the blocks as they lie, `[b h, nb, t, _]`):
            // the whole of the flash path's cost against the composition.
            let combined = traced(
                &format!("qwen4/attention/flash[2,8192,256]x{live}x256 (live blocks + combine)"),
                &|q| {
                    let parts =
                        flash(q, &narrow_mask, &narrow_bias, Some(&blocks)).expect("one op");
                    vec![combined_blocks(parts).reshape([1, kv, m, dd])]
                },
            );
            // The whole rows as one op over every block, the blocks combined as they come
            // (`burn_tt::attention_online`): no partials, no combine ops, no bias.
            let online = traced("qwen4/attention/online[2,8192,256]x36x256", &|q| {
                vec![burn_tt::attention_online(&q, &k, &v, &later, scale, lb, t).expect("one op")]
            });
            let named = burn_tt::attention_fallbacks_named();
            assert!(named.is_empty(), "refused as one op: {named:?}");
            for (i, (a, s)) in all.iter().zip(&some).enumerate() {
                assert!(
                    a.iter().zip(s).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "part {i}: the live blocks differ"
                );
            }
            let worst = furthest(&composed[0], &combined[0]);
            println!("BENCH {{\"kind\":\"note\",\"flash_vs_composed_max_abs\":{worst}}}");
            let worst = furthest(&composed[0], &online[0]);
            println!("BENCH {{\"kind\":\"note\",\"online_vs_composed_max_abs\":{worst}}}");
            println!(
            "BENCH {{\"kind\":\"note\",\"bias_bytes_all\":{},\"bias_bytes_live\":{},\"live_blocks\":{live},\"blocks\":{}}}",
            kv * m * l * 4,
            kv * m * live * lb * 4,
            l / lb
        );
        });
    });
}

/// `n` values in [-0.5, 0.5] from a generator of its own.
fn uniform(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 0.5
        })
        .collect()
}

fn prim(x: Tensor<TtBackend, 4>) -> burn_tt::TtTensor {
    match x.into_primitive() {
        TensorPrimitive::Float(x) => x,
        TensorPrimitive::QFloat(_) => unreachable!("a float tensor"),
    }
}

/// `f` of `q` captured and its replays timed, each held to the capture: a small corner of each result, so that a
/// replay's read is small.
fn corners_replayed(
    key: &str,
    (q, qp, qv): (&Tensor<TtBackend, 4>, &burn_tt::TtTensor, &[f32]),
    f: &dyn Fn(Tensor<TtBackend, 4>) -> Vec<Tensor<TtBackend, 4>>,
) -> Vec<Vec<f32>> {
    use burn_tt::{InputPayload, OutputPayload, TracedInference};
    let floats = |o: &OutputPayload| match o {
        OutputPayload::F32(v) => v.clone(),
        other @ OutputPayload::Bits(_) => panic!("an output as {other:?}"),
    };
    let corner = |x: Tensor<TtBackend, 4>| {
        let [a, b, _, _] = x.dims();
        x.slice([0..a, 0..b.min(2), 0..32, 0..32])
    };
    let (trace, first) = TracedInference::capture(&[qp], || {
        f(q.clone()).into_iter().map(|x| prim(corner(x))).collect()
    })
    .unwrap_or_else(|e| panic!("{key}: capture: {e}"));
    let want: Vec<Vec<f32>> = first.iter().map(floats).collect();
    let mut replay = Vec::new();
    for repetition in 0..7 {
        let run = trace
            .run_timed(vec![InputPayload::F32(qv.to_vec())])
            .unwrap();
        let got: Vec<Vec<f32>> = run.outputs.iter().map(floats).collect();
        let same = got
            .iter()
            .zip(&want)
            .all(|(g, w)| g.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(same, "{key}: replay {repetition} differs from the capture");
        if repetition >= 2 {
            replay.push(run.replay.as_secs_f64() * 1e6);
        }
    }
    report(&format!("{key}/replay"), "us", "host", Stats::of(replay));
    want
}

/// The blocks' outputs weighed by their largest and summed scores and added up.
fn combined_blocks([o, mx, sm]: [Tensor<TtBackend, 4>; 3]) -> Tensor<TtBackend, 4> {
    let nb = o.dims()[1];
    let slice = |x: &Tensor<TtBackend, 4>, j: usize| x.clone().narrow(1, j, 1);
    let top = (1..nb).fold(slice(&mx, 0), |a, j| a.max_pair(slice(&mx, j)));
    let w: Vec<Tensor<TtBackend, 4>> = (0..nb)
        .map(|j| (slice(&mx, j) - top.clone()).exp())
        .collect();
    let den = (1..nb).fold(w[0].clone() * slice(&sm, 0), |a, j| {
        a + w[j].clone() * slice(&sm, j)
    });
    let part = |j: usize| slice(&o, j) * w[j].clone();
    (1..nb).fold(part(0), |a, j| a + part(j)) / den
}

fn furthest(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max)
}

/// `select_add/[rows,width] by n`: an embedding's gradient, `n` rows added to those of a table that `n` random
/// indices name, in index order, replayed. Every replay is held to the host's sums in that order, bit for bit. A
/// training batch has `batch * seq` of them: 128 in `tt-mnist`'s transformer, 2,048 to 8,192 in a real one.
#[test]
#[ignore = "benchmark"]
fn select_add_by_length() {
    use burn::tensor::{IndexingUpdateOp, Int};
    use burn_tt::{InputPayload, TracedInference};
    const ROWS: usize = 4096;
    const WIDTH: usize = 256;
    with_device(Config::default(), |d| {
        for n in [128, 2048, 8192] {
            let index: Vec<i32> = (uniform(n, 3).iter())
                .map(|u| ((u + 0.5) * ROWS as f32) as i32 % ROWS as i32)
                .collect();
            let rows = uniform(n * WIDTH, 5);
            let mut want = vec![0.0f32; ROWS * WIDTH];
            for (row, &at) in rows.chunks(WIDTH).zip(&index) {
                let to = &mut want[at as usize * WIDTH..][..WIDTH];
                to.iter_mut().zip(row).for_each(|(to, x)| *to += x);
            }
            let index = Tensor::<TtBackend, 1, Int>::from_data(TensorData::new(index, [n]), &d);
            let values =
                Tensor::<TtBackend, 2>::from_data(TensorData::new(rows.clone(), [n, WIDTH]), &d);
            let input = values.clone().into_primitive().tensor();
            input.ensure_resident();
            let step = || {
                let zeros = Tensor::<TtBackend, 2>::zeros([ROWS, WIDTH], &d);
                let sum =
                    zeros.select_assign(0, index.clone(), values.clone(), IndexingUpdateOp::Add);
                vec![sum.into_primitive().tensor()]
            };
            let (trace, _) = TracedInference::capture(&[&input], step).unwrap();
            let mut replays = Vec::new();
            for repetition in 0..12 {
                let run = trace
                    .run_timed(vec![InputPayload::F32(rows.clone())])
                    .unwrap();
                let got = run.outputs[0].as_f32().unwrap();
                assert!(bits(got) == bits(&want), "{n} rows, replay {repetition}");
                if repetition >= 2 {
                    replays.push(run.replay.as_secs_f64() * 1e6);
                }
            }
            let key = format!("select_add/[{ROWS},{WIDTH}] by {n}");
            report(&key, "us", "host", Stats::of(replays));
            eprintln!("MEASURE {key}: {} ops", trace.ops().unwrap().len());
        }
    });
}

/// `decode_row/<op>`: what a decode step pays for a norm over groups of one wide row and for a mean over its
/// streams (Qwen4's hyper-connection read: 4 streams of 2,048), us each, over 16 in a row of one trace, each
/// reading the one before. Validated outside the timing: every replay equals the capture bit for bit, and the
/// capture the same ops run eagerly.
#[test]
#[ignore = "benchmark"]
fn ops_over_one_wide_row() {
    use burn_tt::{InputPayload, TracedInference};
    const GROUP: usize = 2048;
    const WIDTH: usize = 4 * GROUP;
    const IN_A_ROW: usize = 16;
    const EPS: f64 = 1e-6;
    type Row = Tensor<TtBackend, 3>;
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        let values = uniform(WIDTH, 7);
        let x = Row::from_data(TensorData::new(values.clone(), [1, 1, WIDTH]), &d);
        let scale =
            Tensor::<TtBackend, 1>::from_data(TensorData::new(uniform(WIDTH, 9), [WIDTH]), &d)
                .add_scalar(1.5);
        let input = x.clone().into_primitive().tensor();
        input.ensure_resident();
        let by_reciprocal = |x: Row| -> Row {
            let x = x.reshape([1, 1, WIDTH / GROUP, GROUP]);
            let mean = (x.clone() * x.clone()).mean_dim(3);
            let normed = x * mean.add_scalar(EPS).sqrt().recip();
            normed.reshape([1, 1, WIDTH]) * scale.clone().unsqueeze::<3>()
        };
        let divided = |x: Row| -> Row {
            burn_tt::rms_norm_grouped(&x, &scale, GROUP, EPS).expect("whole tiles a group")
        };
        let one_op = |x: Row| -> Row {
            burn_tt::rms_norm_grouped_by_reciprocal(&x, &scale, GROUP, EPS).expect("whole tiles")
        };
        let row = scale.clone().narrow(0, 0, GROUP).unsqueeze::<4>();
        let weights = scale
            .clone()
            .narrow(0, 0, WIDTH / GROUP)
            .reshape([1, 1, 1, WIDTH / GROUP]);
        // The product needs the rows that the broadcast left undefined to be zero.
        let repaired = |x: Row| -> Row {
            let streams = x.reshape([1, 1, WIDTH / GROUP, GROUP]) + row.clone();
            (streams.clone() + weights.clone().matmul(streams)).reshape([1, 1, WIDTH])
        };
        let mean = |x: Row| -> Row {
            let streams = x.reshape([1, 1, WIDTH / GROUP, GROUP]);
            let mean = streams.clone().mean_dim(2);
            (streams + mean).reshape([1, 1, WIDTH])
        };
        let arms: [(&str, &dyn Fn(Row) -> Row); 5] = [
            ("norm by reciprocal, composed", &by_reciprocal),
            ("norm by reciprocal", &one_op),
            ("product of repaired streams", &repaired),
            ("norm divided", &divided),
            ("mean of streams and a sum", &mean),
        ];
        for (name, op) in arms {
            let run = || (0..IN_A_ROW).fold(x.clone(), |x, _| op(x));
            let eager = run().into_data().to_vec::<f32>().unwrap();
            let (trace, first) =
                TracedInference::capture(&[&input], || vec![run().into_primitive().tensor()])
                    .unwrap();
            let key = format!("decode_row/{name}");
            assert_eq!(bits(first[0].as_f32().unwrap()), bits(&eager), "{key}");
            let mut us = Vec::new();
            for repetition in 0..22 {
                let run = trace
                    .run_timed(vec![InputPayload::F32(values.clone())])
                    .unwrap();
                assert_eq!(
                    bits(run.outputs[0].as_f32().unwrap()),
                    bits(&eager),
                    "{key}"
                );
                if repetition >= 2 {
                    us.push(run.replay.as_secs_f64() * 1e6 / IN_A_ROW as f64);
                }
            }
            let hash = (eager.iter()).fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
                (h ^ u64::from(x.to_bits())).wrapping_mul(0x100_0000_01b3)
            });
            report(&key, "us", "host", Stats::of(us));
            eprintln!(
                "MEASURE {key}: {} ops a {IN_A_ROW}, bits {hash:016x}",
                trace.ops().unwrap().len()
            );
        }
    });
}
