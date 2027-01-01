//! `conv2d`'s gradients without chunks: each one select and one product over NHWC tables (`ops/nhwc.rs`), where a
//! convolution's backward pass was a product every 32 output positions and, for the input's, a sum every 32 cells.
//!
//! - The gradients of the weight and of the input equal a scalar oracle's exactly, on small integers, which every order
//!   of summation adds exactly. The output gradient differs from position to position, so a gradient taken from another
//!   position does not pass; `step85` has ones there, and bounds fractions by the Matrix Unit's error.
//! - Strides that leave cells unread, padding, dilation, batches, ragged channels, and tables of whole tile rows.
//! - Each pass selects once. **Control**: a grouped convolution, which goes in chunks, selects never and is right too.
//! - A training step of two layers replays from a trace with other inputs as it runs op by op.

use burn::backend::Autodiff;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{module, Tensor, TensorData};
use burn_tt::{tensor_traffic, InputPayload, TracedInference, TtBackend, TtDevice};
use tt_tests::burn_device::{assert_native_model, jobs_run, with_device, Config};

type Ad = Autodiff<TtBackend>;

/// Small integers of both signs, `seed` apart.
fn integers(seed: usize, n: usize, most: usize) -> Vec<f32> {
    let of = |i: usize| ((i * 7 + i / 11 + i / 64 * 3 + seed) % (2 * most + 1)) as f32;
    (0..n).map(|i| of(i) - most as f32).collect()
}

/// The gradients of `sum(conv2d(x, w) * g)` by `x` and by `w`.
fn oracle(
    [x, w, g]: [&[f32]; 3],
    [xs, ws, ys]: [[usize; 4]; 3],
    o: &ConvOptions<2>,
) -> [Vec<f32>; 2] {
    let (mut dx, mut dw) = (vec![0.0; x.len()], vec![0.0; w.len()]);
    let group = ws[0] / o.groups;
    for (q, &grad) in g.iter().enumerate() {
        let (n, oc) = (q / (ys[1] * ys[2] * ys[3]), q / (ys[2] * ys[3]) % ys[1]);
        let at = [q / ys[3] % ys[2], q % ys[3]];
        for k in 0..ws[1] * ws[2] * ws[3] {
            let (ic, tap) = (k / (ws[2] * ws[3]), [k / ws[3] % ws[2], k % ws[3]]);
            let place = |a: usize| {
                let from = at[a] * o.stride[a] + tap[a] * o.dilation[a];
                from.checked_sub(o.padding[a]).filter(|&i| i < xs[a + 2])
            };
            let (Some(r), Some(c)) = (place(0), place(1)) else {
                continue;
            };
            let xi = ((n * xs[1] + oc / group * ws[1] + ic) * xs[2] + r) * xs[3] + c;
            let wi = oc * ws[1] * ws[2] * ws[3] + k;
            dx[xi] += grad * w[wi];
            dw[wi] += grad * x[xi];
        }
    }
    [dx, dw]
}

fn tensor<const D: usize>(v: &[f32], dims: [usize; D], d: &TtDevice) -> Tensor<Ad, D> {
    Tensor::from_data(TensorData::new(v.to_vec(), dims), d)
}

fn check(xs: [usize; 4], ws: [usize; 4], o: &ConvOptions<2>, d: &TtDevice) {
    let what = format!("x {xs:?}, w {ws:?}, {o:?}");
    let out = |a: usize| {
        (xs[a + 2] + 2 * o.padding[a] - o.dilation[a] * (ws[a + 2] - 1) - 1) / o.stride[a] + 1
    };
    let ys = [xs[0], ws[0], out(0), out(1)];
    let n = |dims: [usize; 4]| dims.iter().product();
    let (xv, wv, gv) = (
        integers(1, n(xs), 3),
        integers(2, n(ws), 2),
        integers(5, n(ys), 4),
    );
    let x = tensor(&xv, xs, d).require_grad();
    let w = tensor(&wv, ws, d).require_grad();
    let g = tensor(&gv, ys, d);
    let (selects, downloads) = (jobs_run("select_taps"), tensor_traffic().downloads);
    let ([dx, dw], report) = burn_tt::with_report(|| {
        let y = module::conv2d(x.clone(), w.clone(), None, o.clone());
        assert_eq!(y.dims(), ys, "{what}");
        let grads = (y * g).sum().backward();
        [x.grad(&grads).unwrap(), w.grad(&grads).unwrap()]
    });
    assert_native_model(&report);
    assert_eq!(tensor_traffic().downloads, downloads, "{what}");
    let want = oracle([&xv, &wv, &gv], [xs, ws, ys], o);
    for ((got, want), of) in [dx, dw].into_iter().zip(want).zip(["input", "weight"]) {
        assert!(want.iter().any(|&v| v != 0.0));
        assert!(
            got.into_data().to_vec::<f32>().unwrap() == want,
            "{what}: the {of}'s"
        );
    }
    let chunkless = o.groups == 1;
    let passes = if chunkless { 3 } else { 0 };
    assert_eq!(jobs_run("select_taps") - selects, passes, "{what}");
}

#[test]
fn the_gradients_are_the_scalar_oracle_s() {
    with_device(Config::default(), |d| {
        let conv = ConvOptions::new;
        for (xs, ws, o) in [
            // The MNIST CNN's shape: a stride wider than what it skips, one channel.
            (
                [3, 1, 28, 28],
                [8, 1, 5, 5],
                conv([4, 4], [0, 0], [1, 1], 1),
            ),
            // Padding, and 49 taps: two tile rows of indices.
            (
                [1, 3, 12, 14],
                [8, 3, 7, 7],
                conv([2, 2], [3, 3], [1, 1], 1),
            ),
            // More channels than a tile has columns, ragged, both ways.
            (
                [1, 40, 6, 7],
                [33, 40, 3, 3],
                conv([1, 1], [1, 1], [1, 1], 1),
            ),
            // Tables of 64 rows, in and out: no padding row to read zeros from.
            (
                [1, 32, 8, 8],
                [32, 32, 3, 3],
                conv([1, 1], [1, 1], [1, 1], 1),
            ),
            // Cells that no position reads, between and past the windows.
            ([2, 5, 11, 9], [7, 5, 1, 1], conv([3, 2], [0, 0], [1, 1], 1)),
            // Unequal strides, padding and dilations.
            ([2, 5, 11, 9], [7, 5, 3, 2], conv([2, 1], [2, 1], [2, 3], 1)),
            // Every cell read by the one tap: no zero row.
            ([2, 3, 4, 8], [5, 3, 1, 1], conv([1, 1], [0, 0], [1, 1], 1)),
            // The control, in chunks.
            ([1, 4, 5, 7], [6, 2, 2, 3], conv([2, 2], [1, 2], [2, 1], 2)),
        ] {
            check(xs, ws, &o, &d);
        }
    });
}

#[test]
fn a_trace_of_the_gradients_replays_other_inputs() {
    with_device(Config::default(), |d| {
        let (xs, ws) = ([1, 3, 9, 8], [[6, 3, 3, 3], [4, 6, 2, 2]]);
        let count = xs.iter().product();
        let x = tensor(&integers(1, count, 3), xs, &d).inner();
        let input = x.clone().into_primitive().tensor();
        input.ensure_resident();
        let weights = ws.map(|ws| tensor(&integers(2, ws.iter().product(), 2), ws, &d));
        let step = |x: &Tensor<TtBackend, 4>| {
            let [a, b] = weights.clone().map(Tensor::require_grad);
            let options = || ConvOptions::new([2, 1], [1, 0], [1, 1], 1);
            let h = module::conv2d(Tensor::from_inner(x.clone()), a.clone(), None, options());
            let y = module::conv2d(h, b.clone(), None, options());
            let grads = (y.clone() * y).sum().backward();
            [a, b].map(|w| w.grad(&grads).unwrap().into_primitive().tensor())
        };
        let (trace, _) = TracedInference::capture(&[&input], || step(&x).to_vec()).unwrap();
        for seed in [1, 4, 9] {
            let v = integers(seed, count, 3);
            let want = step(&tensor(&v, xs, &d).inner());
            let got = trace.run(vec![InputPayload::F32(v)]).unwrap();
            for (got, want) in got.iter().zip(want) {
                let want = Tensor::<TtBackend, 4>::from_primitive(
                    burn::tensor::TensorPrimitive::Float(want),
                );
                let want = want.into_data().to_vec::<f32>().unwrap();
                assert!(want.iter().any(|&v| v != 0.0));
                assert!(got.as_f32().unwrap() == &want[..], "seed {seed}");
            }
        }
    });
}
