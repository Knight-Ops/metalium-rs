//! Pooling and its gradients over NHWC tables (`ops/nhwc/pool.rs`), a select a tap, where they ran 32 windows at a time.
//!
//! - `avg_pool2d`, `adaptive_avg_pool2d`, `max_pool2d_with_indices` and `max_pool2d` of any channel count, and every
//!   gradient, equal a scalar oracle's exactly. The data are multiples of every divisor, so a mean is a whole number and
//!   no order of addition rounds. The output gradient differs from window to window, so one taken from another window
//!   does not pass.
//! - The maximum and its place agree on signed zeros, ties, infinities, subnormals and NaNs with payloads: the first
//!   NaN, else the first maximum.
//! - Each pass selects as often as its windows have taps, or its cells have windows. **Control**: a mean of one window
//!   of 256 taps, which is fewer operations staged, selects never and is right too.
//! - A training step replays from a trace with other inputs as it runs op by op.

use burn::backend::Autodiff;
use burn::tensor::{module, Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::{tensor_traffic, InputPayload, TracedInference, TtBackend, TtDevice};
use tt_tests::burn_device::{assert_native_model, jobs_run, with_device, Config};

type Ad = Autodiff<TtBackend>;

/// A multiple of every divisor here: 1, 2, 3, 4, 6, 9 and 12.
const WHOLE: f32 = 36.0;

/// A window's `[kernel, stride, padding, dilation]`, each `[height, width]`, and ceil mode.
type Window = ([[usize; 2]; 4], bool);

/// Multiples of `scale` of both signs, `seed` apart.
fn integers(seed: usize, n: usize, scale: f32) -> Vec<f32> {
    let of = |i: usize| ((i * 7 + i / 11 + i / 64 * 3 + seed) % 9) as f32;
    (0..n).map(|i| (of(i) - 4.0) * scale).collect()
}

/// Output `y`'s window along an axis of `len`, in order: the places it reads.
fn places(([k, s, p, d], _): Window, a: usize, y: usize, len: usize) -> Vec<usize> {
    let at = |t: usize| (y * s[a] + t * d[a]).checked_sub(p[a]);
    (0..k[a]).filter_map(at).filter(|&i| i < len).collect()
}

/// The places in an image of `[h, w]` that window `(r, c)` reads, row by row.
fn cells(window: Window, [h, w]: [usize; 2], r: usize, c: usize) -> Vec<usize> {
    let rows = places(window, 0, r, h);
    let of = |i: usize| places(window, 1, c, w).into_iter().map(move |j| i * w + j);
    rows.into_iter().flat_map(of).collect()
}

/// The cells of every window of `ys` in the whole tensor, each image's apart.
fn windows(
    xs: [usize; 4],
    ys: [usize; 4],
    of: impl Fn(usize, usize) -> Vec<usize>,
) -> Vec<Vec<usize>> {
    let image = xs[2] * xs[3];
    (0..ys.iter().product())
        .map(|q: usize| {
            let (plane, r, c) = (q / (ys[2] * ys[3]), q / ys[3] % ys[2], q % ys[3]);
            of(r, c).iter().map(|i| plane * image + i).collect()
        })
        .collect()
}

fn tensor(v: &[f32], dims: [usize; 4], d: &TtDevice) -> Tensor<Ad, 4> {
    Tensor::from_data(TensorData::new(v.to_vec(), dims), d)
}

fn bits<B: burn::tensor::backend::Backend>(x: Tensor<B, 4>) -> Vec<u32> {
    let v = x.into_data().to_vec::<f32>().unwrap();
    v.into_iter().map(f32::to_bits).collect()
}

/// Runs `f`, which computes on the device alone, and counts its selects.
fn on_device<R>(what: &str, f: impl FnOnce() -> R) -> (R, u64) {
    let (selects, downloads) = (jobs_run("select_taps"), tensor_traffic().downloads);
    let (r, report) = burn_tt::with_report(f);
    assert_native_model(&report);
    assert_eq!(tensor_traffic().downloads, downloads, "{what}");
    (r, jobs_run("select_taps") - selects)
}

/// The mean of `windows` over `divisors`, and the input's gradient of `sum(mean * g)`.
fn mean_oracle(x: &[f32], g: &[f32], windows: &[Vec<usize>], divisors: &[usize]) -> [Vec<f32>; 2] {
    let mut dx = vec![0.0; x.len()];
    let y = windows.iter().zip(divisors).zip(g).map(|((w, &n), g)| {
        for &i in w {
            dx[i] += g / n as f32;
        }
        w.iter().map(|&i| x[i]).sum::<f32>() / n as f32
    });
    let y = y.collect();
    [y, dx]
}

fn check_mean(
    what: &str,
    xs: [usize; 4],
    windows: impl Fn([usize; 4]) -> (Vec<Vec<usize>>, Vec<usize>),
    pool: impl Fn(Tensor<Ad, 4>) -> Tensor<Ad, 4>,
    d: &TtDevice,
) {
    let xv = integers(1, xs.iter().product(), WHOLE);
    let x = tensor(&xv, xs, d).require_grad();
    let ((y, g, dx), selects) = on_device(what, || {
        let y = pool(x.clone());
        let g = tensor(&integers(5, y.shape().num_elements(), WHOLE), y.dims(), d);
        let grads = (y.clone() * g.clone()).sum().backward();
        (y, g, x.grad(&grads).unwrap())
    });
    let (windows, divisors) = windows(y.dims());
    let g = g.into_data().to_vec::<f32>().unwrap();
    let want = mean_oracle(&xv, &g, &windows, &divisors);
    for (got, want) in [y.inner(), dx].into_iter().zip(want) {
        assert!(want.iter().any(|&v| v != 0.0));
        assert!(got.into_data().to_vec::<f32>().unwrap() == want, "{what}");
    }
    assert!(selects > 0, "{what}: the backward pass selects");
}

const WINDOWS: [([usize; 4], Window); 6] = [
    // The MNIST CNN's: windows side by side, eight channels.
    ([3, 8, 6, 6], ([[2, 2], [2, 2], [0, 0], [1, 1]], false)),
    // Overlapping, with padding, 33 channels.
    ([1, 33, 7, 8], ([[3, 3], [2, 2], [1, 1], [1, 1]], false)),
    // A partial last window, and cells that none reads.
    ([2, 5, 8, 7], ([[2, 2], [3, 3], [0, 0], [1, 1]], true)),
    // A kernel and steps that differ by axis.
    ([1, 40, 9, 8], ([[3, 2], [1, 2], [1, 0], [1, 1]], false)),
    // 64 windows and 64 cells: no padding row to read zeros from.
    ([1, 32, 8, 8], ([[3, 3], [1, 1], [1, 1], [1, 1]], false)),
    // Whole tiles of channels over a batch.
    ([2, 64, 4, 6], ([[2, 2], [2, 2], [0, 0], [1, 1]], false)),
];

#[test]
fn averages_and_their_gradients_are_the_scalar_oracle_s() {
    with_device(Config::default(), |d| {
        for (xs, window) in WINDOWS {
            let ([k, s, p, _], ceil) = window;
            for pad in [false, true] {
                // With the padding counted, a window's places in the padded image.
                let divisor = |r: usize, c: usize| {
                    let count = |a: usize, y: usize| {
                        let end = xs[a + 2] + 2 * p[a];
                        (0..k[a]).filter(|t| y * s[a] + t < end).count()
                    };
                    match pad {
                        true => count(0, r) * count(1, c),
                        false => cells(window, [xs[2], xs[3]], r, c).len(),
                    }
                };
                let what = format!("{xs:?} {window:?}, padding counted: {pad}");
                let of = |ys: [usize; 4]| {
                    let all = windows(xs, ys, |r, c| cells(window, [xs[2], xs[3]], r, c));
                    let q = (0..all.len()).map(|q| divisor(q / ys[3] % ys[2], q % ys[3]));
                    (all, q.collect())
                };
                let pool = |x| module::avg_pool2d(x, k, s, p, pad, ceil);
                check_mean(&what, xs, of, pool, &d);
            }
        }
        for (xs, out) in [
            ([2, 5, 6, 9], [4, 3]),
            ([1, 32, 3, 4], [5, 7]),
            ([1, 7, 6, 6], [1, 1]),
        ] {
            let range =
                |y: usize, len: usize, out: usize| y * len / out..((y + 1) * len).div_ceil(out);
            let cells = |r: usize, c: usize| -> Vec<usize> {
                let rows = range(r, xs[2], out[0]);
                let cols = range(c, xs[3], out[1]);
                rows.flat_map(|i| cols.clone().map(move |j| i * xs[3] + j))
                    .collect()
            };
            let of = |ys| {
                let all = windows(xs, ys, cells);
                let counts = all.iter().map(Vec::len).collect();
                (all, counts)
            };
            let what = format!("{xs:?} to {out:?}");
            check_mean(&what, xs, of, |x| module::adaptive_avg_pool2d(x, out), &d);
        }
    });
}

/// Signed zeros, ties, infinities, subnormals and NaNs with payloads among small integers.
fn specials(seed: u64, n: usize) -> Vec<f32> {
    const SPECIAL: [u32; 10] = [
        0x8000_0000,
        0x0000_0000,
        0x0000_0001,
        0x8000_0001,
        0x7fc1_2345,
        0xffc0_0001,
        0x7f80_0000,
        0xff80_0000,
        0x7f7f_ffff,
        0x807f_ffff,
    ];
    let mut state = seed * 7919 + 1;
    (0..n)
        .map(|i| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            match i % 4 {
                0 => f32::from_bits(SPECIAL[(state >> 40) as usize % SPECIAL.len()]),
                _ => ((state >> 33) % 7) as f32 - 3.0,
            }
        })
        .collect()
}

#[test]
fn maxima_their_places_and_gradients_are_the_scalar_oracle_s() {
    with_device(Config::default(), |d| {
        let dilated = ([1, 3, 9, 10], ([[3, 2], [2, 1], [1, 1], [2, 2]], false));
        for (seed, (xs, window)) in WINDOWS.into_iter().chain([dilated]).enumerate() {
            let ([k, s, p, dl], ceil) = window;
            let what = format!("{xs:?} {window:?}");
            let count = xs.iter().product();
            let xv = specials(seed as u64, count);
            let x = tensor(&xv, xs, &d).require_grad();
            let ((y, at, plain, g, dx), _) = on_device(&what, || {
                let (y, at) = module::max_pool2d_with_indices(x.clone(), k, s, p, dl, ceil);
                let plain = module::max_pool2d(x.clone().inner(), k, s, p, dl, ceil);
                let g = tensor(&integers(5, y.shape().num_elements(), 1.0), y.dims(), &d);
                // The gradient by `y` is `g` whatever `y` holds.
                let dx = max_backward(&x, &g, &at, window);
                (y, at, plain, g, dx)
            });
            let image = xs[2] * xs[3];
            let all = windows(xs, y.dims(), |r, c| cells(window, [xs[2], xs[3]], r, c));
            let g = g.into_data().to_vec::<f32>().unwrap();
            let (mut best, mut want_at, mut want_dx) = (vec![], vec![], vec![0.0f32; count]);
            for (w, g) in all.iter().zip(&g) {
                let first = |a: usize, &b: &usize| {
                    let (x, y) = (xv[a], xv[b]);
                    if !x.is_nan() && (y.is_nan() || y > x) {
                        b
                    } else {
                        a
                    }
                };
                let i = w[1..].iter().fold(w[0], first);
                best.push(xv[i].to_bits());
                want_at.push((i % image) as i32);
                want_dx[i] += g;
            }
            assert!(bits(y.inner()) == best, "{what}: the maxima");
            assert!(bits(plain) == best, "{what}: the maxima without places");
            assert!(
                at.into_data().to_vec::<i32>().unwrap() == want_at,
                "{what}: the places"
            );
            assert!(
                dx.into_data().to_vec::<f32>().unwrap() == want_dx,
                "{what}: the gradient"
            );
        }
    });
}

/// The gradient of the input of a maximum, whose output gradient is `g`.
fn max_backward(
    x: &Tensor<Ad, 4>,
    g: &Tensor<Ad, 4>,
    at: &Tensor<Ad, 4, Int>,
    ([k, s, p, dl], ceil): Window,
) -> Tensor<TtBackend, 4> {
    use burn::tensor::ops::ModuleOps;
    let float = |x: &Tensor<Ad, 4>| x.clone().inner().into_primitive().tensor();
    let at = at.clone().inner().into_primitive();
    let (x, g) = (float(x), float(g));
    let grads = TtBackend::max_pool2d_with_indices_backward(x, k, s, p, dl, ceil, g, at);
    Tensor::from_primitive(TensorPrimitive::Float(grads.x_grad))
}

#[test]
fn a_pass_selects_once_a_tap_unless_staging_is_shorter() {
    with_device(Config::default(), |d| {
        // 2x2 windows side by side: four taps a window, and each cell in one.
        let xs = [2, 5, 16, 16];
        let xv = integers(1, xs.iter().product(), WHOLE);
        let x = tensor(&xv, xs, &d).inner();
        fn mean<B: burn::tensor::backend::Backend>(x: Tensor<B, 4>) -> Tensor<B, 4> {
            module::avg_pool2d(x, [2, 2], [2, 2], [0, 0], false, false)
        }
        let (_, selects) = on_device("averages", || mean(x.clone()));
        assert_eq!(selects, 4, "a select a tap");
        let (_, selects) = on_device("maxima", || {
            module::max_pool2d_with_indices(x.clone(), [2, 2], [2, 2], [0, 0], [1, 1], false)
        });
        assert_eq!(selects, 4, "a select a tap");
        let x = Tensor::<Ad, 4>::from_inner(x).require_grad();
        let (_, selects) = on_device("gradient", || {
            x.grad(&mean(x.clone()).sum().backward()).unwrap()
        });
        assert_eq!(
            selects, 5,
            "the forward pass's, and the one window of a cell"
        );
        // One window over the whole image, whose 256 taps would be 256 selects.
        let whole = |x| module::avg_pool2d(x, [16, 16], [1, 1], [0, 0], false, false);
        let sum = tensor(&[256.0 * WHOLE; 2560], xs, &d).inner();
        let (y, selects) = on_device("one window", || whole(sum));
        assert_eq!(selects, 0, "a window of many taps stays staged");
        assert_eq!(y.into_data().to_vec::<f32>().unwrap(), [256.0 * WHOLE; 10]);
    });
}

#[test]
fn a_trace_of_the_gradients_replays_other_inputs() {
    with_device(Config::default(), |d| {
        let xs = [2, 5, 8, 9];
        let count = xs.iter().product();
        let input = tensor(&integers(1, count, WHOLE), xs, &d).inner();
        let input = input.into_primitive().tensor();
        input.ensure_resident();
        let step = |x: Tensor<TtBackend, 4>| {
            let x = Tensor::<Ad, 4>::from_inner(x).require_grad();
            let (h, _) =
                module::max_pool2d_with_indices(x.clone(), [3, 3], [1, 1], [1, 1], [1, 1], false);
            let y = module::avg_pool2d(h, [2, 2], [2, 2], [0, 0], true, false);
            let dx = x.grad(&(y.clone() * y.clone()).sum().backward()).unwrap();
            [y.inner(), dx].map(|t| t.into_primitive().tensor())
        };
        let captured = || {
            step(Tensor::from_primitive(TensorPrimitive::Float(
                input.clone(),
            )))
            .to_vec()
        };
        let (trace, _) = TracedInference::capture(&[&input], captured).unwrap();
        for seed in [1, 4, 7] {
            let v = integers(seed, count, WHOLE);
            let want = step(tensor(&v, xs, &d).inner());
            let got = trace.run(vec![InputPayload::F32(v)]).unwrap();
            for (got, want) in got.iter().zip(want) {
                let want = Tensor::<TtBackend, 4>::from_primitive(TensorPrimitive::Float(want));
                let want = want.into_data().to_vec::<f32>().unwrap();
                assert!(want.iter().any(|&v| v != 0.0));
                assert!(got.as_f32().unwrap() == &want[..], "seed {seed}");
            }
        }
    });
}
