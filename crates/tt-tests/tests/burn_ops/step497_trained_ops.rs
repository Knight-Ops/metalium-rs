//! The gradients of `burn_tt`'s own ops on `Autodiff` over each of the card's backends, with and without
//! checkpointing: `matmul_as` and `matmul_wide` (a weight stored BF16 or BFP8 read where it lies), `rope`, `rms_norm`,
//! `silu_mul_as`, `attention` and `cross_entropy`.
//!
//! - The oracle is the chain rule written out in `f64`, each number with a bound of what the card's arithmetic may add
//!   to it ([`Num`]): a term of a product loses less than `2^-10` of each operand in the Matrix Unit's registers, an
//!   SFPU operation its stated bound. So the tolerance is derived, number by number, and nowhere chosen.
//! - Products and turns of small integers have no error at all, and are compared exactly.
//! - **Controls**: the same gradients of an op that is a little different (another scale, another `gamma`, the sine's
//!   halves not changed over) lie outside the bounds.
//! - Every wrapper runs natively, and the forward result is the op's own without gradients, bit for bit.

use std::ops::{Add, Mul};

use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
use burn::backend::Autodiff;
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, Int, Tensor, TensorData};
use burn_tt::storage::{StorageFormat, TensorStorageExt};
use burn_tt::{Tt, TtBackend, TtDevice};
use tt_kernels::sfpu::ops::{EXP_BOUND, RSQRT_BOUND, SIGMOID_BOUND};
use tt_tests::burn_device::{assert_native_model, reported, with_device, Config};

/// One rounding of F32.
const ROUND: f64 = 1.0 / 16_777_216.0;
/// What a term of a product loses: less than `2^-10` of each operand.
const TERM: f64 = 2.0 / 1024.0;

/// A number and how far the card's may lie from it.
#[derive(Clone, Copy, Debug)]
struct Num {
    v: f64,
    e: f64,
}

impl Num {
    fn of(v: f32) -> Self {
        Self {
            v: v.into(),
            e: 0.0,
        }
    }

    /// With a further relative error of `by`.
    fn within(self, by: f64) -> Self {
        let e = self.e + (self.v.abs() + self.e) * by;
        Self { v: self.v, e }
    }

    /// `f`, whose slope is at most `slope` near here, with a relative error of `by` of its own.
    fn through(self, f: impl Fn(f64) -> f64, slope: f64, by: f64) -> Self {
        let made = Self {
            v: f(self.v),
            e: self.e * slope,
        };
        made.within(by)
    }

    fn recip(self) -> Self {
        let low = self.v.abs() - self.e;
        // A reciprocal is a seed and two Newton steps, closer than the reciprocal root's three.
        self.through(f64::recip, 1.0 / (low * low), RSQRT_BOUND)
    }

    fn holds(self, got: f32) -> bool {
        (f64::from(got) - self.v).abs() <= self.e
    }
}

impl Mul for Num {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let e = self.v.abs() * o.e + o.v.abs() * self.e + self.e * o.e;
        Self { v: self.v * o.v, e }.within(ROUND)
    }
}

impl Add for Num {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            e: self.e + o.e,
        }
        .within(ROUND)
    }
}

/// A sum of `terms` in any order: each passes at most all of the additions.
fn sum(terms: impl Iterator<Item = Num>) -> Num {
    let terms: Vec<Num> = terms.collect();
    let (v, e) = terms
        .iter()
        .fold((0.0, 0.0), |(v, e), t| (v + t.v, e + t.e));
    let size: f64 = terms.iter().map(|t| t.v.abs() + t.e).sum();
    Num {
        v,
        e: e + size * ROUND * terms.len() as f64,
    }
}

/// `[rows, cols]` numbers.
#[derive(Clone)]
struct Mat {
    at: Vec<Num>,
    cols: usize,
}

impl Mat {
    fn of(v: &[f32], cols: usize) -> Self {
        Self {
            at: v.iter().map(|&v| Num::of(v)).collect(),
            cols,
        }
    }

    fn rows(&self) -> usize {
        self.at.len() / self.cols
    }

    fn make(rows: usize, cols: usize, f: impl Fn(usize, usize) -> Num) -> Self {
        let at = (0..rows * cols).map(|i| f(i / cols, i % cols)).collect();
        Self { at, cols }
    }

    /// Each row through `f`.
    fn rows_mapped(&self, f: impl Fn(&[Num]) -> Vec<Num>) -> Self {
        Self {
            at: self.at.chunks(self.cols).flat_map(f).collect(),
            cols: self.cols,
        }
    }

    fn get(&self, r: usize, c: usize) -> Num {
        self.at[r * self.cols + c]
    }

    fn t(&self) -> Self {
        Self::make(self.cols, self.rows(), |r, c| self.get(c, r))
    }

    /// The Matrix Unit's product.
    fn matmul(&self, o: &Self) -> Self {
        Self::make(self.rows(), o.cols, |r, c| {
            sum((0..self.cols).map(|k| (self.get(r, k) * o.get(k, c)).within(TERM)))
        })
    }

    fn zip(&self, o: &Self, f: impl Fn(Num, Num) -> Num) -> Self {
        Self::make(self.rows(), self.cols, |r, c| {
            f(self.get(r, c), o.get(r, c))
        })
    }
}

/// Values of both signs under `most`, in steps of an eighth, `seed` apart.
fn values(seed: usize, n: usize, most: f32) -> Vec<f32> {
    let steps = (most * 8.0) as usize;
    (0..n)
        .map(|i| {
            (((i * 7 + i / 5 * 3 + i / 64 + seed) % (2 * steps + 1)) as f32 - steps as f32) / 8.0
        })
        .collect()
}

fn integers(seed: usize, n: usize) -> Vec<f32> {
    values(seed, n, 3.0 * 8.0)
        .iter()
        .map(|v| (v / 8.0).round())
        .collect()
}

fn leaf<B: AutodiffBackend, const D: usize>(
    v: &[f32],
    dims: [usize; D],
    d: &B::Device,
) -> Tensor<B, D> {
    Tensor::from_data(TensorData::new(v.to_vec(), dims), d).require_grad()
}

fn host<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data().convert::<f32>().to_vec().unwrap()
}

/// The backward pass of `sum(out * g)`.
fn backward<B: AutodiffBackend, const D: usize>(out: Tensor<B, D>, g: &[f32]) -> B::Gradients {
    let g = Tensor::<B, D>::from_data(TensorData::new(g.to_vec(), out.dims()), &out.device());
    (out * g).sum().backward()
}

fn gradient<B: AutodiffBackend, const D: usize>(
    of: &Tensor<B, D>,
    made: &B::Gradients,
) -> Vec<f32> {
    host(of.grad(made).expect("a gradient"))
}

/// That `got` lies in `want`'s bounds, and that `other`'s does not.
fn held(what: &str, got: &[f32], want: &Mat, other: &Mat) {
    assert_eq!(got.len(), want.at.len(), "{what}");
    for (i, (&g, w)) in got.iter().zip(&want.at).enumerate() {
        assert!(w.holds(g), "{what}, element {i}: {g} against {w:?}");
    }
    let outside = got
        .iter()
        .zip(&other.at)
        .filter(|(&g, w)| !w.holds(g))
        .count();
    assert!(
        outside * 4 > got.len(),
        "{what}: the control differs in only {outside} of {}",
        got.len()
    );
}

/// Runs `$body` with `$b` each of the four backends.
macro_rules! on_each {
    ($b:ident, $d:ident => $body:expr) => {
        with_device(Config::default(), |$d: TtDevice| {
            {
                type $b = Autodiff<TtBackend>;
                $body
            }
            {
                type $b = Autodiff<TtBackend, BalancedCheckpointing>;
                $body
            }
            {
                type $b = Autodiff<Tt>;
                $body
            }
            {
                type $b = Autodiff<Tt, BalancedCheckpointing>;
                $body
            }
        })
    };
}

/// `x^T @ g` and `g @ w^T` of integers, exactly, whatever the weight is stored as.
fn products<B: AutodiffBackend>(d: &B::Device)
where
    Tensor<B, 2>: TensorStorageExt,
{
    let (n, m, k, c) = (2, 33, 64, 40);
    let (x, w, g) = (
        integers(1, n * m * k),
        integers(2, k * c),
        integers(3, n * m * c),
    );
    let (mx, mw, mg) = (Mat::of(&x, k), Mat::of(&w, c), Mat::of(&g, c));
    let exact = |m: Mat| m.at.iter().map(|n| n.v as f32).collect::<Vec<_>>();
    let (of_x, of_w) = (exact(mg.matmul(&mw.t())), exact(mx.t().matmul(&mg)));
    let stored = [
        None,
        Some(StorageFormat::Bfp8),
        // ttsim makes no BF16 result (`docs/learnings/ttsim-divergence.md`, row 117).
        #[cfg(feature = "silicon")]
        Some(StorageFormat::Bf16),
    ];
    for stored in stored {
        for wide in [false, true] {
            let what = format!("{stored:?}, wide {wide}");
            let (tx, tw) = (leaf::<B, 3>(&x, [n, m, k], d), leaf::<B, 2>(&w, [k, c], d));
            let read = match stored {
                Some(format) => tw.clone().with_storage(format),
                None => tw.clone(),
            };
            let out = match wide {
                true => burn_tt::matmul_wide(&tx, &read),
                false => burn_tt::matmul_as(&tx, &read, tx.dtype()),
            };
            let out = out.expect("the card's product");
            assert_eq!(host(out.clone()), exact(mx.matmul(&mw)), "{what}");
            let made = backward(out, &g);
            assert_eq!(gradient(&tx, &made), of_x, "{what}: x");
            assert_eq!(gradient(&tw, &made), of_w, "{what}: w");
            // A frozen weight: the activations' gradient alone.
            let frozen = read.detach();
            let out = match wide {
                true => burn_tt::matmul_wide(&tx, &frozen),
                false => burn_tt::matmul_as(&tx, &frozen, tx.dtype()),
            };
            let out = out.expect("the card's product");
            assert_eq!(gradient(&tx, &backward(out, &g)), of_x, "{what}: frozen");
        }
    }
}

#[test]
fn products_over_stored_weights_give_exact_gradients() {
    on_each!(B, d => products::<B>(&d));
}

/// The activations' gradient through Burn's own linear layer over a frozen stored weight, exactly, with the weight
/// read where it lies: the layer gives the transposed weight its input's rank.
fn linear_layer<B: AutodiffBackend>(d: &B::Device)
where
    Tensor<B, 2>: TensorStorageExt,
{
    let (n, m, k, c) = (2, 33, 64, 40);
    let (x, w, g) = (
        integers(1, n * m * k),
        integers(2, k * c),
        integers(3, n * m * c),
    );
    let exact = |m: Mat| m.at.iter().map(|n| n.v as f32).collect::<Vec<_>>();
    let (mx, mw, mg) = (Mat::of(&x, k), Mat::of(&w, c), Mat::of(&g, c));
    let frozen = Tensor::<B, 2>::from_data(TensorData::new(w, [k, c]), d);
    let formats = [
        StorageFormat::Bfp8,
        // ttsim makes no BF16 result (`docs/learnings/ttsim-divergence.md`, row 117).
        #[cfg(feature = "silicon")]
        StorageFormat::Bf16,
    ];
    for format in formats {
        let stored = frozen.clone().with_storage(format);
        let tx = leaf::<B, 3>(&x, [n, m, k], d);
        // On every thread: a fusion stream runs its ops on its own.
        let ((out, got), ops) = reported(|| {
            let out = burn::tensor::module::linear(tx.clone(), stored, None);
            (host(out.clone()), gradient(&tx, &backward(out, &g)))
        });
        assert_eq!(out, exact(mx.matmul(&mw)), "{format:?}");
        assert_eq!(got, exact(mg.matmul(&mw.t())), "{format:?}");
        assert!(ops.contains_key("float_matmul"), "the products are seen");
        let widened = ops.contains_key("with_storage");
        assert!(!widened, "{format:?}: the weight is widened");
    }
}

#[test]
fn a_linear_layer_reads_its_frozen_weight_where_it_lies() {
    on_each!(B, d => linear_layer::<B>(&d));
}

/// `a @ b` of small integers, whose sums an F32 holds exactly in any order.
#[cfg(feature = "silicon")]
fn integer_product(a: &[f32], b: &[f32], [k, n]: [usize; 2]) -> Vec<f32> {
    let row = |a: &[f32]| {
        let mut out = vec![0f32; n];
        for (a, b) in a.iter().zip(b.chunks_exact(n)) {
            out.iter_mut().zip(b).for_each(|(out, b)| *out += a * b);
        }
        out
    };
    a.chunks_exact(k).flat_map(row).collect()
}

/// A captured training step passes its large products round the grid (`tt_kernels::compiled::Rotated`), forward and
/// backward, the latter over its frozen weight transposed: exactly, over ragged rows. **Controls**: under the
/// reference contract no product of the same step goes so, and under the performance contract none of an
/// inference trace does.
#[test]
#[cfg(feature = "silicon")]
fn a_training_steps_large_products_go_round_the_grid() {
    use burn::tensor::TensorPrimitive;
    use burn_tt::{InputPayload, Numerics, StepKind, TracedInference, TracedTrainingStep};
    const ROUND_THE_GRID: &str = "rotated matmul";
    type Ad = Autodiff<TtBackend>;
    let (m, k, n) = (1000, 2048, 2048);
    let (x, w, g) = (integers(1, m * k), integers(2, k * n), integers(3, m * n));
    let turned: Vec<f32> = (0..n * k).map(|i| w[i % k * n + i / k]).collect();
    let want = [
        integer_product(&x, &w, [k, n]),
        integer_product(&g, &turned, [n, k]),
    ];
    let rounds = |ops: Vec<tt_kernels::trace::OpRecord>| {
        let so = ops.iter().filter(|op| op.desc.name == ROUND_THE_GRID);
        so.count()
    };
    for (numerics, trained) in [(Numerics::Performance, 2), (Numerics::Reference, 0)] {
        let config = Config {
            numerics: Some(numerics),
            tiles: Some(burn_tt::TileChoice::All),
            ..Config::default()
        };
        with_device(config, |d| {
            let of = |v: &[f32], dims: [usize; 2]| {
                Tensor::<TtBackend, 2>::from_data(TensorData::new(v.to_vec(), dims), &d)
            };
            let primitive = |t: Tensor<TtBackend, 2>| t.into_primitive().tensor();
            let (weight, g) = (
                of(&w, [k, n]).with_storage(StorageFormat::Bfp8),
                of(&g, [m, n]),
            );
            let input = primitive(of(&x, [m, k]));
            input.ensure_resident();
            let held =
                [[m, n], [m, k]].map(|dims| primitive(of(&vec![0.0; dims[0] * dims[1]], dims)));
            let mut run = TracedTrainingStep::new(&[&input], held.to_vec(), |state, inputs, _| {
                let x = Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    inputs[0].clone(),
                ));
                let x = Tensor::<Ad, 2>::from_inner(x).require_grad();
                let weight = Tensor::<Ad, 2>::from_inner(weight.clone());
                let out = burn_tt::matmul_as(&x, &weight, x.dtype()).expect("the card's product");
                let loss = (out.clone() * Tensor::from_inner(g.clone())).sum();
                let made = loss.backward();
                *state = vec![
                    primitive(out.inner()),
                    primitive(x.grad(&made).expect("a gradient")),
                ];
                loss.inner().into_primitive().tensor()
            })
            .unwrap();
            let mut last = StepKind::Eager;
            for _ in 0..4 {
                last = run.step(vec![InputPayload::F32(x.clone())]).unwrap().kind;
            }
            assert_eq!(last, StepKind::Replayed, "{numerics:?}");
            assert_eq!(rounds(run.ops().unwrap()), trained, "{numerics:?}");
            for (state, want) in run.state().iter().zip(&want) {
                let held = state.download_device().to_vec::<f32>().unwrap();
                let wrong = held.iter().zip(want).filter(|(a, b)| a != b).count();
                assert_eq!(wrong, 0, "{numerics:?}: of {} values", want.len());
            }
            let (inferred, _) = TracedInference::capture(&[&input], || {
                let x =
                    Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(input.clone()));
                let out = burn_tt::matmul_as(&x, &weight, x.dtype()).expect("the card's product");
                vec![primitive(out)]
            })
            .unwrap();
            assert_eq!(
                rounds(inferred.ops().unwrap()),
                0,
                "{numerics:?}: inference"
            );
        });
    }
}

/// A stored weight is read transposed where it lies, bit for bit as its widened values are: fractions, whose product
/// depends on the route, unlike an integer's. **Control**: the format's own rounding of an F32 weight shows.
#[test]
fn a_transposed_stored_weight_is_read_as_its_widened_values() {
    // ttsim makes no BF16 result (`docs/learnings/ttsim-divergence.md`, row 117).
    let formats = [
        StorageFormat::Bfp8,
        #[cfg(feature = "silicon")]
        StorageFormat::Bf16,
    ];
    with_device(Config::default(), |d| {
        let (m, k, c) = (70, 96, 64);
        let fractions = |seed: usize, n: usize| {
            let v = values(seed, n, 3.0);
            v.iter()
                .enumerate()
                .map(|(i, v)| v * (1.0 + (i % 911) as f32 / 1777.0))
                .collect::<Vec<_>>()
        };
        let of =
            |v: Vec<f32>, dims| Tensor::<TtBackend, 2>::from_data(TensorData::new(v, dims), &d);
        let (g, w) = (
            of(fractions(20, m * c), [m, c]),
            of(fractions(21, k * c), [k, c]),
        );
        let product = |w: Tensor<TtBackend, 2>| {
            host(burn_tt::matmul_as(&g, &w.transpose(), g.dtype()).expect("the card's product"))
        };
        let unrounded = product(w.clone());
        for format in formats {
            let stored = w.clone().with_storage(format);
            let widened = stored.clone().with_storage(StorageFormat::F32);
            let (got, report) = burn_tt::with_report(|| product(stored));
            assert_native_model(&report);
            assert!(report.op("with_storage").is_none(), "{format:?}: widened");
            assert_eq!(got, product(widened), "{format:?}");
            assert_ne!(got, unrounded, "{format:?}");
        }
    });
}

/// A turn by sines and cosines that are small integers, exactly.
fn turn<B: AutodiffBackend>(d: &B::Device) {
    let (n, h, t, c) = (2, 3, 32, 64);
    let (x, g) = (integers(4, n * h * t * c), integers(5, n * h * t * c));
    // A row's two halves of each table are not alike, which a model's are: so the halves' order shows.
    let (cos, sin) = (integers(6, t * c), integers(7, t * c));
    let table = |v: &[f32]| Tensor::<B, 4>::from_data(TensorData::new(v.to_vec(), [1, 1, t, c]), d);
    let tx = leaf::<B, 4>(&x, [n, h, t, c], d);
    let out = burn_tt::rope(&tx, &table(&cos), &table(&sin)).expect("the card's turn");
    let plain = burn_tt::rope(
        &tx.clone().inner(),
        &table(&cos).inner(),
        &table(&sin).inner(),
    );
    assert_eq!(host(out.clone()), host(plain.expect("the card's turn")));
    let got = gradient(&tx, &backward(out, &g));
    let of = |changed: bool| -> Vec<f32> {
        (0..x.len())
            .map(|i| {
                let (row, col) = (i / c, i % c);
                let other = (col + c / 2) % c;
                let at = |v: &[f32], c_: usize| v[row % t * c + c_];
                // `out[other]` has `x[col] sin[other]`: the sine's own sign is the table's.
                let sine = at(&sin, if changed { other } else { col });
                g[i] * at(&cos, col) + g[row * c + other] * sine
            })
            .collect()
    };
    assert_eq!(got, of(true));
    assert_ne!(got, of(false), "the halves of the sine must matter");
}

#[test]
fn a_turn_gives_exact_gradients() {
    on_each!(B, d => turn::<B>(&d));
}

/// `RmsNorm`'s gradients over `[rows, cols]`, `scale` times `gamma`.
fn norm_oracle(x: &Mat, gamma: &Mat, g: &Mat, eps: f32, scale: f32) -> [Mat; 2] {
    let (rows, cols) = (x.rows(), x.cols);
    let gamma = Mat::make(1, cols, |_, c| gamma.get(0, c) * Num::of(scale));
    let share = Num::of(1.0 / cols as f32);
    let squared: Vec<Num> = (0..rows)
        .map(|r| (sum((0..cols).map(|c| x.get(r, c) * x.get(r, c))) * share + Num::of(eps)).recip())
        .collect();
    let root = |r: usize| {
        let s = squared[r];
        let slope = 0.5 / (s.v - s.e).sqrt();
        // A root is the number times its reciprocal root.
        s.through(f64::sqrt, slope, RSQRT_BOUND + ROUND)
    };
    let u = Mat::make(rows, cols, |r, c| g.get(r, c) * gamma.get(0, c));
    let along: Vec<Num> = (0..rows)
        .map(|r| sum((0..cols).map(|c| x.get(r, c) * u.get(r, c))) * share * squared[r])
        .collect();
    let minus = Num::of(-1.0);
    let of_x = Mat::make(rows, cols, |r, c| {
        (u.get(r, c) + minus * (x.get(r, c) * along[r])) * root(r)
    });
    let of_gamma = Mat::make(1, cols, |_, c| {
        sum((0..rows).map(|r| g.get(r, c) * x.get(r, c) * root(r)))
    });
    [of_x, of_gamma]
}

fn norm<B: AutodiffBackend>(d: &B::Device) {
    let (n, t, c, eps) = (2, 33, 96, 1e-5);
    let (x, g) = (values(8, n * t * c, 4.0), values(9, n * t * c, 2.0));
    let gamma = values(10, c, 1.5);
    let (tx, tg) = (leaf::<B, 3>(&x, [n, t, c], d), leaf::<B, 1>(&gamma, [c], d));
    let out = burn_tt::rms_norm(&tx, &tg, eps).expect("the card's norm");
    let plain = burn_tt::rms_norm(&tx.clone().inner(), &tg.clone().inner(), eps);
    assert_eq!(host(out.clone()), host(plain.expect("the card's norm")));
    let made = backward(out, &g);
    let (mx, mgamma, mg) = (Mat::of(&x, c), Mat::of(&gamma, c), Mat::of(&g, c));
    let [want_x, want_gamma] = norm_oracle(&mx, &mgamma, &mg, eps as f32, 1.0);
    let [other_x, _] = norm_oracle(&mx, &mgamma, &mg, eps as f32, 1.001);
    held("norm, x", &gradient(&tx, &made), &want_x, &other_x);
    // `gamma`'s does not depend on `gamma`: its control is the gradient of another epsilon.
    let [_, other_gamma] = norm_oracle(&mx, &mgamma, &mg, 0.1, 1.0);
    held(
        "norm, gamma",
        &gradient(&tg, &made),
        &want_gamma,
        &other_gamma,
    );
}

#[test]
fn the_norms_gradients_lie_within_their_bounds() {
    on_each!(B, d => norm::<B>(&d));
}

fn gated<B: AutodiffBackend>(d: &B::Device) {
    let dims = [2, 33, 64];
    let n = dims.iter().product();
    let (gate, up, g) = (values(11, n, 6.0), values(12, n, 3.0), values(13, n, 2.0));
    let (tgate, tup) = (leaf::<B, 3>(&gate, dims, d), leaf::<B, 3>(&up, dims, d));
    let out = burn_tt::silu_mul_as(&tgate, &tup, tgate.dtype()).expect("the card's op");
    let (a, b) = (tgate.clone().inner(), tup.clone().inner());
    let plain = burn_tt::silu_mul_as(&a, &b, a.dtype());
    assert_eq!(host(out.clone()), host(plain.expect("the card's op")));
    let made = backward(out, &g);
    let [mgate, mup, mg] = [&gate, &up, &g].map(|v| Mat::of(v, 64));
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    // `slope` is one for the op's own gradient; the control's leaves out the sigmoid's.
    let of = |slope: f32| {
        let made = mgate.zip(&mup, |x, up| {
            let s = Num::of(0.0) + x.through(sigmoid, 0.25, SIGMOID_BOUND);
            let rest = Num::of(1.0) + Num::of(-1.0) * s;
            up * (s * (Num::of(1.0) + Num::of(slope) * (x * rest)))
        });
        mg.zip(&made, |g, m| g * m)
    };
    held("gate", &gradient(&tgate, &made), &of(1.0), &of(0.0));
    let of_up = |by: f32| {
        let silu = |x: Num| x * x.through(sigmoid, 0.25, SIGMOID_BOUND) * Num::of(by);
        mg.zip(&mgate, |g, x| g * silu(x))
    };
    held("up", &gradient(&tup, &made), &of_up(1.0), &of_up(1.001));
}

#[test]
fn the_gated_activations_gradients_lie_within_their_bounds() {
    on_each!(B, d => gated::<B>(&d));
}

/// One head's gradients by `q`, `k` and `v`; `masked` names what row `r` may not see.
fn attention_oracle(
    [q, k, v, g]: [&Mat; 4],
    scale: f32,
    masked: impl Fn(usize, usize) -> bool,
) -> [Mat; 3] {
    let scores = q.matmul(&k.t());
    let (rows, cols) = (scores.rows(), scores.cols);
    let p = {
        let seen = |r: usize| (0..cols).filter(|&c| !masked(r, c)).collect::<Vec<_>>();
        let exps: Vec<Vec<Num>> = (0..rows)
            .map(|r| {
                let at = |c: usize| scores.get(r, c) * Num::of(scale);
                let most = seen(r)
                    .into_iter()
                    .map(at)
                    .max_by(|a, b| a.v.total_cmp(&b.v));
                let most = most.unwrap_or_else(|| Num::of(0.0));
                let less = Num {
                    v: -most.v,
                    e: most.e,
                };
                (0..cols)
                    .map(|c| match masked(r, c) {
                        true => Num::of(0.0),
                        false => {
                            let x = at(c) + less;
                            x.through(f64::exp, (x.v + x.e).exp(), EXP_BOUND)
                        }
                    })
                    .collect()
            })
            .collect();
        Mat::make(rows, cols, |r, c| match masked(r, c) {
            true => Num::of(0.0),
            false => exps[r][c] * sum(exps[r].iter().copied()).recip(),
        })
    };
    let along = g.matmul(&v.t());
    let mean: Vec<Num> = (0..rows)
        .map(|r| sum((0..cols).map(|c| p.get(r, c) * along.get(r, c))))
        .collect();
    let of_scores = Mat::make(rows, cols, |r, c| {
        p.get(r, c) * (along.get(r, c) + Num::of(-1.0) * mean[r]) * Num::of(scale)
    });
    [
        of_scores.matmul(k),
        of_scores.t().matmul(q),
        p.t().matmul(g),
    ]
}

/// Attention's gradients over heads of `t` positions, in their bounds.
fn attend<B: AutodiffBackend>(causal: bool, t: usize, d: &B::Device) {
    // Two rows of queries a position, as a model that shares key/value heads folds them, where the mask is given.
    let (n, h, c) = (2, 2, 64);
    let rows = if causal { t } else { 2 * t };
    let (q, k) = (
        values(14, n * h * rows * c, 0.5),
        values(15, n * h * t * c, 0.5),
    );
    let (v, g) = (
        values(16, n * h * t * c, 3.0),
        values(17, n * h * rows * c, 2.0),
    );
    let tq = leaf::<B, 4>(&q, [n, h, rows, c], d);
    let (tk, tv) = (
        leaf::<B, 4>(&k, [n, h, t, c], d),
        leaf::<B, 4>(&v, [n, h, t, c], d),
    );
    let masked = |r: usize, c: usize| c > r % t;
    let mask = (!causal).then(|| {
        let all = (0..rows * t)
            .map(|i| masked(i / t, i % t))
            .collect::<Vec<_>>();
        Tensor::<B, 4, Bool>::from_data(TensorData::new(all, [1, 1, rows, t]), d)
    });
    let options = AttentionModuleOptions {
        scale: None,
        softcap: None,
        is_causal: causal,
    };
    let out = burn_tt::attention(tq.clone(), tk.clone(), tv.clone(), mask.clone(), options);
    let [pq, pk, pv] = [&tq, &tk, &tv].map(|t| t.clone().inner());
    let plain = burn_tt::attention(pq, pk, pv, mask.map(Tensor::inner), options);
    assert_eq!(host(out.clone()), host(plain));
    let made = backward(out, &g);
    let got = [&tq, &tk, &tv].map(|t| gradient(t, &made));
    for head in 0..n * h {
        let part = |v: &[f32], rows: usize| Mat::of(&v[head * rows * c..(head + 1) * rows * c], c);
        let given = [&part(&q, rows), &part(&k, t), &part(&v, t), &part(&g, rows)];
        let want = attention_oracle(given, 1.0 / (c as f32).sqrt(), masked);
        // The control has another scale.
        let other = attention_oracle(given, 1.5 / (c as f32).sqrt(), masked);
        for (i, rows) in [rows, t, t].into_iter().enumerate() {
            let got = &got[i][head * rows * c..(head + 1) * rows * c];
            held(
                &format!("attention, causal {causal}, head {head}, operand {i}"),
                got,
                &want[i],
                &other[i],
            );
        }
    }
}

#[test]
fn attentions_gradients_lie_within_their_bounds() {
    on_each!(B, d => {
        attend::<B>(true, 32, &d);
        attend::<B>(false, 32, &d);
        // Tile rows that see different keys; and heads of no whole tiles, which are composed.
        attend::<B>(true, 96, &d);
        attend::<B>(true, 40, &d);
    });
}

/// The gradients of `q`, `k` and `v` of heads that lie beside one another, as a projection leaves them.
fn heads_gradients<B: AutodiffBackend>(
    [n, h, t, l]: [usize; 4],
    [c, cv]: [usize; 2],
    (masked, scale): (bool, Option<f64>),
    d: &B::Device,
) -> [Vec<f32>; 3] {
    let of = |seed, rows, width, most| {
        let v = values(seed, n * rows * h * width, most);
        leaf::<B, 4>(&v, [n, rows, h, width], d)
    };
    let (q, k, v) = (of(21, t, c, 0.5), of(22, l, c, 0.5), of(23, l, cv, 3.0));
    let g = values(24, n * h * t * cv, 2.0);
    let mask = masked.then(|| {
        // Every third key of a query is hidden, from another one on in each row, and one row sees none.
        let hidden = |i: usize| (i / l + i % l) % 3 == 0 || i / l == 5;
        let all = (0..t * l).map(hidden).collect::<Vec<_>>();
        Tensor::<B, 4, Bool>::from_data(TensorData::new(all, [1, 1, t, l]), d)
    });
    let options = AttentionModuleOptions {
        scale,
        softcap: None,
        is_causal: !masked,
    };
    let of_head = |x: &Tensor<B, 4>| x.clone().swap_dims(1, 2);
    let out = burn_tt::attention(of_head(&q), of_head(&k), of_head(&v), mask, options);
    let made = backward(out, &g);
    [&q, &k, &v].map(|x| gradient(x, &made))
}

/// The backward pass as one op and two products is the composed one's bit for bit, over heads dealt to fewer units than
/// there are and to more, with a causal mask and a given one. **Control**: another scale's are not.
#[test]
fn attentions_gradient_as_one_op_is_the_composition() {
    const OP: &str = "attention/gradient";
    with_device(Config::default(), |d: TtDevice| {
        type B = Autodiff<TtBackend>;
        for (shape, widths, masked) in [
            ([1, 3, 96, 96], [64, 32], false),
            ([2, 2, 64, 128], [32, 64], false),
            ([2, 2, 64, 96], [64, 64], true),
            ([1, 2, 256, 256], [64, 64], false),
        ] {
            let what = format!("{shape:?} of {widths:?}, a given mask {masked}");
            let run = |one_op: bool, scale| {
                burn_tt::set_attention_gradient(one_op);
                let (made, ops) =
                    reported(|| heads_gradients::<B>(shape, widths, (masked, scale), &d));
                burn_tt::set_attention_gradient(true);
                let jobs = ops.get(OP).map_or(0, |&(_, jobs)| jobs);
                assert_eq!(jobs > 0, one_op, "{what}: {jobs} jobs of {OP}");
                made
            };
            let (got, want, other) = (run(true, None), run(false, None), run(true, Some(0.13)));
            for (i, ((got, want), other)) in got.iter().zip(&want).zip(&other).enumerate() {
                let differ = |x: &[f32]| x.iter().zip(want).filter(|(x, w)| x != w).count();
                assert!(want.iter().all(|w| w.is_finite()), "{what}: operand {i}");
                assert_eq!(differ(got), 0, "{what}: operand {i} of {}", want.len());
                assert!(differ(other) * 2 > want.len(), "{what}: the control, {i}");
            }
        }
    });
}

/// Attention's backward pass runs on the card, and its graph keeps its three operands alone: the composition's keeps
/// the scores as well.
/// Rows of logits, a class for each and a gradient for each: the losses are Burn's composition's bit for bit, and the
/// logits' gradient is `g (softmax - onehot)`.
fn loss<B: AutodiffBackend>(rows: usize, classes: usize, d: &B::Device) {
    let (z, g) = (values(21, rows * classes, 4.0), values(22, rows, 2.0));
    let of: Vec<usize> = (0..rows).map(|r| (r * 37 + 5) % classes).collect();
    let ids = of.iter().map(|&t| t as i32).collect();
    let targets = Tensor::<B, 1, Int>::from_data(TensorData::new(ids, [rows]), d);
    let logits = leaf::<B, 2>(&z, [rows, classes], d);
    let out = burn_tt::cross_entropy(logits.clone(), targets.clone());
    let plain = burn::tensor::activation::log_softmax(logits.clone().inner(), 1)
        .gather(1, targets.inner().reshape([rows, 1]));
    assert_eq!(host(out.clone()), host(plain.neg()), "{rows}x{classes}");
    let made = backward(out, &g);

    let mz = Mat::of(&z, classes);
    // `temper` is one for the op's own gradient; the control's softmax is of other logits.
    let want = |temper: f64, hot: bool| {
        let exp = mz.rows_mapped(|row| {
            let max = row.iter().fold(f64::MIN, |m, n| m.max(n.v));
            let shifted = row.iter().map(|&n| n + Num::of(-max as f32));
            let exp = |n: Num| n.through(|v| (temper * v).exp(), n.v.exp() * 1.001, EXP_BOUND);
            shifted.map(exp).collect()
        });
        Mat::make(rows, classes, |r, c| {
            let total = sum((0..classes).map(|c| exp.get(r, c)));
            let all = exp.get(r, c) * (Num::of(g[r]) * total.recip());
            let taken = if hot && of[r] == c { -g[r] } else { 0.0 };
            all + Num::of(taken)
        })
    };
    let (right, got) = (want(1.0, true), gradient(&logits, &made));
    held("logits", &got, &right, &want(0.99, true));
    // The targets are one number a row, too few for that control: without their share each is another.
    let bare = want(1.0, false);
    for (r, &t) in of.iter().enumerate().filter(|&(r, _)| g[r] != 0.0) {
        assert!(!bare.get(r, t).holds(got[r * classes + t]), "row {r}");
    }
}

#[test]
fn cross_entropy_is_burns_and_its_gradient_lies_within_its_bounds() {
    on_each!(B, d => {
        loss::<B>(33, 70, &d);
        loss::<B>(1, 32, &d);
        // Past the width from which a pick reads its target's tile alone (`burn_tt`, `FAR_COLUMNS`).
        loss::<B>(3, 8_200, &d);
    });
}

#[test]
fn the_wrappers_run_natively() {
    with_device(Config::default(), |d| {
        type B = Autodiff<TtBackend>;
        let (_, report) = burn_tt::with_report(|| {
            let dims = [1, 2, 64, 64];
            let [q, k, v] = [1, 2, 3].map(|s| leaf::<B, 4>(&values(s, 2 * 64 * 64, 1.0), dims, &d));
            let options = AttentionModuleOptions {
                scale: None,
                softcap: None,
                is_causal: true,
            };
            let out = burn_tt::attention(q.clone(), k, v, None, options);
            q.grad(&out.sum().backward()).expect("a gradient")
        });
        assert_native_model(&report);
        assert!(
            !report.to_string().contains("float_argmax"),
            "the scores' maximum needs no index"
        );
    });
}
