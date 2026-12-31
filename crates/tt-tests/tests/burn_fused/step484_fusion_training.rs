//! Training on `Autodiff<Tt>`: a fused `relu` leaves what the backward pass reads.
//!
//! Burn's autodiff keeps the input of a `relu` for the backward pass. In a layer `relu(x @ w + b)` that input is
//! the sum `x @ w + b`, so the stream reads it again after the `add` and the `relu` that `ElementWiseFuser` runs as
//! one op. See `docs/guide/kernel-fusion.md`, "Rules every fuser keeps".
//!
//! The claims, all on small integers, which every operation here computes exactly:
//! - a small network's losses and trained weights on `Tt` are burn-flex's, and so are `TtBackend`'s;
//! - the sum before a `relu`, and the mask Burn makes for it, can be read afterwards. The control: with nothing read
//!   afterwards the `relu` runs fused.

use burn::backend::Autodiff;
use burn::tensor::activation::relu;
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{Tt, TtBackend};
use tt_tests::burn_device::{with_device, Config};
use tt_ttsim::outside_fork;

/// Rows, inputs, hidden units and classes: a tile's edge crossed, and a ragged row.
const SIZES: [usize; 4] = [5, 6, 33, 3];
const STEPS: usize = 2;

/// Small integers of both signs, zero included.
fn integers(seed: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + i / 5 + seed) % 3) as f32 - 1.0)
        .collect()
}

fn tensor<B: Backend, const D: usize>(
    seed: usize,
    shape: [usize; D],
    d: &B::Device,
) -> Tensor<B, D> {
    let n = shape.iter().product();
    Tensor::from_data(TensorData::new(integers(seed, n), shape), d)
}

fn read<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data().to_vec().unwrap()
}

/// `STEPS` steps of a two-layer network: each step's loss, then the weights and biases it ends with.
fn train<B: AutodiffBackend>(d: &B::Device) -> Vec<Vec<f32>> {
    let [rows, inputs, hidden, classes] = SIZES;
    let x = tensor::<B, 2>(0, [rows, inputs], d);
    let target = tensor::<B, 2>(3, [rows, classes], d);
    let mut w1 = tensor::<B, 2>(1, [inputs, hidden], d).require_grad();
    let mut b1 = tensor::<B, 2>(2, [1, hidden], d).require_grad();
    let mut w2 = tensor::<B, 2>(4, [hidden, classes], d).require_grad();
    let mut out = Vec::new();
    for _ in 0..STEPS {
        let h = relu(x.clone().matmul(w1.clone()) + b1.clone());
        let loss = (h.matmul(w2.clone()) * target.clone()).sum();
        out.push(read(loss.clone()));
        let grads = loss.backward();
        let step = |p: Tensor<B, 2>| {
            let g = p.grad(&grads).unwrap();
            Tensor::from_inner(p.inner() - g).require_grad()
        };
        (w1, b1, w2) = (step(w1), step(b1), step(w2));
    }
    out.extend([read(w1), read(b1), read(w2)]);
    out
}

#[test]
fn a_network_trains() {
    let want = outside_fork(|| train::<Autodiff<Flex>>(&FlexDevice));
    with_device(Config::default(), |d| {
        assert_eq!(train::<Autodiff<TtBackend>>(&d), want, "without fusion");
        assert_eq!(train::<Autodiff<Tt>>(&d), want, "with fusion");
    });
}

/// What a fused `relu` would drop, although it is read afterwards: the sum before it, or the mask Burn makes for it.
#[test]
fn what_is_read_after_a_relu_is_kept() {
    const SHAPE: [usize; 2] = [3, 33];
    let (a, b) = (integers(0, 99), integers(4, 99));
    let sums: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
    let relu_of = |v: &[f32]| v.iter().map(|v| v.max(0.0)).collect::<Vec<_>>();
    let mask_of = |v: &[f32]| v.iter().map(|&v| v <= 0.0).collect::<Vec<_>>();
    with_device(Config::default(), |d| {
        let input = |seed| tensor::<Tt, 2>(seed, SHAPE, &d);
        // Burn's `relu`, its mask read afterwards.
        let masked = |x: Tensor<Tt, 2>| {
            let mask = x.clone().lower_equal_elem(0.0);
            let y = read(x.mask_fill(mask.clone(), 0.0));
            (y, mask.into_data().iter::<bool>().collect::<Vec<_>>())
        };

        let sum = input(0) + input(4);
        assert_eq!(read(relu(sum.clone())), relu_of(&sums));
        assert_eq!(read(sum), sums, "the sum");
        assert_eq!(
            masked(input(0) + input(4)),
            (relu_of(&sums), mask_of(&sums)),
            "a sum's mask"
        );
        assert_eq!(masked(input(0)), (relu_of(&a), mask_of(&a)), "a mask");

        // Control: with nothing read afterwards, both forms run fused.
        burn_tt::reset_fusion_counters();
        assert_eq!(read(relu(input(0) + input(4))), relu_of(&sums));
        assert_eq!(read(relu(input(0))), relu_of(&a));
        assert_eq!(burn_tt::fused_add_relu_count(), 1);
        assert_eq!(burn_tt::fused_relu_count(), 1);
    });
}
