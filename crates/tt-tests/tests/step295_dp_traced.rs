//! Data-parallel training, traced: `tt_mnist::dp::TracedDp`'s two traces a card (the forward
//! and backward pass; then the fold and the optimizer) replay what the eager data-parallel step
//! computes, bit for bit (`docs/plans/data-parallel-training.md`, Phase 3).
//!
//! A mechanism gate, so one `Linear` layer and three steps, on two chips: the simulator's `bh_x2`
//! build (every chip served by its one thread), or cards 0 and 1. The model-scale traced run is
//! silicon-only (`tt-mnist --data-parallel`, step294's successor).
//!
//! What is claimed: every step's loss on each rank, and the final weights of both replicas, equal
//! the eager data-parallel run's (`tt_mnist::dp::step` with the cards' all-reduce) bit for bit, and
//! the replicas stay identical. Negative control: rank 0 trained alone on its own shard ends with
//! other weights, so the comparison sees whether the peers' gradients were folded in.

use burn::backend::Autodiff;
use burn::module::{Module, Param};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::Linear;
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{ElementConversion, Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::distributed::ReduceOp;
use burn_tt::{InputPayload, TtBackend, TtDevice, TtTensor};
use tt_mnist::dp::{self, TracedDp, TtReducer};
use tt_tests::burn_device::{with_devices, Config};

type Ad = Autodiff<TtBackend>;

const ROWS: usize = 32;
const D_IN: usize = 64;
const D_OUT: usize = 16;
const STEPS: usize = 3;
const LR: f64 = 0.25;

#[derive(Module, Debug)]
struct Lin<B: Backend> {
    l: Linear<B>,
}

fn unit(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 33) as f64 / (1u64 << 30) as f64 - 1.0) as f32
}

fn model(device: &TtDevice) -> Lin<Ad> {
    let mut s = 0x5eed;
    let w: Vec<f32> = (0..D_IN * D_OUT).map(|_| unit(&mut s) * 0.125).collect();
    let b: Vec<f32> = (0..D_OUT).map(|_| unit(&mut s) * 0.125).collect();
    Lin {
        l: Linear {
            weight: Param::from_tensor(Tensor::from_data(
                TensorData::new(w, [D_IN, D_OUT]),
                device,
            )),
            bias: Some(Param::from_tensor(Tensor::from_data(
                TensorData::new(b, [D_OUT]),
                device,
            ))),
        },
    }
}

/// Rank `r`'s batch at `step`: inputs and labels.
fn batch(step: usize, r: usize) -> (Vec<f32>, Vec<i32>) {
    let mut s = (step * 7 + r * 13 + 1) as u64;
    let x = (0..ROWS * D_IN).map(|_| unit(&mut s)).collect();
    let y = (0..ROWS)
        .map(|i| ((i * 5 + step * 3 + r) % D_OUT) as i32)
        .collect();
    (x, y)
}

fn loss_of(m: &Lin<Ad>, x: Tensor<Ad, 2>, y: Tensor<Ad, 1, Int>) -> Tensor<Ad, 1> {
    CrossEntropyLossConfig::new()
        .init(&x.device())
        .forward(m.l.forward(x), y)
}

fn tensors(step: usize, r: usize, device: &TtDevice) -> (Tensor<Ad, 2>, Tensor<Ad, 1, Int>) {
    let (x, y) = batch(step, r);
    (
        Tensor::from_data(TensorData::new(x, [ROWS, D_IN]), device),
        Tensor::from_data(TensorData::new(y, [ROWS]), device),
    )
}

fn weights(m: &Lin<Ad>) -> Vec<u32> {
    // From the card: a parameter the traces update in place keeps its stale initial host copy.
    let read = |t: Tensor<Ad, 1>| t.inner().into_primitive().tensor().download_device();
    let mut v: Vec<u32> = Vec::new();
    for t in [
        read(m.l.weight.val().flatten(0, 1)),
        read(m.l.bias.as_ref().unwrap().val()),
    ] {
        v.extend(t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits));
    }
    v
}

#[test]
fn traced_data_parallel_steps_are_the_eager_ones() {
    with_devices(Config::default(), 2, |devices| {
        // Eager: `dp::step` with the cards' all-reduce.
        let mut replicas = dp::replicate(model(&devices[0]), devices);
        let mut optims = vec![SgdConfig::new().init(), SgdConfig::new().init()];
        let mut eager_losses = Vec::new();
        for step in 0..STEPS {
            let (next, losses) = dp::step(
                replicas,
                &mut optims,
                LR,
                &TtReducer,
                ReduceOp::Mean,
                |m, r| {
                    let (x, y) = tensors(step, r, &devices[r]);
                    loss_of(m, x, y)
                },
            );
            replicas = next;
            eager_losses.push(
                losses
                    .into_iter()
                    .map(|l| l.into_scalar().elem::<f32>().to_bits())
                    .collect::<Vec<_>>(),
            );
        }
        let eager_weights: Vec<Vec<u32>> = replicas.iter().map(weights).collect();
        assert_eq!(
            eager_weights[0], eager_weights[1],
            "the eager replicas diverged"
        );

        // Traced: step 0 captured, the rest replayed.
        let replicas = dp::replicate(model(&devices[0]), devices);
        let mut optims = vec![SgdConfig::new().init(), SgdConfig::new().init()];
        let inputs: Vec<Vec<TtTensor>> = devices
            .iter()
            .enumerate()
            .map(|(r, d)| {
                let (x, y) = tensors(0, r, d);
                let x = tt_mnist::trace::primitive_float(x);
                let y = tt_mnist::trace::primitive_int(y);
                x.ensure_resident();
                y.ensure_resident();
                vec![x, y]
            })
            .collect();
        let (traced, first) = TracedDp::capture(replicas, &mut optims, LR, &inputs, |m, ins| {
            let x = Tensor::<Ad, 2>::from_inner(Tensor::from_primitive(TensorPrimitive::Float(
                ins[0].clone(),
            )));
            let y = Tensor::<Ad, 1, Int>::from_inner(Tensor::from_primitive(ins[1].clone()));
            loss_of(m, x, y)
        })
        .unwrap_or_else(|e| panic!("capturing the data-parallel step: {e}"));
        let mut traced_losses = vec![first.iter().map(|l| l.to_bits()).collect::<Vec<_>>()];
        for step in 1..STEPS {
            let batches = (0..2)
                .map(|r| {
                    let (x, y) = batch(step, r);
                    vec![
                        InputPayload::F32(x),
                        InputPayload::Bits(y.into_iter().map(|v| v as u32).collect()),
                    ]
                })
                .collect();
            let t = traced
                .step(batches)
                .unwrap_or_else(|e| panic!("replaying data-parallel step {step}: {e}"));
            traced_losses.push(t.losses.iter().map(|l| l.to_bits()).collect());
        }
        let traced_weights: Vec<Vec<u32>> = traced.replicas.iter().map(weights).collect();

        assert_eq!(traced_losses, eager_losses, "losses, traced against eager");
        assert_eq!(
            traced_weights[0], traced_weights[1],
            "the traced replicas diverged"
        );
        assert_eq!(
            traced_weights[0], eager_weights[0],
            "weights, traced against eager"
        );

        // Negative control: rank 0 alone, on its own shards.
        let alone = {
            let mut m = model(&devices[0]);
            let mut o = SgdConfig::new().init();
            for step in 0..STEPS {
                let (x, y) = tensors(step, 0, &devices[0]);
                let g = GradientsParams::from_grads(loss_of(&m, x, y).backward(), &m);
                m = o.step(LR, m, g);
            }
            weights(&m)
        };
        assert_ne!(
            alone, eager_weights[0],
            "the peers' gradients must change the weights"
        );
    });
}
