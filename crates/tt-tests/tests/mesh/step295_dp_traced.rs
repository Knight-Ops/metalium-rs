//! Data-parallel training, traced: `tt_mnist::dp::TracedDp`'s two traces a card (the forward
//! and backward pass; then the fold and the optimizer) replay what the eager data-parallel step
//! computes, bit for bit (`docs/guide/multi-card.md`).
//!
//! A mechanism gate, so one `Linear` layer and three steps, on two chips: the simulator's `bh_x2`
//! build (every chip served by its one thread), or cards 0 and 1. The model-scale traced run is
//! silicon-only (`tt-mnist --data-parallel`, step294's successor).
//!
//! What is claimed: every step's loss on each rank, and the final weights of both replicas, equal
//! the eager data-parallel run's (`tt_mnist::dp::step` with the cards' all-reduce) bit for bit, and
//! the replicas stay identical, on `TtBackend` and on `Tt`, whose ops are fused. Negative control: rank 0 trained alone on its own shard ends with
//! other weights, so the comparison sees whether the peers' gradients were folded in.

use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::ElementConversion;
use burn_tt::distributed::ReduceOp;
use burn_tt::{InputPayload, Tt, TtTensor};
use tt_mnist::dp::{self, TracedDp, TtReducer};
use tt_mnist::trace::{primitive_float, primitive_int, tensor_float, tensor_int, TrainingBackend};
use tt_tests::burn_device::{with_devices, Config};

use crate::dp_support;
use dp_support::{batch, loss_of, model, tensors, weights, Ad, LR, STEPS};

#[test]
fn traced_data_parallel_steps_are_the_eager_ones() {
    traced_as_eager::<Ad>();
}

#[test]
fn fused_traced_data_parallel_steps_are_the_eager_ones() {
    traced_as_eager::<burn::backend::Autodiff<Tt>>();
}

fn traced_as_eager<B: TrainingBackend>() {
    with_devices(Config::default(), 2, |devices| {
        // Eager: `dp::step` with the cards' all-reduce.
        let mut replicas = dp::replicate(model::<B>(&devices[0]), devices);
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
                    let (x, y) = tensors::<B>(step, r, &devices[r]);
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
        let replicas = dp::replicate(model::<B>(&devices[0]), devices);
        let mut optims = vec![SgdConfig::new().init(), SgdConfig::new().init()];
        let inputs: Vec<Vec<TtTensor>> = devices
            .iter()
            .enumerate()
            .map(|(r, d)| {
                let (x, y) = tensors::<B>(0, r, d);
                let x = primitive_float(x);
                let y = primitive_int(y);
                x.ensure_resident();
                y.ensure_resident();
                vec![x, y]
            })
            .collect();
        let (traced, first) = TracedDp::capture(replicas, &mut optims, LR, &inputs, |m, ins| {
            loss_of(
                m,
                tensor_float::<B, 2>(&ins[0]),
                tensor_int::<B, 1>(&ins[1]),
            )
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
            let mut m = model::<B>(&devices[0]);
            let mut o = SgdConfig::new().init();
            for step in 0..STEPS {
                let (x, y) = tensors::<B>(step, 0, &devices[0]);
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
