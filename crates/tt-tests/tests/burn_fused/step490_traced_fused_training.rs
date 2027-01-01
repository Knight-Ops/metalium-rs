//! A traced training step on `Autodiff<Tt>`, whose ops run fused on another thread than the one that notes them: the
//! cases of `traced_training`, each against the eager run on `Tt`.
//!
//! And what those cases cannot tell, since an op fused or not computes the same bits: that the captured step has fused
//! ops, and that what the caller queued before a step is in neither its note nor its capture.

use burn::backend::Autodiff;
use burn::tensor::{Tensor, TensorData};
use burn_tt::{fused_counts, InputPayload, StepKind, TracedTrainingStep, Tt, TtDevice, TtTensor};
use tt_mnist::trace::{primitive_float, tensor_float};
use tt_tests::burn_device::{with_device, Config};

use crate::traced_training;

type Ad = Autodiff<Tt>;

const DIMS: [usize; 2] = [5, 40];
const STEPS: usize = 8;

fn fused() -> usize {
    fused_counts().iter().map(|(_, n)| n).sum()
}

fn values(by: f32) -> Vec<f32> {
    let n = DIMS.iter().product::<usize>();
    (0..n).map(|i| (i % 7) as f32 * by - 0.3).collect()
}

fn on(d: &TtDevice, by: f32) -> Tensor<Ad, 2> {
    Tensor::from_data(TensorData::new(values(by), DIMS), d)
}

/// `w -= rate * |w * x + x|` by ops that fuse, `rate` another at every step: the loss is the sum of `w`.
fn step(w: &mut TtTensor, inputs: &[TtTensor], step: usize) -> TtTensor {
    let x = tensor_float::<Ad, 2>(&inputs[0]);
    let was = tensor_float::<Ad, 2>(w);
    let by = (was.clone() * x.clone() + x).abs();
    let now = was - by.mul_scalar(0.5 / (1 + step) as f32);
    *w = primitive_float(now.clone());
    primitive_float(now.sum())
}

fn bits(t: &TtTensor) -> Vec<u32> {
    let v = t.download_device().to_vec::<f32>().unwrap();
    v.into_iter().map(f32::to_bits).collect()
}

#[test]
fn a_captured_step_is_fused_and_is_the_steps_alone() {
    with_device(Config::default(), |d| {
        let x = primitive_float(on(&d, 0.1));
        let mut w = primitive_float(on(&d, 0.2));
        let eager: Vec<u32> = (0..STEPS)
            .flat_map(|i| bits(&step(&mut w, std::slice::from_ref(&x), i)))
            .collect();
        // With `queued`, the caller leaves ops that nobody reads in its stream before every step.
        for queued in [false, true] {
            let x = primitive_float(on(&d, 0.1));
            let start = primitive_float(on(&d, 0.2));
            let mut run = TracedTrainingStep::new(&[&x], start, step).unwrap();
            let mut losses = Vec::new();
            let mut replays = 0;
            for i in 0..STEPS {
                let left = queued.then(|| on(&d, i as f32).exp() + 1.0);
                let before = fused();
                let ran = run.step(vec![InputPayload::F32(values(0.1))]).unwrap();
                if ran.kind == StepKind::Replayed {
                    replays += 1;
                    // Of the note, which the replay is held to. What was left in the stream fuses as one.
                    let of_step = fused() - before - usize::from(queued);
                    assert!(of_step > 0, "step {i} has no fused op");
                }
                drop(left);
                losses.push(ran.loss.to_bits());
            }
            assert!(replays >= 3, "{replays} of {STEPS} steps replayed");
            assert_eq!(losses, eager, "queued: {queued}");
            assert_eq!(bits(run.state()), bits(&w), "queued: {queued}");
        }
    });
}

#[test]
fn a_traced_optimizer_is_the_eager_one() {
    traced_training::a_traced_optimizer_is_the_eager_one::<Ad>();
}

#[test]
fn a_traced_model_is_the_eager_one() {
    traced_training::a_traced_model_is_the_eager_one::<Ad>();
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "ttsim refuses a BF16 result (docs/learnings/ttsim-divergence.md, row 117)"
)]
fn a_traced_model_in_bf16_is_the_eager_one() {
    traced_training::a_traced_model_in_bf16_is_the_eager_one::<Ad>();
}

#[test]
fn a_step_with_its_numbers_built_in_goes_another_way() {
    traced_training::a_step_with_its_numbers_built_in_goes_another_way::<Ad>();
}

#[test]
fn a_built_in_number_that_moves_is_refused() {
    traced_training::a_built_in_number_that_moves_is_refused::<Ad>();
}

#[test]
fn a_checkpoint_of_a_traced_run_continues_it() {
    traced_training::a_checkpoint_of_a_traced_run_continues_it::<Ad>();
}

#[test]
fn steps_started_before_the_last_one_ended_are_the_same() {
    traced_training::steps_started_before_the_last_one_ended_are_the_same::<Ad>();
}

#[test]
fn a_tensor_kept_from_the_state_is_never_silently_newer() {
    traced_training::a_tensor_kept_from_the_state_is_never_silently_newer::<Ad>();
}

#[test]
fn a_step_that_cannot_be_replayed_is_refused() {
    traced_training::a_step_that_cannot_be_replayed_is_refused::<Ad>();
}
