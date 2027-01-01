//! A traced training step is the step it was captured from: the cases of `traced_training`, on `Autodiff<TtBackend>`.

use burn::backend::Autodiff;
use burn_tt::TtBackend;

use crate::traced_training;

type Ad = Autodiff<TtBackend>;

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
