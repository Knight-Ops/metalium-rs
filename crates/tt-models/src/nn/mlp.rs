//! A gated feed-forward of three projections: kept apart ([`Mlp`]), or with two of them as one
//! ([`JoinableMlp`]).
//!
//! The ViT's is neither: two projections with a bias and no gate, named `fc1` and `fc2`
//! ([`crate::vit::Mlp`]).

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

use super::{linear, project, split_columns};

/// `down(act(gate(x)) up(x))`, its projections without a bias and named as checkpoints name them.
/// For a model that keeps the three apart; [`JoinableMlp`] is for the others.
#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    pub(crate) gate_proj: Linear<B>,
    pub(crate) up_proj: Linear<B>,
    pub(crate) down_proj: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    /// A feed-forward of inner width `ff`, with its initialiser's weights.
    pub(crate) fn new(hidden: usize, ff: usize, device: &B::Device) -> Self {
        Self {
            gate_proj: linear(hidden, ff, device),
            up_proj: linear(hidden, ff, device),
            down_proj: linear(ff, hidden, device),
        }
    }

    /// What `down` reads: `act(gate(x)) up(x)`.
    pub(crate) fn inner(
        &self,
        x: Tensor<B, 3>,
        act: impl FnOnce(Tensor<B, 3>) -> Tensor<B, 3>,
    ) -> Tensor<B, 3> {
        act(project(x.clone(), &self.gate_proj)) * project(x, &self.up_proj)
    }

    pub(crate) fn forward(
        &self,
        x: Tensor<B, 3>,
        act: impl FnOnce(Tensor<B, 3>) -> Tensor<B, 3>,
    ) -> Tensor<B, 3> {
        project(self.inner(x, act), &self.down_proj)
    }
}

/// An [`Mlp`] whose `gate` and `up` a model may join into one matrix, so that one product reads
/// what both do. Its fields are the names of the checkpoint's tensors, joined or not.
#[derive(Module, Debug)]
pub struct JoinableMlp<B: Backend> {
    /// The two projections as loaded; `None` once joined into `gate_up`.
    pub(crate) gate_proj: Option<Linear<B>>,
    pub(crate) up_proj: Option<Linear<B>>,
    pub(crate) down_proj: Linear<B>,
    /// `gate|up` as one `[hidden, 2 ff]` matrix. `None` as loaded.
    pub(crate) gate_up: Option<Linear<B>>,
}

impl<B: Backend> JoinableMlp<B> {
    /// A feed-forward of inner width `ff`, its projections apart, with its initialiser's weights.
    pub(crate) fn new(hidden: usize, ff: usize, device: &B::Device) -> Self {
        Self {
            gate_proj: Some(linear(hidden, ff, device)),
            up_proj: Some(linear(hidden, ff, device)),
            down_proj: linear(ff, hidden, device),
            gate_up: None,
        }
    }

    /// `[gate(x), up(x)]`, each projection read by `product`. Joining them, and what is made of the
    /// two results, is the model's: where its weights are when it does, and how it rounds.
    pub(crate) fn gate_and_up(
        &self,
        x: Tensor<B, 3>,
        product: impl Fn(Tensor<B, 3>, &Linear<B>) -> Tensor<B, 3>,
    ) -> [Tensor<B, 3>; 2] {
        match (&self.gate_up, &self.gate_proj, &self.up_proj) {
            (Some(gate_up), ..) => {
                let both = product(x, gate_up);
                let ff = both.dims()[2] / 2;
                split_columns(both, [ff, ff])
            }
            (None, Some(gate), Some(up)) => [product(x.clone(), gate), product(x, up)],
            _ => unreachable!("the feed-forward's projections, joined or apart"),
        }
    }

    /// `down(act(gate(x)) up(x))`, both products before `act`.
    pub(crate) fn forward(
        &self,
        x: Tensor<B, 3>,
        act: impl FnOnce(Tensor<B, 3>) -> Tensor<B, 3>,
    ) -> Tensor<B, 3> {
        let [gate, up] = self.gate_and_up(x, project);
        project(act(gate) * up, &self.down_proj)
    }
}
