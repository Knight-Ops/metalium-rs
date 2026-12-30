//! A gated feed-forward of three projections ([`Mlp`]).

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

use super::{linear, project};

/// `down(act(gate(x)) up(x))`, its projections without a bias and named as checkpoints name them.
/// For a model that keeps the three apart: one that joins `gate` and `up` into one product does so
/// in its own way, where its weights are when it does.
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
