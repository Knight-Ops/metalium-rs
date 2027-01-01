//! Low-rank adapters (LoRA): a trained `x A B` beside a product whose own weight stays as it was loaded.
//!
//! An adapter knows a projection's widths and nothing of the model. A model keeps its adapters in a module of their
//! own ([`crate::llama::LlamaLora`]), so what a training step carries, updates and saves is the adapters alone, and the
//! frozen weights stay in whatever format the card's products read them.

use burn::module::{Module, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Distribution, Tensor};

/// How large an adapter is, and how much of it is added.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoraConfig {
    /// The columns of `A` and rows of `B`.
    pub rank: usize,
    /// `x A B` is added `alpha / rank` times.
    pub alpha: f64,
}

/// `x A B alpha / rank`, for a projection of `[inp]` columns to `[out]`.
#[derive(Module, Debug)]
pub struct Lora<B: Backend> {
    /// `[inp, rank]`.
    pub a: Param<Tensor<B, 2>>,
    /// `[rank, out]`, zero until it is trained: a new adapter adds nothing.
    pub b: Param<Tensor<B, 2>>,
    scale: f64,
}

impl<B: Backend> Lora<B> {
    /// An adapter that adds nothing yet: `A` uniform within `1 / sqrt(inp)` (the initialiser of the projection itself,
    /// as the reference implementation's), `B` zero. Both F32, whatever the frozen weight is stored in.
    pub fn new([inp, out]: [usize; 2], config: LoraConfig, device: &B::Device) -> Self {
        assert!(config.rank > 0, "an adapter of no columns");
        let bound = (inp as f64).sqrt().recip();
        let on = (device, DType::F32);
        let a = Tensor::random([inp, config.rank], Distribution::Uniform(-bound, bound), on);
        Self {
            a: Param::from_tensor(a),
            b: Param::from_tensor(Tensor::zeros([config.rank, out], on)),
            scale: config.alpha / config.rank as f64,
        }
    }

    /// `y`, the projection's own product of `x`, with the adapter's added. `x` may be narrower than `y` (a BF16 operand
    /// of an F32 stream): the adapter is computed in F32.
    pub fn add<const D: usize>(&self, x: Tensor<B, D>, y: Tensor<B, D>) -> Tensor<B, D> {
        let x = match x.dtype() {
            DType::F32 => x,
            _ => x.cast(DType::F32),
        };
        // Every row in one matrix, so that the adapter's gradients are one product each, whatever the batch; and
        // scaled where it is narrowest.
        let (dims, [inp, _]) = (y.dims(), self.a.dims());
        let rows = x.shape().num_elements() / inp;
        let low = x.reshape([rows, inp]).matmul(self.a.val());
        let high = low.mul_scalar(self.scale).matmul(self.b.val());
        y + high.reshape(dims)
    }

    /// `weight` (`[inp, out]`) with the adapter in it: a projection that gives [`Lora::add`]'s values by itself.
    pub fn merged(&self, weight: Tensor<B, 2>) -> Tensor<B, 2> {
        weight + self.a.val().mul_scalar(self.scale).matmul(self.b.val())
    }
}
