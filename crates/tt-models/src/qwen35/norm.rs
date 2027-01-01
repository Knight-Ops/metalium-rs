//! The DeltaNet's gated output norm ([`GatedNorm`]).

use burn::module::{Module, Param};
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

use super::config::GateActivation;
use crate::nn::rms;

/// The DeltaNet's output norm: `rms(x) weight act(z)`, the RMS in F32, the scale in `x`'s dtype;
/// `act` is [`Qwen35Config::output_gate`](super::Qwen35Config::output_gate).
#[derive(Module, Debug)]
pub struct GatedNorm<B: Backend> {
    pub(super) weight: Param<Tensor<B, 1>>,
    /// `weight` over every head's columns, `[heads width]` ([`Qwen35::prepared`](super::Qwen35::prepared)): the norm as
    /// one grouped norm over token-major rows ([`Self::forward_grouped`]).
    pub(super) weight_heads: Option<Param<Tensor<B, 1>>>,
    eps: f64,
    /// The gate is `sigmoid(z)` ([`GateActivation::Sigmoid`]) rather than `silu(z)`.
    sigmoid_gate: bool,
}

impl<B: Backend> GatedNorm<B> {
    pub(super) fn new(width: usize, eps: f64, gate: GateActivation, device: &B::Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::ones([width], device)),
            weight_heads: None,
            eps,
            sigmoid_gate: gate == GateActivation::Sigmoid,
        }
    }

    fn gate<const D: usize>(&self, z: Tensor<B, D>) -> Tensor<B, D> {
        let z = z.cast(DType::F32);
        if self.sigmoid_gate {
            sigmoid(z)
        } else {
            silu(z)
        }
    }

    pub(super) fn forward(&self, x: Tensor<B, 4>, z: Tensor<B, 4>) -> Tensor<B, 4> {
        let dtype = x.dtype();
        let weight = self.weight.val();
        // On the card: the scaled norm as one op (`burn_tt::rms_norm`), then the gate as
        // `act(z) * normed`, the chain `Tt`'s fuser runs as one op.
        if dtype == DType::F32 && weight.dtype() == DType::F32 {
            if let Some(normed) = burn_tt::rms_norm(&x, &weight, self.eps) {
                return self.gate(z) * normed;
            }
        }
        let normed = rms(x, self.eps).cast(dtype) * weight.cast(dtype).unsqueeze::<4>();
        (normed.cast(DType::F32) * self.gate(z)).cast(dtype)
    }

    /// [`Self::forward_grouped`] over heads `x` `[n, t, heads, width]` read where they lie
    /// (`burn_tt::rms_norm_heads`, gamma `weight_heads`), `z` and the result `[n, t, heads
    /// width]`; `None` where the heads are not tile-aligned blocks of one buffer.
    pub(super) fn forward_heads(&self, x: Tensor<B, 4>, z: Tensor<B, 3>) -> Option<Tensor<B, 3>> {
        let [n, t, heads, width] = x.dims();
        let w = self.weight_heads.as_ref().map(Param::val)?;
        if x.dtype() != DType::F32 || w.dtype() != DType::F32 {
            return None;
        }
        let normed = burn_tt::rms_norm_heads(&x, &w, self.eps)?.reshape([n, t, heads * width]);
        Some(self.gate(z) * normed)
    }

    /// [`Self::forward`] over token-major rows `[n, t, heads width]` of `x` and `z`: on the card one
    /// grouped norm in groups of `width` (`burn_tt::rms_norm_grouped`, gamma `weight_heads`), so
    /// neither `x`, `z` nor the result is laid out by head; else the heads' norms as rows.
    pub(super) fn forward_grouped(
        &self,
        x: Tensor<B, 3>,
        z: Tensor<B, 3>,
        heads: usize,
    ) -> Tensor<B, 3> {
        let [n, t, cols] = x.dims();
        let width = cols / heads;
        if let Some(w) = self.weight_heads.as_ref().map(Param::val) {
            if x.dtype() == DType::F32 && w.dtype() == DType::F32 {
                if let Some(normed) = burn_tt::rms_norm_grouped(&x, &w, width, self.eps) {
                    return self.gate(z) * normed;
                }
            }
        }
        let rows = |x: Tensor<B, 3>| x.reshape([n, t, heads, width]);
        self.forward(rows(x), rows(z)).reshape([n, t, cols])
    }
}
