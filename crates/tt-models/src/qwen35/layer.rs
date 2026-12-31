//! One decoder layer ([`Layer`]) with its feed-forward, and what a fixed-shape pass shares among the layers.

use burn::module::Module;
use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, Tensor};

use super::attention::{GatedAttention, Reads};
use super::config::Qwen35Config;
use super::delta_net::GatedDeltaNet;
use super::projection::concat;
use super::LayerState;
use crate::kv_cache::FixedWrite;
use crate::nn::{CenteredNorm, JoinableMlp};
use crate::rope::Rope;

/// One decoder layer: exactly one of `linear_attn` and `self_attn` is present
/// ([`Qwen35Config::is_full`]).
#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    pub(super) input_layernorm: CenteredNorm<B>,
    pub(super) linear_attn: Option<GatedDeltaNet<B>>,
    pub(super) self_attn: Option<GatedAttention<B>>,
    pub(super) post_attention_layernorm: CenteredNorm<B>,
    pub(super) mlp: JoinableMlp<B>,
}

/// `mlp`'s `gate|up` as one product.
pub(super) fn join<B: Backend>(mlp: &mut JoinableMlp<B>) {
    if let (Some(gate), Some(up)) = (mlp.gate_proj.take(), mlp.up_proj.take()) {
        mlp.gate_up = Some(concat(&[gate, up]));
    }
}

impl<B: Backend> Layer<B> {
    pub(super) fn new(cfg: &Qwen35Config, index: usize, device: &B::Device) -> Self {
        let full = cfg.is_full(index);
        Self {
            input_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            linear_attn: (!full).then(|| GatedDeltaNet::new(cfg, device)),
            self_attn: full.then(|| GatedAttention::new(cfg, device)),
            post_attention_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            mlp: JoinableMlp::new(cfg.hidden, cfg.ff, device),
        }
    }

    pub(super) fn forward(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        start: usize,
        state: &mut LayerState<B>,
    ) -> Tensor<B, 3> {
        let h = self.input_layernorm.forward(x.clone());
        let mixed = match (state, &self.linear_attn, &self.self_attn) {
            (LayerState::Recurrent { conv, s }, Some(net), None) => {
                net.forward(cfg, h, conv, s, None, false)
            }
            (LayerState::Attention(kv), None, Some(attn)) => {
                attn.forward(cfg, h, rope, start, kv, None)
            }
            _ => unreachable!("a layer's state is of its mixer's kind"),
        };
        let x = x + mixed;
        let h = self.post_attention_layernorm.forward(x.clone());
        x + self.mlp.forward(h, silu)
    }

    /// [`Self::forward`] over a [`HybridCache`](super::HybridCache): the layer's state tensors in (`state`, its two:
    /// keys and values, or convolution inputs `[1, 1, conv_kernel - 1, conv_dim]` and recurrent
    /// state), the output and the new state out.
    pub(super) fn forward_fixed(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        state: [Tensor<B, 4>; 2],
        at: &FixedAt<B>,
    ) -> (Tensor<B, 3>, [Tensor<B, 4>; 2]) {
        let h = self.input_layernorm.forward(x.clone());
        let [a, b] = state;
        let (mixed, state) = match (&self.linear_attn, &self.self_attn) {
            (Some(net), None) => {
                let [_, _, past, c] = a.dims();
                let mut conv = a.reshape([1, past, c]);
                let mut s = b;
                let y = net.forward(cfg, h, &mut conv, &mut s, at.padding.as_ref(), false);
                (y, [conv.reshape([1, 1, past, c]), s])
            }
            (None, Some(attn)) => {
                let reads = Reads::Prefix(at.write().later());
                attn.forward_fixed(cfg, h, [a, b], at, reads, false)
            }
            _ => unreachable!("a layer has one mixer"),
        };
        let x = x + mixed;
        let h = self.post_attention_layernorm.forward(x.clone());
        (x + self.mlp.forward(h, silu), state)
    }
}

/// What a DeltaNet's pass leaves in its state ([`GatedDeltaNet::pass`]).
#[derive(Clone, Copy)]
pub(super) enum Rows<'a, B: Backend> {
    /// Every row a token.
    Tokens,
    /// Padding after the tokens.
    Padded(&'a Padding<B>),
    /// Tokens that may yet be refused: the state stays, the updates are returned.
    Held,
}

/// A padded chunk's rows past the prompt, for a DeltaNet ([`GatedDeltaNet::forward`]).
#[derive(Clone, Debug)]
pub(crate) struct Padding<B: Backend> {
    /// `[1, c, v_heads]`: set on the rows past the prompt's last.
    pub(super) rows: Tensor<B, 3, Bool>,
    /// The `conv_kernel - 1` rows of `[carried inputs, chunk]` that end at the prompt's last token,
    /// and their reads, made once a chunk for every DeltaNet layer.
    pub(super) conv_rows: crate::short_conv::Carry<B>,
}

/// What every layer of a fixed-shape step shares: where an attention layer writes and what it
/// attends to, the rotary rows of the step's positions, and a chunk's padding.
pub(crate) struct FixedAt<B: Backend> {
    /// Where the keys and values go, and that write's mask, a row a position (`[1, 1, t, len]`),
    /// but where the pass asked for none (`None` for a model without attention layers).
    pub(crate) attend: Option<FixedWrite<B>>,
    pub(crate) rope: Rope<B>,
    pub(crate) padding: Option<Padding<B>>,
}

impl<B: Backend> FixedAt<B> {
    /// Where an attention layer's keys and values go.
    pub(crate) fn write(&self) -> &FixedWrite<B> {
        let write = self.attend.as_ref();
        write.expect("a write for an attention layer")
    }
}
