//! Qwen4-35B-A3B's text model (`qwen4_moe`), the plan in `docs/plans/qwen4-35b-a3b.md`.
//!
//! The model is a Qwen3.5-style hybrid with four additions. Its token mixers are the Qwen3.5 ones
//! ([`crate::qwen35`]): three Gated DeltaNet layers, then one gated softmax attention, repeated.
//! The additions:
//! - **MoE.** Every MLP is a mixture of experts: 256 experts of width 512, softmax routing, the
//!   top 8 renormalised, plus a shared expert scaled by `sigmoid(shared_expert_gate(x))`.
//! - **Hyper-connections.** The residual is four streams of the hidden width
//!   ([`Qwen4Config::hc_count`]). A block reads a gated mean of the normalised streams, and its
//!   output is added back to each stream with a per-stream weight in `(0, 2)`.
//! - **QSA.** The attention layers carry an indexer that selects the top 512 groups of 4 keys
//!   ([`qsa`]). Up to 2,051 tokens it selects every causal key, so the attention is exactly dense
//!   and no selection is computed.
//! - **PLE.** One layer ([`Qwen4Config::ple_layer`]) adds hashed n-gram embeddings. Their table
//!   stays on the host SSD (ADR 0007; [`ple`]).
//!
//! The reference is `transformers`' `modeling_qwen4_moe.py` at
//! `08641c5b43aff7e606734299c606e3a62171bc5f`. These are its details the configuration does not
//! state (`docs/plans/qwen4-35b-a3b.md`, Phase 0):
//! - Every RMSNorm is zero-centred (`1 + w`, in F32), the stream norms grouped per `hidden`
//!   features. The exception is the DeltaNet's output norm: plain `w`, gated by `sigmoid(z)`.
//! - There is no final norm: the hyper-connection mixer's read goes straight to the head.
//! - `norm_topk_prob` is true.
//! - `ple_layer_ids` is one-indexed: `[2]` is 0-based layer 1.

pub mod experts;
pub mod hyper;
pub mod model;
pub mod mtp;
pub mod ple;
pub mod qsa;

use crate::qwen35::{GateActivation, Qwen35Config};

/// The shape of a Qwen4 MoE text model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4Config {
    /// The token mixers', embedding's and head's shape, as Qwen3.5 states it. Its `ff` is unused,
    /// since every MLP here is [`Self::experts`]; its `tied_head` is `false`.
    pub mixer: Qwen35Config,
    /// Routed experts: their count, how many a token uses, and each one's inner width.
    pub experts: usize,
    pub top_k: usize,
    pub expert_ff: usize,
    /// The shared expert's inner width.
    pub shared_ff: usize,
    /// Residual streams, and the width of the mix weights' low-rank bottleneck.
    pub hc_count: usize,
    pub hc_lowrank: usize,
    /// The QSA indexer: query heads, key heads, head width, tokens a compressed key averages, and
    /// the token budget. Up to `budget + compress - 1` tokens every key is selected.
    pub indexer_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_dim: usize,
    pub indexer_compress: usize,
    pub indexer_budget: usize,
    /// The n-gram embedding (PLE): the 0-based layer it feeds, the n-gram order (also its
    /// convolution's dilation), hash heads per order, the width of the concatenated rows, the
    /// convolution's taps, the moduli's base, the table's padding multiple, and the hash seed.
    pub ple_layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub ple_dim: usize,
    pub ple_conv_kernel: usize,
    pub ngram_vocab_base: u64,
    pub ngram_pad: u64,
    pub seed: u64,
    /// The end-of-text token, which is also the beginning of text: it resets the n-gram context.
    pub eos: u32,
}

/// Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B-FP8`, text). It has 40 layers of width 2048, and every
/// fourth layer is QSA attention: 16 query and 2 key/value heads of 256, with 64 of each head's
/// dimensions rotated (θ 1e7). The other layers are DeltaNets: 16 key and 32 value heads of 128,
/// and a 4-token convolution. Every MLP has 256 experts of 512 (top 8) plus a shared expert of
/// 512. The residual is 4 streams with a 256-wide mix bottleneck. One n-gram embedding sits on
/// layer 1 (orders 2 and 3, 8 heads each, 2048 wide, a 4-tap convolution with dilation 3). The
/// vocabulary has 248,320 tokens, and the head is untied. These are the values of the pinned
/// `config.json`; `crates/tt-models/reference/qwen4_reference.py` prints them.
pub const QWEN4_35B_A3B: Qwen4Config = Qwen4Config {
    mixer: Qwen35Config {
        hidden: 2048,
        heads: 16,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 10_000_000.0,
        linear_k_heads: 16,
        linear_k_dim: 128,
        linear_v_heads: 32,
        linear_v_dim: 128,
        conv_kernel: 4,
        full_every: 4,
        ff: 0,
        vocab: 248_320,
        layers: 40,
        model_layers: 40,
        eps: 1e-6,
        tied_head: false,
        output_gate: GateActivation::Sigmoid,
    },
    experts: 256,
    top_k: 8,
    expert_ff: 512,
    shared_ff: 512,
    hc_count: 4,
    hc_lowrank: 256,
    indexer_heads: 4,
    indexer_kv_heads: 1,
    indexer_dim: 128,
    indexer_compress: 4,
    indexer_budget: 2048,
    ple_layer: 1,
    ngram: 3,
    heads_per_ngram: 8,
    ple_dim: 2048,
    ple_conv_kernel: 4,
    ngram_vocab_base: 10_000_000,
    ngram_pad: 512,
    seed: 1234,
    eos: 248_044,
};

/// Every part of Qwen4 at toy shapes, for gates with random weights ([`model::Qwen4::random`]):
/// three DeltaNets and an attention layer (sigmoid-gated), 8 experts of 32 (top 2) and a shared
/// expert, four streams, and the n-gram layer on layer 1 over a synthetic table. Its dimensions
/// are whole tiles where the card's products need them (an expert's 32 columns are one block of a
/// routed product).
pub const QWEN4_TOY: Qwen4Config = Qwen4Config {
    mixer: Qwen35Config {
        hidden: 64,
        heads: 2,
        kv_heads: 1,
        head_dim: 32,
        rotary_dim: 8,
        rope_theta: 10_000_000.0,
        linear_k_heads: 2,
        linear_k_dim: 32,
        linear_v_heads: 4,
        linear_v_dim: 32,
        conv_kernel: 4,
        full_every: 4,
        ff: 0,
        vocab: 96,
        layers: 4,
        model_layers: 4,
        eps: 1e-6,
        tied_head: false,
        output_gate: GateActivation::Sigmoid,
    },
    experts: 8,
    top_k: 2,
    expert_ff: 32,
    shared_ff: 32,
    hc_count: 4,
    hc_lowrank: 32,
    indexer_heads: 4,
    indexer_kv_heads: 1,
    indexer_dim: 32,
    indexer_compress: 4,
    indexer_budget: 2048,
    ple_layer: 1,
    ngram: 3,
    heads_per_ngram: 8,
    ple_dim: 32,
    ple_conv_kernel: 4,
    ngram_vocab_base: 10_000_000,
    ngram_pad: 512,
    seed: 1234,
    eos: 95,
};

/// The shards of `Qwen/Qwen4-35B-A3B-FP8` (`cargo xtask fetch-weights --model qwen4-35b-a3b`).
pub const QWEN4_35B_A3B_FILES: [&str; 33] = [
    "model-00001-of-00033.safetensors",
    "model-00002-of-00033.safetensors",
    "model-00003-of-00033.safetensors",
    "model-00004-of-00033.safetensors",
    "model-00005-of-00033.safetensors",
    "model-00006-of-00033.safetensors",
    "model-00007-of-00033.safetensors",
    "model-00008-of-00033.safetensors",
    "model-00009-of-00033.safetensors",
    "model-00010-of-00033.safetensors",
    "model-00011-of-00033.safetensors",
    "model-00012-of-00033.safetensors",
    "model-00013-of-00033.safetensors",
    "model-00014-of-00033.safetensors",
    "model-00015-of-00033.safetensors",
    "model-00016-of-00033.safetensors",
    "model-00017-of-00033.safetensors",
    "model-00018-of-00033.safetensors",
    "model-00019-of-00033.safetensors",
    "model-00020-of-00033.safetensors",
    "model-00021-of-00033.safetensors",
    "model-00022-of-00033.safetensors",
    "model-00023-of-00033.safetensors",
    "model-00024-of-00033.safetensors",
    "model-00025-of-00033.safetensors",
    "model-00026-of-00033.safetensors",
    "model-00027-of-00033.safetensors",
    "model-00028-of-00033.safetensors",
    "model-00029-of-00033.safetensors",
    "model-00030-of-00033.safetensors",
    "model-00031-of-00033.safetensors",
    "model-00032-of-00033.safetensors",
    "model-00033-of-00033.safetensors",
];

/// The checkpoint's name under `vendor/weights/`.
pub const QWEN4_35B_A3B_MODEL: &str = "qwen4-35b-a3b";

impl Qwen4Config {
    /// The same architecture with its first `layers` layers.
    pub fn with_layers(self, layers: usize) -> Self {
        Self {
            mixer: self.mixer.with_layers(layers),
            ..self
        }
    }

    /// The width of the four residual streams together.
    pub fn streams(&self) -> usize {
        self.hc_count * self.mixer.hidden
    }

    /// The n-gram hash heads: `(ngram - 1)` orders of [`Self::heads_per_ngram`].
    pub fn ngram_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// The longest sequence the dense attention computes exactly. A query at valid count `c` sees
    /// its top `budget / compress` complete groups and its tail tokens, so every causal key is
    /// selected while `c / compress <= budget / compress`.
    pub fn dense_limit(&self) -> usize {
        self.indexer_budget + self.indexer_compress - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_dense_limit_is_where_the_selection_stops_taking_every_group() {
        let c = QWEN4_35B_A3B;
        let groups = c.indexer_budget / c.indexer_compress;
        let limit = c.dense_limit();
        assert_eq!(limit, 2051);
        assert!(limit / c.indexer_compress <= groups);
        assert!((limit + 1) / c.indexer_compress > groups);
    }

    #[test]
    fn layer_pattern() {
        let c = QWEN4_35B_A3B.mixer;
        let full: Vec<usize> = (0..c.layers).filter(|&i| c.is_full(i)).collect();
        assert_eq!(full, (0..10).map(|i| 4 * i + 3).collect::<Vec<_>>());
        assert!(
            !c.is_full(QWEN4_35B_A3B.ple_layer),
            "the PLE feeds a DeltaNet layer"
        );
    }
}
