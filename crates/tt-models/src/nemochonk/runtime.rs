//! The runtime view of `params.json`: every number the forward pass needs, derived
//! once from [`super::NemoChonkConfig`] and the layer plan. The burn-vllm reference's
//! `NemoConfig` is the same view (`src/nemochonk/mod.rs` there).

use super::config::NemoChonkConfig;
use super::{CheckpointError, LayerPlan};

/// Hyperparameters of one NemoChonk text decoder, as the forward uses them.
#[derive(Debug, Clone, PartialEq)]
pub struct Runtime {
    /// Decoder width (`dim`).
    pub dim: usize,
    /// Megatron slots (`n_layers`; only the non-`E` pattern positions carry tensors).
    pub slots: usize,
    /// Vocabulary (`vocab_size`).
    pub vocab: usize,
    /// Maximum context (`max_position_embeddings`).
    pub max_pos: usize,
    /// RMS norm epsilon (`norm_eps`).
    pub norm_eps: f32,
    /// Attention query heads (`n_heads`), key/value heads (`n_kv_heads`), head width
    /// (`head_dim`). No RoPE (`nope`).
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Dense FFN width (`hidden_dim`).
    pub ffn_hidden: usize,
    /// The squared-ReLU clamp (`squared_relu_tanh_clamp_scale`).
    pub srelu_clamp: f32,
    // GDP mixer (`gdp`).
    pub gdp_qk_heads: usize,
    pub gdp_v_heads: usize,
    pub gdp_qk_dim: usize,
    pub gdp_v_dim: usize,
    pub gdp_conv: usize,
    pub gdp_householder: usize,
    // DSA indexer (`dsa`).
    pub dsa_topk: usize,
    pub dsa_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_eps: f32,
    // MoE (`moe`).
    pub n_experts: usize,
    pub experts_per_tok: usize,
    pub expert_hidden: usize,
    pub expert_latent: usize,
    pub routed_scale: f32,
    // Wide residual (`residual.wide_residual`).
    pub wide_streams: usize,
    pub retention_init: f32,
    pub max_forget: f32,
    // MTP (`mtp`).
    pub mtp_layers: usize,
    pub mtp_depth: usize,
}

impl Runtime {
    /// Derive the runtime view from `params.json` and check the ranges the forward
    /// assumes.
    pub fn from_params(p: &NemoChonkConfig, plan: &LayerPlan) -> Result<Self, CheckpointError> {
        let err = |field: &str, expected: &'static str| CheckpointError::Metadata {
            field: field.to_owned(),
            expected: expected.to_owned(),
        };
        let r = Self {
            dim: p.dim,
            slots: p.n_layers,
            vocab: p.vocab_size,
            max_pos: p.max_position_embeddings,
            norm_eps: p.norm_eps,
            n_heads: p.n_heads,
            n_kv_heads: p.n_kv_heads,
            head_dim: p.head_dim,
            ffn_hidden: p.hidden_dim,
            srelu_clamp: p.squared_relu_tanh_clamp_scale,
            gdp_qk_heads: p.gdp.n_qk_heads,
            gdp_v_heads: p.gdp.n_v_heads,
            gdp_qk_dim: p.gdp.qk_head_dim,
            gdp_v_dim: p.gdp.v_head_dim,
            gdp_conv: p.gdp.conv_kernel_size,
            gdp_householder: p.gdp.num_householder,
            dsa_topk: p.dsa.topk,
            dsa_heads: p.dsa.n_heads,
            dsa_head_dim: p.dsa.head_dim,
            dsa_eps: p.dsa.norm_eps,
            n_experts: p.moe.num_experts,
            experts_per_tok: p.moe.num_experts_per_tok,
            expert_hidden: p.moe.expert_hidden_dim,
            expert_latent: p.moe.expert_latent_dim,
            routed_scale: p.moe.routed_scale,
            wide_streams: p.residual.wide_residual.num_residuals,
            retention_init: p.residual.wide_residual.retention_init,
            max_forget: p.residual.wide_residual.max_forget,
            mtp_layers: p.mtp.n_layers,
            mtp_depth: p.mtp.depth,
        };
        if plan.len() != p.n_layers {
            return Err(err("n_layers", "one plan slot per layer slot"));
        }
        if r.n_heads % r.n_kv_heads != 0 {
            return Err(err("n_heads", "a multiple of n_kv_heads"));
        }
        if r.gdp_qk_heads * r.gdp_qk_dim != r.dim {
            return Err(err("gdp.n_qk_heads * gdp.qk_head_dim", "dim"));
        }
        if r.gdp_qk_heads != r.gdp_v_heads {
            return Err(err("gdp.n_v_heads", "gdp.n_qk_heads"));
        }
        if r.wide_streams == 0 || r.dim == 0 || r.vocab == 0 {
            return Err(err("dim", "positive"));
        }
        if r.experts_per_tok > r.n_experts {
            return Err(err("moe.num_experts_per_tok", "at most num_experts"));
        }
        if r.dsa_topk == 0 {
            return Err(err("dsa.topk", "positive"));
        }
        Ok(r)
    }

    /// GDP projections' widths: `q` is `[dim]`, `k`/`v` are `[householder * heads * dim]`.
    pub fn gdp_k_width(&self) -> usize {
        self.gdp_householder * self.gdp_qk_heads * self.gdp_qk_dim
    }
    pub fn gdp_v_width(&self) -> usize {
        self.gdp_householder * self.gdp_v_heads * self.gdp_v_dim
    }
    /// The recurrent state: one `[v_dim, qk_dim]` block per value head, flattened as
    /// `[v_heads * v_dim, qk_dim]` rows of `(head, value index)`.
    pub fn gdp_state_rows(&self) -> usize {
        self.gdp_v_heads * self.gdp_v_dim
    }
}
