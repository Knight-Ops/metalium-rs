//! `params.json` of the NemoChonk (Mistral 5 Nano) consolidated checkpoint: the
//! fields the inventory validation reads. Unknown fields are ignored, so the
//! file stays the model's own metadata, not ours.

use std::path::Path;

use serde::Deserialize;

use super::CheckpointError;

/// One field's value is outside the range the rest of the config assumes; the
/// field is named with what was expected.
pub(crate) fn range_err(field: impl Into<String>, expected: &'static str) -> CheckpointError {
    CheckpointError::Metadata {
        field: field.into(),
        expected: expected.to_owned(),
    }
}

/// The checkpoint's `params.json`, trimmed to what validation and the forward need.
/// Fields the L0 validation does not read carry the release's defaults, so a minimal
/// fixture still parses.
#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub tied_embeddings: bool,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    pub hybrid_layer_pattern: String,
    #[serde(default = "default_ffn_type")]
    pub ffn_type: String,
    #[serde(default = "default_srelu_clamp")]
    pub squared_relu_tanh_clamp_scale: f32,
    #[serde(default)]
    pub dsa: DsaConfig,
    #[serde(default)]
    pub moe: MoeConfig,
    #[serde(default)]
    pub gdp: GdpConfig,
    #[serde(default)]
    pub residual: ResidualConfig,
    #[serde(default)]
    pub vision_encoder: VisionEncoderConfig,
    #[serde(default)]
    pub mtp: MtpConfig,
}

fn default_rope_theta() -> f32 {
    1e4
}
fn default_norm_eps() -> f32 {
    1e-5
}
fn default_max_pos() -> usize {
    1_048_576
}
fn default_ffn_type() -> String {
    "squared_relu".to_owned()
}
fn default_srelu_clamp() -> f32 {
    16.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct DsaConfig {
    #[serde(default)]
    pub sharing: Option<String>,
    #[serde(default = "default_dsa_topk")]
    pub topk: usize,
    #[serde(default = "default_dsa_heads")]
    pub n_heads: usize,
    #[serde(default = "default_dsa_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_dsa_eps")]
    pub norm_eps: f32,
}

fn default_dsa_topk() -> usize {
    2048
}
fn default_dsa_heads() -> usize {
    4
}
fn default_dsa_head_dim() -> usize {
    128
}
fn default_dsa_eps() -> f32 {
    1e-6
}

impl Default for DsaConfig {
    fn default() -> Self {
        Self {
            sharing: None,
            topk: default_dsa_topk(),
            n_heads: default_dsa_heads(),
            head_dim: default_dsa_head_dim(),
            norm_eps: default_dsa_eps(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default = "default_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_routed_scale")]
    pub routed_scale: f32,
    #[serde(default = "default_expert_hidden")]
    pub expert_hidden_dim: usize,
    #[serde(default = "default_expert_latent")]
    pub expert_latent_dim: usize,
}

fn default_experts_per_tok() -> usize {
    10
}
fn default_routed_scale() -> f32 {
    3.16
}
fn default_expert_hidden() -> usize {
    4096
}
fn default_expert_latent() -> usize {
    768
}

impl Default for MoeConfig {
    fn default() -> Self {
        Self {
            num_experts: 1,
            num_shared_experts: 0,
            num_experts_per_tok: default_experts_per_tok(),
            routed_scale: default_routed_scale(),
            expert_hidden_dim: default_expert_hidden(),
            expert_latent_dim: default_expert_latent(),
        }
    }
}

/// The GDP mixer's geometry (`gdp` in `params.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct GdpConfig {
    #[serde(default = "default_gdp_qk_heads")]
    pub n_qk_heads: usize,
    #[serde(default = "default_gdp_v_heads")]
    pub n_v_heads: usize,
    #[serde(default = "default_gdp_qk_dim")]
    pub qk_head_dim: usize,
    #[serde(default = "default_gdp_v_dim")]
    pub v_head_dim: usize,
    #[serde(default = "default_gdp_conv")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_gdp_householder")]
    pub num_householder: usize,
}

fn default_gdp_qk_heads() -> usize {
    24
}
fn default_gdp_v_heads() -> usize {
    24
}
fn default_gdp_qk_dim() -> usize {
    128
}
fn default_gdp_v_dim() -> usize {
    64
}
fn default_gdp_conv() -> usize {
    4
}
fn default_gdp_householder() -> usize {
    3
}

impl Default for GdpConfig {
    fn default() -> Self {
        Self {
            n_qk_heads: default_gdp_qk_heads(),
            n_v_heads: default_gdp_v_heads(),
            qk_head_dim: default_gdp_qk_dim(),
            v_head_dim: default_gdp_v_dim(),
            conv_kernel_size: default_gdp_conv(),
            num_householder: default_gdp_householder(),
        }
    }
}

/// The wide residual (`residual.wide_residual` in `params.json`).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ResidualConfig {
    #[serde(default)]
    pub wide_residual: WideConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WideConfig {
    #[serde(default = "default_wide_streams")]
    pub num_residuals: usize,
    #[serde(default = "default_retention_init")]
    pub retention_init: f32,
    #[serde(default = "default_max_forget")]
    pub max_forget: f32,
}

fn default_wide_streams() -> usize {
    3
}
fn default_retention_init() -> f32 {
    0.999
}
fn default_max_forget() -> f32 {
    0.1
}

impl Default for WideConfig {
    fn default() -> Self {
        Self {
            num_residuals: default_wide_streams(),
            retention_init: default_retention_init(),
            max_forget: default_max_forget(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct VisionEncoderConfig {
    #[serde(default)]
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub add_pre_mm_projector_layer_norm: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    #[serde(default)]
    pub n_layers: usize,
    #[serde(default = "default_mtp_depth")]
    pub depth: usize,
}

fn default_mtp_depth() -> usize {
    3
}

impl Default for MtpConfig {
    fn default() -> Self {
        Self {
            n_layers: 0,
            depth: default_mtp_depth(),
        }
    }
}

impl NemoChonkConfig {
    /// Read and parse `<dir>/params.json`-style JSON from a string.
    pub fn from_json_str(json: &str) -> Result<Self, CheckpointError> {
        serde_json::from_str(json).map_err(|e| CheckpointError::Json(None, e.to_string()))
    }

    /// Read and parse a `params.json` file.
    pub fn from_path(path: &Path) -> Result<Self, CheckpointError> {
        let bytes = std::fs::read(path).map_err(|e| CheckpointError::Io(path.to_path_buf(), e))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| CheckpointError::Json(Some(path.to_path_buf()), e.to_string()))
    }

    /// The layer slots whose DSA indexer shares its weights: `dsa.sharing` as a
    /// list of `off`/`full`, one per layer slot.
    pub fn dsa_shared_layers(&self) -> Result<Vec<usize>, CheckpointError> {
        let Some(sharing) = &self.dsa.sharing else {
            return Ok(Vec::new());
        };
        let entries: Vec<&str> = sharing.split(',').collect();
        if entries.len() != self.n_layers {
            return Err(range_err(
                "dsa.sharing",
                "one off/full entry per layer slot",
            ));
        }
        let mut shared = Vec::new();
        for (i, entry) in entries.iter().enumerate() {
            match *entry {
                "off" => {}
                "full" => shared.push(i),
                _ => return Err(range_err("dsa.sharing", "only off or full entries")),
            }
        }
        Ok(shared)
    }

    /// Structural range checks; tensor presence is checked by
    /// [`super::inventory::validate_nemochonk`].
    pub fn validate(&self) -> Result<(), CheckpointError> {
        let check = |cond: bool, field: &str, expected: &'static str| {
            if cond {
                Ok(())
            } else {
                Err(range_err(field, expected))
            }
        };
        check(self.n_layers > 0, "n_layers", "a positive slot count")?;
        check(self.dim > 0, "dim", "a positive hidden width")?;
        check(self.head_dim > 0, "head_dim", "a positive head width")?;
        check(self.n_heads > 0, "n_heads", "a positive head count")?;
        check(
            self.n_kv_heads > 0,
            "n_kv_heads",
            "a positive KV head count",
        )?;
        check(
            self.n_heads % self.n_kv_heads == 0,
            "n_heads",
            "a multiple of n_kv_heads",
        )?;
        check(self.hidden_dim > 0, "hidden_dim", "a positive FFN width")?;
        check(self.vocab_size > 0, "vocab_size", "a positive vocabulary")?;
        check(
            self.hybrid_layer_pattern.len() == self.n_layers,
            "hybrid_layer_pattern",
            "one character per layer slot",
        )?;
        check(
            self.hybrid_layer_pattern
                .chars()
                .all(|c| matches!(c, 'M' | '*' | 'E' | '-')),
            "hybrid_layer_pattern",
            "only M, *, E and -",
        )?;
        check(
            self.moe.num_experts > 0,
            "moe.num_experts",
            "a positive expert count",
        )?;
        Ok(())
    }
}

/// NemoChonk's runtime knobs from the environment, parsed once at first use.
/// Keeping every read here leaves no model module touching the environment
/// directly (`cargo xtask check-quality` counts reads outside config files).
#[derive(Clone, Debug)]
pub struct Env {
    pub expert_ring: usize,
    pub kv_cache_blocks: usize,
    pub kv_uring_depth: u32,
    pub block_trace: bool,
    pub step_trace: bool,
    pub pager_trace: bool,
    pub packed_trace: bool,
    pub serve_trace: bool,
    pub seg_trace: bool,
}

impl Env {
    /// The process's NemoChonk knobs, read once.
    pub fn get() -> &'static Self {
        static ENV: std::sync::OnceLock<Env> = std::sync::OnceLock::new();
        ENV.get_or_init(|| {
            let flag = |name: &str| std::env::var(name).is_ok();
            let number = |name: &str| {
                std::env::var(name)
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
            };
            Self {
                expert_ring: number("NEMOCHONK_EXPERT_RING").unwrap_or(16).max(1),
                kv_cache_blocks: number("NEMOCHONK_KV_CACHE_BLOCKS").unwrap_or(2048),
                kv_uring_depth: number("NEMOCHONK_KV_URING_DEPTH").unwrap_or(128) as u32,
                block_trace: flag("NEMOCHONK_BLOCK_TRACE"),
                step_trace: flag("NEMOCHONK_STEP_TRACE"),
                pager_trace: flag("NEMOCHONK_PAGER_TRACE"),
                packed_trace: flag("NEMOCHONK_PACKED_TRACE"),
                serve_trace: flag("NEMOCHONK_SERVE_TRACE"),
                seg_trace: flag("NEMOCHONK_SEG_TRACE"),
            }
        })
    }
}
