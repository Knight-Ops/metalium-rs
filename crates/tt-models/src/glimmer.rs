//! The Muse Glimmer text model: a dense decoder whose layers are sliding-window attention but every
//! [`GlimmerConfig::global_every`]th, which attends to every position **without a rotary
//! embedding** (NoPE); attention with grouped keys and values, unit-RMS queries and keys, and a
//! sigmoid **output gate** of its own projection; a SwiGLU MLP; zero-centred norms before and after
//! both; logits scaled, then soft-capped. `meta-models/Muse-Glimmer-1.5-30B`
//! ([`MUSE_GLIMMER_1_5`], 52 layers of width 6656) is the checkpoint the gates load; the code is
//! the architecture's. docs/plans/muse-glimmer.md is the bring-up plan.
//!
//! The reference is HuggingFace `transformers`' `modeling_muse_glimmer.py` (5.24.1), and these are
//! its details the configuration does not state:
//!
//! * The embedding is normed without a scale (`rms(table[token])`, eps `rms_norm_eps`), not scaled
//!   by `sqrt(hidden)`.
//! * The four norms of a layer are zero-centred, `rms(x) (1 + weight)` in F32
//!   ([`CenteredNorm`](crate::qwen35::CenteredNorm)): `input_layernorm` and
//!   `pre_feedforward_layernorm` with `rms_norm_eps`, the two that norm the attention's and the
//!   MLP's outputs before the residual add with `post_norm_eps` (1e-8). The final norm is not
//!   centred: its scale is `weight`.
//! * Each query and key head is normed to unit RMS without a scale (eps `rms_norm_eps`), the query
//!   then multiplied by `qk_scale_factor` (3.87); scores are scaled by `head_dim^-0.5` as usual.
//!   The values are not normed.
//! * Sliding layers attend to the `sliding_window` latest positions, their own included, with the
//!   ordinary rotate-half embedding over the whole head (`theta^(-2i / head_dim)`). A layer whose
//!   `layer_rope_theta` is 0 (the global ones) is not rotated at all; a non-zero entry only says
//!   the layer rotates, the frequencies being the global `rope_theta`'s.
//! * The attention's context is multiplied by `sigmoid(gate_proj(x))` (`x` the layer's normed
//!   input, one gate per element of `heads head_dim`) before `o_proj`.
//! * The head is not tied. The logits are `cap tanh(logits output_multiplier / cap)`.
//!
//! Text only: the checkpoint's vision tower, adapter and projection (`model.vision_*`) are left in
//! the last shard, by name ([`Glimmer::pretrained`]). A model may hold only its first `depth`
//! layers (a truncated model, the host gates' cheap check); [`Glimmer::streamed_logits`] runs the
//! rest of the depth reading each layer from the checkpoint in turn, so the whole model is computed
//! on a host that cannot hold it.
//!
//! Attention here is Burn's `attention` over keys and values repeated to the query heads
//! (`repeat_kv`, 16 copies of each of the 2 key/value heads): the host oracle's simplicity. A
//! decoder for the card must not copy them; it folds each key/value head's query heads into rows,
//! as Llama's fixed-shape step does (docs/plans/muse-glimmer.md, gap G1).

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear};
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{DType, Int, Tensor, TensorData};

use crate::gemma4::{mask, Norm, ToF32};
use crate::generate::{eager, EagerDecoder, Generation};
use crate::llama::{project, repeat_kv, Precision};
use crate::load::{load_safetensors_shards, weights_files, Layout, LoadError, Loaded};
use crate::qwen35::{linear, CenteredNorm};
use crate::rope::Rope;

/// The shape of a Muse Glimmer text model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlimmerConfig {
    /// The residual stream's width.
    pub hidden: usize,
    /// Query heads, and key/value heads, in every layer.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Layer `i` is global (full attention) when `(i + 1) % global_every == 0`, else sliding.
    pub global_every: usize,
    /// How many latest positions a sliding layer sees, its own included.
    pub sliding_window: usize,
    /// The rotary base of the sliding layers.
    pub rope_theta: f64,
    /// The global layers' rotary base; `None` when they are not rotated (NoPE).
    pub global_rope_theta: Option<f64>,
    /// The MLP's inner width.
    pub ff: usize,
    pub vocab: usize,
    pub layers: usize,
    /// The input norms', the query/key norms' and the final norm's epsilon.
    pub eps: f64,
    /// The epsilon of the norms of the attention's and the MLP's outputs.
    pub post_norm_eps: f64,
    /// The queries' scale after their unit-RMS norm (`qk_scale_factor`).
    pub qk_scale: f64,
    /// The logits' scale before the soft cap.
    pub output_multiplier: f64,
    /// The logits' soft cap (`final_logit_softcapping`).
    pub logit_cap: f64,
}

/// Muse Glimmer 1.5 (30B, text): 52 layers of width 6656, three sliding-window layers (a window of
/// 2,048) to each global one, the global layers unrotated; 32 query heads and 2 key/value heads of
/// 128; an MLP of 19,968; a 202,048-token vocabulary with its own head; logits scaled by
/// `1 / sqrt(6656 / 256)` and capped at 20. Checked against the checkpoint's `config.json` by
/// `crates/tt-models/reference/glimmer_reference.py` (`tests/glimmer_host.rs`).
pub const MUSE_GLIMMER_1_5: GlimmerConfig = GlimmerConfig {
    hidden: 6656,
    heads: 32,
    kv_heads: 2,
    head_dim: 128,
    global_every: 4,
    sliding_window: 2048,
    rope_theta: 500_000.0,
    global_rope_theta: None,
    ff: 19968,
    vocab: 202_048,
    layers: 52,
    eps: 1e-5,
    post_norm_eps: 1e-8,
    qk_scale: 3.87,
    output_multiplier: 0.196_116_135_138_184_04,
    logit_cap: 20.0,
};

/// The shards of `meta-models/Muse-Glimmer-1.5-30B` (`cargo xtask fetch-weights --model
/// muse-glimmer-1.5`).
pub const MUSE_GLIMMER_1_5_FILES: [&str; 12] = [
    "model-00001-of-00012.safetensors",
    "model-00002-of-00012.safetensors",
    "model-00003-of-00012.safetensors",
    "model-00004-of-00012.safetensors",
    "model-00005-of-00012.safetensors",
    "model-00006-of-00012.safetensors",
    "model-00007-of-00012.safetensors",
    "model-00008-of-00012.safetensors",
    "model-00009-of-00012.safetensors",
    "model-00010-of-00012.safetensors",
    "model-00011-of-00012.safetensors",
    "model-00012-of-00012.safetensors",
];

impl GlimmerConfig {
    /// Whether layer `index` is global (full attention, else sliding-window).
    pub fn is_global(&self, index: usize) -> bool {
        (index + 1) % self.global_every == 0
    }

    /// Layer `index`'s rotary base, `None` when it is not rotated.
    pub fn rope_theta_of(&self, index: usize) -> Option<f64> {
        if self.is_global(index) {
            self.global_rope_theta
        } else {
            Some(self.rope_theta)
        }
    }

    fn check(&self) {
        assert!(
            self.layers >= 1
                && self.global_every >= 1
                && self.kv_heads >= 1
                && self.heads % self.kv_heads == 0
                && self.head_dim % 2 == 0
                && self.sliding_window >= 1,
            "{self:?}"
        );
    }
}

#[derive(Module, Debug)]
pub struct Attention<B: Backend> {
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    /// The output gate, `[hidden, heads head_dim]`.
    gate_proj: Linear<B>,
    o_proj: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    gate_proj: Linear<B>,
    up_proj: Linear<B>,
    down_proj: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    input_layernorm: CenteredNorm<B>,
    self_attn: Attention<B>,
    post_attention_layernorm: CenteredNorm<B>,
    pre_feedforward_layernorm: CenteredNorm<B>,
    mlp: Mlp<B>,
    post_feedforward_layernorm: CenteredNorm<B>,
}

/// One layer's keys and values, `[1, kv_heads, max_len, head_dim]`, filled front to back.
#[derive(Clone, Debug)]
pub struct LayerCache<B: Backend> {
    pub k: Tensor<B, 4>,
    pub v: Tensor<B, 4>,
}

impl<B: Backend> LayerCache<B> {
    fn new(cfg: &GlimmerConfig, max_len: usize, dtype: DType, device: &B::Device) -> Self {
        let shape = [1, cfg.kv_heads, max_len, cfg.head_dim];
        Self {
            k: Tensor::zeros(shape, (device, dtype)),
            v: Tensor::zeros(shape, (device, dtype)),
        }
    }
}

/// The keys and values of every position a model has seen, for each layer it holds. A sliding
/// layer keeps every position here too (the host reference's simplicity, not the device's plan: a
/// sliding layer needs only the window's).
pub struct Cache<B: Backend> {
    layers: Vec<LayerCache<B>>,
    len: usize,
    max_len: usize,
}

impl<B: Backend> Cache<B> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<B: Backend> Attention<B> {
    fn new(cfg: &GlimmerConfig, device: &B::Device) -> Self {
        let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        Self {
            q_proj: linear(cfg.hidden, q, device),
            k_proj: linear(cfg.hidden, kv, device),
            v_proj: linear(cfg.hidden, kv, device),
            gate_proj: linear(cfg.hidden, q, device),
            o_proj: linear(q, cfg.hidden, device),
        }
    }

    /// The attention's output for the normed `x` (`[1, t, hidden]`) at positions `start..`, this
    /// step's keys and values written into `cache` there. `rope` is `None` for an unrotated layer.
    fn forward(
        &self,
        cfg: &GlimmerConfig,
        index: usize,
        x: Tensor<B, 3>,
        rope: Option<&Rope<B>>,
        start: usize,
        cache: &mut LayerCache<B>,
    ) -> Tensor<B, 3> {
        let [n, t, _] = x.dims();
        let (heads, kv_heads, d) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let total = start + t;
        let unit = Norm::unscaled(cfg.eps);
        let q = project(x.clone(), &self.q_proj).reshape([n, t, heads, d]);
        let k = project(x.clone(), &self.k_proj).reshape([n, t, kv_heads, d]);
        let v = project(x.clone(), &self.v_proj).reshape([n, t, kv_heads, d]);
        let q = unit.forward(q).mul_scalar(cfg.qk_scale).swap_dims(1, 2);
        let k = unit.forward(k).swap_dims(1, 2);
        let (q, k) = match rope {
            Some(rope) => (rope.apply(q), rope.apply(k)),
            None => (q, k),
        };
        let at = [0..n, 0..kv_heads, start..total, 0..d];
        cache.k = cache.k.clone().slice_assign(at.clone(), k);
        cache.v = cache.v.clone().slice_assign(at, v.swap_dims(1, 2));
        let seen = [0..n, 0..kv_heads, 0..total, 0..d];
        let groups = heads / kv_heads;
        let keys = repeat_kv(cache.k.clone().slice(seen.clone()), groups);
        let values = repeat_kv(cache.v.clone().slice(seen), groups);
        let window = (!cfg.is_global(index)).then_some(cfg.sliding_window);
        let out = attention(
            q,
            keys,
            values,
            mask(start, t, window, &x.device()),
            None,
            AttentionModuleOptions {
                scale: Some((d as f64).powf(-0.5)),
                softcap: None,
                is_causal: false,
            },
        );
        let context = out.swap_dims(1, 2).reshape([n, t, heads * d]);
        let gate = sigmoid(project(x, &self.gate_proj));
        project(context * gate, &self.o_proj)
    }
}

impl<B: Backend> Layer<B> {
    fn new(cfg: &GlimmerConfig, device: &B::Device) -> Self {
        Self {
            input_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            self_attn: Attention::new(cfg, device),
            post_attention_layernorm: CenteredNorm::new(cfg.hidden, cfg.post_norm_eps, device),
            pre_feedforward_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            mlp: Mlp {
                gate_proj: linear(cfg.hidden, cfg.ff, device),
                up_proj: linear(cfg.hidden, cfg.ff, device),
                down_proj: linear(cfg.ff, cfg.hidden, device),
            },
            post_feedforward_layernorm: CenteredNorm::new(cfg.hidden, cfg.post_norm_eps, device),
        }
    }

    /// Layer `index` of a checkpoint (its `model.language_model.layers.{index}.` tensors, every
    /// other tensor of the files left unread), computing in `precision`.
    pub fn pretrained(
        config: &GlimmerConfig,
        index: usize,
        weights: &str,
        files: &[&str],
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        config.check();
        assert!(index < config.layers, "layer {index} of {}", config.layers);
        let mut layer = Self::new(config, device);
        let prefix = format!(r"^model\.language_model\.layers\.{index}\.");
        // Every name the remap did not shorten belongs to another part of the model.
        let ignore = |name: &str| name.starts_with("model.") || name == "lm_head.weight";
        let loaded = load_safetensors_shards(
            &mut layer,
            &weights_files(weights, files),
            &Layout {
                remaps: &[(prefix.as_str(), "")],
                pytorch: true,
                ignore: &ignore,
            },
        )?;
        let layer = match precision {
            Precision::Bf16 => layer,
            Precision::F32 => layer.map(&mut ToF32),
        };
        Ok((layer, loaded))
    }

    /// The layer's output for the stream `x` at positions `start..`, its keys and values written
    /// into `cache`.
    pub fn forward(
        &self,
        cfg: &GlimmerConfig,
        index: usize,
        x: Tensor<B, 3>,
        rope: Option<&Rope<B>>,
        start: usize,
        cache: &mut LayerCache<B>,
    ) -> Tensor<B, 3> {
        let h = self.input_layernorm.forward(x.clone());
        let h = self.self_attn.forward(cfg, index, h, rope, start, cache);
        let x = x + self.post_attention_layernorm.forward(h);

        let h = self.pre_feedforward_layernorm.forward(x.clone());
        let m = &self.mlp;
        let h = silu(project(h.clone(), &m.gate_proj)) * project(h, &m.up_proj);
        x + self
            .post_feedforward_layernorm
            .forward(project(h, &m.down_proj))
    }
}

/// The Muse Glimmer text model, holding its first `layers.len()` layers.
#[derive(Module, Debug)]
pub struct Glimmer<B: Backend> {
    embed_tokens: Embedding<B>,
    layers: Vec<Layer<B>>,
    norm: Norm<B>,
    lm_head: Linear<B>,
    /// The whole architecture's shape, whatever depth is held. Not a parameter.
    config: GlimmerConfig,
}

impl<B: Backend> Glimmer<B> {
    /// The architecture `config` describes, its first `depth` layers, with its initialiser's
    /// weights.
    pub fn new(config: &GlimmerConfig, depth: usize, device: &B::Device) -> Self {
        config.check();
        assert!(
            depth <= config.layers,
            "{depth} of {} layers",
            config.layers
        );
        Self {
            embed_tokens: EmbeddingConfig::new(config.vocab, config.hidden).init(device),
            layers: (0..depth).map(|_| Layer::new(config, device)).collect(),
            norm: Norm::new(config.hidden, config.eps, device),
            lm_head: linear(config.hidden, config.vocab, device),
            config: *config,
        }
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    /// The layers held (the whole model when it is `config().layers`).
    pub fn depth(&self) -> usize {
        self.layers.len()
    }

    /// A pretrained checkpoint (`vendor/weights/<weights>/<files>`) whose text shape `config`
    /// gives, its first `depth` layers, computing in `precision`. The language model's tensors live
    /// under `model.language_model.`, the head is `lm_head`; the vision tower, adapter and
    /// projection (`model.vision_*`) and the layers past `depth` are the only tensors the files may
    /// hold besides, and are not read.
    pub fn pretrained(
        config: &GlimmerConfig,
        weights: &str,
        files: &[&str],
        depth: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let mut model = Self::new(config, depth, device);
        let ignore = |name: &str| {
            if name.starts_with("model.vision_") {
                return true;
            }
            name.strip_prefix("layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|i| i.parse::<usize>().ok())
                .is_some_and(|i| i >= depth && i < config.layers)
        };
        let loaded = load_safetensors_shards(
            &mut model,
            &weights_files(weights, files),
            &Layout {
                remaps: &[(r"^model\.language_model\.", "")],
                pytorch: true,
                ignore: &ignore,
            },
        )?;
        let model = match precision {
            Precision::Bf16 => model,
            Precision::F32 => model.widened(),
        };
        Ok((model, loaded))
    }

    /// Every parameter widened to F32 but the token table, whose looked-up rows are widened
    /// instead (the same values, without holding the 1.3-billion-entry table twice).
    fn widened(self) -> Self {
        Self {
            layers: self.layers.into_iter().map(|l| l.map(&mut ToF32)).collect(),
            norm: self.norm.map(&mut ToF32),
            lm_head: self.lm_head.map(&mut ToF32),
            ..self
        }
    }

    /// Muse Glimmer 1.5 ([`MUSE_GLIMMER_1_5`], `cargo xtask fetch-weights --model
    /// muse-glimmer-1.5`), its first `depth` layers.
    pub fn muse_glimmer_1_5(
        depth: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained(
            &MUSE_GLIMMER_1_5,
            "muse-glimmer-1.5",
            &MUSE_GLIMMER_1_5_FILES,
            depth,
            precision,
            device,
        )
    }

    /// Layer `index` of Muse Glimmer 1.5, alone ([`Layer::pretrained`]), for
    /// [`Glimmer::streamed_logits`].
    pub fn muse_glimmer_1_5_layer(
        index: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Layer<B>, Loaded), LoadError> {
        Layer::pretrained(
            &MUSE_GLIMMER_1_5,
            index,
            "muse-glimmer-1.5",
            &MUSE_GLIMMER_1_5_FILES,
            precision,
            device,
        )
    }

    /// An empty cache for `max_len` positions of one sequence, in `dtype`, for the layers held.
    pub fn cache(&self, max_len: usize, dtype: DType, device: &B::Device) -> Cache<B> {
        Cache {
            layers: (0..self.depth())
                .map(|_| LayerCache::new(&self.config, max_len, dtype, device))
                .collect(),
            len: 0,
            max_len,
        }
    }

    /// The normed embedding `[1, t, hidden]` of `tokens` (`[1, t]`), in `dtype`.
    pub fn embed(&self, tokens: Tensor<B, 2, Int>, dtype: DType) -> Tensor<B, 3> {
        Norm::unscaled(self.config.eps).forward(self.embed_tokens.forward(tokens).cast(dtype))
    }

    /// The rotary tables of positions `start..start + t` (every rotated layer shares the base).
    fn rope(&self, start: usize, t: usize, dtype: DType, device: &B::Device) -> Rope<B> {
        let cfg = &self.config;
        if let Some(global) = cfg.global_rope_theta {
            assert_eq!(
                global, cfg.rope_theta,
                "one rotary base for every rotated layer"
            );
        }
        Rope::new(start, t, cfg.head_dim, cfg.rope_theta, dtype, device)
    }

    /// The logits `[n, vocab]` of final hidden states `[n, hidden]` (after the last norm): the
    /// head, scaled, then soft-capped.
    pub fn logits(&self, hidden: Tensor<B, 2>) -> Tensor<B, 2> {
        let [n, h] = hidden.dims();
        let cfg = &self.config;
        project(hidden.reshape([1, n, h]), &self.lm_head)
            .reshape([n, cfg.vocab])
            .mul_scalar(cfg.output_multiplier)
            .div_scalar(cfg.logit_cap)
            .tanh()
            .mul_scalar(cfg.logit_cap)
    }

    /// The final hidden states `[1, t, hidden]` (after the last norm, which follows the last layer
    /// held) of `tokens` (`[1, t]`), whose positions follow `cache`'s, which they are appended to.
    pub fn hidden(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut Cache<B>,
        dtype: DType,
    ) -> Tensor<B, 3> {
        let cfg = &self.config;
        let [n, t] = tokens.dims();
        assert_eq!(n, 1, "one sequence at a time");
        let start = cache.len;
        assert!(start + t <= cache.max_len, "the cache is full");
        let device = tokens.device();
        let rope = self.rope(start, t, dtype, &device);
        let mut x = self.embed(tokens, dtype);
        for (i, (layer, kv)) in self.layers.iter().zip(&mut cache.layers).enumerate() {
            let rope = cfg.rope_theta_of(i).map(|_| &rope);
            x = layer.forward(cfg, i, x, rope, start, kv);
        }
        cache.len += t;
        self.norm.forward(x)
    }

    /// The logits `[1, vocab]` after the last of `tokens` (`[1, t]`), which are appended to
    /// `cache`.
    pub fn forward(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut Cache<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let hidden = self.config.hidden;
        let x = self.hidden(tokens, cache, dtype);
        self.logits(x.slice([0..1, t - 1..t, 0..hidden]).reshape([1, hidden]))
    }

    /// The logits `[t, vocab]` at every position of `tokens` through the first `depth` layers,
    /// none of which `self` need hold: `layer(i)` gives layer `i` (read from the checkpoint,
    /// [`Glimmer::muse_glimmer_1_5_layer`]), which is run over every position and dropped before
    /// the next is read. So the whole model runs on a host that holds one layer of it, the
    /// embedding table and the head. Teacher-forced: position `p`'s logits predict token `p + 1`.
    pub fn streamed_logits(
        &self,
        tokens: &[i32],
        depth: usize,
        dtype: DType,
        device: &B::Device,
        mut layer: impl FnMut(usize) -> Result<Layer<B>, LoadError>,
    ) -> Result<Tensor<B, 2>, LoadError> {
        let cfg = &self.config;
        assert!(depth <= cfg.layers, "{depth} of {} layers", cfg.layers);
        let t = tokens.len();
        let ids = Tensor::from_data(TensorData::new(tokens.to_vec(), [1, t]), device);
        let rope = self.rope(0, t, dtype, device);
        let mut x = self.embed(ids, dtype);
        for i in 0..depth {
            let one = layer(i)?;
            let mut kv = LayerCache::new(cfg, t, dtype, device);
            x = one.forward(cfg, i, x, cfg.rope_theta_of(i).map(|_| &rope), 0, &mut kv);
        }
        let x = self.norm.forward(x).reshape([t, cfg.hidden]);
        Ok(self.logits(x))
    }
}

impl<B: Backend> EagerDecoder<B> for Glimmer<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let len = prompt.len() + steps;
        let mut cache = self.cache(len, dtype, device);
        eager(prompt, steps, None, device, |ids| {
            self.forward(ids, &mut cache, dtype)
        })
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let len = prompt.len() + continuation.len() + 1;
        let mut cache = self.cache(len, dtype, device);
        eager(prompt, 0, Some(continuation), device, |ids| {
            self.forward(ids, &mut cache, dtype)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::{Module, ModuleMapper, Param};
    use burn::tensor::Distribution;
    use burn_flex::{Flex, FlexDevice};

    /// Two sliding layers and a global one, twice; a window shorter than the prompts.
    const TINY: GlimmerConfig = GlimmerConfig {
        hidden: 32,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        global_every: 3,
        sliding_window: 3,
        rope_theta: 10_000.0,
        global_rope_theta: None,
        ff: 48,
        vocab: 64,
        layers: 6,
        eps: 1e-5,
        post_norm_eps: 1e-8,
        qk_scale: 3.87,
        output_multiplier: 0.5,
        logit_cap: 20.0,
    };

    /// Every parameter redrawn from N(0, 0.3^2): the initialiser leaves the centred norms' weights
    /// at zero, and a model whose every norm is the identity would hide a wrong norm.
    struct Redraw;

    impl ModuleMapper<Flex> for Redraw {
        fn map_float<const D: usize>(
            &mut self,
            param: Param<Tensor<Flex, D>>,
        ) -> Param<Tensor<Flex, D>> {
            param.map(|t| {
                let shape = t.shape();
                Tensor::random(shape, Distribution::Normal(0.0, 0.3), &FlexDevice)
            })
        }
    }

    fn model(cfg: &GlimmerConfig) -> Glimmer<Flex> {
        <Flex as burn::tensor::backend::Backend>::seed(&FlexDevice, 7);
        Glimmer::<Flex>::new(cfg, cfg.layers, &FlexDevice).map(&mut Redraw)
    }

    fn ids(tokens: &[i32]) -> Tensor<Flex, 2, Int> {
        Tensor::from_data(
            TensorData::new(tokens.to_vec(), [1, tokens.len()]),
            &FlexDevice,
        )
    }

    fn last_logits(model: &Glimmer<Flex>, prompt: &[i32]) -> Vec<f32> {
        let mut cache = model.cache(prompt.len(), DType::F32, &FlexDevice);
        model
            .forward(ids(prompt), &mut cache, DType::F32)
            .into_data()
            .to_vec::<f32>()
            .unwrap()
    }

    fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    #[test]
    fn every_fourth_layer_of_glimmer_1_5_is_global_and_unrotated() {
        let cfg = MUSE_GLIMMER_1_5;
        let global: Vec<usize> = (0..cfg.layers).filter(|&i| cfg.is_global(i)).collect();
        // The model card's 13 global layers, 3, 7, ..., 51 (GETTING_STARTED.md, "Hybrid KV cache").
        assert_eq!(global, (3..52).step_by(4).collect::<Vec<_>>());
        assert!(global.iter().all(|&i| cfg.rope_theta_of(i).is_none()));
        assert_eq!(cfg.rope_theta_of(0), Some(500_000.0));
        assert_eq!(
            cfg.heads * cfg.head_dim,
            4096,
            "q_proj's width is not hidden"
        );
        // `1 / sqrt(hidden / 256)`, as `configuration_muse_glimmer.py` documents it.
        let multiplier = (cfg.hidden as f64 / 256.0).sqrt().recip();
        assert!((cfg.output_multiplier - multiplier).abs() < 1e-15);
    }

    /// The cache a prompt leaves is what feeding its tokens one at a time leaves, with the window
    /// shorter than the prompt: the last token's logits agree to the rounding of sums over other
    /// shapes (measured 1.5e-7 to 2.2e-7 over runs), where a misplaced window, a rotated global
    /// layer or a cache written at the wrong place moves them by tenths.
    #[test]
    fn a_prompt_at_once_leaves_the_cache_its_tokens_one_at_a_time_do() {
        let model = model(&TINY);
        let prompt = [3, 17, 42, 5, 9, 60, 1, 33];
        let at_once = last_logits(&model, &prompt);
        let mut cache = model.cache(prompt.len(), DType::F32, &FlexDevice);
        let mut stepped = Vec::new();
        for &token in &prompt {
            stepped = model
                .forward(ids(&[token]), &mut cache, DType::F32)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
        }
        let worst = largest_difference(&at_once, &stepped);
        eprintln!("largest logit difference: {worst:e}");
        assert!(worst < 1e-4, "{worst}");

        // The control: a token the window has passed still reaches the logits through the global
        // layers, so changing it moves them.
        let mut changed = prompt;
        changed[0] = 4;
        let moved = largest_difference(&last_logits(&model, &changed), &at_once);
        eprintln!("the first token changed: {moved:e}");
        assert!(moved > 1e-2, "{moved}");
    }

    /// One unrotated global layer does not know a position: the last token attends to the set of
    /// tokens before it, so its logits do not change when they are reordered (to summation order,
    /// measured 1.8e-7). (Over several causal layers the order is no longer hidden: an earlier
    /// position's output depends on its own prefix.) Rotating the layer is the control: then the
    /// order moves the logits by tenths.
    #[test]
    fn an_unrotated_global_layer_does_not_see_the_order_of_earlier_tokens() {
        let nope = GlimmerConfig {
            global_every: 1,
            layers: 1,
            ..TINY
        };
        let prompt = [3, 17, 42, 5, 9, 60, 1, 33];
        let reordered = [60, 9, 3, 42, 1, 17, 5, 33];
        let model_nope = model(&nope);
        let worst = largest_difference(
            &last_logits(&model_nope, &prompt),
            &last_logits(&model_nope, &reordered),
        );
        eprintln!("reordered, unrotated: {worst:e}");
        assert!(worst < 1e-4, "{worst}");

        let rotated = model(&GlimmerConfig {
            global_rope_theta: Some(TINY.rope_theta),
            ..nope
        });
        let moved = largest_difference(
            &last_logits(&rotated, &prompt),
            &last_logits(&rotated, &reordered),
        );
        eprintln!("reordered, rotated: {moved:e}");
        assert!(moved > 1e-2, "{moved}");
    }

    /// [`Glimmer::streamed_logits`], given the resident model's layers one at a time, computes the
    /// resident model's logits: the same operations on the same values, so bit for bit at every
    /// position, the last one checked against [`Glimmer::forward`].
    #[test]
    fn streaming_the_layers_computes_the_resident_model() {
        let model = model(&TINY);
        let prompt = [3, 17, 42, 5, 9, 60, 1, 33];
        let streamed = model
            .streamed_logits(&prompt, TINY.layers, DType::F32, &FlexDevice, |i| {
                Ok(model.layers[i].clone())
            })
            .unwrap();
        let [t, vocab] = streamed.dims();
        assert_eq!([t, vocab], [prompt.len(), TINY.vocab]);
        let last = streamed
            .slice([t - 1..t, 0..vocab])
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(last, last_logits(&model, &prompt));
    }
}
