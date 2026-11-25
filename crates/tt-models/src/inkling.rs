//! Inkling 2 Mini's text model (Thinking Machines, `thinkingmachines/Inkling-2-Mini`): a 24-layer
//! **looped mixture-of-experts** decoder. Layers 0-5 run once, layers 6-17 three times with the same
//! weights (each pass its own keys, values and convolution state), layers 18-23 once: 48 **layer
//! visits** a token ([`InklingConfig::visits`]). [`INKLING_2_MINI`] is the checkpoint the gates
//! load; `docs/plans/inkling-2-mini.md` is the plan.
//!
//! The reference is HuggingFace `transformers`' `modeling_inkling2_loop.py` (5.24.1). What it does,
//! which the configuration does not say:
//!
//! * **Attention residuals instead of a residual stream.** Layers come in blocks of six. A
//!   sublayer's input is a softmax mix, with one learned query, over the RMS-normalised **block
//!   states** (the embedding, each finished block's output) and the running sum of the current
//!   block ([`attention_residual`]). At a block's first layer the running sum restarts from the
//!   attention output (no residual add), and the layer's input becomes a block state. The final norm
//!   reads such a mix too (`output_query`).
//! * **Messages between passes.** Passes 2 and 3 restart from layer 5's output and read the previous
//!   pass's last two states (`[h11, h17]`) with four queries a layer (query, key, value and MLP
//!   inputs), mixed in by rank-64 gates: `(1 - tanh(F z)) x + tanh(G z) m`,
//!   `z = D [rms(x); rms(m)]` ([`Gate`]).
//! * **Attention** has no rotary embedding. A learned **relative position bias**: each head's
//!   L2-clipped `d_rel`-wide state of the query's input times a `[d_rel, extent]` bank of profiles,
//!   read at the query-key distance, zero at or past the extent ([`RelativeIndex`]). A per-token
//!   **sink** logit (an extra softmax term with no value), queries L2-clipped after a learned scale,
//!   keys L2-clipped, values RMS-normalised without a scale, and a sigmoid **output gate** of the
//!   query's input. Keys and values pass a **short causal convolution** (kernel 4) after their
//!   projection, `(conv(x) + x) / sqrt(5)`; in the full-attention layers the taps are **dynamic**
//!   (static plus a per-token, per-head projection of the input) and the scale `1 / 3`, and the
//!   queries and position states are log-scaled past position `log_floor - 1`. Sliding layers see
//!   the latest `window` positions, their own included.
//! * **After** the attention and after the MoE, a short convolution over the hidden width,
//!   `(conv(x) + x) / sqrt(5)`.
//! * **The MoE**: top `top_k` of `experts` by `sigmoid(router) + bias`; the weights are the unbiased
//!   scores of those, normalised and scaled by `route_scale`. An expert is
//!   `down(softcap(g, 4) sigmoid(g) softcap(u, 25))`, `softcap(x, c) = c tanh(x / c)`. No shared
//!   expert ([`moe_experts`]).
//! * **The head** is untied and padded: `unpadded_vocab` of its `vocab` rows are read; the logits are
//!   soft-capped at `logit_softcap`.
//!
//! **Experts are not module parameters.** The checkpoint stores them NVFP4 (layers 0-19) and MXFP8
//! (20-23), 98 GB as F32: an [`ExpertBank`] keeps them packed in the memory-mapped file and
//! dequantises an expert, exactly as `transformers` does, when it is needed. On the host the MoE
//! reads the routed experts from the bank (the oracle); on the card a layer's experts are dense
//! matrices stored in a block floating-point format ([`Inkling::with_dense_experts`]), every expert
//! computed and the unrouted ones weighted zero, one arithmetic with the bank's ([`moe_experts`]).
//!
//! Text only: the vision tower (`model.visual.*`) is left in the file.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

use burn::module::{Module, ModuleMapper, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Distribution, Int, Tensor, TensorData};
use rayon::prelude::*;

use crate::generate::{eager, EagerDecoder, Generation};
use crate::llama::{project, repeat_kv, Precision};
use crate::load::{weights_files, LoadError, Loaded};
use crate::quant::{bfp_round_trip, Format};

/// The shape of an Inkling 2 text model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InklingConfig {
    pub hidden: usize,
    pub layers: usize,
    /// Query heads, key/value heads and their width; the sliding and full layers share them.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Positions a sliding layer sees, its own included; also its position bias's extent.
    pub window: usize,
    /// Every `full_every`th layer (`i + 1` a multiple) attends to every position.
    pub full_every: usize,
    /// Each head's position state's width, and the full layers' position bias's extent.
    pub d_rel: usize,
    pub rel_extent: usize,
    /// The full layers' queries and position states are scaled by
    /// `1 + log_alpha ln(max((position + 1) / log_floor, 1))`.
    pub log_floor: usize,
    pub log_alpha: f64,
    /// The largest L2 norm of a query or key head, and of a position state head.
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub conv_kernel: usize,
    /// Layers a block of the attention residuals sums.
    pub block: usize,
    /// Layers `loop_start..loop_end` run `passes` times.
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    pub gate_rank: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_ff: usize,
    pub route_scale: f64,
    pub gate_softcap: f64,
    pub up_softcap: f64,
    pub logit_softcap: f64,
    /// The head's stored rows, and the rows that are tokens.
    pub vocab: usize,
    pub unpadded_vocab: usize,
    pub eps: f64,
}

/// `thinkingmachines/Inkling-2-Mini`'s `text_config`.
pub const INKLING_2_MINI: InklingConfig = InklingConfig {
    hidden: 2304,
    layers: 24,
    heads: 24,
    kv_heads: 8,
    head_dim: 128,
    window: 1024,
    full_every: 6,
    d_rel: 16,
    rel_extent: 1024,
    log_floor: 8192,
    log_alpha: 0.1,
    qk_clip: 22.627416997969522,
    rel_clip: 8.0,
    conv_kernel: 4,
    block: 6,
    loop_start: 6,
    loop_end: 18,
    passes: 3,
    gate_rank: 64,
    experts: 128,
    top_k: 8,
    expert_ff: 1152,
    route_scale: 8.0,
    gate_softcap: 4.0,
    up_softcap: 25.0,
    logit_softcap: 30.0,
    vocab: 201024,
    unpadded_vocab: 200058,
    eps: 1e-6,
};

/// The full structure (two blocks of prelude, the loop of two blocks thrice, a block after) at
/// toy widths, its window and log floor short enough for a short prompt to pass them: a model to test
/// the code with (random weights, [`Inkling::new`]).
pub const TOY: InklingConfig = InklingConfig {
    hidden: 64,
    layers: 24,
    heads: 4,
    kv_heads: 2,
    head_dim: 16,
    window: 8,
    full_every: 6,
    d_rel: 4,
    rel_extent: 8,
    log_floor: 12,
    log_alpha: 0.1,
    qk_clip: 4.0,
    rel_clip: 2.0,
    conv_kernel: 4,
    block: 6,
    loop_start: 6,
    loop_end: 18,
    passes: 3,
    gate_rank: 8,
    experts: 8,
    top_k: 2,
    expert_ff: 32,
    route_scale: 8.0,
    gate_softcap: 4.0,
    up_softcap: 25.0,
    logit_softcap: 30.0,
    vocab: 96,
    unpadded_vocab: 90,
    eps: 1e-6,
};

/// One run of a layer: its weights, which pass of the loop, and the slot of the keys, values and
/// convolution states it owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub layer: usize,
    pub pass: usize,
    pub slot: usize,
}

impl InklingConfig {
    /// The prelude only: the first `layers` layers (at most `loop_start`), then the final mix, norm
    /// and head. A model of the checkpoint's own computation up to there, for gates that cannot hold
    /// the whole model's F32 experts.
    pub fn prelude(self, layers: usize) -> Self {
        assert!(
            (1..=self.loop_start).contains(&layers),
            "a prelude of {layers} layers"
        );
        Self { layers, ..self }
    }

    pub fn is_full(&self, layer: usize) -> bool {
        (layer + 1) % self.full_every == 0
    }

    pub fn is_loop(&self, layer: usize) -> bool {
        self.loop_end <= self.layers && (self.loop_start..self.loop_end).contains(&layer)
    }

    fn loop_len(&self) -> usize {
        if self.loop_end <= self.layers {
            self.loop_end - self.loop_start
        } else {
            0
        }
    }

    /// The layer visits in order, each with the slot of its state: a layer's first (or only) pass
    /// uses slot `layer`, pass `p > 0` of a looped layer slot
    /// `layers + (p - 1) loop_len + (layer - loop_start)` (`transformers`' cache layer).
    pub fn visits(&self) -> Vec<Visit> {
        let mut out = Vec::new();
        let first = self.layers.min(self.loop_start);
        for layer in 0..first {
            out.push(Visit {
                layer,
                pass: 0,
                slot: layer,
            });
        }
        if self.loop_len() > 0 {
            for pass in 0..self.passes {
                for layer in self.loop_start..self.loop_end {
                    let slot = if pass == 0 {
                        layer
                    } else {
                        self.layers + (pass - 1) * self.loop_len() + layer - self.loop_start
                    };
                    out.push(Visit { layer, pass, slot });
                }
            }
            for layer in self.loop_end..self.layers {
                out.push(Visit {
                    layer,
                    pass: 0,
                    slot: layer,
                });
            }
        }
        out
    }

    /// Slots of state: one a visit.
    pub fn slots(&self) -> usize {
        self.layers + (self.passes - 1) * self.loop_len()
    }

    fn check(&self) {
        assert!(self.heads % self.kv_heads == 0, "{self:?}");
        assert!(
            self.conv_kernel >= 1 && self.top_k <= self.experts,
            "{self:?}"
        );
        assert!(
            self.loop_start % self.block == 0 && self.loop_end % self.block == 0,
            "the loop is whole blocks: {self:?}"
        );
        assert!(
            self.layers <= self.loop_start || self.layers >= self.loop_end,
            "a model stops before the loop or contains it: {self:?}"
        );
        assert!(self.loop_start > 0 && self.passes >= 1, "{self:?}");
        assert!(self.unpadded_vocab <= self.vocab, "{self:?}");
    }
}

fn linear<B: Backend>(inp: usize, out: usize, device: &B::Device) -> Linear<B> {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

fn param<B: Backend, const D: usize>(shape: [usize; D], device: &B::Device) -> Param<Tensor<B, D>> {
    Param::from_tensor(Tensor::random(
        shape,
        Distribution::Normal(0.0, 0.2),
        device,
    ))
}

/// `x rsqrt(mean(x^2) + eps)` over the last dimension, in F32 (`Inkling2LoopUnweightedRMSNorm`).
fn rms<B: Backend, const D: usize>(x: Tensor<B, D>, eps: f64) -> Tensor<B, D> {
    let x = x.cast(DType::F32);
    let mean_square = (x.clone() * x.clone()).mean_dim(D - 1);
    x * mean_square.add_scalar(eps).sqrt().recip()
}

/// `x min(threshold / (|x| + 1e-6), 1)`, `|x|` the L2 norm over the last dimension
/// (`Inkling2LoopL2Clip`).
fn l2_clip<B: Backend, const D: usize>(x: Tensor<B, D>, threshold: f64) -> Tensor<B, D> {
    let norm = (x.clone() * x.clone()).sum_dim(D - 1).sqrt();
    x * norm
        .add_scalar(1e-6)
        .recip()
        .mul_scalar(threshold)
        .clamp_max(1.0)
}

/// `c tanh(x / c)`.
fn softcap<B: Backend, const D: usize>(x: Tensor<B, D>, cap: f64) -> Tensor<B, D> {
    x.div_scalar(cap).tanh().mul_scalar(cap)
}

/// An RMSNorm with a scale: `weight rms(x)` in F32 (`Inkling2LoopRMSNorm`).
#[derive(Module, Debug)]
pub struct Norm<B: Backend> {
    weight: Param<Tensor<B, 1>>,
    eps: f64,
}

impl<B: Backend> Norm<B> {
    fn new(width: usize, eps: f64, device: &B::Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::random(
                [width],
                Distribution::Normal(1.0, 0.1),
                device,
            )),
            eps,
        }
    }

    fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let scale = self.weight.val().cast(DType::F32);
        if let Some(y) = burn_tt::rms_norm(&x, &scale, self.eps) {
            return y;
        }
        rms(x, self.eps) * scale.unsqueeze::<D>()
    }
}

/// A learned per-head scale before an L2 clip (`q_l2_clip`, `rel_l2_clip`): `[heads, width]`.
#[derive(Module, Debug)]
pub struct Scale<B: Backend> {
    scale: Param<Tensor<B, 2>>,
}

/// The relative position bias's bank of profiles, `[d_rel, extent]`.
#[derive(Module, Debug)]
pub struct RelProj<B: Backend> {
    proj: Param<Tensor<B, 2>>,
}

/// A depthwise causal convolution's taps, `[channels, 1, kernel]` (PyTorch `Conv1d`).
#[derive(Module, Debug)]
pub struct Conv<B: Backend> {
    weight: Param<Tensor<B, 3>>,
}

/// A key or value convolution: static taps (sliding layers, `weight`), or static taps by lag
/// (`static_w`, `[kernel, channels]`, lag 0 the current token) plus a per-token, per-head projection
/// of the input (`weight_proj`, `[hidden] -> [kv_heads kernel]`) in the full layers.
#[derive(Module, Debug)]
pub struct KvConv<B: Backend> {
    weight: Option<Param<Tensor<B, 3>>>,
    static_w: Option<Param<Tensor<B, 2>>>,
    weight_proj: Option<Linear<B>>,
}

#[derive(Module, Debug)]
pub struct Attention<B: Backend> {
    wq_du: Linear<B>,
    wk_dv: Linear<B>,
    wv_dv: Linear<B>,
    wo_ud: Linear<B>,
    /// The output gate's projection of the query's input.
    gate_attn: Linear<B>,
    /// The position state's projection, `[hidden] -> [heads d_rel]`.
    wr_du: Linear<B>,
    attn_sink_proj: Linear<B>,
    q_l2_clip: Scale<B>,
    rel_l2_clip: Scale<B>,
    rel_logits_proj: RelProj<B>,
    k_sconv: KvConv<B>,
    v_sconv: KvConv<B>,
}

/// A message gate (`controllers.*`): `(1 - tanh(z F)) x + tanh(z G) m`, `z = [rms(x); rms(m)] D`.
#[derive(Module, Debug)]
pub struct Gate<B: Backend> {
    down: Linear<B>,
    forget: Linear<B>,
    gain: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Controllers<B: Backend> {
    attn: Gate<B>,
    k: Gate<B>,
    v: Gate<B>,
    mlp: Gate<B>,
}

/// The MoE's router and, on the card, its experts as three dense matrices
/// ([`Inkling::with_dense_experts`]): `gate` and `up` `[hidden, experts expert_ff]` (expert `e`'s
/// columns `e expert_ff..`), `down` `[experts expert_ff, hidden]`.
#[derive(Module, Debug)]
pub struct Moe<B: Backend> {
    gate: Linear<B>,
    /// The selection bias (`e_score_correction_bias`): it chooses experts, it does not weight them.
    gate_bias: Param<Tensor<B, 1>>,
    dense_gate: Option<Param<Tensor<B, 2>>>,
    dense_up: Option<Param<Tensor<B, 2>>>,
    dense_down: Option<Param<Tensor<B, 2>>>,
}

#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    attn: Attention<B>,
    /// The sliding layers' input norm.
    attn_norm: Option<Norm<B>>,
    /// The full layers' query, key and value input norms.
    q_input_norm: Option<Norm<B>>,
    k_input_norm: Option<Norm<B>>,
    v_input_norm: Option<Norm<B>>,
    mlp_norm: Norm<B>,
    attn_sconv: Conv<B>,
    mlp_sconv: Conv<B>,
    mlp: Moe<B>,
    /// The looped layers' message gates.
    controllers: Option<Controllers<B>>,
    /// The attention input's query (a sliding layer past the first), or the q, k and v inputs'
    /// three (a full layer), `[3, hidden]`.
    attn_query: Option<Param<Tensor<B, 1>>>,
    attn_queries: Option<Param<Tensor<B, 2>>>,
    mlp_query: Param<Tensor<B, 1>>,
}

/// The Inkling 2 text model.
#[derive(Module, Debug)]
pub struct Inkling<B: Backend> {
    embed: Embedding<B>,
    embed_norm: Norm<B>,
    layers: Vec<Layer<B>>,
    norm: Norm<B>,
    unembed: Linear<B>,
    output_query: Param<Tensor<B, 1>>,
    /// Each looped layer's message queries, two rows a layer: `[query, mlp]` and `[key, value]`.
    message_queries: Option<Param<Tensor<B, 2>>>,
    message_kv_queries: Option<Param<Tensor<B, 2>>>,
    #[module(skip)]
    config: InklingConfig,
    /// The experts, where they are not dense matrices on the module.
    #[module(skip)]
    bank: Option<Arc<ExpertBank>>,
}

impl<B: Backend> Layer<B> {
    fn new(cfg: &InklingConfig, index: usize, device: &B::Device) -> Self {
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let full = cfg.is_full(index);
        let kv = cfg.kv_heads * hd;
        let kv_conv = || {
            if full {
                KvConv {
                    weight: None,
                    static_w: Some(param([cfg.conv_kernel, kv], device)),
                    weight_proj: Some(linear(h, cfg.kv_heads * cfg.conv_kernel, device)),
                }
            } else {
                KvConv {
                    weight: Some(param([kv, 1, cfg.conv_kernel], device)),
                    static_w: None,
                    weight_proj: None,
                }
            }
        };
        let extent = if full { cfg.rel_extent } else { cfg.window };
        let gate = || Gate {
            down: linear(2 * h, cfg.gate_rank, device),
            forget: linear(cfg.gate_rank, h, device),
            gain: linear(cfg.gate_rank, h, device),
        };
        let norm = || Norm::new(h, cfg.eps, device);
        Self {
            attn: Attention {
                wq_du: linear(h, cfg.heads * hd, device),
                wk_dv: linear(h, kv, device),
                wv_dv: linear(h, kv, device),
                wo_ud: linear(cfg.heads * hd, h, device),
                gate_attn: linear(h, cfg.heads * hd, device),
                wr_du: linear(h, cfg.heads * cfg.d_rel, device),
                attn_sink_proj: linear(h, cfg.heads, device),
                q_l2_clip: Scale {
                    scale: param([cfg.heads, hd], device),
                },
                rel_l2_clip: Scale {
                    scale: param([cfg.heads, cfg.d_rel], device),
                },
                rel_logits_proj: RelProj {
                    proj: param([cfg.d_rel, extent], device),
                },
                k_sconv: kv_conv(),
                v_sconv: kv_conv(),
            },
            attn_norm: (!full).then(norm),
            q_input_norm: full.then(norm),
            k_input_norm: full.then(norm),
            v_input_norm: full.then(norm),
            mlp_norm: norm(),
            attn_sconv: Conv {
                weight: param([h, 1, cfg.conv_kernel], device),
            },
            mlp_sconv: Conv {
                weight: param([h, 1, cfg.conv_kernel], device),
            },
            mlp: Moe {
                gate: linear(h, cfg.experts, device),
                gate_bias: param([cfg.experts], device),
                dense_gate: None,
                dense_up: None,
                dense_down: None,
            },
            controllers: cfg.is_loop(index).then(|| Controllers {
                attn: gate(),
                k: gate(),
                v: gate(),
                mlp: gate(),
            }),
            attn_query: (index > 0 && !full).then(|| param([h], device)),
            attn_queries: (index > 0 && full).then(|| param([3, h], device)),
            mlp_query: param([h], device),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The experts.

/// One expert's dequantised weights, each `[in, out]` row-major (a product's `B`): `gate` and `up`
/// `[hidden, expert_ff]`, `down` `[expert_ff, hidden]`.
#[derive(Debug)]
pub struct Expert {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// Where a packed expert tensor lies in the file: `[experts, rows, ...]`.
#[derive(Clone, Debug)]
enum Packed {
    /// NVFP4: two E2M1 codes a byte (the even element in the low nibble), an E4M3 scale a 16
    /// values, and a factor an expert, `amax / denominator`.
    Nvfp4 {
        codes: usize,
        scales: usize,
        factor: Vec<f32>,
    },
    /// MXFP8: E4M3 values, an E8M0 scale (`2^(s - 127)`) a 32.
    Mxfp8 { values: usize, scales: usize },
}

#[derive(Clone, Debug)]
struct PackedLayer {
    /// `[experts, 2 expert_ff, hidden]`, the gate and up rows interleaved (`g0, u0, g1, ...`).
    w13: Packed,
    /// `[experts, hidden, expert_ff]`.
    w2: Packed,
}

/// The E2M1 values of the 16 codes.
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// An E4M3 (`float8_e4m3fn`) byte's value: bias 7, no infinities, `S.1111.111` NaN.
fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = (b >> 3) & 0xf;
    let m = (b & 7) as f32;
    if e == 15 && b & 7 == 7 {
        return f32::NAN;
    }
    if e == 0 {
        sign * m / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e as i32 - 7)
    }
}

/// An E8M0 byte's power of two, `2^(s - 127)`, for the exponents a checkpoint's scales use: the
/// subnormal `2^-127` and the NaN 255 are refused rather than guessed.
fn e8m0(s: u8) -> f32 {
    assert!(
        (1..255).contains(&s),
        "an MXFP8 scale of {s}: not a normal power of two"
    );
    f32::from_bits((s as u32) << 23)
}

/// The experts of every layer, packed as the checkpoint stores them in the memory-mapped file,
/// each dequantised when asked for (`transformers`' `Inkling2LoopDequantizeExperts`, value for
/// value), the most recently used kept. With [`ExpertBank::rounded`], each expert is also put through
/// a block floating-point format as the card would hold it ([`bfp_round_trip`]): the host
/// reference of a performance-contract model.
pub struct ExpertBank {
    path: std::path::PathBuf,
    file: memmap2::Mmap,
    layers: Vec<PackedLayer>,
    hidden: usize,
    ff: usize,
    experts: usize,
    format: Option<Format>,
    cache: Mutex<ExpertCache>,
    capacity: usize,
}

impl std::fmt::Debug for ExpertBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertBank")
            .field("layers", &self.layers.len())
            .field("experts", &self.experts)
            .field("format", &self.format)
            .finish()
    }
}

/// Finds the packed experts' tensors in the file, recording what does not match.
struct Lookup<'a> {
    tensors: &'a safetensors::SafeTensors<'a>,
    base: usize,
    problems: Vec<String>,
}

impl Lookup<'_> {
    /// The offset of `name` in the file, if it is a `dtype` tensor of `shape`.
    fn at(&mut self, name: &str, dtype: safetensors::Dtype, shape: &[usize]) -> Option<usize> {
        match self.tensors.tensor(name) {
            Ok(t) if t.dtype() == dtype && t.shape() == shape => {
                Some(t.data().as_ptr() as usize - self.base)
            }
            Ok(t) => {
                self.problems.push(format!(
                    "'{name}' is {:?} {:?}, not {dtype:?} {shape:?}",
                    t.dtype(),
                    t.shape()
                ));
                None
            }
            Err(err) => {
                self.problems.push(format!("'{name}': {err}"));
                None
            }
        }
    }

    /// The F32 values of `name`, a `[len]` tensor.
    fn floats(&mut self, name: &str, len: usize) -> Option<Vec<f32>> {
        self.at(name, safetensors::Dtype::F32, &[len])?;
        let t = self.tensors.tensor(name).ok()?;
        Some(
            t.data()
                .chunks(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        )
    }

    /// Expert tensor `w` of the layer whose names start `prefix`, `[experts, rows, cols]` as values:
    /// NVFP4 (`nv`) or MXFP8.
    fn packed(
        &mut self,
        prefix: &str,
        w: &str,
        nv: bool,
        [e, rows, cols]: [usize; 3],
    ) -> Option<Packed> {
        let name = format!("{prefix}{w}");
        if nv {
            let codes = self.at(&name, safetensors::Dtype::U8, &[e, rows, cols / 2]);
            let scales = self.at(
                &format!("{name}_scale"),
                safetensors::Dtype::F8_E4M3,
                &[e, rows, cols / 16],
            );
            let amax = self.floats(&format!("{name}_amax"), e);
            let denom = self.floats(&format!("{name}_outer_scale_denominator"), 1);
            let denom = denom?[0];
            Some(Packed::Nvfp4 {
                codes: codes?,
                scales: scales?,
                // `amax.float() / denominator.float()`, as the reference divides.
                factor: amax?.iter().map(|a| a / denom).collect(),
            })
        } else {
            let values = self.at(&name, safetensors::Dtype::F8_E4M3, &[e, rows, cols]);
            let scales = self.at(
                &format!("{name}_scale"),
                safetensors::Dtype::U8,
                &[e, rows, cols / 32],
            );
            Some(Packed::Mxfp8 {
                values: values?,
                scales: scales?,
            })
        }
    }
}

/// The bank's dequantised experts and the order they were made in (the oldest evicted first).
type ExpertCache = (
    HashMap<(usize, usize), Arc<Expert>>,
    VecDeque<(usize, usize)>,
);

impl ExpertBank {
    /// The experts of `cfg.layers` layers in the checkpoint at `path`, every shape checked.
    pub fn open(path: &Path, cfg: &InklingConfig) -> Result<Self, LoadError> {
        if !path.exists() {
            return Err(LoadError::NotFetched(path.to_path_buf()));
        }
        let f = std::fs::File::open(path).map_err(|e| LoadError::Store(e.to_string()))?;
        // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
        let file =
            unsafe { memmap2::Mmap::map(&f) }.map_err(|e| LoadError::Store(e.to_string()))?;
        let tensors = safetensors::SafeTensors::deserialize(&file)
            .map_err(|e| LoadError::Store(e.to_string()))?;
        let (e, h, ff) = (cfg.experts, cfg.hidden, cfg.expert_ff);
        let mut find = Lookup {
            tensors: &tensors,
            base: file.as_ptr() as usize,
            problems: Vec::new(),
        };
        let mut layers = Vec::new();
        for layer in 0..cfg.layers {
            let p = format!("model.llm.layers.{layer}.mlp.experts.");
            let nv = tensors.tensor(&format!("{p}w13_weight_amax")).is_ok();
            let w13 = find.packed(&p, "w13_weight", nv, [e, 2 * ff, h]);
            let w2 = find.packed(&p, "w2_weight", nv, [e, h, ff]);
            match (w13, w2) {
                (Some(w13), Some(w2)) => layers.push(PackedLayer { w13, w2 }),
                _ => find
                    .problems
                    .push(format!("layer {layer}'s experts are incomplete")),
            }
        }
        let problems = find.problems;
        if !problems.is_empty() {
            return Err(LoadError::Mismatch(problems));
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            layers,
            hidden: h,
            ff,
            experts: e,
            format: None,
            cache: Mutex::new((HashMap::new(), VecDeque::new())),
            // 128 experts of 32 MB (F32): 4 GB, a token's top 8 at sixteen layers.
            capacity: 128,
        })
    }

    /// The same experts put through `format` (a block floating-point format) as they are read, as
    /// the card holds them: the host reference of a model whose experts the card stores so.
    pub fn rounded(&self, format: Format) -> Self {
        // A second mapping of the same file: each bank owns its map.
        let f = std::fs::File::open(&self.path).expect("the checkpoint");
        // SAFETY: as in `open`.
        let file = unsafe { memmap2::Mmap::map(&f) }.expect("mapping the checkpoint");
        Self {
            path: self.path.clone(),
            file,
            layers: self.layers.clone(),
            hidden: self.hidden,
            ff: self.ff,
            experts: self.experts,
            format: Some(format),
            cache: Mutex::new((HashMap::new(), VecDeque::new())),
            capacity: self.capacity,
        }
    }

    pub fn format(&self) -> Option<Format> {
        self.format
    }

    /// The dequantised rows of `w` (`rows x cols` of expert `expert`), PyTorch's `[out, in]`.
    fn rows(&self, w: &Packed, expert: usize, rows: usize, cols: usize) -> Vec<f32> {
        let bytes = &self.file[..];
        let mut out = vec![0f32; rows * cols];
        match w {
            Packed::Nvfp4 {
                codes,
                scales,
                factor,
            } => {
                let codes = &bytes[codes + expert * rows * cols / 2..][..rows * cols / 2];
                let scales = &bytes[scales + expert * rows * cols / 16..][..rows * cols / 16];
                let factor = factor[expert];
                for (i, (dst, pair)) in out.chunks_mut(2).zip(codes).enumerate() {
                    let scale = e4m3(scales[i * 2 / 16]);
                    dst[0] = (E2M1[(pair & 0xf) as usize] * scale) * factor;
                    dst[1] = (E2M1[(pair >> 4) as usize] * scale) * factor;
                }
            }
            Packed::Mxfp8 { values, scales } => {
                let values = &bytes[values + expert * rows * cols..][..rows * cols];
                let scales = &bytes[scales + expert * rows * cols / 32..][..rows * cols / 32];
                for (i, (dst, &v)) in out.iter_mut().zip(values).enumerate() {
                    *dst = e4m3(v) * e8m0(scales[i / 32]);
                }
            }
        }
        out
    }

    /// Expert `expert` of layer `layer`, dequantised (and rounded, [`Self::rounded`]).
    fn dequantise(&self, layer: usize, expert: usize) -> Expert {
        let (h, ff) = (self.hidden, self.ff);
        let packed = &self.layers[layer];
        // w13: `[2 ff, h]`, gate row `f` at `2 f`, up row `f` at `2 f + 1` (`Interleave(dim=1)`).
        let w13 = self.rows(&packed.w13, expert, 2 * ff, h);
        let w2 = self.rows(&packed.w2, expert, h, ff);
        let mut gate = vec![0f32; h * ff];
        let mut up = vec![0f32; h * ff];
        for f in 0..ff {
            for c in 0..h {
                gate[c * ff + f] = w13[2 * f * h + c];
                up[c * ff + f] = w13[(2 * f + 1) * h + c];
            }
        }
        let mut down = vec![0f32; ff * h];
        for r in 0..h {
            for c in 0..ff {
                down[c * h + r] = w2[r * ff + c];
            }
        }
        if let Some(format) = self.format {
            gate = bfp_round_trip(&gate, ff, format);
            up = bfp_round_trip(&up, ff, format);
            down = bfp_round_trip(&down, h, format);
        }
        Expert { gate, up, down }
    }

    /// Expert `expert` of layer `layer`, from the cache or dequantised.
    pub fn expert(&self, layer: usize, expert: usize) -> Arc<Expert> {
        let key = (layer, expert);
        if let Some(e) = self.cache.lock().unwrap().0.get(&key) {
            return e.clone();
        }
        let made = Arc::new(self.dequantise(layer, expert));
        let mut cache = self.cache.lock().unwrap();
        let (map, order) = &mut *cache;
        if map.insert(key, made.clone()).is_none() {
            order.push_back(key);
        }
        while order.len() > self.capacity {
            if let Some(old) = order.pop_front() {
                map.remove(&old);
            }
        }
        made
    }

    /// Layer `layer`'s experts as the three dense matrices of [`Moe`]: `gate` and `up`
    /// `[hidden, experts ff]` and `down` `[experts ff, hidden]`, row-major.
    pub fn dense(&self, layer: usize) -> [Vec<f32>; 3] {
        let (h, ff, e) = (self.hidden, self.ff, self.experts);
        let experts: Vec<Expert> = (0..e)
            .into_par_iter()
            .map(|x| self.dequantise(layer, x))
            .collect();
        let mut gate = vec![0f32; h * e * ff];
        let mut up = vec![0f32; h * e * ff];
        gate.par_chunks_mut(e * ff)
            .zip(up.par_chunks_mut(e * ff))
            .enumerate()
            .for_each(|(c, (g, u))| {
                for (x, ex) in experts.iter().enumerate() {
                    g[x * ff..][..ff].copy_from_slice(&ex.gate[c * ff..][..ff]);
                    u[x * ff..][..ff].copy_from_slice(&ex.up[c * ff..][..ff]);
                }
            });
        let mut down = Vec::with_capacity(e * ff * h);
        for ex in &experts {
            down.extend_from_slice(&ex.down);
        }
        [gate, up, down]
    }
}

/// The checkpoint: its directory under `vendor/weights/` and its file.
const INKLING_FILES: (&str, &str) = ("inkling-2-mini", "model-00001-of-00001.safetensors");

// ---------------------------------------------------------------------------------------------
// The MoE.

/// The routing weights `[t, experts]` of `x` (`[t, hidden]`): the top `top_k` experts by
/// `sigmoid(router) + bias` carry their unbiased scores, normalised and scaled by `route_scale`;
/// every other expert's weight is zero. The k-th largest is found by a descending sort and every
/// expert at or above it is chosen, which is `torch.topk`'s choice but for exact ties at the k-th.
pub fn route<B: Backend>(cfg: &InklingConfig, moe: &Moe<B>, x: Tensor<B, 2>) -> Tensor<B, 2> {
    let [t, _] = x.dims();
    let logits = project(x.unsqueeze::<3>(), &moe.gate).reshape([t, cfg.experts]);
    let scores = sigmoid(logits.cast(DType::F32));
    let chosen = scores.clone() + moe.gate_bias.val().cast(DType::F32).unsqueeze::<2>();
    let kth = chosen
        .clone()
        .sort_descending(1)
        .narrow(1, cfg.top_k - 1, 1);
    let mask = chosen.greater_equal(kth.expand([t, cfg.experts]));
    let weights = scores.mask_fill(mask.bool_not(), 0.0);
    let sum = weights.clone().sum_dim(1).add_scalar(1e-20);
    (weights / sum).mul_scalar(cfg.route_scale)
}

/// The MoE's output `[t, hidden]` for `x` (`[t, hidden]`, normed) and the routing weights `w`
/// (`[t, experts]`, zero for the unrouted). One arithmetic for both forms of the experts:
/// `sum_e (w_e act_e) @ down_e`, `act_e = softcap(x gate_e, 4) sigmoid(x gate_e) softcap(x up_e, 25)`,
/// the sum the product's over the chosen experts' rows in ascending expert order (a zero-weighted
/// expert adds exact zeros).
///
/// - **Dense** ([`Moe`]'s three matrices, the card): every expert computed, two products of width
///   `experts expert_ff` and one of depth `experts expert_ff`.
/// - **From the bank** (the host): each token's chosen experts' columns and rows gathered on the
///   host, then the same three products at width `top_k expert_ff`. Reads `w` back: for a backend
///   whose tensors are on the host.
pub fn moe_experts<B: Backend>(
    cfg: &InklingConfig,
    moe: &Moe<B>,
    bank: Option<(&ExpertBank, usize)>,
    x: Tensor<B, 2>,
    w: Tensor<B, 2>,
) -> Tensor<B, 2> {
    let [t, h] = x.dims();
    let (e, ff) = (cfg.experts, cfg.expert_ff);
    let act = |g: Tensor<B, 2>, u: Tensor<B, 2>| {
        softcap(g.clone(), cfg.gate_softcap) * sigmoid(g) * softcap(u, cfg.up_softcap)
    };
    let product = |a: Tensor<B, 2>, b: &Param<Tensor<B, 2>>| {
        let weight = b.val();
        let wdt = weight.dtype();
        let a = if a.dtype() == wdt || wdt != DType::BF16 {
            a
        } else {
            a.cast(wdt)
        };
        a.matmul(weight).cast(DType::F32)
    };
    if let (Some(g), Some(u), Some(d)) = (&moe.dense_gate, &moe.dense_up, &moe.dense_down) {
        let a = act(product(x.clone(), g), product(x, u));
        let scaled = a.reshape([t, e, ff]) * w.reshape([t, e, 1]).expand([t, e, ff]);
        return product(scaled.reshape([t, e * ff]), d);
    }
    let (bank, layer) = bank.expect("the experts: dense on the module, or a bank");
    let device = x.device();
    let weights = w.into_data().convert::<f32>().to_vec::<f32>().unwrap();
    let mut rows = Vec::with_capacity(t);
    for i in 0..t {
        let row = x.clone().narrow(0, i, 1);
        let chosen: Vec<usize> = (0..e).filter(|&j| weights[i * e + j] != 0.0).collect();
        let k = chosen.len();
        let mut gate = vec![0f32; h * k * ff];
        let mut up = vec![0f32; h * k * ff];
        let mut down = Vec::with_capacity(k * ff * h);
        let mut scale = Vec::with_capacity(k * ff);
        for (j, &which) in chosen.iter().enumerate() {
            let ex = bank.expert(layer, which);
            for c in 0..h {
                gate[c * k * ff + j * ff..][..ff].copy_from_slice(&ex.gate[c * ff..][..ff]);
                up[c * k * ff + j * ff..][..ff].copy_from_slice(&ex.up[c * ff..][..ff]);
            }
            down.extend_from_slice(&ex.down);
            scale.extend(std::iter::repeat_n(weights[i * e + which], ff));
        }
        let m = |v: Vec<f32>, r: usize, c: usize| {
            Tensor::<B, 2>::from_data(TensorData::new(v, [r, c]), &device)
        };
        let a = act(
            row.clone().matmul(m(gate, h, k * ff)),
            row.matmul(m(up, h, k * ff)),
        );
        let scaled = a * m(scale, 1, k * ff);
        rows.push(scaled.matmul(m(down, k * ff, h)));
    }
    Tensor::cat(rows, 0)
}

// ---------------------------------------------------------------------------------------------
// Attention residuals, messages and convolutions.

/// `transformers`' `Inkling2LoopBlockAttentionResidual`: for each query (`queries`, `[q, hidden]`),
/// the softmax mix (scaled by `hidden^-0.5`) of the RMS-normalised `states` (each `[1, t, hidden]`),
/// as `[1, t, hidden]` each.
pub fn attention_residual<B: Backend>(
    queries: Tensor<B, 2>,
    states: &[Tensor<B, 3>],
    eps: f64,
) -> Vec<Tensor<B, 3>> {
    let [nq, h] = queries.dims();
    let [_, t, _] = states[0].dims();
    let n = states.len();
    let normed: Vec<Tensor<B, 4>> = states
        .iter()
        .map(|s| rms(s.clone(), eps).reshape([1, t, 1, h]))
        .collect();
    let stacked = Tensor::cat(normed, 2); // [1, t, n, h]
    let scores = stacked
        .clone()
        .reshape([t * n, h])
        .matmul(queries.cast(DType::F32).transpose())
        .mul_scalar((h as f64).powf(-0.5))
        .reshape([1, t, n, nq]);
    let weights = burn::tensor::activation::softmax(scores, 2);
    (0..nq)
        .map(|q| {
            let w = weights.clone().narrow(3, q, 1); // [1, t, n, 1]
            (stacked.clone() * w.expand([1, t, n, h]))
                .sum_dim(2)
                .reshape([1, t, h])
        })
        .collect()
}

impl<B: Backend> Gate<B> {
    /// `(1 - tanh(z F)) x + tanh(z G) m`, `z = [rms(x); rms(m)] D`.
    fn forward(&self, x: Tensor<B, 3>, m: Tensor<B, 3>, eps: f64) -> Tensor<B, 3> {
        let z = Tensor::cat(vec![rms(x.clone(), eps), rms(m.clone(), eps)], 2);
        let z = project(z, &self.down);
        let forget = project(z.clone(), &self.forget).tanh();
        let gain = project(z, &self.gain).tanh();
        (forget.neg().add_scalar(1.0)) * x + gain * m
    }
}

/// A depthwise causal convolution of `x` (`[1, t, c]`) after the `kernel - 1` inputs in `state`
/// (`[1, kernel - 1, c]`), whose taps are `taps(j)` (`[1, t or 1, c]`, `j = 0` the oldest input),
/// plus `x`, divided by `scale`; `state` becomes the last `kernel - 1` inputs (or what `carry`
/// selects of `[state, x]`'s rows: a padded chunk's).
fn convolve<B: Backend>(
    x: Tensor<B, 3>,
    state: &mut Tensor<B, 3>,
    kernel: usize,
    taps: impl Fn(usize) -> Tensor<B, 3>,
    scale: f64,
    carry: Option<&Tensor<B, 1, Int>>,
) -> Tensor<B, 3> {
    let [n, t, c] = x.dims();
    let past = kernel - 1;
    let padded = Tensor::cat(vec![state.clone(), x.clone()], 1);
    *state = match carry {
        None => padded.clone().narrow(1, t, past),
        Some(rows) => padded
            .clone()
            .reshape([past + t, c])
            .select(0, rows.clone())
            .reshape([n, past, c]),
    };
    let mut out = padded.clone().narrow(1, 0, t) * taps(0);
    for j in 1..kernel {
        out = out + padded.clone().narrow(1, j, t) * taps(j);
    }
    (out + x).div_scalar(scale)
}

impl<B: Backend> Conv<B> {
    /// `(conv(x) + x) / sqrt(kernel + 1)` (`Inkling2LoopShortConvolution`).
    fn forward(
        &self,
        x: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        carry: Option<&Tensor<B, 1, Int>>,
    ) -> Tensor<B, 3> {
        static_conv(&self.weight, x, state, carry)
    }
}

fn static_conv<B: Backend>(
    weight: &Param<Tensor<B, 3>>,
    x: Tensor<B, 3>,
    state: &mut Tensor<B, 3>,
    carry: Option<&Tensor<B, 1, Int>>,
) -> Tensor<B, 3> {
    let w = weight.val().cast(DType::F32);
    let [c, _, kernel] = w.dims();
    let rows = w.reshape([c, kernel]).transpose(); // [kernel, c]: row j the tap of input j
    convolve(
        x.cast(DType::F32),
        state,
        kernel,
        |j| rows.clone().narrow(0, j, 1).reshape([1, 1, c]),
        ((kernel + 1) as f64).sqrt(),
        carry,
    )
}

impl<B: Backend> KvConv<B> {
    /// The key or value convolution of `x` (the projection, `[1, t, kv]`), with `input` (the
    /// projection's input) for the dynamic taps.
    fn forward(
        &self,
        cfg: &InklingConfig,
        x: Tensor<B, 3>,
        input: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        carry: Option<&Tensor<B, 1, Int>>,
    ) -> Tensor<B, 3> {
        if let Some(weight) = &self.weight {
            return static_conv(weight, x, state, carry);
        }
        let (static_w, proj) = (
            self.static_w.as_ref().expect("static taps"),
            self.weight_proj.as_ref().expect("dynamic taps"),
        );
        let [_, t, c] = x.dims();
        let (kh, k) = (cfg.kv_heads, cfg.conv_kernel);
        let per_head = c / kh;
        // `dynamic[t, head, lag]`, lag 0 the current token.
        let dynamic = project(input, proj).cast(DType::F32).reshape([1, t, kh, k]);
        let statics = static_w.val().cast(DType::F32); // [kernel, c], row `lag`
        convolve(
            x.cast(DType::F32),
            state,
            k,
            |j| {
                // Input `j` of the window is `kernel - 1 - j` tokens back.
                let lag = k - 1 - j;
                let d = dynamic
                    .clone()
                    .narrow(3, lag, 1)
                    .expand([1, t, kh, per_head])
                    .reshape([1, t, c]);
                d + statics.clone().narrow(0, lag, 1).reshape([1, 1, c])
            },
            ((2 * k + 1) as f64).sqrt(),
            carry,
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Attention.

/// What every attention of one pass shares, made once from its tokens' positions.
pub struct RelativeIndex<B: Backend> {
    /// Rows of the per-pass `[t extent, heads]` table each `(query, key)` reads: the query's row
    /// times `extent`, plus the distance clamped into `0..extent`.
    index: Tensor<B, 1, Int>,
    /// `(query, key)` pairs at or past the extent, whose bias is zero: `[1, 1, t, len]`.
    far: Tensor<B, 4, Bool>,
    /// Keys a full layer's query must not see (later positions), and a sliding layer's (later, or
    /// `window` or more back): `[1, 1, t, len]`.
    full_mask: Tensor<B, 4, Bool>,
    sliding_mask: Tensor<B, 4, Bool>,
    /// The full layers' log scale of each query, `[1, t, 1, 1]`; `None` where every position is
    /// below the floor (the scale is exactly 1).
    tau: Option<Tensor<B, 4>>,
    len: usize,
}

impl<B: Backend> RelativeIndex<B> {
    /// For queries at `positions` (`[t]`) over the first `len` positions; `below_floor` when every
    /// position is known to be below `log_floor - 1`.
    pub fn new(
        cfg: &InklingConfig,
        positions: Tensor<B, 1, Int>,
        len: usize,
        below_floor: bool,
    ) -> Self {
        let [t] = positions.dims();
        let device = positions.device();
        assert_eq!(
            cfg.window, cfg.rel_extent,
            "one position table extent for both kinds of layer"
        );
        let extent = cfg.rel_extent as i64;
        let keys = Tensor::<B, 1, Int>::arange(0..len as i64, &device);
        let d = positions.clone().reshape([t, 1]).expand([t, len])
            - keys.reshape([1, len]).expand([t, len]);
        let later = d.clone().lower_elem(0);
        let far = d.clone().greater_equal_elem(extent);
        let sliding_mask = later
            .clone()
            .bool_or(d.clone().greater_equal_elem(cfg.window as i64));
        let rows = Tensor::<B, 1, Int>::arange(0..t as i64, &device)
            .mul_scalar(extent)
            .reshape([t, 1])
            .expand([t, len]);
        let index = (d.clamp(0, extent - 1) + rows).reshape([t * len]);
        let tau = (!below_floor).then(|| {
            let p = positions
                .float()
                .add_scalar(1.0)
                .div_scalar(cfg.log_floor as f64);
            p.clamp_min(1.0)
                .log()
                .mul_scalar(cfg.log_alpha)
                .add_scalar(1.0)
                .reshape([1, t, 1, 1])
        });
        Self {
            index,
            far: far.reshape([1, 1, t, len]),
            full_mask: later.reshape([1, 1, t, len]),
            sliding_mask: sliding_mask.reshape([1, 1, t, len]),
            tau,
            len,
        }
    }
}

/// The attention's keys and values: what is attended, given this pass's new ones.
pub trait KvSlot<B: Backend> {
    /// Store `k` and `v` (`[1, kv_heads, t, head_dim]`) and return every attended position's,
    /// `[1, kv_heads, len, head_dim]`.
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>);
}

impl<B: Backend> Attention<B> {
    /// The attention of a layer: queries, gate, sink and position bias from `q_in`, keys from
    /// `k_in`, values from `v_in` (each `[1, t, hidden]`, normed).
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        cfg: &InklingConfig,
        full: bool,
        q_in: Tensor<B, 3>,
        k_in: Tensor<B, 3>,
        v_in: Tensor<B, 3>,
        kv: &mut dyn KvSlot<B>,
        conv: [&mut Tensor<B, 3>; 2],
        carry: Option<&Tensor<B, 1, Int>>,
        at: &RelativeIndex<B>,
    ) -> Tensor<B, 3> {
        let [_, t, _] = q_in.dims();
        let (hs, kvh, hd, dr) = (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.d_rel);
        let [k_state, v_state] = conv;
        let log_scaled = |x: Tensor<B, 4>| match (&at.tau, full) {
            (Some(tau), true) => {
                let [a, b, c, d] = x.dims();
                x * tau.clone().expand([a, b, c, d])
            }
            _ => x,
        };
        // Queries: `[1, heads, t, hd]`, clipped after their learned scale.
        let q = project(q_in.clone(), &self.wq_du)
            .cast(DType::F32)
            .reshape([1, t, hs, hd]);
        let q = l2_clip(
            q * self
                .q_l2_clip
                .scale
                .val()
                .cast(DType::F32)
                .reshape([1, 1, hs, hd]),
            cfg.qk_clip,
        );
        let q = log_scaled(q).swap_dims(1, 2);
        // Keys and values: projected, convolved, then clipped (keys) or normed (values).
        let kp = project(k_in.clone(), &self.wk_dv);
        let k = self.k_sconv.forward(cfg, kp, k_in, k_state, carry);
        let k = l2_clip(k.reshape([1, t, kvh, hd]), cfg.qk_clip).swap_dims(1, 2);
        let vp = project(v_in.clone(), &self.wv_dv);
        let v = self.v_sconv.forward(cfg, vp, v_in, v_state, carry);
        let v = rms(v.reshape([1, t, kvh, hd]), cfg.eps).swap_dims(1, 2);
        let (k, v) = kv.store(k, v);
        let len = at.len;
        // The position bias: each head's state times the profiles, read at each pair's distance.
        let rs = project(q_in.clone(), &self.wr_du)
            .cast(DType::F32)
            .reshape([1, t, hs, dr]);
        let rs = l2_clip(
            rs * self
                .rel_l2_clip
                .scale
                .val()
                .cast(DType::F32)
                .reshape([1, 1, hs, dr]),
            cfg.rel_clip,
        );
        let rs = log_scaled(rs).reshape([t * hs, dr]);
        let proj = self.rel_logits_proj.proj.val().cast(DType::F32);
        let extent = proj.dims()[1];
        // `[t, heads, extent]` -> rows `(query, distance)`, a column a head.
        let table = rs
            .matmul(proj)
            .reshape([t, hs, extent])
            .swap_dims(1, 2)
            .reshape([t * extent, hs]);
        let bias = table
            .select(0, at.index.clone())
            .reshape([1, t, len, hs])
            .permute([0, 3, 1, 2])
            .mask_fill(at.far.clone().expand([1, hs, t, len]), 0.0);
        let sink = project(q_in.clone(), &self.attn_sink_proj)
            .cast(DType::F32)
            .reshape([1, t, hs])
            .swap_dims(1, 2)
            .reshape([1, hs, t, 1]);
        let groups = hs / kvh;
        let k = repeat_kv(k.cast(DType::F32), groups);
        let v = repeat_kv(v.cast(DType::F32), groups);
        let mask = if full {
            &at.full_mask
        } else {
            &at.sliding_mask
        };
        let scores = q
            .matmul(k.swap_dims(2, 3))
            .mul_scalar((hd as f64).powf(-0.5))
            + bias;
        let scores = scores.mask_fill(mask.clone().expand([1, hs, t, len]), f32::NEG_INFINITY);
        // The softmax over the scores and the sink, the sink's column dropped.
        let top = scores.clone().max_dim(3).max_pair(sink.clone());
        let e = (scores - top.clone().expand([1, hs, t, len])).exp();
        let denom = e.clone().sum_dim(3) + (sink - top).exp();
        let probs = e / denom.expand([1, hs, t, len]);
        let o = probs.matmul(v).swap_dims(1, 2).reshape([1, t, hs * hd]);
        let gate = sigmoid(project(q_in, &self.gate_attn).cast(DType::F32));
        project(o * gate, &self.wo_ud).cast(DType::F32)
    }
}

/// One visit's state: its keys and values (as its [`KvSlot`] keeps them) and four convolution
/// states (key, value, after the attention, after the MoE), `[1, kernel - 1, channels]`.
pub struct Convs<B: Backend> {
    pub k: Tensor<B, 3>,
    pub v: Tensor<B, 3>,
    pub attn: Tensor<B, 3>,
    pub mlp: Tensor<B, 3>,
}

impl<B: Backend> Convs<B> {
    fn zeros(cfg: &InklingConfig, device: &B::Device) -> Self {
        let past = cfg.conv_kernel - 1;
        let kv = cfg.kv_heads * cfg.head_dim;
        let z = |c: usize| Tensor::zeros([1, past, c], (device, DType::F32));
        Self {
            k: z(kv),
            v: z(kv),
            attn: z(cfg.hidden),
            mlp: z(cfg.hidden),
        }
    }
}

impl<B: Backend> Inkling<B> {
    /// One layer visit: `x` the running state (`[1, t, hidden]`), `blocks` the finished block
    /// states, `messages` the previous pass's four (query, key, value, MLP) in passes after the
    /// first. Returns the layer's output.
    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self,
        layer: usize,
        x: Tensor<B, 3>,
        blocks: &[Tensor<B, 3>],
        messages: Option<&[Tensor<B, 3>; 4]>,
        kv: &mut dyn KvSlot<B>,
        convs: &mut Convs<B>,
        carry: Option<&Tensor<B, 1, Int>>,
        at: &RelativeIndex<B>,
    ) -> Tensor<B, 3> {
        let cfg = &self.config;
        let l = &self.layers[layer];
        let full = cfg.is_full(layer);
        let eps = cfg.eps;
        let with = |more: &Tensor<B, 3>| {
            let mut s = blocks.to_vec();
            s.push(more.clone());
            s
        };
        let block_residual = x.clone();
        let gates = l.controllers.as_ref().filter(|_| messages.is_some());
        let (q_in, k_in, v_in) = if full {
            let (q, k, v) = match &l.attn_queries {
                None => (x.clone(), x.clone(), x.clone()),
                Some(queries) => {
                    let mut out = attention_residual(queries.val(), &with(&x), eps).into_iter();
                    let q = out.next().unwrap();
                    let k = out.next().unwrap();
                    (q, k, out.next().unwrap())
                }
            };
            let (q, k, v) = match (gates, messages) {
                (Some(g), Some(m)) => (
                    g.attn.forward(q, m[0].clone(), eps),
                    g.k.forward(k, m[1].clone(), eps),
                    g.v.forward(v, m[2].clone(), eps),
                ),
                _ => (q, k, v),
            };
            (
                l.q_input_norm.as_ref().unwrap().forward(q),
                l.k_input_norm.as_ref().unwrap().forward(k),
                l.v_input_norm.as_ref().unwrap().forward(v),
            )
        } else {
            let h = match &l.attn_query {
                None => x.clone(),
                Some(query) => {
                    attention_residual(query.val().unsqueeze::<2>(), &with(&x), eps).remove(0)
                }
            };
            let norm = l.attn_norm.as_ref().unwrap();
            match (gates, messages) {
                (Some(g), Some(m)) => (
                    norm.forward(g.attn.forward(h.clone(), m[0].clone(), eps)),
                    norm.forward(g.k.forward(h.clone(), m[1].clone(), eps)),
                    norm.forward(g.v.forward(h, m[2].clone(), eps)),
                ),
                _ => {
                    let h = norm.forward(h);
                    (h.clone(), h.clone(), h)
                }
            }
        };
        let a = l.attn.forward(
            cfg,
            full,
            q_in,
            k_in,
            v_in,
            kv,
            [&mut convs.k, &mut convs.v],
            carry,
            at,
        );
        let a = l.attn_sconv.forward(a, &mut convs.attn, carry);
        let boundary = layer % cfg.block == 0;
        let (states, residual) = if boundary {
            (with(&block_residual), a)
        } else {
            (blocks.to_vec(), block_residual.cast(DType::F32) + a)
        };
        let mut states = states;
        states.push(residual.clone());
        let m_in = attention_residual(l.mlp_query.val().unsqueeze::<2>(), &states, eps).remove(0);
        let m_in = match (gates, messages) {
            (Some(g), Some(m)) => g.mlp.forward(m_in, m[3].clone(), eps),
            _ => m_in,
        };
        let m_in = l.mlp_norm.forward(m_in);
        let [_, t, h] = m_in.dims();
        let flat = m_in.reshape([t, h]);
        let w = route(cfg, &l.mlp, flat.clone());
        let bank = self.bank.as_deref().map(|b| (b, layer));
        let y = moe_experts(cfg, &l.mlp, bank, flat, w).reshape([1, t, h]);
        let y = l.mlp_sconv.forward(y, &mut convs.mlp, carry);
        residual + y
    }

    /// Every visit of `x` (embedded, `[1, t, hidden]`), each with its slot's keys, values and
    /// convolution states, then the final mix and norm: `[1, t, hidden]`.
    fn decode(
        &self,
        x: Tensor<B, 3>,
        kv: &mut [Box<dyn KvSlot<B> + '_>],
        convs: &mut [Convs<B>],
        carry: Option<&Tensor<B, 1, Int>>,
        at: &RelativeIndex<B>,
    ) -> Tensor<B, 3> {
        let cfg = &self.config;
        let eps = cfg.eps;
        let mut h = x;
        let mut blocks: Vec<Tensor<B, 3>> = Vec::new();
        let mut pre: Option<(Tensor<B, 3>, Vec<Tensor<B, 3>>)> = None;
        let mut messages_from: Option<Vec<Tensor<B, 3>>> = None;
        let pre_blocks = cfg.loop_start / cfg.block;
        for visit in cfg.visits() {
            let Visit { layer, pass, slot } = visit;
            if layer == cfg.loop_start && cfg.is_loop(layer) {
                if pass == 0 {
                    pre = Some((h.clone(), blocks.clone()));
                } else {
                    // The previous pass's block states past its first (`transformers` skips the one
                    // the pass appended at its first layer) and its output; restart from the
                    // prelude's state.
                    let mut from = blocks[pre_blocks + 1..].to_vec();
                    from.push(h.clone());
                    messages_from = Some(from);
                    let (ph, pb) = pre.clone().expect("the prelude's state");
                    h = ph;
                    blocks = pb;
                }
            }
            let messages = match (&messages_from, pass > 0) {
                (Some(from), true) => {
                    let i = layer - cfg.loop_start;
                    let rows = |q: &Option<Param<Tensor<B, 2>>>, r: usize| {
                        q.as_ref()
                            .expect("message queries")
                            .val()
                            .narrow(0, 2 * i + r, 1)
                    };
                    let queries = Tensor::cat(
                        vec![
                            rows(&self.message_queries, 0),
                            rows(&self.message_kv_queries, 0),
                            rows(&self.message_kv_queries, 1),
                            rows(&self.message_queries, 1),
                        ],
                        0,
                    );
                    let m = attention_residual(queries, from, eps);
                    Some([m[0].clone(), m[1].clone(), m[2].clone(), m[3].clone()])
                }
                _ => None,
            };
            let out = self.visit(
                layer,
                h.clone(),
                &blocks,
                messages.as_ref(),
                kv[slot].as_mut(),
                &mut convs[slot],
                carry,
                at,
            );
            if layer % cfg.block == 0 {
                blocks.push(h);
            }
            h = out;
        }
        let mut states = blocks;
        states.push(h);
        let mixed =
            attention_residual(self.output_query.val().unsqueeze::<2>(), &states, eps).remove(0);
        self.norm.forward(mixed)
    }

    /// The logits `[1, unpadded_vocab]` of a normed row `[1, hidden]`, soft-capped.
    fn head(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        let cfg = &self.config;
        let weight = self.unembed.weight.val();
        let last = if weight.dtype() == DType::BF16 {
            last.cast(DType::BF16)
        } else {
            last
        };
        let logits = last.matmul(weight).cast(DType::F32);
        let logits = if logits.dims()[1] > cfg.unpadded_vocab {
            logits.narrow(1, 0, cfg.unpadded_vocab)
        } else {
            logits
        };
        softcap(logits, cfg.logit_softcap)
    }

    /// The normed embedding rows of `tokens` (`[1, t]`), F32.
    pub fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.embed_norm
            .forward(self.embed.forward(tokens).cast(DType::F32))
    }
}

// ---------------------------------------------------------------------------------------------
// Construction and loading.

/// Widens every float parameter to F32.
struct ToF32;

impl<B: Backend> ModuleMapper<B> for ToF32 {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|t| t.cast(DType::F32))
    }
}

impl<B: Backend> Inkling<B> {
    /// The architecture `config` describes, with random weights and random dense experts (a model to
    /// test the code on, not to run).
    pub fn new(config: &InklingConfig, device: &B::Device) -> Self {
        let mut model = Self::skeleton(config, device);
        let (h, e, ff) = (config.hidden, config.experts, config.expert_ff);
        for l in &mut model.layers {
            l.mlp.dense_gate = Some(param([h, e * ff], device));
            l.mlp.dense_up = Some(param([h, e * ff], device));
            l.mlp.dense_down = Some(Param::from_tensor(Tensor::random(
                [e * ff, h],
                Distribution::Normal(0.0, 0.05),
                device,
            )));
        }
        model
    }

    /// The architecture without its experts (a pretrained model's bank holds them).
    fn skeleton(config: &InklingConfig, device: &B::Device) -> Self {
        config.check();
        let looped = config.loop_len() > 0;
        Self {
            embed: EmbeddingConfig::new(config.vocab, config.hidden).init(device),
            embed_norm: Norm::new(config.hidden, config.eps, device),
            layers: (0..config.layers)
                .map(|i| Layer::new(config, i, device))
                .collect(),
            norm: Norm::new(config.hidden, config.eps, device),
            unembed: linear(config.hidden, config.vocab, device),
            output_query: param([config.hidden], device),
            message_queries: looped.then(|| param([2 * config.loop_len(), config.hidden], device)),
            message_kv_queries: looped
                .then(|| param([2 * config.loop_len(), config.hidden], device)),
            config: *config,
            bank: None,
        }
    }

    pub fn config(&self) -> &InklingConfig {
        &self.config
    }

    pub fn device(&self) -> B::Device {
        self.embed.weight.val().device()
    }

    /// The pretrained checkpoint (`cargo xtask fetch-weights --model inkling-2-mini`) with the shape
    /// `config` gives (the whole model, or a [`InklingConfig::prelude`]), in F32, its experts in an
    /// [`ExpertBank`]. Every tensor of the file is consumed but the vision tower's and the experts'
    /// (the bank reads those), and those of layers a prelude drops.
    pub fn pretrained(
        config: &InklingConfig,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let path = weights_files(INKLING_FILES.0, &[INKLING_FILES.1]);
        let bank = ExpertBank::open(&path[0], config)?;
        let model = Self::skeleton(config, device);
        let (model, loaded) = load_checkpoint(model, &path[0], config)?;
        let mut model = model.map(&mut ToF32);
        model.bank = Some(Arc::new(bank));
        Ok((model, loaded))
    }

    /// The same model on another backend's `device`: every parameter's values copied (in the
    /// module's visiting order), the bank shared. For a gate that runs one random model on two
    /// backends.
    pub fn copied_to<B2: Backend>(&self, device: &B2::Device) -> Inkling<B2> {
        use burn::module::ModuleVisitor;
        struct Collect(Vec<TensorData>);
        impl<B: Backend> ModuleVisitor<B> for Collect {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                self.0.push(param.val().into_data());
            }
        }
        struct Fill(std::vec::IntoIter<TensorData>);
        impl<B: Backend> ModuleMapper<B> for Fill {
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<B, D>>,
            ) -> Param<Tensor<B, D>> {
                let data = self.0.next().expect("as many parameters");
                param.map(|t| {
                    assert_eq!(t.dims().to_vec(), data.shape.to_vec(), "the same shapes");
                    Tensor::from_data(data, &t.device())
                })
            }
        }
        let mut collect = Collect(Vec::new());
        Module::visit(self, &mut collect);
        let dense = self.layers.iter().any(|l| l.mlp.dense_gate.is_some());
        let target = if dense {
            Inkling::<B2>::new(&self.config, device)
        } else {
            Inkling::<B2>::skeleton(&self.config, device)
        };
        let mut fill = Fill(collect.0.into_iter());
        let mut out = target.map(&mut fill);
        assert!(fill.0.next().is_none(), "as many parameters");
        out.bank = self.bank.clone();
        out
    }

    /// The experts' bank, where the module does not hold them dense.
    pub fn bank(&self) -> Option<&Arc<ExpertBank>> {
        self.bank.as_ref()
    }

    /// The same model reading its experts from `bank` (a [`ExpertBank::rounded`] one, say).
    pub fn with_bank(mut self, bank: Arc<ExpertBank>) -> Self {
        self.bank = Some(bank);
        self
    }
}

impl<B: burn_tt::storage::StorageBackend> Inkling<B> {
    /// Every layer's experts made dense matrices on the module from the bank, stored in `format`
    /// (F32, or a block floating-point format the card's products read where it lies): what the
    /// card computes the MoE with. A layer's three F32 matrices pass through the host one at a time.
    pub fn with_dense_experts(mut self, format: Format) -> Self {
        use burn_tt::storage::TensorStorageExt;
        let bank = self.bank.clone().expect("a bank to read the experts from");
        let device = self.device();
        let (h, e, ff) = (
            self.config.hidden,
            self.config.experts,
            self.config.expert_ff,
        );
        for (i, l) in self.layers.iter_mut().enumerate() {
            let [gate, up, down] = bank.dense(i);
            let store = |v: Vec<f32>, r: usize, c: usize| {
                let t = Tensor::<B, 2>::from_data(TensorData::new(v, [r, c]), &device);
                let t = if format == Format::F32 {
                    t
                } else {
                    t.with_storage(format.storage())
                };
                Some(Param::from_tensor(t))
            };
            l.mlp.dense_gate = store(gate, h, e * ff);
            l.mlp.dense_up = store(up, h, e * ff);
            l.mlp.dense_down = store(down, e * ff, h);
        }
        self.bank = None;
        self
    }
}

/// The checkpoint's name of a parameter at `path` (the module's), and whether the file holds it
/// transposed (a PyTorch `Linear`'s `[out, in]`).
fn checkpoint_name(path: &[String], containers: &[String]) -> (String, bool) {
    let joined = path.join(".");
    let linear = containers.last().is_some_and(|c| c.ends_with("Linear"));
    let field = |i: usize| path.get(i).map(String::as_str);
    let name = match (field(0), field(2)) {
        (Some("layers"), Some("attn_query" | "attn_queries")) => {
            let layer: usize = path[1].parse().expect("a layer index");
            format!("attn_res.attn_queries.{}", layer - 1)
        }
        (Some("layers"), Some("mlp_query")) => format!("attn_res.mlp_queries.{}", path[1]),
        (Some("layers"), Some("mlp")) if field(3) == Some("gate_bias") => {
            format!("layers.{}.mlp.gate.bias", path[1])
        }
        (Some("layers"), Some("controllers")) => {
            // `controllers.attn.down.weight` is the file's `controllers.attn.down_weight`.
            format!(
                "layers.{}.controllers.{}.{}_weight",
                path[1], path[3], path[4]
            )
        }
        (Some("layers"), Some("attn"))
            if field(4) == Some("weight_proj") && field(5) == Some("weight") =>
        {
            format!("layers.{}.attn.{}.weight_proj", path[1], path[3])
        }
        (Some("output_query"), _) => "attn_res.output_query".into(),
        (Some("message_queries"), _) => "middle_cycle_cross_pass_queries".into(),
        (Some("message_kv_queries"), _) => "middle_cycle_cross_pass_kv_queries".into(),
        _ => joined,
    };
    (format!("model.llm.{name}"), linear)
}

/// Fills a module's float parameters from the mapped checkpoint by [`checkpoint_name`], each in the
/// file's values (BF16 or F32, read as F32), refusing a missing tensor or a shape mismatch.
struct FromCheckpoint<'a> {
    tensors: &'a safetensors::SafeTensors<'a>,
    path: Vec<String>,
    containers: Vec<String>,
    consumed: Vec<String>,
    problems: Vec<String>,
}

impl<B: Backend> ModuleMapper<B> for FromCheckpoint<'_> {
    fn enter_module(&mut self, name: &str, container: &str) {
        self.path.push(name.to_string());
        self.containers.push(container.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
        self.containers.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        // The container a field is entered with is the struct that holds it: a `Linear`'s
        // `weight` is entered with `Struct:Linear`.
        let (name, transposed) = checkpoint_name(&self.path, &self.containers);
        let view = match self.tensors.tensor(&name) {
            Ok(v) => v,
            Err(_) => {
                self.problems.push(format!(
                    "'{}' ({name}) is not in the file",
                    self.path.join(".")
                ));
                return param;
            }
        };
        let values: Vec<f32> = match view.dtype() {
            safetensors::Dtype::BF16 => view
                .data()
                .chunks(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect(),
            safetensors::Dtype::F32 => view
                .data()
                .chunks(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            other => {
                self.problems.push(format!("'{name}' is {other:?}"));
                return param;
            }
        };
        let mut shape = view.shape().to_vec();
        let values = if transposed && shape.len() == 2 {
            let (r, c) = (shape[0], shape[1]);
            let mut t = vec![0f32; r * c];
            for i in 0..r {
                for j in 0..c {
                    t[j * r + i] = values[i * c + j];
                }
            }
            shape = vec![c, r];
            t
        } else {
            values
        };
        let want = param.val().dims().to_vec();
        if shape != want {
            self.problems
                .push(format!("'{name}' is {shape:?}, the module's {want:?}"));
            return param;
        }
        self.consumed.push(name);
        param.map(|t| {
            let device = t.device();
            Tensor::from_data(TensorData::new(values, want), &device)
        })
    }
}

/// `model` with every float parameter read from the checkpoint at `path` (F32 values), strictly: a
/// parameter the file lacks, a shape that differs, or a tensor of the file nothing reads is an
/// error, but for the experts (an [`ExpertBank`] reads them), the vision tower and the layers a
/// prelude drops.
fn load_checkpoint<B: Backend>(
    model: Inkling<B>,
    path: &Path,
    cfg: &InklingConfig,
) -> Result<(Inkling<B>, Loaded), LoadError> {
    let f = std::fs::File::open(path).map_err(|e| LoadError::Store(e.to_string()))?;
    // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
    let file = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| LoadError::Store(e.to_string()))?;
    let tensors = safetensors::SafeTensors::deserialize(&file)
        .map_err(|e| LoadError::Store(e.to_string()))?;
    let mut mapper = FromCheckpoint {
        tensors: &tensors,
        path: Vec::new(),
        containers: Vec::new(),
        consumed: Vec::new(),
        problems: Vec::new(),
    };
    let model = model.map(&mut mapper);
    let consumed: std::collections::HashSet<&str> =
        mapper.consumed.iter().map(String::as_str).collect();
    let mut problems = mapper.problems.clone();
    let layer_of = |name: &str, prefix: &str| {
        name.strip_prefix(prefix)
            .and_then(|rest| rest.split('.').next())
            .and_then(|i| i.parse::<usize>().ok())
    };
    let looped = cfg.loop_len() > 0;
    let dropped = |name: &str| {
        layer_of(name, "model.llm.layers.").is_some_and(|i| i >= cfg.layers)
            || layer_of(name, "model.llm.attn_res.attn_queries.")
                .is_some_and(|i| i + 1 >= cfg.layers)
            || layer_of(name, "model.llm.attn_res.mlp_queries.").is_some_and(|i| i >= cfg.layers)
            || (!looped && name.starts_with("model.llm.middle_cycle_cross_pass_"))
    };
    let mut ignored = Vec::new();
    for name in tensors.names() {
        if consumed.contains(name) {
            continue;
        }
        if name.starts_with("model.visual.") || name.contains(".mlp.experts.") || dropped(name) {
            ignored.push(name.to_string());
        } else {
            problems.push(format!(
                "'{name}' is in the file and the model has no such parameter"
            ));
        }
    }
    if problems.is_empty() {
        Ok((
            model,
            Loaded {
                applied: consumed.len(),
                ignored,
            },
        ))
    } else {
        Err(LoadError::Mismatch(problems))
    }
}

// ---------------------------------------------------------------------------------------------
// Eager decoding: a state that grows.

/// A visit's keys and values, grown by concatenation.
struct Grown<B: Backend> {
    k: Option<Tensor<B, 4>>,
    v: Option<Tensor<B, 4>>,
}

impl<B: Backend> KvSlot<B> for Grown<B> {
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let grow = |old: &Option<Tensor<B, 4>>, new: Tensor<B, 4>| match old {
            None => new,
            Some(old) => Tensor::cat(vec![old.clone(), new], 2),
        };
        let k = grow(&self.k, k);
        let v = grow(&self.v, v);
        self.k = Some(k.clone());
        self.v = Some(v.clone());
        (k, v)
    }
}

/// The state of one sequence for eager decoding: each slot's keys, values and convolution states.
pub struct State<B: Backend> {
    kv: Vec<Grown<B>>,
    convs: Vec<Convs<B>>,
    len: usize,
}

impl<B: Backend> State<B> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<B: Backend> Inkling<B> {
    pub fn state(&self, device: &B::Device) -> State<B> {
        let n = self.config.slots();
        State {
            kv: (0..n).map(|_| Grown { k: None, v: None }).collect(),
            convs: (0..n).map(|_| Convs::zeros(&self.config, device)).collect(),
            len: 0,
        }
    }

    /// The final hidden states `[1, t, hidden]` of `tokens` (`[1, t]`), appended to `state`.
    pub fn hidden(&self, tokens: Tensor<B, 2, Int>, state: &mut State<B>) -> Tensor<B, 3> {
        let [_, t] = tokens.dims();
        let device = tokens.device();
        let start = state.len;
        let len = start + t;
        let positions = Tensor::<B, 1, Int>::arange(start as i64..len as i64, &device);
        let at = RelativeIndex::new(&self.config, positions, len, len <= self.config.log_floor);
        let x = self.embed(tokens);
        let mut kv: Vec<Box<dyn KvSlot<B> + '_>> = state
            .kv
            .iter_mut()
            .map(|g| Box::new(GrownRef(g)) as Box<dyn KvSlot<B> + '_>)
            .collect();
        let out = self.decode(x, &mut kv, &mut state.convs, None, &at);
        state.len = len;
        out
    }

    /// The logits `[1, unpadded_vocab]` after the last of `tokens` (`[1, t]`), appended to `state`.
    pub fn forward(&self, tokens: Tensor<B, 2, Int>, state: &mut State<B>) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let h = self.config.hidden;
        let x = self.hidden(tokens, state);
        self.head(x.narrow(1, t - 1, 1).reshape([1, h]))
    }
}

/// A borrowed [`Grown`].
struct GrownRef<'a, B: Backend>(&'a mut Grown<B>);

impl<B: Backend> KvSlot<B> for GrownRef<'_, B> {
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        self.0.store(k, v)
    }
}

impl<B: Backend> EagerDecoder<B> for Inkling<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        _precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let mut state = self.state(device);
        eager(prompt, steps, None, device, |ids| {
            self.forward(ids, &mut state)
        })
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        _precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let mut state = self.state(device);
        eager(prompt, 0, Some(continuation), device, |ids| {
            self.forward(ids, &mut state)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_flex::{Flex, FlexDevice};

    #[test]
    fn the_visits_are_the_references_cache_layers() {
        let v = INKLING_2_MINI.visits();
        assert_eq!(v.len(), 48);
        assert_eq!(INKLING_2_MINI.slots(), 48);
        // The prelude, the loop's first pass, its second and third (slots 24..48), the rest.
        assert_eq!(
            v[6],
            Visit {
                layer: 6,
                pass: 0,
                slot: 6
            }
        );
        assert_eq!(
            v[18],
            Visit {
                layer: 6,
                pass: 1,
                slot: 24
            }
        );
        assert_eq!(
            v[30],
            Visit {
                layer: 6,
                pass: 2,
                slot: 36
            }
        );
        assert_eq!(
            v[41],
            Visit {
                layer: 17,
                pass: 2,
                slot: 47
            }
        );
        assert_eq!(
            v[42],
            Visit {
                layer: 18,
                pass: 0,
                slot: 18
            }
        );
        let mut slots: Vec<usize> = v.iter().map(|v| v.slot).collect();
        slots.sort_unstable();
        assert_eq!(slots, (0..48).collect::<Vec<_>>());
        assert_eq!(INKLING_2_MINI.prelude(6).visits().len(), 6);
        assert!((0..24)
            .filter(|&i| INKLING_2_MINI.is_full(i))
            .eq([5, 11, 17, 23]));
    }

    #[test]
    fn the_formats_decode_as_the_reference_does() {
        assert_eq!(e4m3(0x00), 0.0);
        assert_eq!(e4m3(0x38), 1.0); // e 7, m 0
        assert_eq!(e4m3(0x7e), 448.0); // the largest
        assert_eq!(e4m3(0x01), 2f32.powi(-9)); // the smallest subnormal
        assert_eq!(e4m3(0xb8), -1.0);
        assert!(e4m3(0x7f).is_nan());
        assert_eq!(e8m0(127), 1.0);
        assert_eq!(e8m0(130), 8.0);
        assert_eq!(e8m0(1), 2f32.powi(-126));
    }

    fn ids(tokens: &[i32]) -> Tensor<Flex, 2, Int> {
        Tensor::from_data(
            TensorData::new(tokens.to_vec(), [1, tokens.len()]),
            &FlexDevice,
        )
    }

    fn logits(model: &Inkling<Flex>, state: &mut State<Flex>, tokens: &[i32]) -> Vec<f32> {
        model
            .forward(ids(tokens), state)
            .into_data()
            .to_vec::<f32>()
            .unwrap()
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// A prompt at once and its tokens one at a time leave the same state: what the next token
    /// predicts agrees, through the loop's three passes, the window (longer than it), the convolutions'
    /// carried inputs and the log scale (positions past its floor).
    #[test]
    fn a_prompt_at_once_leaves_the_state_its_tokens_one_at_a_time_do() {
        let model = Inkling::<Flex>::new(&TOY, &FlexDevice);
        let prompt: Vec<i32> = (0..14).map(|i| (i * 7 + 3) % 90).collect();
        let mut whole = model.state(&FlexDevice);
        let a = logits(&model, &mut whole, &prompt);
        let mut steps = model.state(&FlexDevice);
        let mut b = Vec::new();
        for &tok in &prompt {
            b = logits(&model, &mut steps, &[tok]);
        }
        assert_eq!(whole.len(), steps.len());
        let w = worst(&a, &b);
        assert!(w < 1e-3, "{w}");
        // And the next token too.
        let a = logits(&model, &mut whole, &[5]);
        let b = logits(&model, &mut steps, &[5]);
        let w = worst(&a, &b);
        assert!(w < 1e-3, "{w}");
    }

    /// The MoE's two forms are one arithmetic: dense experts with zero weights, and the chosen
    /// experts' columns gathered.
    #[test]
    fn dense_and_gathered_experts_agree() {
        let cfg = TOY;
        let model = Inkling::<Flex>::new(&cfg, &FlexDevice);
        let moe = &model.layers[3].mlp;
        let x: Tensor<Flex, 2> =
            Tensor::random([5, cfg.hidden], Distribution::Normal(0.0, 1.0), &FlexDevice);
        let w = route(&cfg, moe, x.clone());
        // Exactly top_k chosen a row, weights summing to route_scale.
        let wv = w.clone().into_data().to_vec::<f32>().unwrap();
        for row in wv.chunks(cfg.experts) {
            assert_eq!(row.iter().filter(|&&v| v != 0.0).count(), cfg.top_k);
            let s: f32 = row.iter().sum();
            assert!((s - cfg.route_scale as f32).abs() < 1e-4, "{s}");
        }
        let dense = moe_experts(&cfg, moe, None, x.clone(), w.clone());
        // The same experts, gathered per token from host copies of the dense matrices.
        let (h, e, ff) = (cfg.hidden, cfg.experts, cfg.expert_ff);
        let host = |p: &Option<Param<Tensor<Flex, 2>>>| {
            p.as_ref()
                .unwrap()
                .val()
                .into_data()
                .to_vec::<f32>()
                .unwrap()
        };
        let (g, u, d) = (
            host(&moe.dense_gate),
            host(&moe.dense_up),
            host(&moe.dense_down),
        );
        let mut rows = Vec::new();
        for (i, row) in wv.chunks(e).enumerate() {
            let chosen: Vec<usize> = (0..e).filter(|&x| row[x] != 0.0).collect();
            let k = chosen.len();
            let pick = |m: &[f32]| {
                let mut out = vec![0f32; h * k * ff];
                for c in 0..h {
                    for (j, &x) in chosen.iter().enumerate() {
                        out[c * k * ff + j * ff..][..ff]
                            .copy_from_slice(&m[c * e * ff + x * ff..][..ff]);
                    }
                }
                Tensor::<Flex, 2>::from_data(TensorData::new(out, [h, k * ff]), &FlexDevice)
            };
            let mut down = Vec::new();
            let mut scale = Vec::new();
            for &x in &chosen {
                down.extend_from_slice(&d[x * ff * h..][..ff * h]);
                scale.extend(std::iter::repeat_n(row[x], ff));
            }
            let xi = x.clone().narrow(0, i, 1);
            let gi = xi.clone().matmul(pick(&g));
            let ui = xi.matmul(pick(&u));
            let a =
                softcap(gi.clone(), cfg.gate_softcap) * sigmoid(gi) * softcap(ui, cfg.up_softcap);
            let a =
                a * Tensor::<Flex, 2>::from_data(TensorData::new(scale, [1, k * ff]), &FlexDevice);
            rows.push(a.matmul(Tensor::from_data(
                TensorData::new(down, [k * ff, h]),
                &FlexDevice,
            )));
        }
        let gathered = Tensor::cat(rows, 0);
        let a = dense.into_data().to_vec::<f32>().unwrap();
        let b = gathered.into_data().to_vec::<f32>().unwrap();
        let w = worst(&a, &b);
        assert!(w < 1e-4, "{w}");
    }

    #[test]
    fn a_prelude_stops_before_the_loop() {
        let cfg = TOY.prelude(4);
        let model = Inkling::<Flex>::new(&cfg, &FlexDevice);
        let mut s = model.state(&FlexDevice);
        let l = logits(&model, &mut s, &[1, 2, 3]);
        assert_eq!(l.len(), cfg.unpadded_vocab);
        assert!(l.iter().all(|v| v.is_finite() && v.abs() <= 30.0));
    }
}
