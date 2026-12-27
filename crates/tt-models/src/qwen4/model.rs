//! The Qwen4 MoE text decoder, eager, one sequence: the host model (burn-flex) the reference and
//! the card are compared through.
//!
//! A token is embedded, and the embedding is tiled into [`Qwen4Config::hc_count`] streams. Each
//! layer then does three things:
//! - **The n-gram layer** ([`Qwen4Config::ple_layer`] only): its addition to the streams
//!   ([`PleLayer`]), from the rows the host looks up ([`NgramTable`]).
//! - **The token mixer:** it reads its input from the streams ([`HyperConnection::read`]), runs
//!   (a DeltaNet, or the gated attention every [`Qwen35Config::full_every`]th layer), and writes
//!   back ([`write`]).
//! - **The MoE:** the same read and write, around the routed experts (softmax, the top 8
//!   renormalised, from the [`ExpertBank`]) plus the shared expert gated by
//!   `sigmoid(shared_expert_gate(x))`.
//!
//! The model's last read (`hyper_connection_mixer`) goes to the untied head with no norm.
//!
//! The attention is QSA ([`super::qsa`]): past [`Qwen4Config::dense_limit`] tokens each query attends
//! to the keys its layer's indexer selects; up to it, to every key, so a pass attending to no more
//! positions computes no selection. The indexer's raw keys are cached only for states longer than
//! that.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear};
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Distribution, IndexingUpdateOp, Int, Tensor, TensorData};

use burn_tt::Zeros;

use super::experts::{ExpertBank, Projection};
use super::hyper::{write, HyperConnection};
use super::mtp::Mtp;
use super::ple::{NgramContext, NgramHash, NgramRows, NgramTable, PleLayer, SyntheticTable};
use super::qsa::QsaIndexer;
use super::{Qwen4Config, QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};
use crate::chosen_keys::ChosenKeys;
use crate::fp8::bf16;
use crate::generate::{eager_tokens, EagerDecoder, FixedShapeCache, FixedShapeDecoder, Generation};
use crate::kv_cache::{CacheLayout, FixedCache};
use crate::llama::{project, Precision};
use crate::load::{load_mapped_shards, weights_files, LoadError, Loaded};
use crate::moe::{
    bank_experts, dense_experts, routed_experts_swiglu, softmax_routing, swiglu, DenseExperts,
    ExpertLayout, LaidOut,
};
use crate::pipeline::{Enter, StagedDecoder};
use crate::quant::Format;
use crate::qwen35::{
    linear, At, GatedAttention, GatedDeltaNet, HybridCache, LayerState, Mlp, Qwen35Config, Reads,
    ToF32,
};
use crate::rope::Rope;
use crate::short_conv::After;

/// The MoE block's parameters on the module: the router, the shared expert and its gate, and on
/// the card the routed experts as dense matrices ([`Qwen4::with_dense_experts`]). Elsewhere the
/// routed experts are the [`ExpertBank`]'s.
#[derive(Module, Debug)]
pub struct SparseMoe<B: Backend> {
    /// The router, `[hidden, experts]`.
    pub(crate) gate: Linear<B>,
    pub(crate) shared_expert: Mlp<B>,
    /// `[hidden, 1]`.
    pub(crate) shared_expert_gate: Linear<B>,
    /// Every expert, one chunk ([`ExpertLayout`]), or none.
    pub(crate) dense: Vec<DenseExperts<B>>,
}

/// One decoder layer: exactly one of `linear_attn` and `self_attn` is present, `indexer` with
/// `self_attn` (the checkpoint's `self_attn.indexer`), and `ple` only on [`Qwen4Config::ple_layer`].
#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    pub(crate) linear_attn: Option<GatedDeltaNet<B>>,
    pub(crate) self_attn: Option<GatedAttention<B>>,
    pub(crate) indexer: Option<QsaIndexer<B>>,
    pub(crate) ple: Option<PleLayer<B>>,
    pub(crate) attn_hyper_connection: HyperConnection<B>,
    pub(crate) mlp_hyper_connection: HyperConnection<B>,
    pub(crate) mlp: SparseMoe<B>,
}

/// The Qwen4 MoE text model, or a run of its layers ([`Self::stage_for_inference`]): the embedding
/// is then on the stage with the first layer, the mixer and the head on the one with the last.
#[derive(Module, Debug)]
pub struct Qwen4<B: Backend> {
    pub(crate) embed_tokens: Option<Embedding<B>>,
    pub(crate) layers: Vec<Layer<B>>,
    pub(crate) hyper_connection_mixer: Option<HyperConnection<B>>,
    pub(crate) lm_head: Option<Linear<B>>,
    /// Which of the model's layers `layers` are: all of them but for a pipeline stage.
    #[module(skip)]
    span: Range<usize>,
    /// Not a parameter.
    pub(super) config: Qwen4Config,
    /// The routed experts, in the memory-mapped checkpoint, where they are not dense on the
    /// module. Not parameters.
    #[module(skip)]
    pub(super) bank: Option<Arc<ExpertBank>>,
    /// The n-gram rows: the checkpoint's table, or a synthetic one. Not parameters.
    #[module(skip)]
    table: Option<Arc<dyn NgramRows>>,
    /// The n-gram hash, made once: its moduli are 16 prime searches from `ngram_vocab_base`.
    #[module(skip)]
    hash: NgramHash,
    /// Where the dense experts' matrices keep zero blocks ([`ExpertLayout`]).
    #[module(skip)]
    pub(super) zeros: Zeros,
    /// The numeric contract the model was stored for ([`Qwen4::pretrained_for_inference`]).
    #[module(skip)]
    pub(super) numerics: Option<burn_tt::Numerics>,
    /// The DeltaNets' rule for a chunk of 32 rows or more chunkwise, in blocks of 32
    /// (`qwen35::delta_rule_blocks`: the performance contract's prefill;
    /// set with it, on the card's model and on flex's emulation of it), else a token at a time.
    #[module(skip)]
    pub(super) delta_blocks: bool,
    /// The shortest cache laid by the blocks its attention chooses ([`BLOCKS_FROM`]).
    #[module(skip)]
    blocks_from: usize,
    /// The tokens a pass of guesses takes ([`Qwen4::set_held_rows`]); 0: the caches hold none.
    #[module(skip)]
    held_rows: usize,
    /// What guesses the tokens after one, beside the last layers: an [`Mtp`] of this backend
    /// ([`Qwen4::set_guesser`]), its type erased because the derive skips no field that names `B`.
    #[module(skip)]
    guesser: Option<Arc<dyn std::any::Any + Send + Sync>>,
    /// What it was loaded from ([`burn_tt::snapshot::files`]), its guesser too; empty where that is not
    /// known, and it keeps no trace snapshot then.
    #[module(skip)]
    pub(super) files: String,
}

/// The shortest cache whose prompt chunks read each query's chosen blocks alone
/// (`burn_tt::attention_chosen`); a shorter one's read the whole cache under a mask. The first costs
/// a chunk nearly the same at any length, the second grows with the cache. Measured on four layers
/// (`docs/guide/attention.md`).
pub const BLOCKS_FROM: usize = 16_384;

/// The experts' layout of a whole model: two halves, each closed by a zero block, or plain.
fn halves_or_none(halves: bool) -> Zeros {
    match halves {
        true => Zeros::Halves,
        false => Zeros::None,
    }
}

/// Whether the DeltaNets' rule runs chunkwise under `numerics`: under the performance contract
/// only. The reference contract keeps the token-at-a-time op, bit for bit the composition.
fn delta_blocks(numerics: burn_tt::Numerics) -> bool {
    numerics == burn_tt::Numerics::Performance
}

/// The format the card stores the routed experts in under `numerics` (ADR 0006): F32 under the
/// reference contract (an FP8 expert times its block scale is not a BF16 value), BFP8 under the
/// performance contract. `None` for F32.
pub(super) fn experts_format(numerics: burn_tt::Numerics) -> Option<Format> {
    match numerics {
        burn_tt::Numerics::Reference => None,
        burn_tt::Numerics::Performance => Some(Format::Bfp8),
    }
}

/// The formats of every other matrix under `numerics` (ADR 0006): the checkpoint's BF16 values
/// stored BF16 under the reference contract (exact), BFP8 under the performance contract; under
/// both, the embedding table a BF16 tensor, and the router and the shared expert's gate F32 (the
/// reference's own routing). The dense experts are stored as they are made, not by this plan.
pub fn storage_plan(numerics: burn_tt::Numerics) -> crate::quant::Plan {
    let matrices = match numerics {
        burn_tt::Numerics::Reference => Format::Bf16Stored,
        burn_tt::Numerics::Performance => Format::Bfp8,
    };
    crate::quant::Plan::new()
        .rule(".mlp.dense.", Format::F32)
        .rule(".mlp.gate.", Format::F32)
        .rule("shared_expert_gate", Format::F32)
        // The indexer's scores only choose keys, but a rounding that moves one past another
        // changes the choice: stored BF16, as the checkpoint holds it.
        .rule(".indexer.", Format::Bf16Stored)
        .rule("embed_tokens", Format::Bf16)
        .rule("", matrices)
}

/// Every parameter but the matrices to F32: what a model whose matrices are stored in another
/// format takes before they are ([`Qwen4::pretrained_for_inference`]).
pub(super) struct VectorsToF32;

impl<B: Backend> ModuleMapper<B> for VectorsToF32 {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        match D {
            2 => param,
            _ => param.map(|t| t.cast(DType::F32)),
        }
    }
}

/// What the model keeps between steps of one sequence.
pub struct State<B: Backend> {
    layers: Vec<LayerState<B>>,
    /// The n-gram layer's convolution inputs, and the hash's last tokens.
    ple_conv: Option<Tensor<B, 3>>,
    ngram: NgramContext,
    /// Each attention layer's indexer keys, `[1, 1, max_len, indexer_dim]` F32: only for a state
    /// longer than [`Qwen4Config::dense_limit`], where the selection is not every key.
    index_keys: Vec<Tensor<B, 4>>,
    len: usize,
    max_len: usize,
}

impl<B: Backend> State<B> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<B: Backend> Layer<B> {
    /// Layer `index` with its initialiser's weights, and random dense experts when `experts`.
    fn new(cfg: &Qwen4Config, index: usize, experts: bool, device: &B::Device) -> Self {
        let m = &cfg.mixer;
        let full = m.is_full(index);
        let hc = |inject| {
            HyperConnection::new(
                cfg.hc_count,
                m.hidden,
                cfg.hc_lowrank,
                m.eps,
                inject,
                device,
            )
        };
        Self {
            linear_attn: (!full).then(|| GatedDeltaNet::new(m, device)),
            self_attn: full.then(|| GatedAttention::new(m, device)),
            indexer: full.then(|| QsaIndexer::new(cfg, device)),
            ple: (index == cfg.ple_layer).then(|| PleLayer::new(cfg, device)),
            attn_hyper_connection: hc(true),
            mlp_hyper_connection: hc(true),
            mlp: SparseMoe {
                gate: linear(m.hidden, cfg.experts, device),
                shared_expert: Mlp::new(m.hidden, cfg.shared_ff, device),
                shared_expert_gate: linear(m.hidden, 1, device),
                dense: match experts {
                    true => {
                        let (h, w) = (m.hidden, cfg.experts * cfg.expert_ff);
                        let scale = 1.0 / (h as f64).sqrt();
                        let random = |shape: [usize; 2], scale: f64| {
                            Tensor::random(shape, Distribution::Normal(0.0, scale), device)
                        };
                        vec![DenseExperts::new(
                            random([h, w], scale),
                            random([h, w], scale),
                            random([w, h], 1.0 / (cfg.expert_ff as f64).sqrt()),
                        )]
                    }
                    false => Vec::new(),
                },
            },
        }
    }
}

impl<B: Backend> Qwen4<B> {
    /// The architecture `config` describes, with its initialiser's weights and no experts or
    /// n-gram table ([`Self::pretrained`] opens them).
    pub fn new(config: &Qwen4Config, device: &B::Device) -> Self {
        Self::skeleton(config, 0..config.mixer.layers, false, device)
    }

    /// A whole model with random weights: its experts dense on the module, and a synthetic n-gram
    /// table ([`SyntheticTable`]). For gates at toy shapes ([`super::QWEN4_TOY`]).
    pub fn random(config: &Qwen4Config, device: &B::Device) -> Self {
        let mut model = Self::skeleton(config, 0..config.mixer.layers, true, device);
        let heads = model.hash.heads();
        model.table = Some(Arc::new(SyntheticTable {
            dim: config.ple_dim / heads,
            seed: config.seed,
        }));
        model
    }

    pub(super) fn skeleton(
        config: &Qwen4Config,
        span: Range<usize>,
        experts: bool,
        device: &B::Device,
    ) -> Self {
        let m = &config.mixer;
        m.check();
        assert!(
            span.start <= span.end && span.end <= m.layers,
            "layers {span:?} of {}",
            m.layers
        );
        let (first, last) = (span.start == 0, span.end == m.layers);
        assert!(!m.tied_head, "Qwen4's head is untied");
        Self {
            embed_tokens: first.then(|| EmbeddingConfig::new(m.vocab, m.hidden).init(device)),
            layers: span
                .clone()
                .map(|i| Layer::new(config, i, experts, device))
                .collect(),
            hyper_connection_mixer: last.then(|| {
                HyperConnection::new(
                    config.hc_count,
                    m.hidden,
                    config.hc_lowrank,
                    m.eps,
                    false,
                    device,
                )
            }),
            lm_head: last.then(|| linear(m.hidden, m.vocab, device)),
            span,
            config: *config,
            bank: None,
            table: None,
            hash: NgramHash::new(config, 0),
            zeros: Zeros::None,
            numerics: None,
            delta_blocks: false,
            blocks_from: BLOCKS_FROM,
            held_rows: 0,
            guesser: None,
            files: String::new(),
        }
    }

    /// The cold-lookup probe ([`NgramRows::probe_evict`]): the n-gram table's rows dropped from
    /// the host's page cache, with its resident pages before and after, of all of them.
    pub fn probe_evict_ngram_rows(&self) -> std::io::Result<Option<[usize; 3]>> {
        match &self.table {
            Some(table) => table.probe_evict(),
            None => Ok(None),
        }
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// How the dense experts lie in their matrices.
    pub fn layout(&self) -> ExpertLayout {
        ExpertLayout {
            experts: self.config.experts,
            ff: self.config.expert_ff,
            zeros: self.zeros,
        }
    }

    pub fn device(&self) -> B::Device {
        match &self.embed_tokens {
            Some(table) => table.weight.val().device(),
            None => self.layers[0].mlp.gate.weight.val().device(),
        }
    }

    /// Which of the model's layers are here.
    pub fn span(&self) -> Range<usize> {
        self.span.clone()
    }

    /// `tokens`' four streams `[n, t, hc_count * hidden]`, each the embedding.
    fn embedded(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let table = self
            .embed_tokens
            .as_ref()
            .expect("the first layers' embedding");
        let embedded = table.forward(tokens).cast(DType::F32);
        embedded.repeat_dim(2, self.config.hc_count)
    }

    fn head_weight(&self) -> Tensor<B, 2> {
        let head = self.lm_head.as_ref().expect("the last layers' head");
        head.weight.val().cast(DType::F32)
    }

    /// The same model on another backend's `device`: every parameter's values, and the same bank
    /// and n-gram table.
    pub fn copied_to<B2: Backend>(&self, device: &B2::Device) -> Qwen4<B2> {
        self.copied_layers_to(self.span.clone(), device)
    }

    /// [`Self::copied_to`] of layers `span` alone, as a pipeline stage holds them.
    pub fn copied_layers_to<B2: Backend>(
        &self,
        span: Range<usize>,
        device: &B2::Device,
    ) -> Qwen4<B2> {
        assert!(
            self.span.start <= span.start && span.end <= self.span.end,
            "layers {span:?} of {:?}",
            self.span
        );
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
                    let dtype = data.dtype;
                    Tensor::from_data(data, (&t.device(), dtype))
                })
            }
        }
        let mut collect = Collect(Vec::new());
        // The module's own order: the embedding, the layers, the mixer, the head.
        if span.start == 0 {
            self.embed_tokens.visit(&mut collect);
        }
        let from = self.span.start;
        for layer in &self.layers[span.start - from..span.end - from] {
            layer.visit(&mut collect);
        }
        if span.end == self.config.mixer.layers {
            self.hyper_connection_mixer.visit(&mut collect);
            self.lm_head.visit(&mut collect);
        }
        let dense = self.layers.iter().any(|l| !l.mlp.dense.is_empty());
        let mut target = Qwen4::<B2>::skeleton(&self.config, span, dense, device);
        target.bank = self.bank.clone();
        target.table = self.table.clone();
        target.zeros = self.zeros;
        target.numerics = self.numerics;
        target.delta_blocks = self.delta_blocks;
        target.blocks_from = self.blocks_from;
        target.held_rows = self.held_rows;
        let mut fill = Fill(collect.0.into_iter());
        let target = target.map(&mut fill);
        assert!(fill.0.next().is_none(), "as many parameters");
        target
    }

    /// The pretrained checkpoint in `files` of `vendor/weights/<weights>/`, its first
    /// `config.mixer.layers` layers, computing in `precision`.
    ///
    /// The file's other tensors, left by name:
    /// - the routed experts, opened as an [`ExpertBank`];
    /// - the n-gram table, opened as an [`NgramTable`];
    /// - the vision tower and the multi-token-prediction head;
    /// - the dropped layers.
    pub fn pretrained(
        config: &Qwen4Config,
        weights: &str,
        files: &[&str],
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let paths: Vec<PathBuf> = weights_files(weights, files);
        let matrices_f32 = match precision {
            Precision::F32 => true,
            Precision::Bf16 => false,
        };
        let (mut model, loaded) =
            Self::load(config, 0..config.mixer.layers, &paths, matrices_f32, device)?;
        model.bank = Some(Arc::new(ExpertBank::open(&paths, config)?));
        Ok((model, loaded))
    }

    /// Layers `span` of the checkpoint in `paths` but the experts, prepared, with the n-gram table: every
    /// matrix in the file's BF16 unless `matrices_f32`, everything else F32.
    fn load(
        config: &Qwen4Config,
        span: Range<usize>,
        paths: &[PathBuf],
        matrices_f32: bool,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        const TEXT: &str = "model.language_model.";
        let (from, until) = (span.start, span.end);
        let (first, last) = (from == 0, until == config.mixer.layers);
        let ignore = move |name: &str| {
            let text = name.strip_prefix(TEXT);
            let layer = text
                .and_then(|rest| rest.strip_prefix("layers."))
                .and_then(|rest| rest.split('.').next())
                .and_then(|i| i.parse::<usize>().ok());
            name.starts_with("model.visual.")
                || name.starts_with("mtp.")
                || name.contains(".mlp.experts.")
                || name.contains(".ple.ple_embedding.")
                || layer.is_some_and(|i| !(from..until).contains(&i))
                || !first && text.is_some_and(|rest| rest.starts_with("embed_tokens."))
                || !last
                    && (name.starts_with("lm_head.")
                        || text.is_some_and(|rest| rest.starts_with("hyper_connection_mixer.")))
        };
        // The module's names are the file's but for the text model's prefix, the head's lack of
        // it, and three parameters the module holds as tensors rather than as layers.
        let name = |path: &str| {
            if path.starts_with("lm_head.") {
                return path.to_string();
            }
            // The indexer is the layer's on the module, its attention's in the file.
            let path = path.replacen(".indexer.", ".self_attn.indexer.", 1);
            // The module counts its layers from the stage's first.
            let in_layer = path
                .strip_prefix("layers.")
                .and_then(|rest| rest.split_once('.'));
            let path = match in_layer {
                Some((i, rest)) => {
                    let i: usize = i.parse().expect("a layer's index");
                    format!("layers.{}.{rest}", from + i)
                }
                None => path,
            };
            let path = path.as_str();
            let path = if let Some(stem) = path.strip_suffix(".linear_attn.a_log") {
                format!("{stem}.linear_attn.A_log")
            } else if path.ends_with(".conv1d") {
                format!("{path}.weight")
            } else {
                path.to_string()
            };
            format!("{TEXT}{path}")
        };
        let (model, loaded) = load_mapped_shards(
            Self::skeleton(config, span.clone(), false, device),
            paths,
            &name,
            &ignore,
        )?;
        let mut model = match matrices_f32 {
            true => model.map(&mut ToF32),
            false => model.map(&mut VectorsToF32),
        };
        model.files = burn_tt::snapshot::files(paths).unwrap_or_default();
        let m = config.mixer;
        for layer in &mut model.layers {
            if let Some(attn) = &mut layer.self_attn {
                attn.prepare();
            }
            if let Some(indexer) = &mut layer.indexer {
                indexer.prepare();
            }
            if let Some(net) = &mut layer.linear_attn {
                net.prepare(&m);
            }
        }
        if span.contains(&config.ple_layer) {
            let table: Arc<dyn NgramRows> = Arc::new(NgramTable::open(paths, config, &model.hash)?);
            model.table = Some(table);
        }
        Ok((model, loaded))
    }

    /// The model's stored values kept, its arithmetic run under `numerics` (ADR 0006): what a
    /// [`TracedGenerator`](crate::generate::TracedGenerator) captures under, and the KV cache's
    /// dtype (BF16 under the performance contract, else F32). A probe of what a contract's
    /// arithmetic costs on values another contract stored (`silicon_tp_qwen4`).
    pub fn computing_under(mut self, numerics: burn_tt::Numerics) -> Self {
        self.numerics = Some(numerics);
        self.delta_blocks = delta_blocks(numerics);
        self
    }

    /// Lay caches of `positions` or more by the blocks the attention chooses, in place of
    /// [`BLOCKS_FROM`]: for a gate, whose caches are short.
    pub fn set_blocks_from(&mut self, positions: usize) {
        self.blocks_from = positions;
    }

    /// Give this model's caches room for the updates of a pass of `t` tokens that may yet be
    /// refused ([`Self::held_pass`]): the last token chosen and `t - 1` guesses. At most the
    /// positions of an indexer group, of which a pass writes one.
    pub fn set_held_rows(&mut self, t: usize) {
        assert!(
            t <= self.config.indexer_compress,
            "a pass of {t} held tokens writes more than one group of {}",
            self.config.indexer_compress
        );
        self.held_rows = t;
    }

    /// Have `mtp` guess the tokens a pass of [`Self::set_held_rows`] takes after the last chosen one:
    /// for a model with its last layers. Its keys are kept in this model's caches, a row a position,
    /// and written by every prompt chunk.
    pub fn set_guesser(&mut self, mtp: Mtp<B>) {
        assert!(self.lm_head.is_some(), "a guesser beside the last layers");
        assert!(self.held_rows > 1, "a pass of guesses to guess for");
        self.guesser = Some(Arc::new(mtp));
    }

    fn guesser(&self) -> Option<&Mtp<B>> {
        let guesser = self.guesser.as_ref()?;
        Some(guesser.downcast_ref().expect("a guesser of this backend"))
    }

    /// The host reference of [`Qwen4::pretrained_for_inference`]: the same values in F32, every
    /// matrix the card would store in another format rounded as the card holds it
    /// ([`crate::quant::Emulated`]), and the bank's experts rounded as the card stores them
    /// ([`ExpertBank::rounded`]). What the card's model is checked against (the KV cache's BF16
    /// rounding is the card's alone).
    pub fn emulating(self, numerics: burn_tt::Numerics) -> Result<Self, LoadError> {
        let mut model = crate::quant::apply(self, &storage_plan(numerics), &crate::quant::Emulated);
        model.delta_blocks = delta_blocks(numerics);
        if let Some(format) = experts_format(numerics) {
            let bank = model.bank.as_ref().expect("a bank");
            model.bank = Some(Arc::new(bank.rounded(format)?));
        }
        Ok(model)
    }

    /// Qwen4-35B-A3B ([`QWEN4_35B_A3B`], `cargo xtask fetch-weights --model qwen4-35b-a3b`), its
    /// first `layers` layers of forty.
    pub fn qwen4_35b_a3b(
        layers: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained(
            &QWEN4_35B_A3B.with_layers(layers),
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            precision,
            device,
        )
    }

    /// An empty state for `max_len` positions: keys and values in `dtype`, the DeltaNets'
    /// convolution inputs in their taps' dtype, every recurrent and n-gram state and the indexers'
    /// keys in F32.
    pub fn state(&self, max_len: usize, dtype: DType, device: &B::Device) -> State<B> {
        let m = &self.config.mixer;
        let layers = self
            .layers
            .iter()
            .map(|layer| match &layer.linear_attn {
                Some(_) => LayerState::Recurrent {
                    conv: Tensor::zeros([1, m.conv_kernel - 1, m.conv_dim()], (device, DType::F32)),
                    s: Tensor::zeros(
                        [1, m.linear_v_heads, m.linear_k_dim, m.linear_v_dim],
                        (device, DType::F32),
                    ),
                },
                None => {
                    let shape = [1, m.kv_heads, max_len, m.head_dim];
                    LayerState::Attention {
                        k: Tensor::zeros(shape, (device, dtype)),
                        v: Tensor::zeros(shape, (device, dtype)),
                    }
                }
            })
            .collect();
        let ple_conv = self
            .layers
            .iter()
            .find_map(|l| l.ple.as_ref())
            .map(|ple| ple.state(1, device));
        let index_keys = match max_len > self.config.dense_limit() {
            true => self
                .layers
                .iter()
                .filter(|l| l.indexer.is_some())
                .map(|_| {
                    Tensor::zeros(
                        [1, 1, max_len, self.config.indexer_dim],
                        (device, DType::F32),
                    )
                })
                .collect(),
            false => Vec::new(),
        };
        State {
            layers,
            ple_conv,
            ngram: self.hash.context(),
            index_keys,
            len: 0,
            max_len,
        }
    }

    /// The n-gram rows of `tokens` after `state`'s, `[1, t, ple_dim]` in F32 (the BF16 lookups
    /// widened exactly). The one host computation the model has (ADR 0007).
    fn ngram_rows(&self, tokens: &[u32], state: &mut State<B>, device: &B::Device) -> Tensor<B, 3> {
        let table = self
            .table
            .as_ref()
            .expect("the n-gram table (Qwen4::pretrained)");
        let ids = self.hash.ids(&mut state.ngram, tokens);
        let rows: Vec<f32> = table.lookup(&ids).into_iter().map(bf16).collect();
        Tensor::from_data(
            TensorData::new(rows, [1, tokens.len(), self.config.ple_dim]),
            device,
        )
    }

    /// The MoE's output `[1, t, hidden]` for `x` (`[1, t, hidden]`) at layer `index` of those here.
    ///
    /// The router's logits are F32, as the reference's: under the reference contract on the card
    /// each a column of F32 products summed on the SFPU, bit for bit the composition, not the
    /// Matrix Unit's product, whose TF32 operands move a logit enough to swap the 8th expert for
    /// the 9th where their scores are that close (as Inkling's router, `inkling::route`). Under
    /// the performance contract (ADR 0008) a prompt chunk's logits are one matmul on the Matrix
    /// Unit (TF32 operands, HiFi4). The routed experts are the bank's on the host, the dense
    /// matrices' routed form on the card.
    fn moe(&self, index: usize, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [n, t, h] = x.dims();
        let cfg = &self.config;
        let moe = &self.layers[index].mlp;
        let dev = x.device();
        let router = section::<B>(&dev, "router");
        let flat = x.clone().reshape([n * t, h]).cast(DType::F32);
        // `[hidden, experts]`.
        let weight = moe.gate.weight.val().cast(DType::F32);
        // The logits under the performance contract: one matmul on the Matrix Unit (TF32 operands,
        // `MatmulMode::Fast`, HiFi4), where the SFPU's F32 products took ~2.4 ms a layer a 1,024-row
        // chunk (profile `1797911835`; 4L 8k prefill -6.3%, 0.29% of rows' expert sets changed, all near
        // ties) and 36 us a layer a decode step (25 now, `1798075353`). Under the reference contract
        // every row's logits as one op on the card where it takes them (`burn_tt::row_products`, bit for
        // bit this composition), else a row at a time.
        let matrix = self.numerics == Some(burn_tt::Numerics::Performance);
        let logits = match matrix {
            true => flat.clone().matmul(weight.clone()),
            false => burn_tt::row_products(&flat, &weight).unwrap_or_else(|| {
                Tensor::cat(
                    (0..n * t)
                        .map(|i| {
                            (flat.clone().narrow(0, i, 1).reshape([h, 1]) * weight.clone())
                                .sum_dim(0)
                        })
                        .collect(),
                    0,
                )
            }),
        };
        if matrix && router_compare() {
            compare_router(index, &logits, &flat, &weight, cfg.top_k);
        }
        let routing = softmax_routing(logits, cfg.top_k, true);
        drop(router);
        let _experts = section::<B>(&dev, "experts");
        let routed = match (&self.bank, moe.dense.as_slice()) {
            (Some(bank), _) => bank_experts(
                flat,
                &routing,
                cfg.expert_ff,
                &|e| bank.expert(self.span.start + index, e),
                &swiglu,
            ),
            (None, [one]) => {
                match routed_experts_swiglu(self.layout(), one, flat.clone(), &routing) {
                    Some(y) => y,
                    None => dense_experts(self.layout(), &moe.dense, flat, &routing, &swiglu),
                }
            }
            (None, []) => panic!("layer {index}'s experts: a bank (Qwen4::pretrained) or dense"),
            (None, chunks) => dense_experts(self.layout(), chunks, flat, &routing, &swiglu),
        };
        let _shared = section::<B>(&dev, "shared");
        let shared = moe.shared_expert.forward(x.clone()).cast(DType::F32);
        let gate = sigmoid(project(x, &moe.shared_expert_gate).cast(DType::F32));
        routed.reshape([n, t, h]) + gate * shared
    }

    /// The streams `[1, t, hc_count * hidden]` after every layer, for `tokens` following
    /// `state`'s positions, which they are appended to.
    pub fn streams(&self, tokens: &[u32], state: &mut State<B>) -> Tensor<B, 3> {
        self.streams_each(tokens, state, &mut |_, _| {})
    }

    /// [`Self::streams`], showing `each` the streams before every layer, with the layer's index.
    pub fn streams_each(
        &self,
        tokens: &[u32],
        state: &mut State<B>,
        each: &mut dyn FnMut(usize, &Tensor<B, 3>),
    ) -> Tensor<B, 3> {
        let cfg = &self.config;
        let m = &cfg.mixer;
        let t = tokens.len();
        let start = state.len;
        assert!(start + t <= state.max_len, "the state is full");
        let device = self.device();
        let ids: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
        let ids = Tensor::<B, 2, Int>::from_data(TensorData::new(ids, [1, t]), &device);
        let mut x = self.embedded(ids);
        let rope = Rope::new(start, t, m.rotary_dim, m.rope_theta, DType::F32, &device);
        let rows = (self.host_rows_width() > 0).then(|| self.ngram_rows(tokens, state, &device));
        let total = start + t;
        let sparse = total > cfg.dense_limit();
        // The indexers' keys rotate at their groups' first positions: rows of the attention's table.
        let table = (!state.index_keys.is_empty())
            .then(|| Rope::new(0, total, m.rotary_dim, m.rope_theta, DType::F32, &device));
        let mut attention = 0;
        let mut pending_mlp: Option<(Tensor<B, 3>, Tensor<B, 3>)> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let conv = state.ple_conv.as_mut().expect("an n-gram state");
                let rows = rows.clone().expect("n-gram rows");
                let delta = match pending_mlp.take() {
                    Some((y, w)) => {
                        let (x_next, delta) =
                            ple.write_and_forward(x, y, w, rows, conv, &After::Advanced);
                        x = x_next;
                        each(i, &x);
                        delta
                    }
                    None => {
                        each(i, &x);
                        ple.forward(x.clone(), rows, conv, &After::Advanced)
                    }
                };
                x = x + delta;
            }
            let (h, w) = match pending_mlp.take() {
                Some((y, w_prev)) => {
                    let (x_next, h, w) = layer.attn_hyper_connection.write_and_read(x, y, w_prev);
                    x = x_next;
                    each(i, &x);
                    (h, w)
                }
                None => {
                    if layer.ple.is_none() {
                        each(i, &x);
                    }
                    layer.attn_hyper_connection.read(x.clone())
                }
            };
            let y = match (&mut state.layers[i], &layer.linear_attn, &layer.self_attn) {
                (LayerState::Recurrent { conv, s }, Some(net), None) => {
                    net.forward(m, h, conv, s, None, self.delta_blocks)
                }
                (LayerState::Attention { k, v }, None, Some(attn)) => {
                    let unselected = match (&layer.indexer, &table) {
                        (Some(indexer), Some(table)) => {
                            let cached = &mut state.index_keys[attention];
                            let (keys, q) = indexer.project(cfg, h.clone(), &rope, sparse);
                            let d = cfg.indexer_dim;
                            *cached = cached
                                .clone()
                                .slice_assign([0..1, 0..1, start..total, 0..d], keys);
                            q.map(|q| {
                                let visible =
                                    Tensor::arange(start as i64 + 1..total as i64 + 1, &device);
                                let keys = cached.clone().slice([0..1, 0..1, 0..total, 0..d]);
                                let grouped = indexer.pool_prefix(cfg, keys, table);
                                indexer.unselected(cfg, q, grouped, total, visible)
                            })
                        }
                        _ => None,
                    };
                    attention += 1;
                    attn.forward(m, h, &rope, start, k, v, unselected)
                }
                _ => unreachable!("a layer's state is of its mixer's kind"),
            };
            let (x_next, h, w) =
                layer
                    .mlp_hyper_connection
                    .write_and_read(x, y, w.expect("a block's read"));
            x = x_next;
            let y = self.moe(i, h);
            pending_mlp = Some((y, w.expect("a block's read")));
        }
        if let Some((y, w)) = pending_mlp {
            x = write(x, y, w);
        }
        state.len += t;
        x
    }

    /// The head's input `[1, t, hidden]`: the mixer's read of the streams.
    pub fn mixed(&self, streams: Tensor<B, 3>) -> Tensor<B, 3> {
        let mixer = self.hyper_connection_mixer.as_ref();
        mixer.expect("the last layers' mixer").read(streams).0
    }

    /// The logits `[1, vocab]` after the last of `tokens`, which are appended to `state`.
    pub fn forward(&self, tokens: &[u32], state: &mut State<B>) -> Tensor<B, 2> {
        let t = tokens.len();
        let h = self.config.mixer.hidden;
        let x = self.mixed(self.streams(tokens, state));
        let last = x.slice([0..1, t - 1..t, 0..h]).reshape([1, h]);
        last.matmul(self.head_weight())
    }

    /// The logits `[t, vocab]` at every position of `tokens`, appended to `state`.
    pub fn forward_all(&self, tokens: &[u32], state: &mut State<B>) -> Tensor<B, 2> {
        let t = tokens.len();
        let h = self.config.mixer.hidden;
        let x = self.mixed(self.streams(tokens, state)).reshape([t, h]);
        x.matmul(self.head_weight())
    }

    /// The mixer configuration, for gates that compare layer by layer.
    pub fn mixer_config(&self) -> &Qwen35Config {
        &self.config.mixer
    }
}

impl<B: Backend> EagerDecoder<B> for Qwen4<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let mut state = self.state(prompt.len() + steps, precision.dtype(), device);
        eager_tokens(prompt, steps, None, |ids| {
            self.forward(&host_ids(ids), &mut state)
        })
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let mut state = self.state(
            prompt.len() + continuation.len() + 1,
            precision.dtype(),
            device,
        );
        eager_tokens(prompt, 0, Some(continuation), |ids| {
            self.forward(&host_ids(ids), &mut state)
        })
    }
}

fn host_ids(ids: &[i32]) -> Vec<u32> {
    ids.iter()
        .map(|&v| u32::try_from(v).expect("a token id"))
        .collect()
}

/// What a fixed-shape pass of `t` rows returns.
pub struct Passed<B: Backend> {
    /// The logits (`[1, vocab]`, or a held pass's `[t, vocab]`), or before the last layers the
    /// streams `[t, streams]`.
    pub out: Tensor<B, 2>,
    /// The streams `[t, streams]` as they leave the last layer, before the mixer, beside the logits:
    /// what the multi-token-prediction layer reads (`super::mtp`).
    pub streams: Option<Tensor<B, 2>>,
    /// The cache's new state.
    pub state: Vec<Tensor<B, 4>>,
}

impl<B: Backend> Passed<B> {
    fn outputs(self) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        (self.out, self.state)
    }
}

/// Qwen4's state for fixed-shape steps ([`FixedShapeDecoder`]): Qwen3.5's [`HybridCache`] of its
/// mixers (the attention layers' keys and values, each DeltaNet's convolution inputs and
/// recurrent state, the rotary table), and the n-gram layer's dilated convolution inputs,
/// `[1, 1, past, streams * hidden]` in F32. As a DeltaNet's, they cannot be overwritten later:
/// a padded chunk carries the ones that end at its prompt's last token, and a chunk from
/// position 0 starts from zeros.
#[derive(Clone, Debug)]
pub struct Qwen4Cache<B: Backend> {
    hybrid: HybridCache<B>,
    /// The attention layers' indexer keys, for a cache longer than [`Qwen4Config::dense_limit`]:
    /// a [`FixedCache`] of `[1, 1, max_len, indexer_dim]` F32 layers whose keys and values are
    /// two attention layers' (attention layer `a`'s is state `a`), so a pass writes and attends to
    /// them as to the keys.
    index_keys: Option<FixedCache<B>>,
    /// How many of `index_keys`' tensors are attention layers' (an odd count leaves one spare).
    index_layers: usize,
    /// Each attention layer's indexer group keys, with `index_keys`: `[1, 1, max_len / compress,
    /// indexer_dim]` F32, group `g`'s at row `g` ([`QsaIndexer::pool`]'s,
    /// `docs/guide/attention.md`). The pass that writes a group's last row writes the group
    /// whole; until then it holds a partial or stale key no query reads.
    pooled: Vec<Tensor<B, 4>>,
    ple: Option<Tensor<B, 4>>,
    /// The last held pass's updates ([`Qwen4::held_pass`]), which the states above do not have yet:
    /// each DeltaNet's (`[1, 1, held_rows, GatedDeltaNet::held_width]`), then the n-gram layer's
    /// convolution inputs (`[1, 1, held_rows, streams * hidden]`), F32. Empty without
    /// [`Qwen4::set_held_rows`].
    held: Vec<Tensor<B, 4>>,
    /// With a guesser ([`Qwen4::set_guesser`]).
    guessing: Option<Box<Guessing<B>>>,
}

/// What a guesser keeps between passes.
#[derive(Clone, Debug)]
struct Guessing<B: Backend> {
    /// Its own keys and values, a row a position.
    cache: Qwen4Cache<B>,
    /// The streams the last pass left (`[1, 1, held_rows, streams * hidden]`, F32): a pass of guesses'
    /// rows, or a chunk's last token's and a step's one row in each.
    seen: Tensor<B, 4>,
}

impl<B: Backend> Qwen4Cache<B> {
    /// The model's own state, a guesser's apart: the hybrid cache's, the indexers' keys and group
    /// keys, the n-gram layer's convolution inputs, then the held updates.
    fn own_state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self.hybrid.state();
        state.extend(self.index_keys.iter().flat_map(|c| c.state()));
        state.extend(self.pooled.iter().cloned());
        state.extend(self.ple.iter().cloned());
        state.extend(self.held.iter().cloned());
        state
    }

    fn set_own_state(&mut self, mut state: Vec<Tensor<B, 4>>) {
        let at = state.len().checked_sub(self.held.len());
        let held = state.split_off(at.expect("the held updates"));
        for (new, old) in held.into_iter().zip(&mut self.held) {
            assert_eq!(new.dims(), old.dims(), "the held updates' shape");
            *old = new;
        }
        if let Some(ple) = &mut self.ple {
            let new = state.pop().expect("the n-gram layer's state");
            assert_eq!(new.dims(), ple.dims(), "the n-gram state's shape");
            *ple = new;
        }
        let at = state
            .len()
            .checked_sub(self.pooled.len())
            .expect("the group keys");
        for (new, old) in state.split_off(at).into_iter().zip(&mut self.pooled) {
            assert_eq!(new.dims(), old.dims(), "the group keys' shape");
            *old = new;
        }
        if let Some(keys) = &mut self.index_keys {
            let n = 2 * keys.layers();
            let at = state.len().checked_sub(n).expect("the indexers' keys");
            keys.set_state(state.split_off(at));
        }
        self.hybrid.set_state(state);
    }
}

impl<B: Backend> FixedShapeCache<B> for Qwen4Cache<B> {
    fn max_len(&self) -> usize {
        self.hybrid.max_len()
    }

    /// The model's own state, then its guesser's keys and the streams it is to guess from.
    fn state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self.own_state();
        if let Some(g) = &self.guessing {
            state.extend(g.cache.state());
            state.push(g.seen.clone());
        }
        state
    }

    fn set_state(&mut self, mut state: Vec<Tensor<B, 4>>) {
        let own = self.own_state().len();
        if let Some(g) = &mut self.guessing {
            let seen = state.pop().expect("the streams a guess is made from");
            assert_eq!(seen.dims(), g.seen.dims(), "the guesser's streams' shape");
            g.seen = seen;
            g.cache.set_state(state.split_off(own));
        }
        self.set_own_state(state);
    }

    /// The DeltaNets' and the n-gram layer's. The indexers' keys and group keys hold a row a
    /// position and a group, and the held updates are no part of a sequence that has none pending
    /// ([`Qwen4::settle_held`]).
    fn running(&self) -> Vec<usize> {
        let mut running = self.hybrid.running();
        let ple = self.own_state().len() - self.held.len();
        running.extend(self.ple.iter().map(|_| ple - 1));
        running
    }

    /// The held updates and the streams a guess is made from.
    fn passing(&self) -> Vec<usize> {
        let own = self.own_state().len();
        let seen = self.guessing.iter().map(|_| self.state().len() - 1);
        (own - self.held.len()..own).chain(seen).collect()
    }
}

impl<B: Backend> Qwen4<B> {
    /// An empty [`Qwen4Cache`] for `max_len` positions: keys and values in `kv`, the rotary table
    /// and the DeltaNets' convolution inputs in F32 (the stream's), every other state F32.
    pub fn fixed_cache(&self, max_len: usize, kv: DType, device: &B::Device) -> Qwen4Cache<B> {
        let m = &self.config.mixer;
        let convs = self
            .layers
            .iter()
            .filter(|l| l.linear_attn.is_some())
            .map(|_| DType::F32);
        // Kept whole on each card of a tensor-parallel device: the attention runs replicated
        // there (only the routed experts are dealt, by expert), as Inkling's.
        let index_layers = self.layers.iter().filter(|l| l.indexer.is_some()).count();
        let selects = index_layers > 0 && max_len > self.config.dense_limit();
        let hybrid = HybridCache::new(
            m,
            self.span.clone(),
            convs,
            max_len,
            DType::F32,
            (kv, true),
            (selects && max_len >= self.blocks_from).then_some(self.config.indexer_compress),
            device,
        );
        let ple = self.layers.iter().find_map(|l| l.ple.as_ref()).map(|ple| {
            assert!(max_len >= ple.past(), "a cache of {max_len} positions");
            ple.state(1, device).unsqueeze_dim::<4>(1)
        });
        let index_keys = selects.then(|| {
            let layout = CacheLayout::for_heads(1, self.config.indexer_dim);
            FixedCache::zeros_whole_in(
                index_layers.div_ceil(2),
                layout,
                max_len,
                DType::F32,
                device,
            )
        });
        let c = self.config.indexer_compress;
        let pooled = match index_keys {
            Some(_) => {
                assert_eq!(
                    max_len % c,
                    0,
                    "a cache of {max_len} positions in groups of {c}"
                );
                let shape = [1, 1, max_len / c, self.config.indexer_dim];
                (0..index_layers)
                    .map(|_| Tensor::zeros(shape, (device, DType::F32)))
                    .collect()
            }
            None => Vec::new(),
        };
        let held = match self.held_rows {
            0 => Vec::new(),
            t => {
                let nets = self.layers.iter().filter(|l| l.linear_attn.is_some());
                let nets = nets.map(|_| GatedDeltaNet::<B>::held_width(m));
                nets.chain(ple.iter().map(|_| self.config.streams()))
                    .map(|w| Tensor::zeros([1, 1, t, w], (device, DType::F32)))
                    .collect()
            }
        };
        let guessing = self.guesser().map(|mtp| {
            let seen = [1, 1, self.held_rows, self.config.streams()];
            Box::new(Guessing {
                cache: mtp.layer().fixed_cache(max_len, kv, device),
                seen: Tensor::zeros(seen, (device, DType::F32)),
            })
        });
        Qwen4Cache {
            hybrid,
            index_keys,
            index_layers,
            pooled,
            ple,
            held,
            guessing,
        }
    }

    /// The width of the host's n-gram rows, 0 where the layer that reads them is not here.
    fn host_rows_width(&self) -> usize {
        match self.span.contains(&self.config.ple_layer) {
            true => self.config.ple_dim,
            false => 0,
        }
    }

    /// One fixed-shape pass over `cache` of the layers here: `enter`, the tokens (`[1, t]`) or the
    /// streams the layers before left (`[t, streams]`), at `at` with the tokens' host rows `rows`
    /// (`[1, t, ple_dim]`), attending to the cache's first `len` positions. The logits `[1, vocab]`
    /// of the step's token or the chunk's row `last` (a held pass's, `[t, vocab]`, of every token), or before the last layers the streams
    /// `[t, streams]`, and the new state. Each row's arithmetic is [`Self::streams`]'.
    ///
    /// `next`: the token after each row (`[1, t]`), a chunk's for the guesser, whose keys it writes.
    fn fixed(
        &self,
        enter: Enter<B>,
        rows: Option<Tensor<B, 3>>,
        at: At<B>,
        next: Option<Tensor<B, 2, Int>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> Passed<B> {
        let mut pass = self.layers_pass(enter, rows, at.clone(), len, cache, false);
        let (Some(mtp), Some(g)) = (self.guesser(), &cache.guessing) else {
            return pass;
        };
        let _s = section::<B>(&g.seen.device(), "guesser");
        let streams = pass.streams.clone().expect("the last layers' streams");
        let row = match &at {
            At::Held { .. } => streams.clone(),
            At::Step(_) => streams.clone().repeat_dim(0, self.held_rows),
            At::Chunk { last, .. } => {
                let row = streams.clone().select(0, last.clone());
                row.repeat_dim(0, self.held_rows)
            }
        };
        pass.state.extend(match (at, next) {
            (At::Chunk { start, .. }, Some(next)) => {
                let x = Enter::Streams(mtp.fused(streams, next));
                let at = At::Held { start };
                (mtp.layer().layers_pass(x, None, at, len, &g.cache, true)).state
            }
            _ => g.cache.state(),
        });
        pass.state.push(row.reshape(g.seen.dims()));
        pass
    }

    /// The guesser's tokens after `chosen[last]`, the model's greedy choice for each by the guesser's
    /// layer, each `[1, 1]`; and the new state. `chosen` (`[1, held_rows]`) are the tokens after each
    /// row of the last pass, the first at position `start` (`[1]`); past `last` (`[1]`) they are
    /// anything: what those rows write is written again before anything reads it.
    fn guesses_after(
        &self,
        chosen: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 4>>) {
        let mtp = self.guesser().expect("a guesser");
        let mut g = *cache.guessing.clone().expect("a cache with a guesser's");
        let mut x = mtp.fused(
            g.seen
                .clone()
                .reshape([self.held_rows, self.config.streams()]),
            chosen,
        );
        let mut at = start.clone();
        let mut guesses = Vec::new();
        for i in 1..self.held_rows {
            let held = At::Held { start: at };
            let pass =
                (mtp.layer()).layers_pass(Enter::Streams(x), None, held, len, &g.cache, false);
            g.cache.set_state(pass.state);
            let (mut out, mut own) = (pass.out, pass.streams.expect("the layer's streams"));
            if i == 1 {
                (out, own) = (out.select(0, last.clone()), own.select(0, last.clone()));
            }
            let guess = crate::generate::greedy(out);
            guesses.push(guess.clone());
            at = start.clone() + last.clone() + i as i64;
            x = match i + 1 < self.held_rows {
                true => mtp.fused(own, guess),
                false => break,
            };
        }
        let mut state = cache.own_state();
        state.extend(g.cache.state());
        state.push(g.seen);
        (guesses, state)
    }

    /// The layers' pass. With `keys_only` an attention layer's keys and values alone: the state of
    /// the one layer of a guesser that nothing is asked of yet.
    fn layers_pass(
        &self,
        enter: Enter<B>,
        rows: Option<Tensor<B, 3>>,
        at: At<B>,
        len: usize,
        cache: &Qwen4Cache<B>,
        keys_only: bool,
    ) -> Passed<B> {
        let cfg = &self.config;
        let m = &cfg.mixer;
        let ([n, t], dev) = match &enter {
            Enter::Tokens(tokens) => (tokens.dims(), tokens.device()),
            Enter::Streams(x) => ([1, x.dims()[0]], x.device()),
        };
        let max_len = cache.max_len();
        assert!(
            n == 1 && t <= len && len <= max_len,
            "{t} tokens attending to {len} of {max_len} positions"
        );
        let embed = section::<B>(&dev, "embed");
        let mut x = match enter {
            Enter::Tokens(tokens) => self.embedded(tokens),
            Enter::Streams(x) => x.reshape([1, t, cfg.streams()]),
        };
        drop(embed);
        let positions = section::<B>(&dev, "positions");
        // The indexers' keys: written every pass of a long cache, the selection computed only
        // where the pass attends past the dense range.
        let sparse = len > cfg.dense_limit();
        // Each query reads its chosen groups' rows alone ([`ChosenKeys`]), a chunk's where the
        // card has that attention as one op; elsewhere a chunk reads the cache under a mask.
        let (c, k) = (
            cfg.indexer_compress,
            cfg.indexer_budget / cfg.indexer_compress,
        );
        let by_row = || {
            let shape = burn_tt::ChosenShape {
                kv: m.kv_heads,
                per: m.heads / m.kv_heads,
                d: m.head_dim,
                ids: ChosenKeys::<B>::rows_of(c, k) / c,
            };
            cache.hybrid.kv().is_some_and(|kv| {
                matches!(kv.layout(), CacheLayout::Blocks { block, .. } if block == c)
                    && burn_tt::attention_chosen_runs::<B>(&dev, shape, kv.dtype())
            })
        };
        let gathers = sparse
            && cache.index_keys.is_some()
            && len % c == 0
            && max_len % c == 0
            && (matches!(at, At::Step(_)) || by_row());
        // No query, so no mask either.
        let gathers = gathers || keys_only;
        let (at_all, recurrent) = cache.hybrid.fixed_at(m, &at, t, len, !gathers);
        let holds = matches!(at, At::Held { .. });
        let mut held_new = Vec::new();

        // The n-gram layer's state: zeros for a chunk from position 0; a padded chunk's ends at
        // its prompt's last token.
        let (mut ple_state, ending) = match &cache.ple {
            None => (None, After::Advanced),
            Some(state) => {
                let [_, _, past, width] = state.dims();
                let mut state = state.clone().reshape([1, past, width]);
                let ending = match &at {
                    At::Step(_) => After::Advanced,
                    At::Held { .. } => After::Inputs,
                    At::Chunk { start, last, mask } => {
                        let fresh = start.clone().equal_elem(0).reshape([1, 1, 1]);
                        state = state.mask_fill(fresh.expand([1, past, width]), 0.0);
                        match mask {
                            true => After::Ending(crate::short_conv::carry(
                                cache.hybrid.positions(),
                                last,
                                past,
                            )),
                            false => After::Advanced,
                        }
                    }
                };
                (Some(state), ending)
            }
        };

        let kv = cache.hybrid.kv().map_or_else(Vec::new, |kv| kv.state());
        let (mut kv_new, mut rec_new) = (Vec::with_capacity(kv.len()), Vec::new());
        let index = cache.index_keys.as_ref().map(|keys| {
            let write = match &at {
                At::Step(position) => keys.step_write_rows(position.clone(), len),
                // The keys' and values' write's causal mask: the same chunk over the same
                // positions, not built again.
                At::Chunk { start, .. } | At::Held { start } if gathers => {
                    keys.chunk_write_rows(start.clone(), t, len).0
                }
                At::Chunk { start, .. } | At::Held { start } => match &at_all.attend {
                    Some(attend) => keys.chunk_write_sharing(start.clone(), t, len, attend.later()),
                    None => keys.chunk_write_within(start.clone(), t, len).0,
                },
            };
            (write, keys.state())
        });
        // Each query's visible positions, those its causal mask leaves: its own and every one
        // before it, at most `len` (a padding row at or past `len` sees them all). Once a pass,
        // only where the pass selects.
        let visible = index.as_ref().filter(|_| sparse && !keys_only).map(|_| {
            let own = match &at {
                At::Step(position) => position.clone(),
                At::Chunk { start, .. } | At::Held { start } => {
                    start.clone().expand([t]) + cache.hybrid.positions().clone().narrow(0, 0, t)
                }
            };
            own.add_scalar(1).clamp_max(len as i64)
        });
        let chosen = visible
            .as_ref()
            .filter(|_| gathers)
            .map(|visible| ChosenKeys::new(visible.clone(), len, c, k));
        // The groups whose last row the pass writes (6.12): of rows `s .. s + t`, at most
        // `ceil(t / c)` groups from `s / c` on, whatever the alignment, all below the cache's end.
        // Their raw keys' rows and rotary rows, made once a pass. A group the pass touches but
        // does not complete is rewritten by the pass that does. Only a selecting pass writes them:
        // in the dense range they would cost every step (1% of a short one) and nothing reads
        // them, so a generator catches the cache up before the first selecting pass after a dense
        // one ([`FixedShapeDecoder::caught_up`]).
        let touched = t.div_ceil(c);
        let groups = index.as_ref().filter(|_| sparse).map(|_| {
            let start = match &at {
                At::Step(position) => position.clone(),
                At::Chunk { start, .. } | At::Held { start } => start.clone(),
            };
            let device = start.device();
            let at = start.div_scalar(c as i64).expand([touched])
                + Tensor::<B, 1, Int>::arange(0..touched as i64, &device);
            let first = at.clone().mul_scalar(c as i64);
            let rows = (first.clone().reshape([touched, 1]).expand([touched, c])
                + Tensor::<B, 1, Int>::arange(0..c as i64, &device)
                    .reshape([1, c])
                    .expand([touched, c]))
            .reshape([touched * c]);
            let rope = cache.hybrid.rope().at(first);
            (at.reshape([touched, 1]), rows, rope)
        });
        drop(positions);
        let mut index_new = Vec::new();
        let mut pooled_new = Vec::new();
        let (mut kv_at, mut rec_at) = (0, 0);
        let mut pending_mlp: Option<(Tensor<B, 3>, Tensor<B, 3>)> = None;
        'layers: for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let state = ple_state.as_mut().expect("an n-gram state");
                let rows = rows.clone().expect("the host's n-gram rows");
                let delta = match pending_mlp.take() {
                    Some((y, w)) => {
                        let _s = section::<B>(&dev, "ple");
                        let (x_next, delta) = ple.write_and_forward(x, y, w, rows, state, &ending);
                        x = x_next;
                        delta
                    }
                    None => {
                        let _s = section::<B>(&dev, "ple");
                        ple.forward(x.clone(), rows, state, &ending)
                    }
                };
                x = x + delta;
            }
            // After the n-gram part, which the whole model runs once, whatever its layers.
            let (kind, here, of) = m.layer_kind(self.span.start + i, self.span());
            let _layer = burn_tt::profile::layer::<B>(&dev, kind, here, of);
            let attn_in = section::<B>(&dev, "attn.in");
            let (h, w) = match pending_mlp.take() {
                Some((y, w_prev)) => {
                    let (x_next, h, w) = layer.attn_hyper_connection.write_and_read(x, y, w_prev);
                    x = x_next;
                    (h, w)
                }
                None => layer.attn_hyper_connection.read(x.clone()),
            };
            drop(attn_in);
            let y = 'mixer: {
                match (&layer.linear_attn, &layer.self_attn) {
                    (Some(net), None) => {
                        rec_at += 2;
                        let (a, b) = (recurrent[rec_at - 2].clone(), recurrent[rec_at - 1].clone());
                        let [_, _, past, c] = a.dims();
                        let mut conv = a.clone().reshape([1, past, c]);
                        if holds {
                            let (y, held) = net.forward_held(m, h, &conv, &b, self.delta_blocks);
                            rec_new.extend([a, b]);
                            held_new.push(held.unsqueeze_dim::<4>(1));
                            break 'mixer y;
                        }
                        let mut s = b;
                        let y = net.forward(
                            m,
                            h,
                            &mut conv,
                            &mut s,
                            at_all.padding.as_ref(),
                            self.delta_blocks,
                        );
                        rec_new.extend([conv.reshape([1, 1, past, c]), s]);
                        y
                    }
                    (None, Some(attn)) => {
                        kv_at += 2;
                        let index_section = section::<B>(&dev, "attn.index");
                        let (a, b) = (kv[kv_at - 2].clone(), kv[kv_at - 1].clone());
                        let write = at_all
                            .attend
                            .as_ref()
                            .expect("a write for an attention layer");
                        // The chosen groups' ids, or the mask over the cache.
                        let (mut ids, mut mask) = (None, None);
                        if let (Some(indexer), Some((index_write, keys))) = (&layer.indexer, &index)
                        {
                            let (new, q) = {
                                let queries = sparse && !keys_only;
                                indexer.project(cfg, h.clone(), &at_all.rope, queries)
                            };
                            let new = index_write.write(keys[index_new.len()].clone(), new);
                            // The touched groups' keys, written over the cache's where the pass
                            // selects; the cache's as they are where it does not.
                            let old = cache.pooled[pooled_new.len()].clone();
                            let d = cfg.indexer_dim;
                            let pooled = match &groups {
                                Some((at, rows, rope)) => {
                                    let raw = new
                                        .clone()
                                        .reshape([max_len, d])
                                        .select(0, rows.clone())
                                        .reshape([1, 1, touched * c, d]);
                                    let fresh =
                                        indexer.pool(cfg, raw, rope).reshape([touched, 1, d]);
                                    let [_, _, slots, _] = old.dims();
                                    old.reshape([slots, 1, d])
                                        .scatter_nd(at.clone(), fresh, IndexingUpdateOp::Assign)
                                        .reshape([1, 1, slots, d])
                                }
                                None => old,
                            };
                            pooled_new.push(pooled.clone());
                            index_new.push(new);
                            if let Some(q) = q {
                                let grouped = pooled.slice([0..1, 0..1, 0..len / c, 0..d]);
                                if let Some(chosen) = &chosen {
                                    ids = Some(chosen.choose(indexer.scores(q, grouped)));
                                } else {
                                    let visible = visible.clone().expect("a selecting pass");
                                    let skip = indexer.unselected(cfg, q, grouped, len, visible);
                                    let skip = skip.reshape([1, 1, t, len]);
                                    mask = Some(write.later().bool_or(skip));
                                }
                            }
                        }
                        if keys_only {
                            drop(index_section);
                            let (k, v) = attn.keys_fixed(m, h, &at_all.rope, a, b, write);
                            kv_new.extend([k, v]);
                            continue 'layers;
                        }
                        let mask = match &ids {
                            Some(_) => None,
                            None => Some(mask.unwrap_or_else(|| write.later())),
                        };
                        let reads = match (&chosen, ids, &mask) {
                            (Some(chosen), Some(ids), _) => Reads::Chosen(chosen, ids),
                            (_, _, Some(mask)) => Reads::Prefix(mask),
                            _ => unreachable!("ids are a choice's, and else there is a mask"),
                        };
                        drop(index_section);
                        let _s = section::<B>(&dev, "attn.core");
                        let (y, k, v) =
                            attn.forward_fixed(m, h, &at_all.rope, a, b, write, reads, true);
                        kv_new.extend([k, v]);
                        y
                    }
                    _ => unreachable!("a layer has one mixer"),
                }
            };
            let mlp_in = section::<B>(&dev, "mlp.in");
            let (x_next, h, w) =
                layer
                    .mlp_hyper_connection
                    .write_and_read(x, y, w.expect("a block's read"));
            x = x_next;
            drop(mlp_in);
            let y = self.moe(i, h);
            pending_mlp = Some((y, w.expect("a block's read")));
        }
        let hidden = m.hidden;
        let mut streams = None;
        let out = match self.lm_head {
            _ if keys_only => x.reshape([t, cfg.streams()]),
            Some(_) => {
                let last_section = section::<B>(&dev, "final");
                let mixed = match pending_mlp.take() {
                    Some((y, w)) => {
                        let mixer = self.hyper_connection_mixer.as_ref();
                        let mixer = mixer.expect("the last layers' mixer");
                        let (left, mixed, _) = mixer.write_and_read(x, y, w);
                        streams = Some(left.reshape([t, cfg.streams()]));
                        mixed
                    }
                    None => self.mixed(x),
                };
                let row = match at {
                    At::Step(_) => mixed.reshape([1, hidden]),
                    At::Held { .. } => mixed.reshape([t, hidden]),
                    At::Chunk { last, .. } => mixed
                        .reshape([t, hidden])
                        .select(0, last)
                        .reshape([1, hidden]),
                };
                drop(last_section);
                let _head = section::<B>(&dev, "head");
                row.matmul(self.head_weight())
            }
            None => {
                if let Some((y, w)) = pending_mlp.take() {
                    let _s = section::<B>(&dev, "mlp.out");
                    x = write(x, y, w);
                }
                x.reshape([t, cfg.streams()])
            }
        };
        kv_new.extend(rec_new);
        if let Some((_, keys)) = index {
            // A spare layer (an odd count of attention layers) is carried as it is.
            index_new.extend(keys.into_iter().skip(cache.index_layers));
            kv_new.extend(index_new);
            kv_new.extend(pooled_new);
        }
        if let Some(state) = ple_state {
            match (&cache.ple, holds) {
                (Some(old), true) => {
                    kv_new.push(old.clone());
                    held_new.push(state.unsqueeze_dim::<4>(1));
                }
                _ => kv_new.push(state.unsqueeze_dim::<4>(1)),
            }
        }
        kv_new.extend(match holds {
            true => held_new,
            false => cache.held.clone(),
        });
        Passed {
            out,
            streams,
            state: kv_new,
        }
    }

    /// `cache`'s state past the first `kept` (`[1]`, 0 to all) tokens of its last held pass
    /// ([`Self::held_pass`]), one tensor for each of the cache's, in its order: the recurrent states
    /// take those tokens' updates and no others'. The keys and values need nothing: what the
    /// refused tokens wrote lies past the sequence's end, masked until it is written again. After it
    /// nothing is pending (`kept` 0 until the next held pass).
    pub fn settle_held(&self, kept: Tensor<B, 1, Int>, cache: &Qwen4Cache<B>) -> Vec<Tensor<B, 4>> {
        let m = &self.config.mixer;
        let mut state = cache.state();
        assert!(!cache.held.is_empty(), "a cache with room for held updates");
        let last = kept.sub_scalar(1);
        let refused = cache.hybrid.padding_after(m, &last, self.held_rows);
        let running = cache.running();
        let nets = self.layers.iter().filter_map(|l| l.linear_attn.as_ref());
        let flat = |t: &Tensor<B, 4>| {
            let [_, _, rows, w] = t.dims();
            t.clone().reshape([1, rows, w])
        };
        for ((net, held), at) in nets.zip(&cache.held).zip(running.chunks(2)) {
            let (mut conv, mut s) = (flat(&state[at[0]]), state[at[1]].clone());
            net.settle(
                m,
                flat(held),
                &refused,
                &mut conv,
                &mut s,
                self.delta_blocks,
            );
            state[at[0]] = conv.unsqueeze_dim::<4>(1);
            state[at[1]] = s;
        }
        if let Some(ple) = &cache.ple {
            let held = cache.held.last().expect("the n-gram layer's inputs");
            let mut conv = flat(ple);
            let past = conv.dims()[1];
            let rows = crate::short_conv::carry(cache.hybrid.positions(), &last, past);
            After::Ending(rows).advance(&mut conv, flat(held));
            state[*running.last().expect("the n-gram state")] = conv.unsqueeze_dim::<4>(1);
        }
        state
    }

    /// A pass of [`Self::set_held_rows`]' tokens (as [`Enter`]) from `start` (`[1]`) that may yet be
    /// refused, over a cache with nothing pending ([`Self::settle_held`]): the logits after each,
    /// `[t, vocab]` (before the last layers their streams `[t, streams]`), and the new state, whose
    /// recurrent states are the old ones and whose held updates are these tokens'.
    pub fn held_pass(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> Passed<B> {
        self.fixed(enter, rows, At::Held { start }, None, len, cache)
    }
}

impl<B: Backend> StagedDecoder<B> for Qwen4<B> {
    fn ends(&self) -> [bool; 2] {
        [self.embed_tokens.is_some(), self.lm_head.is_some()]
    }

    fn width(&self) -> usize {
        self.config.streams()
    }

    fn chunk_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let at = At::Chunk {
            start,
            last,
            mask: true,
        };
        self.fixed(enter, rows, at, None, len, cache).outputs()
    }

    fn step_from(
        &self,
        enter: Enter<B>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.fixed(enter, rows, At::Step(position), None, len, cache)
            .outputs()
    }

    fn guesses(&self) -> usize {
        self.guesser().map_or(0, |_| self.held_rows - 1)
    }

    fn chunk_before(
        &self,
        enter: Enter<B>,
        [start, last]: [Tensor<B, 1, Int>; 2],
        next: Tensor<B, 2, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let at = At::Chunk {
            start,
            last,
            mask: true,
        };
        self.fixed(enter, rows, at, Some(next), len, cache)
            .outputs()
    }

    fn round_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let mut settled = cache.clone();
        settled.set_state(self.settle_held(kept, cache));
        self.held_pass(enter, start, rows, len, &settled).outputs()
    }

    fn guess(
        &self,
        chosen: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 4>>) {
        self.guesses_after(chosen, start, last, len, cache)
    }
}

impl<B: Backend> FixedShapeDecoder<B> for Qwen4<B> {
    type Cache = Qwen4Cache<B>;

    fn numerics(&self) -> Option<burn_tt::Numerics> {
        self.numerics
    }

    /// All that is skipped as no parameter, but what is made from the rest. A model of random weights keeps
    /// none.
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        (!self.files.is_empty()).then(|| burn_tt::snapshot::Identity {
            model: format!(
                "Qwen4 {:?} {:?} {:?} {} {} {} {}",
                self.config,
                self.span,
                self.zeros,
                self.delta_blocks,
                self.blocks_from,
                self.held_rows,
                self.guesser.is_some()
            ),
            files: self.files.clone(),
        })
    }

    /// The keys and values BF16 under the performance contract, else F32.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> Qwen4Cache<B> {
        let kv = match self.numerics {
            Some(burn_tt::Numerics::Performance) => DType::BF16,
            _ => DType::F32,
        };
        self.fixed_cache(max_len, kv, device)
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.chunk_with(tokens, start, last, None, len, cache)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.step_with(token, position, None, len, cache)
    }

    /// Past the dense range, where a pass selects: only such a pass writes the group keys (6.12).
    fn catch_up_past(&self, max_len: usize) -> Option<usize> {
        let indexed = self.layers.iter().any(|l| l.indexer.is_some());
        let limit = self.config.dense_limit();
        (indexed && max_len > limit).then_some(limit)
    }

    /// Every group a pass in the dense range can write a row of, its keys pooled from the raw keys
    /// the passes wrote (a group not yet complete pooled from whatever its rows hold, finite, and
    /// rewritten by the pass that completes it): what a selecting pass would have left there,
    /// bit for bit.
    fn caught_up(&self, cache: &Qwen4Cache<B>) -> Vec<Tensor<B, 4>> {
        let cfg = &self.config;
        let (c, d) = (cfg.indexer_compress, cfg.indexer_dim);
        let max_len = cache.max_len();
        let groups = cfg.dense_limit().div_ceil(c);
        let keys = cache
            .index_keys
            .as_ref()
            .expect("a long cache's keys")
            .state();
        let indexers = self.layers.iter().filter_map(|l| l.indexer.as_ref());
        let pooled: Vec<_> = indexers
            .zip(keys)
            .zip(&cache.pooled)
            .map(|((indexer, raw), old)| {
                let raw = raw
                    .reshape([1, 1, max_len, d])
                    .slice([0..1, 0..1, 0..groups * c, 0..d]);
                let fresh = indexer.pool_prefix(cfg, raw, cache.hybrid.rope());
                let [_, _, slots, _] = old.dims();
                match slots - groups {
                    0 => fresh,
                    _ => Tensor::cat(
                        vec![fresh, old.clone().slice([0..1, 0..1, groups..slots, 0..d])],
                        2,
                    ),
                }
            })
            .collect();
        assert_eq!(
            pooled.len(),
            cache.pooled.len(),
            "a group key state a layer"
        );
        let mut state = cache.own_state();
        let end = state.len() - cache.held.len() - usize::from(cache.ple.is_some());
        state.splice(end - pooled.len()..end, pooled);
        if let (Some(mtp), Some(g)) = (self.guesser(), &cache.guessing) {
            state.extend(mtp.layer().caught_up(&g.cache));
            state.push(g.seen.clone());
        }
        state
    }

    fn held_rows(&self) -> usize {
        self.held_rows
    }

    fn round_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.round_from(Enter::Tokens(tokens), start, kept, rows, len, cache)
    }

    fn settled(&self, kept: Tensor<B, 1, Int>, cache: &Qwen4Cache<B>) -> Vec<Tensor<B, 4>> {
        self.settle_held(kept, cache)
    }

    /// The n-gram rows, `ple_dim` a token, where the model has its n-gram layer.
    fn host_rows(&self) -> usize {
        self.host_rows_width()
    }

    fn prefetch_host_rows(&self, tokens: &[i32]) {
        if self.host_rows() == 0 {
            return;
        }
        if let Some(table) = &self.table {
            let ids = self.hash.ids(&mut self.hash.context(), &host_ids(tokens));
            table.clone().prefetch(ids);
        }
    }

    fn host_input(&self, history: &[i32], tokens: &[i32]) -> Vec<f32> {
        let table = self.table.as_ref().expect("the n-gram table");
        let mut context = self.hash.context_after(&host_ids(history));
        let ids = self.hash.ids(&mut context, &host_ids(tokens));
        table.lookup(&ids).into_iter().map(bf16).collect()
    }

    fn chunk_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.chunk_from(Enter::Tokens(tokens), start, last, rows, len, cache)
    }

    fn step_with(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.step_from(Enter::Tokens(token), position, rows, len, cache)
    }
}

impl<B: burn_tt::storage::StorageBackend> Qwen4<B> {
    /// Every layer's experts made dense matrices on the module from the bank (`[hidden, experts
    /// ff]` for `gate` and `up`, `[experts ff, hidden]` for `down`), stored in `format` (F32, or a
    /// block floating-point format the card's products read where it lies): what the card
    /// computes the MoE with. With `halves`, each half of the experts closed by a zero block, and
    /// on a tensor-parallel device each matrix dealt by expert as soon as it is on the card
    /// (`burn_tt::tp::place_experts`, before its stored format lays it out). A layer's three F32
    /// matrices pass through the host one at a time.
    pub fn with_dense_experts(mut self, format: Format, halves: bool) -> Self {
        let bank = self.bank.take().expect("a bank to read the experts from");
        let device = self.device();
        self.zeros = halves_or_none(halves);
        let layout = self.layout();
        let hidden = self.config.mixer.hidden;
        let first = self.span.start;
        for (i, l) in self.layers.iter_mut().enumerate() {
            l.mlp.dense = vec![dense_layer(
                &bank,
                first + i,
                layout,
                hidden,
                format,
                &device,
            )];
        }
        self
    }

    /// The pretrained checkpoint on `device` as inference runs it under the numeric contract
    /// `numerics` (ADR 0006), its first `config.mixer.layers` layers:
    ///
    /// - the routed experts dense matrices ([`Self::with_dense_experts`]): F32 under the reference
    ///   contract, BFP8 under the performance contract; with `halves`, in two halves, dealt by
    ///   expert over a tensor-parallel device's two cards;
    /// - every other matrix as [`storage_plan`] says, and the KV cache BF16 under the performance
    ///   contract.
    ///
    /// The experts are stored before anything else is on the card (each layer's F32 matrices go
    /// up to be stored one at a time, and the next fits the hole one leaves: Inkling's lesson,
    /// `inkling::Inkling::pretrained_for_inference`). The other matrices are loaded as the file's
    /// BF16 values and stored one at a time after `prepare` fuses them.
    pub fn pretrained_for_inference(
        config: &Qwen4Config,
        weights: &str,
        files: &[&str],
        numerics: burn_tt::Numerics,
        halves: bool,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let span = 0..config.mixer.layers;
        let zeros = halves_or_none(halves);
        Self::stage_for_inference(config, span, weights, files, numerics, zeros, device)
    }

    /// [`Self::pretrained_for_inference`] of layers `span` alone: a pipeline's stage
    /// ([`crate::pipeline::TracedPipeline`]), nothing of the other layers on `device`. A stage's
    /// experts are whole on its card, with [`Zeros::Last`] for its route tables' unused pages.
    pub fn stage_for_inference(
        config: &Qwen4Config,
        span: Range<usize>,
        weights: &str,
        files: &[&str],
        numerics: burn_tt::Numerics,
        zeros: Zeros,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        let paths: Vec<PathBuf> = weights_files(weights, files);
        let bank = Arc::new(ExpertBank::open(&paths, config)?);
        let layout = ExpertLayout {
            experts: config.experts,
            ff: config.expert_ff,
            zeros,
        };
        let format = experts_format(numerics).unwrap_or(Format::F32);
        let dense: Vec<DenseExperts<B>> = span
            .clone()
            .map(|i| dense_layer(&bank, i, layout, config.mixer.hidden, format, device))
            .collect();
        drop(bank);
        let (model, loaded) = Self::load(config, span, &paths, false, device)?;
        let mut model = crate::quant::apply(model, &storage_plan(numerics), &crate::quant::Native);
        for (l, d) in model.layers.iter_mut().zip(dense) {
            l.mlp.dense = vec![d];
        }
        model.zeros = zeros;
        model.numerics = Some(numerics);
        model.delta_blocks = delta_blocks(numerics);
        Ok((model, loaded))
    }

    /// [`Self::pretrained_for_inference`] of Qwen4-35B-A3B's first `layers` layers.
    pub fn qwen4_35b_a3b_for_inference(
        layers: usize,
        numerics: burn_tt::Numerics,
        halves: bool,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained_for_inference(
            &QWEN4_35B_A3B.with_layers(layers),
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            numerics,
            halves,
            device,
        )
    }
}

/// Layer `layer`'s experts from `bank` as one [`DenseExperts`] on `device` in `layout`, stored in
/// `format`: each matrix passes through the card as F32 once, one at a time. With the halves'
/// layout each is dealt by expert as soon as it is on the card (on two cards a layer's matrices
/// whole on both would not fit beside the others'; on one card nothing), before its stored format
/// lays it out for the products: each card's half is then stored on its own.
/// The model code's section on `device` for the ops queued until it is dropped
/// ([`burn_tt::profile::section`], `TT_SECTIONS=1`; nothing otherwise).
fn section<B: Backend>(device: &B::Device, name: &'static str) -> burn_tt::profile::Section {
    burn_tt::profile::section::<B>(device, name)
}

pub(super) fn dense_layer<B: burn_tt::storage::StorageBackend>(
    bank: &Arc<ExpertBank>,
    layer: usize,
    layout: ExpertLayout,
    hidden: usize,
    format: Format,
    device: &B::Device,
) -> DenseExperts<B> {
    use burn_tt::storage::TensorStorageExt;
    let (h, ff, e) = (hidden, layout.ff, layout.experts);
    let blocks = layout.blocks();
    // To a block format on one card each goes straight from the file, packed as it is read.
    if layout.zeros != Zeros::Halves && matches!(format, Format::Bfp8 | Format::Bfp4 | Format::Bfp2)
    {
        let [gate, up, down] = [(0, 1), (1, 1), (2, 0)].map(|(which, dim)| {
            let inner = Projection {
                bank: bank.clone(),
                layer,
                which,
            };
            let source = Arc::new(LaidOut { layout, inner, dim });
            burn_tt::storage::from_source::<B>(source, format.storage(), device)
        });
        return DenseExperts::new(gate, up, down);
    }
    let [gate, up, down] = bank.dense(layer);
    let store = |v: Vec<f32>, r: usize, c: usize, dim: usize| {
        let t = Tensor::<B, 2>::from_data(TensorData::new(v, [r, c]), device);
        if layout.zeros == Zeros::Halves {
            burn_tt::tp::place_experts(&t, dim, e)
                .unwrap_or_else(|err| panic!("layer {layer}'s experts dealt by expert: {err}"));
        }
        match format {
            Format::F32 => t,
            _ => t.with_storage(format.storage()),
        }
    };
    DenseExperts::new(
        store(layout.lay_out(gate, h, e * ff, 1), h, blocks * ff, 1),
        store(layout.lay_out(up, h, e * ff, 1), h, blocks * ff, 1),
        store(layout.lay_out(down, e * ff, h, 0), blocks * ff, h, 0),
    )
}

/// `TT_ROUTER_COMPARE=1` (`step305_qwen4::probe_router_matmul_expert_sets` only, eager; the tool
/// for any later change to the router): each prompt chunk's logits also as the SFPU's products,
/// the reference contract's, both downloaded, and printed: the rows whose top-`k` expert set the
/// matmul changes, the largest logit difference, and the near ties, rows whose `k`-th and next
/// logits (the SFPU's) are closer than that row's largest difference.
fn router_compare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TT_ROUTER_COMPARE").as_deref() == Ok("1"))
}

fn compare_router<B: Backend>(
    layer: usize,
    logits: &Tensor<B, 2>,
    flat: &Tensor<B, 2>,
    weight: &Tensor<B, 2>,
    k: usize,
) {
    let sfpu = burn_tt::row_products(flat, weight).expect("the SFPU's products take the router");
    let [rows, experts] = logits.dims();
    let (a, b) = (
        logits.clone().into_data().to_vec::<f32>().unwrap(),
        sfpu.into_data().to_vec::<f32>().unwrap(),
    );
    let order = |row: &[f32]| {
        let mut i: Vec<usize> = (0..experts).collect();
        i.sort_by(|&x, &y| row[y].total_cmp(&row[x]).then(x.cmp(&y)));
        i
    };
    let (mut changed, mut ties, mut worst, mut gap) = (0usize, 0usize, 0f32, f32::INFINITY);
    for r in 0..rows {
        let (x, y) = (&a[r * experts..][..experts], &b[r * experts..][..experts]);
        let (ox, oy) = (order(x), order(y));
        let set = |o: &[usize]| {
            let mut s = o[..k].to_vec();
            s.sort_unstable();
            s
        };
        changed += usize::from(set(&ox) != set(&oy));
        let diff = x.iter().zip(y).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        let lead = y[oy[k - 1]] - y[oy[k]];
        ties += usize::from(lead <= diff);
        worst = worst.max(diff);
        gap = gap.min(lead);
    }
    eprintln!(
        "MEASURE router sets, layer {layer}: {changed} of {rows} rows' top-{k} sets changed by the \
         matmul; {ties} near ties (k-th lead within the row's largest difference); largest logit \
         difference {worst:.3e}, least k-th lead {gap:.3e}"
    );
}

#[cfg(test)]
mod tests {
    use super::super::QWEN4_TOY;
    use super::*;
    use burn_flex::{Flex, FlexDevice};

    fn logits(model: &Qwen4<Flex>, state: &mut State<Flex>, ids: &[u32]) -> Vec<f32> {
        model
            .forward(ids, state)
            .into_data()
            .to_vec::<f32>()
            .unwrap()
    }

    fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    }

    /// The state a prompt leaves is what feeding its tokens one at a time leaves: every DeltaNet's
    /// convolution inputs and recurrence, the attention's keys and values, the n-gram layer's
    /// dilated convolution inputs and the hash's last tokens. The last token's logits agree to a
    /// few rounding errors (the same F32 operations, sums over other shapes); a state carried
    /// wrongly (a tap a token off, an n-gram context lost) moves them by tenths.
    #[test]
    fn a_prompt_at_once_leaves_the_state_its_tokens_one_at_a_time_do() {
        let model = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
        // Longer than the n-gram convolution's reach (three taps of dilation 3 behind a token).
        let prompt = [3, 17, 42, 5, 9, 60, 1, 33, 70, 12, 4];

        let mut whole = model.state(prompt.len(), DType::F32, &FlexDevice);
        let at_once = logits(&model, &mut whole, &prompt);
        let mut stepped = model.state(prompt.len(), DType::F32, &FlexDevice);
        let mut one_at_a_time = Vec::new();
        for &token in &prompt {
            one_at_a_time = logits(&model, &mut stepped, &[token]);
        }
        let worst = largest_difference(&at_once, &one_at_a_time);
        eprintln!("largest logit difference: {worst:e}");
        assert!(worst < 1e-4, "{worst}");

        // The controls: a token changed far back, behind every convolution, still moves the
        // prediction (through the recurrence and the keys), and so does one only the n-gram
        // hash of the last token reads.
        for at in [0, prompt.len() - 2] {
            let mut changed = prompt;
            changed[at] = 44;
            let mut other = model.state(prompt.len(), DType::F32, &FlexDevice);
            let moved = largest_difference(&logits(&model, &mut other, &changed), &at_once);
            assert!(moved > 1e-3, "token {at}: {moved}");
        }
    }

    /// The layers cut in two at any place, each part with its own cache as a pipeline's stage has
    /// (the n-gram layer, 1, on either side of the cut), compute the whole model's fixed passes bit
    /// for bit: chunks, then steps. The control: a stage fed the streams of the chunk before.
    #[test]
    fn two_stages_compute_what_the_whole_model_does() {
        use crate::generate::{schedule, FixedShapeCache as _};
        let whole = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
        let (layers, max_len) = (QWEN4_TOY.mixer.layers, 32);
        let prompt: Vec<i32> = (0..13).map(|i| (i * 7 + 3) % 90).collect();
        let next = [5, 61, 8];
        // Every pass's logits, through `stages`; `stale` feeds the later stages the streams of
        // the chunk before.
        let run = |stages: &[Qwen4<Flex>], stale: bool| -> Vec<Vec<f32>> {
            let mut caches: Vec<_> = stages
                .iter()
                .map(|s| s.fixed_cache(max_len, DType::F32, &FlexDevice))
                .collect();
            let int = |v: Vec<i32>| Tensor::<Flex, 1, Int>::from_ints(&v[..], &FlexDevice);
            let mut held: Option<Tensor<Flex, 2>> = None;
            let mut passes: Vec<(Vec<i32>, usize, usize, bool)> = schedule(prompt.len(), &[4, 8])
                .into_iter()
                .map(|c| {
                    let mut t = prompt[c.start..c.start + c.n].to_vec();
                    t.resize(c.c, 0);
                    (t, c.start, c.n, true)
                })
                .collect();
            let steps = next.iter().enumerate();
            passes.extend(steps.map(|(i, &t)| (vec![t], prompt.len() + i, 1, false)));
            let mut out = Vec::new();
            for (tokens, start, n, chunk) in passes {
                let t = tokens.len();
                let mut fed = prompt.clone();
                fed.extend(next);
                let mut x: Option<Tensor<Flex, 2>> = None;
                for (s, (stage, cache)) in stages.iter().zip(&mut caches).enumerate() {
                    let enter = match x.take() {
                        None => Enter::Tokens(int(tokens.clone()).reshape([1, t])),
                        Some(x) => Enter::Streams(match stale && chunk {
                            true => held
                                .replace(x.clone())
                                .filter(|h| h.dims() == x.dims())
                                .unwrap_or(x),
                            false => x,
                        }),
                    };
                    let width = stage.host_rows();
                    let rows = (width > 0).then(|| {
                        let mut rows = stage.host_input(&fed[..start], &fed[start..start + n]);
                        rows.resize(t * width, 0.0);
                        Tensor::from_data(TensorData::new(rows, [1, t, width]), &FlexDevice)
                    });
                    let at = int(vec![start as i32]);
                    let (y, state) = match chunk {
                        true => {
                            let last = int(vec![n as i32 - 1]);
                            stage.chunk_from(enter, at, last, rows, max_len, cache)
                        }
                        false => stage.step_from(enter, at, rows, max_len, cache),
                    };
                    cache.set_state(state);
                    assert_eq!(stage.ends()[1], s + 1 == stages.len());
                    x = Some(y);
                }
                out.push(x.expect("a stage").into_data().to_vec::<f32>().unwrap());
            }
            out
        };
        let bits = |v: Vec<Vec<f32>>| -> Vec<Vec<u32>> {
            v.iter()
                .map(|v| v.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        let want = bits(run(std::slice::from_ref(&whole), false));
        assert_eq!(
            want.len(),
            schedule(prompt.len(), &[4, 8]).len() + next.len()
        );
        for cut in 1..layers {
            let stages =
                [0..cut, cut..layers].map(|s| whole.copied_layers_to::<Flex>(s, &FlexDevice));
            assert_eq!(stages[0].ends(), [true, false]);
            assert_eq!(stages[1].ends(), [false, true]);
            assert!(bits(run(&stages, false)) == want, "cut at layer {cut}");
            assert!(
                bits(run(&stages, true)) != want,
                "cut at layer {cut}, stale streams"
            );
        }
    }

    /// The fixed-shape schedule (chunks of 4 and 8 attending to the whole cache, then one token a
    /// step) computes what the eager model does, for prompts that pad a chunk (5: one chunk of 8
    /// holding 3 padding rows), fill one (8), and span two (13: 8, then 5 in a chunk of 8). The
    /// carried n-gram history and the dilated convolution's inputs cross a chunk's end, and the
    /// padding rows must leave every recurrent state as the prompt's last token did. Same
    /// arithmetic over other shapes: within a few rounding errors (as above); a state carried
    /// wrongly moves logits by tenths.
    #[test]
    fn the_fixed_schedule_computes_what_the_eager_model_does() {
        use crate::generate::{generate_fixed, Shapes};
        let model = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
        let shapes = Shapes::new(32, &[4, 8]).with_prefixes(&[]);
        let vocab = QWEN4_TOY.mixer.vocab;
        for len in [5usize, 8, 13] {
            let prompt: Vec<i32> = (0..len)
                .map(|i| ((7 + 31 * i * i + 13 * i) % vocab) as i32)
                .collect();
            let eager = model.generate(&prompt, 4, Precision::F32, &FlexDevice);
            let fixed = generate_fixed(&model, &prompt, 4, &shapes, &FlexDevice).unwrap();
            assert_eq!(fixed.tokens, eager.tokens, "prompt {len}: tokens");
            for (i, (a, b)) in fixed.logits.iter().zip(&eager.logits).enumerate() {
                let worst = largest_difference(a, b);
                assert!(worst < 1e-4, "prompt {len}, prediction {i}: {worst}");
            }
        }
    }

    /// The card's form of the experts on the host: the dense matrices' every expert, weighted
    /// zero where a token is not routed, against the bank's expert by expert, on the toy's
    /// experts. They are the same sums, apart from where their roundings fall.
    #[test]
    fn the_dense_experts_are_the_banks() {
        let model = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
        let cfg = QWEN4_TOY;
        let (h, ff, e) = (cfg.mixer.hidden, cfg.expert_ff, cfg.experts);
        let x = Tensor::<Flex, 2>::random([3, h], Distribution::Normal(0.0, 1.0), &FlexDevice);
        let moe = &model.layers[0].mlp;
        let logits = x.clone().matmul(moe.gate.weight.val());
        let routing = softmax_routing(logits, cfg.top_k, true);
        let dense = dense_experts(model.layout(), &moe.dense, x.clone(), &routing, &swiglu);
        let values = |t: &Param<Tensor<Flex, 2>>| t.val().into_data().to_vec::<f32>().unwrap();
        let [g, u, d] = moe.dense[0].matrices().map(values);
        let fetch = |j: usize| {
            let cols = |m: &[f32]| -> Vec<f32> {
                (0..h)
                    .flat_map(|r| m[r * e * ff + j * ff..][..ff].to_vec())
                    .collect()
            };
            Arc::new(crate::moe::ExpertWeights {
                gate: cols(&g),
                up: cols(&u),
                down: d[j * ff * h..][..ff * h].to_vec(),
            })
        };
        let bank = bank_experts(x, &routing, ff, &fetch, &swiglu);
        let worst = largest_difference(
            &dense.into_data().to_vec::<f32>().unwrap(),
            &bank.into_data().to_vec::<f32>().unwrap(),
        );
        assert!(worst < 1e-5, "{worst}");
    }

    /// The toy with a QSA budget of two groups of four: past 11 tokens a query attends to two of
    /// its complete groups and its tail, so short prompts exercise the selection.
    const SPARSE_TOY: Qwen4Config = Qwen4Config {
        indexer_budget: 8,
        ..QWEN4_TOY
    };

    fn prompt(len: usize) -> Vec<u32> {
        let vocab = QWEN4_TOY.mixer.vocab;
        (0..len)
            .map(|i| ((7 + 31 * i * i + 13 * i) % vocab) as u32)
            .collect()
    }

    /// Past the dense range, a prompt at once and its tokens one at a time agree (the indexer's
    /// keys cached and each query's selection its own); and the selection is real: the same
    /// weights with a budget covering every key (dense attention) predict otherwise.
    #[test]
    fn past_the_dense_range_a_prompt_selects_as_its_tokens_one_at_a_time_do() {
        let model = Qwen4::<Flex>::random(&SPARSE_TOY, &FlexDevice);
        let prompt = prompt(40);
        assert!(prompt.len() > SPARSE_TOY.dense_limit());
        let mut whole = model.state(prompt.len(), DType::F32, &FlexDevice);
        let at_once = logits(&model, &mut whole, &prompt);
        let mut stepped = model.state(prompt.len(), DType::F32, &FlexDevice);
        let mut one_at_a_time = Vec::new();
        for &token in &prompt {
            one_at_a_time = logits(&model, &mut stepped, &[token]);
        }
        let worst = largest_difference(&at_once, &one_at_a_time);
        eprintln!("largest logit difference: {worst:e}");
        assert!(worst < 1e-4, "{worst}");

        let mut dense = model.clone();
        dense.config.indexer_budget = QWEN4_TOY.indexer_budget;
        let mut state = dense.state(prompt.len(), DType::F32, &FlexDevice);
        let moved = largest_difference(&logits(&dense, &mut state, &prompt), &at_once);
        eprintln!("dense against selected: {moved:e}");
        assert!(moved > 1e-3, "{moved}");
    }

    /// Past the dense range, the fixed-shape schedule computes what the eager model does: chunks of
    /// 8 attending to 16, 32 or 64 positions (the selection only where more than 11), decode steps
    /// past the range. Prompts end mid-group and mid-chunk.
    #[test]
    fn past_the_dense_range_the_fixed_schedule_selects_as_the_eager_model_does() {
        fixed_selects_as_eager(&SPARSE_TOY, false);
    }

    /// The same with Qwen4's heads of 256 columns, whose fixed cache is laid by the blocks the
    /// attention chooses.
    #[test]
    fn past_the_dense_range_a_cache_laid_by_block_selects_as_the_eager_model_does() {
        let mixer = crate::qwen35::Qwen35Config {
            head_dim: 256,
            ..SPARSE_TOY.mixer
        };
        fixed_selects_as_eager(
            &Qwen4Config {
                mixer,
                ..SPARSE_TOY
            },
            true,
        );
    }

    fn fixed_selects_as_eager(cfg: &Qwen4Config, by_block: bool) {
        use crate::generate::{generate_fixed, Shapes};
        let mut model = Qwen4::<Flex>::random(cfg, &FlexDevice);
        model.set_blocks_from(64);
        let laid_by_block = |len| {
            let cache = model.fixed_cache(len, DType::F32, &FlexDevice);
            matches!(
                cache.hybrid.kv().unwrap().layout(),
                CacheLayout::Blocks { .. }
            )
        };
        assert_eq!(laid_by_block(64), by_block);
        assert!(!laid_by_block(60), "a cache shorter than the switch");
        let shapes = Shapes::new(64, &[8]);
        for len in [9usize, 21, 38] {
            let prompt: Vec<i32> = prompt(len).into_iter().map(|x| x as i32).collect();
            let eager = model.generate(&prompt, 6, Precision::F32, &FlexDevice);
            let fixed = generate_fixed(&model, &prompt, 6, &shapes, &FlexDevice).unwrap();
            assert_eq!(fixed.tokens, eager.tokens, "prompt {len}: tokens");
            for (i, (a, b)) in fixed.logits.iter().zip(&eager.logits).enumerate() {
                let worst = largest_difference(a, b);
                assert!(worst < 1e-4, "prompt {len}, prediction {i}: {worst}");
            }
        }
    }

    /// Passes of three tokens of which some are refused leave what the tokens kept leave one at a
    /// time: a sequence fed as rounds of its next token and two guesses, right or wrong as each round
    /// says, gives after every kept token the logits of plain steps, in the dense range and past it
    /// (the selection's group keys written by refused tokens included). The control: one kept token
    /// counted as refused moves the next logits.
    #[test]
    fn a_pass_of_guesses_leaves_what_its_kept_tokens_do() {
        const T: usize = 3;
        let dev = FlexDevice;
        let mut model = Qwen4::<Flex>::random(&SPARSE_TOY, &dev);
        model.set_held_rows(T);
        let (len, primed) = (64, 5usize);
        let fed: Vec<i32> = prompt(40).into_iter().map(|x| x as i32).collect();
        let at = |p: usize| Tensor::<Flex, 1, Int>::from_ints([p as i32], &dev);
        let rows = |history: &[i32], t: &[i32]| {
            let v = model.host_input(history, t);
            Tensor::<Flex, 1>::from_floats(&v[..], &dev).reshape([1, t.len(), SPARSE_TOY.ple_dim])
        };
        let ids = |t: &[i32]| Tensor::<Flex, 1, Int>::from_ints(t, &dev).reshape([1, t.len()]);
        let values = |t: Tensor<Flex, 2>| t.into_data().to_vec::<f32>().unwrap();
        let step = |cache: &mut Qwen4Cache<Flex>, p: usize| {
            let (token, rows) = (ids(&fed[p..p + 1]), rows(&fed[..p], &fed[p..p + 1]));
            let (logits, state) = model.step_with(token, at(p), Some(rows), len, cache);
            cache.set_state(state);
            values(logits)
        };
        let mut plain = model.fixed_cache(len, DType::F32, &dev);
        let steps: Vec<Vec<f32>> = (0..fed.len()).map(|p| step(&mut plain, p)).collect();

        // The worst difference over the kept tokens' logits, `wrong` rounds settled one short.
        let run = |kept_of: &[usize], short: Option<usize>| -> f32 {
            let mut cache = model.fixed_cache(len, DType::F32, &dev);
            for p in 0..primed {
                step(&mut cache, p);
            }
            let (mut p, mut worst) = (primed, 0.0f32);
            for (round, &kept) in kept_of.iter().enumerate() {
                let mut tokens = fed[p..p + T].to_vec();
                for t in &mut tokens[kept..] {
                    *t = (*t + 1) % SPARSE_TOY.mixer.vocab as i32;
                }
                let host = rows(&fed[..p], &tokens);
                let enter = Enter::Tokens(ids(&tokens));
                let pass = model.held_pass(enter, at(p), Some(host), len, &cache);
                let (logits, state) = pass.outputs();
                cache.set_state(state);
                let logits = values(logits);
                let vocab = SPARSE_TOY.mixer.vocab;
                assert_eq!(logits.len(), T * vocab);
                for i in 0..kept {
                    let got = &logits[i * vocab..][..vocab];
                    worst = worst.max(largest_difference(got, &steps[p + i]));
                }
                let counted = kept - usize::from(short == Some(round));
                cache.set_state(model.settle_held(at(counted), &cache));
                p += kept;
            }
            // And a plain step after them.
            worst.max(largest_difference(&step(&mut cache, p), &steps[p]))
        };
        for kept in [
            vec![1, 1, 1, 1, 1, 1, 1, 1],
            vec![3, 3, 3, 3, 3, 3, 3],
            vec![2, 1, 3, 2, 2, 3, 1, 1, 2, 3],
            vec![1, 3, 1, 2, 3, 3, 2, 2, 1, 1, 3],
        ] {
            let worst = run(&kept, None);
            eprintln!("kept {kept:?}: largest logit difference {worst:e}");
            assert!(worst < 1e-4, "{kept:?}: {worst}");
        }
        let moved = run(&[2, 3, 1], Some(0));
        eprintln!("a kept token not settled: {moved:e}");
        assert!(moved > 1e-3, "{moved}");
    }

    /// A guesser kept up by prompt chunks, steps and rounds guesses what it does given the whole
    /// sequence at once: its layer over every position's streams and the token after each, then once
    /// more on its own. Past the dense range too (`SPARSE_TOY` selects there). The model's own logits
    /// are bit for bit those of the model without it. The control: a guess from the row before.
    #[test]
    fn a_guesser_kept_up_by_passes_guesses_as_from_the_whole_sequence() {
        const T: usize = 3;
        let dev = FlexDevice;
        let cfg = &SPARSE_TOY;
        let mut plain = Qwen4::<Flex>::random(cfg, &dev);
        plain.set_held_rows(T);
        // A random parameter is made when it is first read: read here, the indexers' past the dense
        // range, so the clone has the same.
        logits(&plain, &mut plain.state(48, DType::F32, &dev), &prompt(48));
        let mut model = plain.clone();
        model.set_guesser(Mtp::random(cfg, &dev));
        let model_mtp = model.guesser().unwrap();
        let (len, c) = (64, 16);
        let fed: Vec<i32> = prompt(48).into_iter().map(|x| x as i32).collect();
        let at = |p: usize| Tensor::<Flex, 1, Int>::from_ints([p as i32], &dev);
        let ids = |t: &[i32]| Tensor::<Flex, 1, Int>::from_ints(t, &dev).reshape([1, t.len()]);
        let rows = |history: &[i32], t: &[i32], n: usize| {
            let v = crate::generate::host_rows(&model, history, t, n).unwrap();
            Tensor::<Flex, 1>::from_floats(&v[..], &dev).reshape([1, n, cfg.ple_dim])
        };
        let values = |t: Tensor<Flex, 2>| t.into_data().to_vec::<f32>().unwrap();
        let one = |t: &Tensor<Flex, 2, Int>| t.clone().into_scalar();

        // Every position's streams, from the plain model's rounds over the right tokens.
        let whole = |n: usize| -> Vec<i32> {
            let mut cache = model.fixed_cache(len, DType::F32, &dev);
            let mut streams = Vec::new();
            for p in 0..n {
                let host = rows(&fed[..p], &fed[p..p + 1], 1);
                let step = model.step_with(ids(&fed[p..p + 1]), at(p), Some(host), len, &cache);
                cache.set_state(step.1);
                let seen = cache.guessing.as_ref().unwrap().seen.clone();
                streams.push(seen.reshape([T, cfg.streams()]).narrow(0, 0, 1));
            }
            let layer = model_mtp.layer();
            let mut own = layer.fixed_cache(len, DType::F32, &dev);
            let mut x = model_mtp.fused(Tensor::cat(streams, 0), ids(&fed[1..n + 1]));
            let (mut p, mut out) = (0, Vec::new());
            for _ in 1..T {
                let t = x.dims()[0];
                let pass = layer.held_pass(Enter::Streams(x), at(p), None, len, &own);
                own.set_state(pass.state);
                let guess = crate::generate::greedy(pass.out.narrow(0, t - 1, 1));
                out.push(one(&guess));
                p += t;
                x = model_mtp.fused(pass.streams.unwrap().narrow(0, t - 1, 1), guess);
            }
            out
        };

        // A prompt of 21 in chunks of 16, a step, then rounds that keep 1 to 3 tokens. `fed[n]` is
        // the token chosen after `n`.
        let run = |off: usize| -> (usize, usize) {
            let mut caches = [&model, &plain].map(|m| m.fixed_cache(len, DType::F32, &dev));
            let (mut right, mut all) = (0, 0);
            // The guesses after `n` tokens are fed, the last pass's rows from `start`.
            let mut check = |cache: &mut Qwen4Cache<Flex>, start: usize, n: usize| {
                let last = n - 1 - start;
                let mut chosen = fed[start + 1..start + 1 + T].to_vec();
                chosen[last + 1..].fill(7);
                let last = at(last.saturating_sub(off));
                let (got, state) = model.guess(ids(&chosen), at(start), last, len, cache);
                cache.set_state(state);
                let got: Vec<i32> = got.iter().map(&one).collect();
                (right, all) = (right + usize::from(got == whole(n)), all + 1);
            };
            let same = |a: Tensor<Flex, 2>, b: Tensor<Flex, 2>, what: &str| {
                let bits = |t| values(t).into_iter().map(f32::to_bits).collect::<Vec<_>>();
                assert!(
                    bits(a) == bits(b),
                    "{what}: the guesser moved the model's logits"
                );
            };
            let mut n = 0;
            for k in [16usize, 5] {
                let mut chunk = fed[n..n + k].to_vec();
                chunk.resize(c, 0);
                let mut next = fed[n + 1..n + k].to_vec();
                next.resize(c, 0);
                if k == c {
                    next[c - 1] = fed[n + c];
                }
                let host = || Some(rows(&fed[..n], &fed[n..n + k], c));
                let guessing = At::Chunk {
                    start: at(n),
                    last: at(k - 1),
                    mask: true,
                };
                let enter = || Enter::Tokens(ids(&chunk));
                let pass =
                    model.fixed(enter(), host(), guessing, Some(ids(&next)), len, &caches[0]);
                let (y, state) = pass.outputs();
                caches[0].set_state(state);
                let (z, state) =
                    plain.chunk_from(enter(), at(n), at(k - 1), host(), len, &caches[1]);
                caches[1].set_state(state);
                same(y, z, "a chunk");
                n += k;
            }
            check(&mut caches[0], n - 1, n);
            let round =
                |n: usize, kept_before: usize, kept: usize, caches: &mut [Qwen4Cache<Flex>; 2]| {
                    let mut tokens = fed[n..n + T].to_vec();
                    tokens[kept..]
                        .iter_mut()
                        .for_each(|t| *t = (*t + 1) % cfg.mixer.vocab as i32);
                    let host = || Some(rows(&fed[..n], &tokens, T));
                    let mut out = Vec::new();
                    for (m, cache) in [&model, &plain].into_iter().zip(caches) {
                        let (y, state) =
                            m.round_with(ids(&tokens), at(n), at(kept_before), host(), len, cache);
                        cache.set_state(state);
                        out.push(y);
                    }
                    let z = out.pop().unwrap();
                    same(out.pop().unwrap(), z, "a round");
                };
            let mut before = 0;
            for kept in [1usize, 3, 2, 3, 1, 2] {
                round(n, before, kept, &mut caches);
                check(&mut caches[0], n, n + kept);
                (n, before) = (n + kept, kept);
            }
            (right, all)
        };
        let (right, all) = run(0);
        assert_eq!(right, all, "guesses as from the whole sequence");
        let (wrong, _) = run(1);
        assert!(wrong < all, "{wrong} of {all} right from the row before");
    }

    /// Q3: with the DeltaNets' rule chunkwise from 32 rows (`qwen35::delta_rule_blocks`: every
    /// fixed chunk of 40 is two blocks of 32, the second padded, a prompt's last chunk's padding
    /// rows log decay 0 and write strength 0; an eager prompt of 45 or 90 two or three blocks, of 5
    /// the token-at-a-time rule), the fixed schedule's and the eager model's tokens are the
    /// token-at-a-time model's. The rule itself is checked against its derived bound in `qwen35`;
    /// here the model's greedy tokens agree, the logits' largest difference printed.
    #[test]
    fn the_chunkwise_delta_rule_generates_the_token_at_a_time_tokens() {
        use crate::generate::{generate_fixed, Shapes};
        // One model, its rule switched between runs (a clone of a random model not yet read is
        // another model: its parameters are made when first read).
        let mut model = Qwen4::<Flex>::random(&SPARSE_TOY, &FlexDevice);
        let shapes = Shapes::new(120, &[40]);
        for len in [5usize, 45, 90] {
            let prompt: Vec<i32> = prompt(len).into_iter().map(|x| x as i32).collect();
            model.delta_blocks = false;
            let want = model.generate(&prompt, 6, Precision::F32, &FlexDevice);
            model.delta_blocks = true;
            let eager = model.generate(&prompt, 6, Precision::F32, &FlexDevice);
            let fixed = generate_fixed(&model, &prompt, 6, &shapes, &FlexDevice).unwrap();
            assert_eq!(eager.tokens, want.tokens, "prompt {len}: eager tokens");
            assert_eq!(fixed.tokens, want.tokens, "prompt {len}: fixed tokens");
            let worst = fixed
                .logits
                .iter()
                .zip(&want.logits)
                .chain(eager.logits.iter().zip(&want.logits))
                .map(|(a, b)| largest_difference(a, b))
                .fold(0.0f32, f32::max);
            eprintln!("prompt {len}: logits within {worst:e} of the token-at-a-time model's");
        }
    }

    /// 6.12: chunks that start off a group's boundary (chunks of 7, at every offset in a group, a
    /// padded last one) and steps select as the eager model does, and leave each attention
    /// layer's cached group keys, every complete group's, the whole prefix's pool bit for bit.
    /// The first chunk and the first steps attend to 7 and 8 positions, inside the dense range
    /// (11), and write no group keys: the generator catches the cache up before the first pass
    /// that selects, in the prompt (21, 38, 45) or in the decode (5).
    #[test]
    fn unaligned_chunks_leave_the_cached_group_keys_the_prefixs_pool_bit_for_bit() {
        use crate::generate::{generate_fixed_cached, Shapes};
        let model = Qwen4::<Flex>::random(&SPARSE_TOY, &FlexDevice);
        let shapes = Shapes::new(56, &[7])
            .with_steps(&[8, 28])
            .with_prefixes(&[7, 14, 28]);
        assert!(SPARSE_TOY.dense_limit() >= 8 && SPARSE_TOY.dense_limit() < 14);
        let (c, d) = (SPARSE_TOY.indexer_compress, SPARSE_TOY.indexer_dim);
        let steps = 8;
        for len in [5usize, 21, 38, 45] {
            let prompt: Vec<i32> = prompt(len).into_iter().map(|x| x as i32).collect();
            let eager = model.generate(&prompt, steps, Precision::F32, &FlexDevice);
            let (fixed, cache) =
                generate_fixed_cached(&model, &prompt, steps, &shapes, &FlexDevice).unwrap();
            assert_eq!(fixed.tokens, eager.tokens, "prompt {len}: tokens");
            for (i, (a, b)) in fixed.logits.iter().zip(&eager.logits).enumerate() {
                let worst = largest_difference(a, b);
                assert!(worst < 1e-4, "prompt {len}, prediction {i}: {worst}");
            }
            // Every position the generation fed is written; the last step's token is not fed.
            let total = len + steps - 1;
            let keys = cache.index_keys.as_ref().expect("a long cache's keys");
            let indexers = model.layers.iter().filter_map(|l| l.indexer.as_ref());
            for (a, indexer) in indexers.enumerate() {
                let (k, v) = keys.layer(a / 2);
                let raw = if a % 2 == 0 { k } else { v };
                let raw = raw
                    .reshape([1, 1, 56, d])
                    .slice([0..1, 0..1, 0..total, 0..d]);
                let want = indexer.pool_prefix(&SPARSE_TOY, raw, cache.hybrid.rope());
                let got = cache.pooled[a]
                    .clone()
                    .slice([0..1, 0..1, 0..total / c, 0..d]);
                let (want, got) = (want.into_data(), got.into_data());
                let (want, got) = (
                    want.as_slice::<f32>().unwrap(),
                    got.as_slice::<f32>().unwrap(),
                );
                for (e, (g, w)) in got.iter().zip(want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "prompt {len}, layer {a}, element {e}"
                    );
                }
            }
        }
    }
}
