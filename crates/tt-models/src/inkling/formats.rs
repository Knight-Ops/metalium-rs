//! The model under a numeric contract: which format each weight is stored in, and the experts
//! as dense matrices.

use std::sync::Arc;

use burn::module::Param;
use burn::tensor::backend::Backend;

use super::config::InklingConfig;
use super::expert_bank::ExpertBank;
use super::load::INKLING_FILES;
use super::moe::DenseChunk;
#[cfg(doc)]
use super::moe::{route, Moe};
use super::Inkling;
use crate::expert_bank::store_experts;
#[cfg(doc)]
use crate::generate::FixedShapeDecoder;
use crate::load::{may_load, weights_files, LoadError, Loaded};
use crate::quant::Format;

impl<B: Backend> Inkling<B> {
    /// The host reference of [`Inkling::pretrained_for_inference`]: the same values in F32, every
    /// matrix the card would store in a block format rounded as the card holds it
    /// (`quant::Emulated`), and the bank's experts rounded to `experts` ([`ExpertBank::rounded`]).
    /// What the card's model is checked against (the KV cache's BF16 rounding is the card's alone).
    pub fn emulating(self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        let mut model =
            crate::quant::apply(self, &plan(numerics, experts), &crate::quant::Emulated);
        if experts != Format::F32 {
            let bank = model.bank.as_ref().expect("a bank");
            model.bank = Some(Arc::new(bank.rounded(experts)));
        }
        model
    }
}

impl<B: burn_tt::storage::StorageBackend> Inkling<B> {
    /// The pretrained checkpoint on `device` as inference runs it under the numeric contract
    /// `numerics` (ADR 0006), its experts dense matrices:
    ///
    /// - **Reference**: the experts F32 (an NVFP4 value is not a BF16 one), the checkpoint's BF16
    ///   matrices stored BF16 (exact), the embedding table BF16.
    /// - **Performance**: the experts in `experts` (BFP8, or BFP4 the option), the attention's
    ///   and the message gates' matrices BFP8, the embedding table BF16, the head as loaded, the KV
    ///   cache BF16 ([`FixedShapeDecoder::new_cache`]).
    ///
    /// Under both the router, the sinks, the dynamic taps' projections, the queries and every
    /// scale stay F32: small, and the routing is the reference's own F32 ([`route`]).
    ///
    /// The experts are stored before anything else is on the card: each layer's F32 matrix (1.36 GB)
    /// goes up to be stored and the next one fits the hole it leaves. Loading the other weights first
    /// (their random initialisation, then the checkpoint's values, then their formats) leaves holes of
    /// every size, and a later layer's F32 matrix finds no run long enough in a channel that has the
    /// room.
    pub fn pretrained_for_inference(
        config: &InklingConfig,
        numerics: burn_tt::Numerics,
        experts: Format,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained_for_inference_in_parts(config, numerics, experts, device, 1)
    }

    /// [`Self::pretrained_for_inference`] with the embedding table and the head in `parts` pieces:
    /// what fits BFP8 experts on one card (run eagerly: its traces do not fit beside them). Stored
    /// first, the experts leave ~611 MB a channel in runs shorter than a whole table's 232 MB.
    pub fn pretrained_for_inference_in_parts(
        config: &InklingConfig,
        numerics: burn_tt::Numerics,
        experts: Format,
        device: &B::Device,
        parts: usize,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        let path = weights_files(INKLING_FILES.0, &[INKLING_FILES.1]);
        let bank = Arc::new(ExpertBank::open(&path[0], config)?);
        let dense: Vec<Vec<DenseChunk<B>>> = (0..config.layers)
            .map(|i| dense_layer::<B>(&bank, i, config, experts, device))
            .collect::<Result<_, _>>()?;
        drop(bank);
        let (mut model, loaded) = Self::load(config, device, &path, true, parts)?;
        for (l, chunks) in model.layers.iter_mut().zip(dense) {
            l.mlp.dense = chunks;
        }
        Ok((model.storing(numerics, experts), loaded))
    }

    /// A model whose experts are dense already ([`Self::new`]'s random ones) as
    /// [`Self::pretrained_for_inference`] makes it: the experts stored in `experts`, the rest in
    /// `numerics`' formats. For probes of the card's model at other shapes.
    pub fn with_formats(mut self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        use burn_tt::storage::TensorStorageExt;
        if experts != Format::F32 {
            for l in &mut self.layers {
                for c in &mut l.mlp.dense {
                    for p in [&mut c.gate, &mut c.up, &mut c.down] {
                        *p = p.clone().map(|t| t.with_storage(experts.storage()));
                    }
                }
            }
        }
        self.storing(numerics, experts)
    }

    /// The non-expert matrices put into `numerics`' formats (the experts are already dense).
    fn storing(self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        // Tables in pieces: the whole ones are never made, so the plan must not touch them.
        let plan = if self.embed_parts.is_empty() {
            plan(numerics, experts)
        } else {
            let p = crate::quant::Plan::new().rule("embed.weight", Format::F32);
            plan_onto(p, numerics, experts)
        };
        let mut model = crate::quant::apply(self, &plan, &crate::quant::Native);
        model.numerics = Some(numerics);
        model
    }
}

/// The formats `numerics` stores the non-expert matrices in
/// ([`Inkling::pretrained_for_inference`]), its experts in `experts`.
fn plan(numerics: burn_tt::Numerics, experts: Format) -> crate::quant::Plan {
    plan_onto(crate::quant::Plan::new(), numerics, experts)
}

/// [`plan`]'s rules after `first`'s.
fn plan_onto(
    first: crate::quant::Plan,
    numerics: burn_tt::Numerics,
    experts: Format,
) -> crate::quant::Plan {
    let stored = match numerics {
        burn_tt::Numerics::Reference => {
            assert_eq!(
                experts,
                Format::F32,
                "the reference contract's experts are F32"
            );
            Format::Bf16Stored
        }
        burn_tt::Numerics::Performance => {
            assert!(
                matches!(experts, Format::Bfp8 | Format::Bfp4 | Format::Bfp2),
                "a block format for the experts"
            );
            Format::Bfp8
        }
    };
    // The head stays as loaded: the checkpoint's BF16 values as a BF16 table
    // (`pretrained_for_inference`, read with an F32 result) or F32.
    let mut plan = first.rule("unembed", Format::F32);
    for m in [
        ".wq_du",
        ".wk_dv",
        ".wv_dv",
        ".wo_ud",
        ".gate_attn",
        ".wr_du",
        "controllers",
    ] {
        plan = plan.rule(m, stored);
    }
    plan.rule("embed.weight", Format::Bf16)
}

/// Layer `layer`'s experts from `bank` as [`Moe`]'s dense chunks on `device`, stored in `format`:
/// each matrix passes through the card as F32 once, one at a time. With the halves' layout each is
/// dealt by expert ([`store_experts`]).
fn dense_layer<B: burn_tt::storage::StorageBackend>(
    bank: &ExpertBank,
    layer: usize,
    cfg: &InklingConfig,
    format: Format,
    device: &B::Device,
) -> Result<Vec<DenseChunk<B>>, LoadError> {
    use burn_tt::startup::{timed, Stage};
    may_load()?;
    let (h, ff, n) = (cfg.hidden, cfg.expert_ff, cfg.expert_chunk());
    let chunks = (0..cfg.experts / n).map(|c| c * n..(c + 1) * n);
    // To a block format on one card each goes straight from the file, packed as it is read.
    let packed = matches!(format, Format::Bfp8 | Format::Bfp4 | Format::Bfp2);
    if packed && !cfg.expert_halves {
        let sources: Option<Vec<_>> = chunks.clone().map(|c| bank.sources(layer, c)).collect();
        if let Some(sources) = sources {
            let stored = |matrices: [_; 3]| {
                let [gate, up, down] = matrices.map(|source| {
                    let source = Arc::new(source);
                    burn_tt::storage::from_source::<B>(source, format.storage(), device)
                        .map(Param::from_tensor)
                });
                Ok(DenseChunk {
                    gate: gate?,
                    up: up?,
                    down: down?,
                })
            };
            return sources
                .into_iter()
                .map(stored)
                .collect::<Result<_, _>>()
                .map_err(LoadError::device(format!("layer {layer}'s experts")));
        }
    }
    let wide = cfg.expert_blocks() * ff;
    let store = |values: Vec<f32>, shape: [usize; 2], dim: usize| {
        let dealt = cfg.expert_halves.then_some((dim, cfg.experts));
        store_experts(values, shape, dealt, format, device).map(Param::from_tensor)
    };
    let chunk = |c| -> Result<DenseChunk<B>, burn_tt::TtError> {
        let [gate, up, down] = bank.dense(layer, c);
        let [gate, up, down] = timed(Stage::HostCopy, || {
            [
                cfg.expert_layout(gate, h, n * ff, 1),
                cfg.expert_layout(up, h, n * ff, 1),
                cfg.expert_layout(down, n * ff, h, 0),
            ]
        });
        Ok(DenseChunk {
            gate: store(gate, [h, wide], 1)?,
            up: store(up, [h, wide], 1)?,
            down: store(down, [wide, h], 0)?,
        })
    };
    chunks
        .map(chunk)
        .collect::<Result<_, _>>()
        .map_err(LoadError::device(format!(
            "layer {layer}'s experts dealt by expert"
        )))
}
