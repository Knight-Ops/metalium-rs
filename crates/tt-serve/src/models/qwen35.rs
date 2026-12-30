//! Qwen3.5-4B, on one card or on two that compute every layer together.

use burn_tt::{Numerics, Tt};
use tt_models::llama::Precision;
use tt_models::qwen35::{Qwen35, QWEN3_5_4B};

use super::load::{on_one_device, Serve};
use super::{smollm2, EngineConfig, Layouts, ModelSpec, StartError};
use crate::text::Family;

pub(super) const SPEC: ModelSpec = ModelSpec {
    name: "qwen3.5-4b",
    family: Family::Think,
    layouts: Layouts::ONE_DEVICE,
    default_max_len: 4096,
    trained_len: 262_144,
    default_chunks: smollm2::default_chunks,
    blocks: &[],
    default_slots: 1,
    several_slots: false,
    quantized: false,
    bfp8_experts_fill_a_card: false,
    load,
};

/// As its benches and gates trace it: every chunk attending to the whole cache.
fn load(config: &EngineConfig, serve: Serve<'_>) -> Result<(), StartError> {
    on_one_device(config, &config.shapes().with_prefixes(&[]), serve, |d| {
        let (m, _) = Qwen35::<Tt>::qwen3_5_4b(QWEN3_5_4B.layers, Precision::F32, d)
            .map_err(StartError::loading(config, ""))?;
        Ok(m.for_inference(Numerics::Performance, Default::default()))
    })
}
