//! Inkling 2 Mini, on one card or on two that compute every layer together.

use burn_tt::{Numerics, Tt};
use tt_models::inkling::{Inkling, InklingConfig, INKLING_2_MINI};

use super::load::{on_one_device, unloaded, Serve};
use super::{EngineConfig, Layouts, ModelSpec};
use crate::text::Family;

pub(super) const SPEC: ModelSpec = ModelSpec {
    name: "inkling-2-mini",
    family: Family::Channels,
    layouts: Layouts::ONE_DEVICE,
    // Measured on two cards with BFP8 experts
    // (`silicon_tp_inkling::probe_context_capacity_on_two_cards`):
    // 4,096 positions are refused by an eager warm-up's repack; 2,048 build, with `default_chunks`.
    default_max_len: 2048,
    trained_len: 1_048_576,
    // Measured as `default_max_len`: chunks of 16, 32 and 64 make a trace whose cross-card
    // exchanges outgrow one loaded list; 8 builds (the gates' size).
    default_chunks: |_, _| Some(vec![8]),
    blocks: &[],
    default_slots: 1,
    several_slots: false,
    quantized: false,
    bfp8_experts_fill_a_card: true,
    load,
};

/// As its benches and gates trace it: every chunk attending to the whole cache.
fn load(config: &EngineConfig, serve: Serve<'_>) -> Result<(), String> {
    on_one_device(config, &config.shapes().with_prefixes(&[]), serve, |d| {
        // Its experts in two halves, the layout two cards deal by expert and one card runs as
        // their oracle (`silicon_tp_inkling`).
        let halves = InklingConfig {
            expert_halves: true,
            ..INKLING_2_MINI
        };
        let (m, _) = Inkling::<Tt>::pretrained_for_inference(
            &halves,
            Numerics::Performance,
            config.experts,
            d,
        )
        .map_err(|e| unloaded(config, e))?;
        let m = m
            .place_experts()
            .map_err(|e| format!("placing the experts: {e}"))?;
        burn_tt::set_capture_reuse(*d, true).map_err(|e| e.to_string())?;
        Ok(m)
    })
}
