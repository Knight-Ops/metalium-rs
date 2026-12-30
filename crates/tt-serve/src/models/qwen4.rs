//! Qwen4-35B-A3B, its layers in as many stages as it has cards.

use std::time::Instant;

use burn_tt::mesh_group::{self, GroupConfig};
use burn_tt::{LayoutSpec, Numerics, TileChoice, Tt, TtDevice, Zeros};
use tt_models::parallel::partition_layers;
use tt_models::pipeline::{load_stages, TracedPipeline};
use tt_models::qwen4::model::Qwen4;
use tt_models::qwen4::mtp::{Mtp, GUESSES};
use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};

use super::load::{devices, serve_built, unbuilt, Built, Serve};
use super::{EngineConfig, Layouts, ModelSpec};
use crate::text::Family;

pub(super) const SPEC: ModelSpec = ModelSpec {
    name: QWEN4_35B_A3B_MODEL,
    family: Family::ThinkLiteral,
    layouts: Layouts {
        tp: &[1],
        pp: &[1, 2, 3, 4],
        weights: 37_000_000_000,
        default: "pipeline:0,1",
    },
    // The whole model's measured cache (docs/learnings/performance-scoreboard.md).
    default_max_len: 9216,
    trained_len: 1_048_576,
    default_chunks,
    blocks: &[GUESSES + 1],
    default_slots: 1,
    several_slots: true,
    quantized: false,
    bfp8_experts_fill_a_card: false,
    load,
};

/// The longest cache at which the small prompt chunks were measured to fit beside the largest
/// (crates/tt-serve/README.md).
const SMALL_CHUNKS_LEN: usize = 24_576;

fn default_chunks(_: &LayoutSpec, max_len: usize) -> Option<Vec<usize>> {
    Some(match max_len <= SMALL_CHUNKS_LEN {
        // A chat's short prompt in a chunk near its size, a long one in the largest.
        true => vec![64, 256, 1024],
        // At 131,072 the traces of 1,024 fit alone, and beside those of 64 or 256 do not.
        // Between the two lengths nothing was measured, so what fits the longer is used.
        false => vec![1024],
    })
}

/// As its bench loads it (`silicon_bench_models::qwen4_pipeline_generation_on_cards`) and traces it: every
/// chunk and every step attending to the whole cache.
fn load(config: &EngineConfig, serve: Serve<'_>) -> Result<(), String> {
    let devices = devices(&config.layout);
    let _attached = mesh_group::attach_kmd(&devices, TileChoice::All, GroupConfig::default())
        .map_err(|e| format!("attaching {devices:?} as a pipeline: {e}"))?;
    let t0 = Instant::now();
    let layers = vec![1.0; QWEN4_35B_A3B.mixer.layers];
    let spans = partition_layers(&layers, [0.0; 2], devices.len());
    let stage = |s: usize, d: TtDevice| {
        let span = spans[s].clone();
        burn_tt::set_capture_reuse(d, true).map_err(|e| e.to_string())?;
        Qwen4::<Tt>::stage_for_inference(
            &QWEN4_35B_A3B,
            span.clone(),
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            Numerics::Performance,
            Zeros::Last,
            &d,
        )
        .map(|(stage, _)| stage)
        .map_err(|e| format!("loading {}'s layers {span:?}: {e}", config.model.name()))
    };
    let mut stages = load_stages(&devices, stage)?;
    if let (Some(_), Some(last)) = (config.guess, devices.last()) {
        let (weights, files) = (QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
        Mtp::guess_for(&mut stages, &QWEN4_35B_A3B, weights, files, last)
            .map_err(|e| format!("loading {}'s guessing layer: {e}", config.model.name()))?;
    }
    let load_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let stages: Vec<_> = stages.iter().collect();
    let shapes = config.shapes().with_prefixes(&[]).with_steps(&[]);
    let g = TracedPipeline::<_, Tt>::with_slots(&stages, &shapes, &devices, config.slots)
        .map_err(|e| unbuilt(config, &e.to_string()))?;
    let built = Built {
        load_secs,
        build_secs: t0.elapsed().as_secs_f64(),
        captures_choices: config.slots == 1,
        keeps_on: &devices,
        keeps_on_host: true,
    };
    serve_built(config, &g, built, serve)
}
