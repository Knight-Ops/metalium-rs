//! Muse Glimmer 1.5, every layer in a shard a card.

use std::sync::Arc;
use std::time::Instant;

use burn_tt::mesh_group::{self, GroupConfig};
use burn_tt::{TileChoice, Tt};
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::dflash::MUSE_GLIMMER_1_5_DFLASH;
use tt_models::glimmer::sharded::ShardedGlimmer;
use tt_models::glimmer::traced::{card_storage, Plan, Traced, FIDELITY};
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_models::parallel::RingLink;

use super::load::{devices, serve_built, unbuilt, unloaded, Built, Serve};
use super::{EngineConfig, Layouts, ModelSpec};
use crate::text::Family;

/// 960 rows fill a card's 120 units evenly in a chunk's attention (`tt_models::glimmer`).
const LARGEST_CHUNK: usize = 960;

pub(super) const SPEC: ModelSpec = ModelSpec {
    name: "muse-glimmer-1.5",
    family: Family::Recipients,
    // Two key/value heads: two shards at the most.
    layouts: Layouts {
        tp: &[1, 2],
        pp: &[1],
        weights: 30_900_000_000,
        default: "tp:0,1",
    },
    default_max_len: 262_144,
    trained_len: 1_048_576,
    // A chat's short prompt goes in the small one.
    default_chunks: |_, _| Some(vec![128, LARGEST_CHUNK]),
    blocks: &[8, 4, MUSE_GLIMMER_1_5_DFLASH.block],
    default_slots: 4,
    several_slots: true,
    quantized: true,
    bfp8_experts_fill_a_card: false,
    load,
};

fn load(config: &EngineConfig, serve: Serve<'_>) -> Result<(), String> {
    let devices = devices(&config.layout);
    let group = GroupConfig {
        fidelity: FIDELITY,
        ..GroupConfig::default()
    };
    let _attached = mesh_group::attach_kmd(&devices, TileChoice::All, group)
        .map_err(|e| format!("attaching {devices:?} as shards: {e}"))?;
    for &d in &devices {
        burn_tt::set_capture_reuse(d, true).map_err(|e| e.to_string())?;
    }
    let t0 = Instant::now();
    let weights = match &config.quantized {
        Some(dir) => Checkpoint::muse_glimmer_1_5_quantized(dir, MUSE_GLIMMER_1_5.layers),
        None => Checkpoint::muse_glimmer_1_5(MUSE_GLIMMER_1_5.layers),
    };
    let weights = weights.map_err(|e| unloaded(config, e))?;
    let model = ShardedGlimmer::<Tt>::new(
        &MUSE_GLIMMER_1_5,
        MUSE_GLIMMER_1_5.layers,
        &weights,
        &card_storage(),
        &devices,
        Arc::new(RingLink),
    );
    let model = match config.guess {
        None => model,
        Some(_) => {
            let weights = Checkpoint::muse_glimmer_1_5_draft().map_err(|e| {
                format!(
                    "loading what guesses {}'s tokens (or serve it with --guess off): {e}",
                    config.model.name()
                )
            })?;
            model.with_draft(&MUSE_GLIMMER_1_5_DFLASH, &weights, &card_storage())
        }
    };
    let load_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let chunks = config.chunks.as_deref().unwrap_or(&[LARGEST_CHUNK]);
    let plan = Plan {
        rounds: config.guess.into_iter().collect(),
        ..Plan::for_context(config.max_len, config.slots, chunks)
    };
    let g = Traced::new(&model, &plan).map_err(|e| unbuilt(config, &e.to_string()))?;
    let built = Built {
        load_secs,
        build_secs: t0.elapsed().as_secs_f64(),
        captures_choices: false,
        // Its cards' memory goes to its slots.
        keeps_on: &[],
        keeps_on_host: true,
    };
    serve_built(config, &g, built, serve)
}
