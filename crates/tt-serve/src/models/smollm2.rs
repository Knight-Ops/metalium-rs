//! SmolLM2-1.7B-Instruct, on one card or on two that compute every layer together.

use burn_tt::{LayoutSpec, Numerics, Tt};
use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};

use super::load::{on_one_device, Serve};
use super::{EngineConfig, Layouts, ModelSpec, StartError};
use crate::text::Family;

pub(super) const SPEC: ModelSpec = ModelSpec {
    name: "smollm2-1.7b-instruct",
    family: Family::Plain,
    layouts: Layouts::ONE_DEVICE,
    default_max_len: 4096,
    trained_len: 8_192,
    default_chunks,
    blocks: &[],
    default_slots: 1,
    several_slots: false,
    quantized: false,
    bfp8_experts_fill_a_card: false,
    load,
};

/// On two cards a row-parallel weight (`o`, `down`) is read by at most 32 rows of `A`
/// (`TT_ROW_PARALLEL=halves`, its one-card oracle, refuses more by name); the tensor-parallel gates and
/// benches use 32.
pub(super) fn default_chunks(layout: &LayoutSpec, _max_len: usize) -> Option<Vec<usize>> {
    (layout.tp == 2).then(|| vec![32])
}

/// As its benches trace it.
fn load(config: &EngineConfig, serve: Serve<'_>) -> Result<(), StartError> {
    on_one_device(config, &config.shapes(), serve, |d| {
        let layers = SMOLLM2_1_7B_INSTRUCT.layers;
        let (m, _) = Llama::<Tt>::smollm2_1_7b_instruct(layers, Precision::F32, d)
            .map_err(StartError::loading(config, ""))?;
        m.for_inference(Numerics::Performance, Default::default())
            .map_err(StartError::loading(config, ""))
    })
}
