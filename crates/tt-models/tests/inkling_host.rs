//! Inkling 2 Mini on the host: the preset is the checkpoint's text shape, the pretrained language
//! model loads completely (its experts into the bank), and it reproduces the reference
//! implementation (HuggingFace `transformers`) on a raw prompt, on a chat-templated one, and in a
//! greedy continuation.
//!
//! Every reference value here was printed by `crates/tt-models/reference/inkling_reference.py`
//! (`transformers` 5.24.1, torch 2.14.1+cpu, `float32`, pinned in the script), on the pinned
//! checkpoint and the revision's `config.json` and tokenizer:
//!
//! ```text
//! uv run crates/tt-models/reference/inkling_reference.py \
//!     --repo thinkingmachines/Inkling-2-Mini --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 \
//!     --weights vendor/weights/inkling-2-mini/model-00001-of-00001.safetensors \
//!     --prompt "The capital of France is" --chat "What is the capital of France?" --generate 16
//! ```
//!
//! The token ids are fixed here, so nothing in the build tokenises. Needs
//! `cargo xtask fetch-weights --model inkling-2-mini` (19.5 GB) and about 8 GB of memory: the
//! experts stay packed in the mapped file and are dequantised as tokens are routed to them.

use burn::tensor::{Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use tt_models::generate::EagerDecoder;
use tt_models::inkling::{Inkling, InklingConfig, INKLING_2_MINI};
use tt_models::llama::Precision;

/// The checkpoint's `text_config`, as the reference script prints it.
const CHECKPOINT: InklingConfig = InklingConfig {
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
    expert_halves: false,
    route_scale: 8.0,
    gate_softcap: 4.0,
    up_softcap: 25.0,
    logit_softcap: 30.0,
    vocab: 201024,
    unpadded_vocab: 200058,
    eps: 1e-06,
};

/// "The capital of France is"
const FRANCE: [i32; 5] = [371, 151451, 149879, 151194, 149884];
const FRANCE_TOP10: [usize; 10] = [
    152717, 167815, 149881, 149876, 145038, 151107, 149878, 154706, 25, 30,
];
const FRANCE_LOGITS: [f32; 10] = [
    27.26573, 25.83614, 25.74838, 25.50701, 25.41843, 25.32425, 25.25022, 25.22314, 25.21002,
    24.78345,
];

/// "What is the capital of France?" in the model's chat template, `reasoning_effort="none"`: the
/// effort's system turn, the user's, then the assistant's turn left to the model.
const CHAT: [i32; 20] = [
    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 1775, 149884,
    149876, 151451, 149879, 151194, 30, 200010,
];
const CHAT_TOP10: [usize; 10] = [
    200001, 20698, 184261, 9850, 5069, 15891, 2986, 193754, 1363, 103241,
];
const CHAT_LOGITS: [f32; 10] = [
    22.80857, -1.89089, -2.19566, -2.76957, -3.97172, -4.22476, -4.40415, -4.40824, -4.41672,
    -4.41735,
];
/// The greedy continuation: "<|message_model|><|content_thinking|>The user asks a simple factual
/// question: capital of France. Need".
const CHAT_ANSWER: [i32; 16] = [
    200001, 200008, 371, 150409, 171960, 149878, 150744, 151231, 1355, 150377, 25, 151451, 149879,
    151194, 13, 170289,
];

fn tokens(ids: &[i32]) -> Tensor<Flex, 2, Int> {
    Tensor::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), &FlexDevice)
}

fn top10(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order.truncate(10);
    order
}

fn run(model: &Inkling<Flex>, ids: &[i32]) -> Vec<f32> {
    let mut state = model.state(&FlexDevice);
    model
        .forward(tokens(ids), &mut state)
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

/// The ten most likely next tokens equal the reference's, in order, and their logits are close. The
/// guard catches a wrong layer or constant, which moves a logit by whole units; it is not an error
/// bound (the summation orders differ: the MoE's products here scale each expert's activations
/// before its `down`, the reference after).
fn reproduces(logits: &[f32], want_top: [usize; 10], want_logits: [f32; 10], what: &str) {
    let top = top10(logits);
    let worst = top
        .iter()
        .zip(want_logits)
        .map(|(&i, want)| (logits[i] - want).abs())
        .fold(0f32, f32::max);
    eprintln!("{what}: top10 {top:?}, largest logit difference from the reference: {worst:e}");
    assert_eq!(top, want_top, "{what}: the ten most likely next tokens");
    assert!(worst < 2e-3, "{what}: {worst}");
}

#[test]
fn the_preset_is_the_checkpoints_shape() {
    assert_eq!(INKLING_2_MINI, CHECKPOINT);
}

/// One test, so the model is loaded once: loading it completely, then reproducing the reference.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs the weights: cargo xtask fetch-weights --model inkling-2-mini, then --features tt-models/weights"
)]
fn the_pretrained_model_loads_completely_and_reproduces_the_reference_implementation() {
    let (model, loaded) = Inkling::<Flex>::pretrained(&INKLING_2_MINI, &FlexDevice).unwrap();
    // Left in the file: the experts' 176 tensors (the bank reads those: eight a NVFP4 layer, four an
    // MXFP8 one) and the vision tower's 422.
    assert_eq!(
        loaded.ignored.len(),
        20 * 8 + 4 * 4 + 422,
        "{:?}",
        loaded.ignored
    );
    assert!(loaded
        .ignored
        .iter()
        .all(|n| n.starts_with("model.visual.") || n.contains(".mlp.experts.")));

    reproduces(
        &run(&model, &FRANCE),
        FRANCE_TOP10,
        FRANCE_LOGITS,
        "raw prompt",
    );
    reproduces(&run(&model, &CHAT), CHAT_TOP10, CHAT_LOGITS, "chat prompt");
    let generation = model.generate(&CHAT, CHAT_ANSWER.len(), Precision::F32, &FlexDevice);
    assert_eq!(generation.tokens, CHAT_ANSWER, "the greedy continuation");
}
