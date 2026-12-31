//! Muse Glimmer 1.5 (text) on the host: the preset is the checkpoint's text shape, and the
//! pretrained language model reproduces the reference implementation (HuggingFace `transformers`)
//! truncated to its first four layers (three sliding, one global and unrotated) on a raw prompt, on
//! one longer than the sliding window and on a chat-templated one; and whole, its 52 layers read
//! from the checkpoint one at a time, on a raw prompt and in a greedy answer.
//!
//! Every reference value here was printed by `crates/tt-models/reference/glimmer_reference.py`
//! (`transformers` 5.24.1, torch 2.14.1+cpu, `float32`, eager attention, pinned in the script), on
//! the pinned shards and the revision's `config.json`, shard index and tokenizer:
//!
//! ```text
//! uv run crates/tt-models/reference/glimmer_reference.py \
//!     --repo meta-models/Muse-Glimmer-1.5-30B \
//!     --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
//!     --weights vendor/weights/muse-glimmer-1.5 --depth 4 \
//!     --prompt "The capital of France is" \
//!     --repeat "The quick brown fox jumps over the lazy dog. " 200 \
//!     --chat "What is the capital of France?" --hidden
//! uv run crates/tt-models/reference/glimmer_reference.py ... --depth 52 \
//!     --prompt "The capital of France is" --chat "What is the capital of France?" --generate 12
//! ```
//!
//! The script checks its own layer-at-a-time loop against `MuseGlimmerTextModel.forward` (equal bit
//! for bit at depth 4). The token ids are fixed here, so nothing in the build tokenises (the
//! tokenizer puts the beginning-of-text token, 200000, before raw text; the chat template, with
//! `reasoning_effort="low"` and `current_date="2026-12-19"`, writes a system turn first). Needs
//! `cargo xtask fetch-weights --model muse-glimmer-1.5` (59.6 GB) and, in F32, 18 GB of memory for
//! the truncated model and 10.5 GB for the streamed one (measured peaks); the two tests take a lock,
//! so they never hold theirs at once. Run them `--release`: 77 s and 12 min (each streamed pass reads
//! and widens the 52 layers, ~6 min).

use std::sync::Mutex;

use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use tt_models::glimmer::{Glimmer, GlimmerConfig, MUSE_GLIMMER_1_5};
use tt_models::llama::Precision;

/// The checkpoint's `text_config`, as the reference script prints it (silu; the head untied; no
/// bias; 1,048,576 positions; `layer_rope_theta` 500,000 on the sliding layers, 0 on the global
/// ones; the rotary embedding the default one).
const CHECKPOINT: GlimmerConfig = GlimmerConfig {
    hidden: 6656,
    heads: 32,
    kv_heads: 2,
    head_dim: 128,
    global_every: 4,
    sliding_window: 2048,
    rope_theta: 500000.0,
    global_rope_theta: None,
    ff: 19968,
    vocab: 202048,
    layers: 52,
    eps: 1e-05,
    post_norm_eps: 1e-08,
    qk_scale: 3.87,
    output_multiplier: 0.19611613513818404,
    logit_cap: 20.0,
};

/// Only one test holds a model at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The first four layers' reference rows. "The capital of France is":
const FRANCE: [i32; 6] = [200000, 954, 7963, 323, 11698, 373];
const FRANCE_TOP10: [usize; 10] = [
    104937, 93490, 100419, 56464, 199972, 2705, 115216, 97303, 111522, 168984,
];
const FRANCE_LOGITS: [f32; 10] = [
    11.90622, 11.0834, 10.73126, 10.53088, 10.52454, 10.41611, 10.31377, 10.13107, 9.9296, 9.83673,
];
const FOX_TOP10: [usize; 10] = [
    156251, 73775, 82747, 16886, 83549, 74642, 26375, 152526, 8113, 152646,
];
const FOX_LOGITS: [f32; 10] = [
    10.78124, 10.63523, 10.54284, 10.42592, 10.34433, 10.33747, 10.23983, 10.07718, 9.92193,
    9.86853,
];
const CHAT: [i32; 159] = [
    200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227,
    101712, 17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 8048,
    4282, 38, 220, 837, 34, 25, 738, 25, 656, 1574, 34956, 300, 9762, 38, 220, 36, 1574, 7533, 290,
    10116, 41712, 393, 1789, 3623, 4568, 25, 392, 2540, 1217, 1566, 35538, 341, 7935, 14479, 335,
    25, 392, 13929, 811, 1217, 1941, 130639, 26001, 18870, 2467, 290, 43910, 917, 6639, 6050, 24,
    4414, 12485, 4298, 328, 290, 1941, 3020, 537, 1867, 7935, 13915, 335, 25, 392, 1556, 1217,
    12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495, 537, 113026, 4097, 511,
    110118, 393, 290, 46103, 22383, 39, 641, 702, 1161, 393, 853, 55985, 18870, 537, 10453, 20276,
    1574, 15, 14757, 73965, 38, 392, 2540, 706, 392, 13929, 811, 706, 392, 1556, 4205, 200008,
    200022, 1556, 200023, 3668, 373, 290, 7963, 323, 11698, 43, 200008, 200022, 140680,
];
const CHAT_TOP10: [usize; 10] = [
    91616, 63655, 48248, 63617, 175203, 188346, 92712, 21264, 75140, 63355,
];
const CHAT_LOGITS: [f32; 10] = [
    11.87035, 11.45625, 11.38646, 11.04673, 10.9876, 10.74964, 10.69258, 10.65908, 10.54874,
    10.50665,
];

/// The whole model's reference rows (52 layers, streamed). "The capital of France is": " Paris"
/// first.
const WHOLE_FRANCE_TOP10: [usize; 10] = [13796, 33241, 262, 24420, 38, 702, 600, 1043, 5789, 1780];
const WHOLE_FRANCE_LOGITS: [f32; 10] = [
    17.37926, 14.1135, 13.9492, 13.91756, 13.83466, 13.76794, 13.66413, 13.57782, 13.56312,
    13.53347,
];
const WHOLE_CHAT_TOP10: [usize; 10] = [328, 153830, 198, 1154, 4282, 517, 1327, 1043, 373, 330];
const WHOLE_CHAT_LOGITS: [f32; 10] = [
    19.35112, 4.76668, 2.65643, 2.10545, 2.09917, 1.99565, 1.94021, 1.91511, 1.90431, 1.63723,
];
/// The chat prompt's greedy answer (`reasoning_effort` "low"): " to=self<|message|>We need answer:
/// Paris. Probably simple." Its narrowest margins are 0.26 (step 7) and 0.32 (step 4).
const ANSWER: [i32; 12] = [
    328, 19669, 200023, 2991, 1657, 3168, 38, 13796, 26, 97147, 5091, 26,
];

/// "The quick brown fox jumps over the lazy dog. " 200 times after the beginning-of-text token:
/// 2,201 tokens, past the 2,048-position window, so the sliding layers' masks hide the start while
/// the global layer still sees it.
const FOX_ONCE: [i32; 11] = [
    954, 7202, 27756, 92637, 67072, 1278, 290, 37463, 10877, 26, 220,
];
const FOX_TIMES: usize = 200;
const BOS: i32 = 200000;

fn fox() -> Vec<i32> {
    let mut ids = vec![BOS];
    for _ in 0..FOX_TIMES {
        ids.extend(FOX_ONCE);
    }
    ids
}

fn tokens(ids: &[i32]) -> Tensor<Flex, 2, Int> {
    Tensor::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), &FlexDevice)
}

fn top10(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order.truncate(10);
    order
}

fn last_logits(model: &Glimmer<Flex>, ids: &[i32]) -> Vec<f32> {
    let mut cache = model.cache(ids.len(), DType::F32, &FlexDevice);
    model
        .forward(tokens(ids), &mut cache, DType::F32)
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

/// The ten most likely next tokens equal the reference's, in order, and their logits are close.
/// Measured (2026-12-19, burn-flex, `--release`, attention's query heads folded by key/value
/// head): four layers 2.3e-5, 2.4e-5 (2,201 positions) and 3.3e-5; the whole model 1.1e-5 and
/// 2.8e-5. The guard is far looser than that, because summation order differs between
/// CPUs and libraries; it exists to catch a wrong layer or a wrong constant, which moves a logit by
/// tenths, not to state an error bound.
fn reproduces(logits: &[f32], want_top: [usize; 10], want_logits: [f32; 10], what: &str) {
    let top = top10(logits);
    assert_eq!(top, want_top, "{what}: the ten most likely next tokens");
    let worst = top
        .iter()
        .zip(want_logits)
        .map(|(&i, want)| (logits[i] - want).abs())
        .fold(0f32, f32::max);
    eprintln!("{what}: largest logit difference from the reference: {worst:e}");
    assert!(worst < 1e-3, "{what}: {worst}");
}

#[test]
fn the_preset_is_the_checkpoints_shape() {
    assert_eq!(MUSE_GLIMMER_1_5, CHECKPOINT);
}

/// One test for the truncated model, so it is loaded once: loading its four layers, the table, the
/// final norm and the head, then reproducing the reference.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs the weights: cargo xtask fetch-weights --model muse-glimmer-1.5, then --features tt-models/weights"
)]
fn the_first_four_layers_load_and_reproduce_the_reference_implementation() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (model, loaded) =
        Glimmer::<Flex>::muse_glimmer_1_5(4, Precision::F32, &FlexDevice).unwrap();
    // Four layers of 12 tensors (four norms, five attention matrices, three MLP ones), the table,
    // the final norm and the head. Left in the files: the other 48 layers and the vision tower.
    assert_eq!(loaded.applied, 4 * 12 + 3, "{loaded:?}");
    assert_eq!(loaded.ignored.len(), 48 * 12 + 809);
    assert!(
        loaded
            .ignored
            .iter()
            .all(|n| n.starts_with("model.vision_") || n.starts_with("layers.")),
        "{:?}",
        loaded.ignored
    );

    reproduces(
        &last_logits(&model, &FRANCE),
        FRANCE_TOP10,
        FRANCE_LOGITS,
        "\"The capital of France is\", four layers",
    );
    let fox = fox();
    assert!(fox.len() > MUSE_GLIMMER_1_5.sliding_window);
    reproduces(
        &last_logits(&model, &fox),
        FOX_TOP10,
        FOX_LOGITS,
        "2,201 tokens, past the window, four layers",
    );
    reproduces(
        &last_logits(&model, &CHAT),
        CHAT_TOP10,
        CHAT_LOGITS,
        "the chat prompt, four layers",
    );
}

/// The whole model streamed: the logits at every position of `ids`, every layer read from the
/// checkpoint in turn ([`Glimmer::streamed_logits`]).
fn streamed(shell: &Glimmer<Flex>, ids: &[i32]) -> Vec<Vec<f32>> {
    let logits = shell
        .streamed_logits(ids, MUSE_GLIMMER_1_5.layers, DType::F32, &FlexDevice, |i| {
            Glimmer::<Flex>::muse_glimmer_1_5_layer(i, Precision::F32, &FlexDevice).map(|(l, _)| l)
        })
        .unwrap();
    let [t, vocab] = logits.dims();
    let flat = logits.into_data().to_vec::<f32>().unwrap();
    (0..t)
        .map(|p| flat[p * vocab..(p + 1) * vocab].to_vec())
        .collect()
}

/// The whole model, its 52 layers read from the checkpoint one at a time beside a model holding
/// only the table, the final norm and the head: the raw prompt's next tokens, and the chat
/// prompt's greedy answer teacher-forced in one pass (the argmax at each of the answer's
/// positions is the reference's next token, and the top ten after the prompt are the reference's).
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs the weights: cargo xtask fetch-weights --model muse-glimmer-1.5, then --features tt-models/weights"
)]
fn the_whole_model_streamed_reproduces_the_reference_implementation() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (shell, loaded) =
        Glimmer::<Flex>::muse_glimmer_1_5(0, Precision::F32, &FlexDevice).unwrap();
    assert_eq!(loaded.applied, 3, "{loaded:?}");
    let (_, layer) =
        Glimmer::<Flex>::muse_glimmer_1_5_layer(51, Precision::F32, &FlexDevice).unwrap();
    assert_eq!(layer.applied, 12, "{layer:?}");

    let france = streamed(&shell, &FRANCE);
    reproduces(
        france.last().unwrap(),
        WHOLE_FRANCE_TOP10,
        WHOLE_FRANCE_LOGITS,
        "\"The capital of France is\", 52 layers",
    );

    // The prompt, then the answer but its last token: position `CHAT.len() - 1 + j` predicts
    // answer token `j`.
    let mut ids = CHAT.to_vec();
    ids.extend(&ANSWER[..ANSWER.len() - 1]);
    let rows = streamed(&shell, &ids);
    reproduces(
        &rows[CHAT.len() - 1],
        WHOLE_CHAT_TOP10,
        WHOLE_CHAT_LOGITS,
        "the chat prompt, 52 layers",
    );
    let answer: Vec<i32> = rows[CHAT.len() - 1..]
        .iter()
        .map(|row| top10(row)[0] as i32)
        .collect();
    assert_eq!(answer, ANSWER, "the greedy answer, teacher-forced");
}
