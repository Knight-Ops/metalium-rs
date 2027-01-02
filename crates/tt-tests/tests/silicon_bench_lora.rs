//! Fine-tuning a pretrained language model with low-rank adapters on one card: a traced step of
//! `tt_models::llama::LlamaLora` over SmolLM2-1.7B-Instruct's frozen weights, AdamW, beside the same step on burn-flex.
//!
//! Each step is the whole of it: the forward pass over `batch * seq` tokens, the loss at every position, the backward
//! pass through every frozen weight, and the adapters' update. It is timed on the host twice: alone, from the step's
//! inputs to its loss (`step`), and as a training loop takes it, each step started while the card is at the one before
//! (`step in a loop`). The tokens are the prompt set's (`tt_models::prompt_sets::smollm2_1_7b`).
//!
//! What is held, outside the timing: the loss falls. burn-flex's first losses from the same adapters are reported beside
//! the card's; the gradients themselves are `step497_trained_ops`'s and `lora_host`'s.
//!
//! Silicon only, `#[ignore]`d: `cargo xtask bench --release --filter silicon_bench_lora`. `TT_LORA_SHAPE=<batch>x<seq>`,
//! `TT_LORA_LAYERS` and `TT_LORA_HOST_STEPS` (burn-flex's steps, 0 for none) choose another run.

#![cfg(feature = "silicon")]

use std::time::Instant;

use burn::backend::Autodiff;
use burn::module::{AutodiffModule, Module};
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::record::{BinBytesRecorder, FullPrecisionSettings, Recorder};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{InputPayload, Numerics, StepKind, TracedTrainingStep, Tt, TtDevice};
use tt_mnist::trace::{primitive_float, primitive_int, tensor_int, Trained};
use tt_models::llama::{Llama, LlamaConfig, LlamaLora, Precision, Target, SMOLLM2_1_7B_INSTRUCT};
use tt_models::lora::LoraConfig;
use tt_models::prompt_sets::smollm2_1_7b::CASES;
use tt_tests::bench::{report, Stats};
use tt_tests::burn_device::{with_device, Config};

type Ad = Autodiff<Tt>;

const LORA: LoraConfig = LoraConfig {
    rank: 16,
    alpha: 32.0,
};
const TARGETS: [Target; 2] = [Target::Q, Target::V];
const RATE: f64 = 1e-3;
/// Batches taken in turn.
const BATCHES: usize = 2;
const SAMPLES: usize = 9;
/// Steps of a run in which the host notes a step while the card takes the one before, and how many such runs.
const AHEAD: [usize; 2] = [8, 3];

fn var(name: &str, default: usize) -> usize {
    let set = std::env::var(name).ok();
    set.map_or(default, |v| v.parse().expect("a number"))
}

/// `[batch, seq]`.
fn shape() -> [usize; 2] {
    let Ok(v) = std::env::var("TT_LORA_SHAPE") else {
        return [4, 256];
    };
    let (b, t) = v.split_once('x').expect("<batch>x<seq>");
    [b, t].map(|n| n.parse().expect("a number"))
}

/// Batch `step`'s tokens and, for each, the one after it.
fn batch(step: usize, [n, t]: [usize; 2]) -> [Vec<i32>; 2] {
    let text = CASES.iter().flat_map(|c| [c.prompt, c.continuation]);
    let text: Vec<i32> = text.flatten().copied().collect();
    // Each row from a place of its own in the text, which is read round and round.
    let at = |row: usize, i: usize| text[((step % BATCHES * n + row) * 61 + i) % text.len()];
    [0, 1].map(|next| {
        let rows = 0..n;
        rows.flat_map(|row| (0..t).map(move |i| (row, i + next)))
            .map(|(row, i)| at(row, i))
            .collect()
    })
}

fn bits(v: Vec<i32>) -> InputPayload {
    InputPayload::Bits(v.into_iter().map(|t| t as u32).collect())
}

fn loss<B: Backend>(
    model: &Llama<B>,
    adapters: &LlamaLora<B>,
    tokens: Tensor<B, 2, Int>,
    next: Tensor<B, 1, Int>,
) -> Tensor<B, 1> {
    let logits = model.logits(tokens, Some(adapters));
    let [n, t, vocab] = logits.dims();
    burn_tt::cross_entropy(logits.reshape([n * t, vocab]), next).mean()
}

/// A step of the adapters: the loss before it, and the adapters after.
fn step<B: AutodiffBackend, O: Optimizer<LlamaLora<B>, B>>(
    model: &Llama<B>,
    adapters: LlamaLora<B>,
    optim: &mut O,
    tokens: Tensor<B, 2, Int>,
    next: Tensor<B, 1, Int>,
) -> (Tensor<B, 1>, LlamaLora<B>) {
    let loss = loss(model, &adapters, tokens, next);
    let grads = GradientsParams::from_grads(loss.backward(), &adapters);
    (loss, optim.step(RATE, adapters, grads))
}

fn recorder() -> BinBytesRecorder<FullPrecisionSettings> {
    BinBytesRecorder::default()
}

/// burn-flex's losses and seconds a step, from the adapters in `start`.
fn on_the_host(config: &LlamaConfig, start: &[u8], steps: usize) -> (Vec<f32>, Vec<f64>) {
    type Host = Autodiff<Flex>;
    if steps == 0 {
        return Default::default();
    }
    let d = FlexDevice;
    let (model, _) =
        Llama::<Flex>::smollm2_1_7b_instruct(config.layers, Precision::F32, &d).unwrap();
    let model = Llama::<Host>::from_inner(model).no_grad();
    let mut adapters = LlamaLora::<Host>::new(config, LORA, &TARGETS, &d)
        .load_record(recorder().load(start.to_vec(), &d).unwrap());
    let mut optim = AdamWConfig::new().init();
    let [n, t] = shape();
    let (mut losses, mut seconds) = (Vec::new(), Vec::new());
    for i in 0..steps {
        let [x, y] = batch(i, [n, t]);
        let t0 = Instant::now();
        let x = Tensor::from_data(TensorData::new(x, [n, t]), &d);
        let y = Tensor::from_data(TensorData::new(y, [n * t]), &d);
        let (loss, next) = step(&model, adapters, &mut optim, x, y);
        losses.push(loss.into_scalar());
        adapters = next;
        seconds.push(t0.elapsed().as_secs_f64());
        eprintln!(
            "burn-flex step {i}: loss {}, {:.1} s",
            losses[i], seconds[i]
        );
    }
    (losses, seconds)
}

fn fine_tune(numerics: Numerics, name: &str) {
    let [n, t] = shape();
    let config =
        SMOLLM2_1_7B_INSTRUCT.with_layers(var("TT_LORA_LAYERS", SMOLLM2_1_7B_INSTRUCT.layers));
    // The same adapters in every run: two runs' losses can be compared bit for bit.
    Flex::seed(&FlexDevice, 1);
    let start = LlamaLora::<Flex>::new(&config, LORA, &TARGETS, &FlexDevice);
    let start = recorder().record(start.into_record(), ()).unwrap();
    let host = on_the_host(&config, &start, var("TT_LORA_HOST_STEPS", 0));
    let key = format!(
        "smollm2-1.7b lora {name}, {} layers, {n}x{t}",
        config.layers
    );
    let attach = Config {
        numerics: Some(numerics),
        tiles: std::env::var("TT_TILES")
            .is_err()
            .then_some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(attach, |d| {
        on_the_card(&d, &config, &start, &key, numerics, &host.0);
    });
    if !host.1.is_empty() {
        let ms = host.1.iter().map(|s| s * 1e3);
        report(
            &format!("{key} step, burn-flex"),
            "ms",
            "host",
            Stats::of(ms),
        );
    }
}

fn on_the_card(
    d: &TtDevice,
    config: &LlamaConfig,
    start: &[u8],
    key: &str,
    numerics: Numerics,
    host: &[f32],
) {
    let [n, t] = shape();
    let (model, _) = Llama::<Tt>::smollm2_1_7b_instruct(config.layers, Precision::F32, d).unwrap();
    let model = Llama::<Ad>::from_inner(model.for_training(numerics)).no_grad();
    let adapters = LlamaLora::<Ad>::new(config, LORA, &TARGETS, d)
        .load_record(recorder().load(start.to_vec(), d).unwrap());
    let made = |v: Vec<i32>, dims: [usize; 2]| {
        primitive_int(Tensor::<Ad, 2, Int>::from_data(TensorData::new(v, dims), d))
    };
    // A step's intermediates are many times what it holds at once.
    burn_tt::set_capture_reuse(*d, true).unwrap();
    let [x, y] = batch(0, [n, t]);
    let inputs = [made(x, [n, t]), made(y, [n, t])];
    for i in &inputs {
        i.ensure_resident();
    }
    let state = Trained::new(adapters, AdamWConfig::new().init());
    let mut run = TracedTrainingStep::new(&[&inputs[0], &inputs[1]], state, |s, inputs, _| {
        let (x, y) = (
            tensor_int::<Ad, 2>(&inputs[0]),
            tensor_int::<Ad, 2>(&inputs[1]),
        );
        let (loss, next) = step(&model, s.model.clone(), &mut s.optim, x, y.reshape([n * t]));
        s.model = next;
        primitive_float(loss)
    })
    .unwrap();
    run.set_name("lora step");
    let (mut losses, mut ms, mut notes, mut cards) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    while ms.len() < SAMPLES {
        let i = losses.len();
        let inputs = batch(i, [n, t]).map(bits).to_vec();
        let t0 = Instant::now();
        let ran = run.step(inputs).unwrap();
        let took = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!("step {i}: loss {}, {took:.1} ms, {ran:?}", ran.loss);
        losses.push(ran.loss);
        if ran.kind == StepKind::Replayed {
            ms.push(took);
            notes.push(ran.note.as_secs_f64() * 1e3);
            cards.push(took - ran.note.as_secs_f64() * 1e3);
        }
    }
    let in_a_loop = (0..AHEAD[1]).map(|_| {
        // The clock starts at the first loss: no step was under way while that step was noted.
        let (mut first, mut under_way) = (None, None);
        for _ in 0..AHEAD[0] {
            let i = losses.len() + usize::from(under_way.is_some());
            let next = run.start(batch(i, [n, t]).map(bits).to_vec());
            if let Some(before) = under_way.replace(next.unwrap()) {
                losses.push(before.wait().unwrap().loss);
                first.get_or_insert_with(Instant::now);
            }
        }
        losses.push(under_way.take().expect("a step").wait().unwrap().loss);
        let first = first.expect("several steps");
        first.elapsed().as_secs_f64() * 1e3 / (AHEAD[0] - 1) as f64
    });
    let in_a_loop = Stats::of(in_a_loop.collect::<Vec<_>>());
    report(&format!("{key} step in a loop"), "ms", "host", in_a_loop);
    report(&format!("{key} step"), "ms", "host", Stats::of(ms));
    report(&format!("{key} note"), "ms", "host", Stats::of(notes));
    report(&format!("{key} replay"), "ms", "host", Stats::of(cards));
    let ops = run.ops().unwrap();
    report(
        &format!("{key} ops"),
        "ops",
        "count",
        Stats::of([ops.len() as f64]),
    );
    if let Ok(path) = std::env::var("TT_TRACE_OPS") {
        let lines: Vec<String> = ops.iter().map(|o| format!("{o:?}")).collect();
        std::fs::write(path, lines.join("\n")).unwrap();
    }
    for (i, (card, host)) in losses.iter().zip(host).enumerate() {
        for (who, loss) in [("card", card), ("burn-flex", host)] {
            report(
                &format!("{key} loss of step {i}, {who}"),
                "nats",
                "value",
                Stats::of([f64::from(*loss)]),
            );
        }
    }
    let last = losses.len() - 1;
    let falls = (0..BATCHES).all(|b| losses[last - b] < losses[(last - b) % BATCHES]);
    assert!(falls, "the loss does not fall: {losses:?}");
}

#[test]
#[ignore = "a card benchmark: cargo xtask bench --filter silicon_bench_lora"]
fn smollm2_1_7b_reference() {
    fine_tune(Numerics::Reference, "reference");
}

#[test]
#[ignore = "a card benchmark: cargo xtask bench --filter silicon_bench_lora"]
fn smollm2_1_7b_performance() {
    fine_tune(Numerics::Performance, "performance");
}
