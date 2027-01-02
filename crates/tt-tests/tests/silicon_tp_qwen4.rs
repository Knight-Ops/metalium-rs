//! Qwen4-35B-A3B on two cards (`crates/tt-models/src/qwen4/README.md`): its routed experts dealt by
//! expert id (`Qwen4::pretrained_for_inference` with `halves`: experts 0-127 on card 0, 128-255 on
//! card 1, each card's routed products over its own, `down`'s two halves summed card 0's first),
//! everything else replicated, traced, under the performance contract (ADR 0006: BFP8 experts and
//! matrices, the KV cache BF16). The n-gram rows are the host's one lookup (ADR 0007), uploaded
//! with each replay.
//!
//! The claims, on silicon (cards 0 and 1):
//! * **bit for bit the one-card oracle**: the first four layers in the halves' layout on two cards
//!   give the logits of the same layout on card 0 alone (each half's experts in turn, then the
//!   halves' sum), greedy and traced, on `TtBackend`;
//! * **the whole model agrees with HuggingFace**: all forty layers (which do not fit one card),
//!   teacher-forced over the prompt set (`tt_models::prompt_sets::qwen4_35b_a3b`), at least
//!   burn-flex's own agreement on the stored values (`Qwen4::emulating`: BFP8 experts and
//!   matrices) less 2 points of top-1 and top-5 (`silicon_tp_inkling`'s margins), and mean PCC
//!   against it at least the reference contract's arithmetic on the same values less 0.005
//!   ([`REFERENCE_ARITHMETIC_PCC_MEAN`], ADR 0006); the decode step timed, and what GDDR is left.
//!   On Qwen4's default backend, `burn_tt::Tt` (`TT_GEN_FUSION=0`: `TtBackend`).
//!   Top-1 equal at every position is not the claim at forty layers: routing near ties part
//!   (run `1796431495` parted at flex's margin 0.044, the largest logit difference 1.21 of 32.6).
//!
//! Model workloads never run on the simulator (`docs/learnings/test-tiers.md`). Out of `SMOKE`, as
//! a newer model's long gates are.
//!
//! `cargo xtask fetch-weights --model qwen4-35b-a3b`, then
//! `cargo xtask silicon --release --device 0 --filter silicon_tp_qwen4` (opens cards 0 and 1)

mod ladder_support;

use burn_flex::{Flex, FlexDevice};
use burn_tt::{TtBackend, TtConfig, TtDevice};
use tt_models::generate::{EagerDecoder, Generation, Shapes, TracedGenerator};
use tt_models::llama::Precision;
use tt_models::pipeline::TracedPipeline;
use tt_models::prompt_sets::{agreement, qwen4_35b_a3b::CASES};
use tt_models::qwen4::model::Qwen4;
use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};

/// "What is the capital of France?" in Qwen's chat template (`step305_qwen4`'s).
const PROMPT: [i32; 17] = [
    248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198, 248068,
    198,
];

fn one_card() -> TtConfig {
    TtConfig::default().topology(burn_tt::Topology::single(0))
}

fn two_cards() -> TtConfig {
    TtConfig::default().topology(burn_tt::Topology::TensorParallel { cards: [0, 1] })
}

fn shapes() -> Shapes {
    Shapes::new(64, &[8, 16]).with_prefixes(&[])
}

fn ms(t: &std::time::Duration) -> f64 {
    t.as_secs_f64() * 1e3
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// The first `layers` layers under the performance contract with the experts in halves, on the
/// device `config` attaches: `steps` greedy tokens after the prompt, traced.
fn greedy(config: TtConfig, layers: usize, steps: usize, label: &str) -> Generation {
    let d = TtDevice::new(0);
    let _guard = burn_tt::attach_with(d, config).unwrap();
    let t0 = std::time::Instant::now();
    let (model, _) = Qwen4::<TtBackend>::qwen4_35b_a3b_for_inference(
        layers,
        burn_tt::Numerics::Performance,
        true,
        &d,
    )
    .unwrap();
    eprintln!("{label}: loaded in {:.1} s", t0.elapsed().as_secs_f64());
    burn_tt::set_capture_reuse(d, true).unwrap();
    let g = TracedGenerator::<_, TtBackend>::new(&model, &shapes(), &d).unwrap();
    let got = g.generate(&PROMPT, steps).unwrap();
    eprintln!("{label}: tokens {:?}", got.tokens);
    got
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter silicon_tp_qwen4"
)]
fn four_layers_on_two_cards_are_the_one_card_oracles_bit_for_bit() {
    const STEPS: usize = 6;
    if let Err(e) = tt_ttsim::fork_scope(|| {
        // Two cards first: a refusal there shows before the oracle's load and build.
        let two = greedy(two_cards(), 4, STEPS, "two cards");
        burn_tt::tp::set_row_parallel_halves(true);
        let oracle = greedy(one_card(), 4, STEPS, "one card, the oracle");
        ladder_support::assert_same(&two, &oracle, "two cards against the one-card oracle");
        println!(
            "MEASURE tp qwen4: 4 layers, BFP8 experts in halves, {} greedy logit rows bit for bit \
             the one-card oracle",
            two.logits.len()
        );
    }) {
        panic!("{e}");
    }
}

/// The whole model's mean logit PCC against burn-flex's emulated model over the prompt set with
/// the performance contract's stored values on two cards and the reference contract's arithmetic
/// (`probe_reference_arithmetic_on_the_stored_values`, run `1796436451`, 2026-12-05; top-1 95.31%,
/// top-5 100% against HuggingFace): the floor's baseline. Not 1: the card's products and SFPU
/// functions are not burn-flex's F32 ones (layer 0 alone moves the streams by ~1e-3), and 40
/// layers of top-8 routing over 256 experts turn that into a few flipped expert choices a
/// prompt, each a step in the streams (`step305_qwen4::probe_streams_by_layer_against_the_emulation`,
/// runs `1796438444`: 3.5e-2 relative by layer 24, in jumps at layers 5, 17-19 and 21-23). The
/// performance contract's own arithmetic lands at the same distance (0.993082, `1796434790`):
/// the reference contract's 0.995 floor of Inkling (`silicon_tp_inkling`) is not this model's.
const REFERENCE_ARITHMETIC_PCC_MEAN: f64 = 0.992340;

/// The key of [`teacher`]'s rows for the emulated model (`tt_tests::reference_cache`): the prompt
/// set, the layers and contract, the source of every workspace crate the host model runs
/// (`tt-models`, and `burn-tt`, `tt-isa`, `tt-layout` that it calls; `tt-kernels` and the firmware
/// run only on the card, and the spot check covers what the key misses), this gate and the shared
/// test code, the lock file and the pinned toolchain, and the weights' stamps.
fn emulated_key(layers: usize, numerics: burn_tt::Numerics) -> tt_tests::reference_cache::Key {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut k = tt_tests::reference_cache::Key::new("qwen4-emulated")
        .bytes(format!("{layers} {numerics:?}").as_bytes());
    for c in &CASES {
        let words = |t: &[i32]| t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        k = k.bytes(&words(c.prompt)).bytes(&words(c.continuation));
    }
    k.sources(
        &root,
        &[
            "Cargo.lock",
            "rust-toolchain.toml",
            "crates/tt-models",
            "crates/burn-tt",
            "crates/tt-isa",
            "crates/tt-layout",
            "crates/tt-tests/src",
            "crates/tt-tests/tests/silicon_tp_qwen4.rs",
        ],
    )
    .file_stamps(
        &root
            .join("vendor/weights")
            .join(tt_models::qwen4::QWEN4_35B_A3B_MODEL),
    )
}

/// burn-flex's teacher-forced logits over the prompt set: after each prompt, then after each of
/// its continuation's tokens but the last ([`tt_models::prompt_sets::Case::top5`]'s positions).
fn teacher(model: &Qwen4<Flex>) -> Vec<Vec<Vec<f32>>> {
    CASES
        .iter()
        .map(|c| {
            let n = c.continuation.len();
            model
                .forced(
                    c.prompt,
                    &c.continuation[..n - 1],
                    Precision::F32,
                    &FlexDevice,
                )
                .logits
        })
        .collect()
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter silicon_tp_qwen4"
)]
fn the_whole_model_on_two_cards_agrees_with_transformers() {
    the_whole_model_agrees(&shapes());
}

/// The same claims, floors and prompts with each prompt one 32-row chunk: from
/// `qwen35::DELTA_BLOCK_ROWS` rows the DeltaNets run the chunkwise delta rule
/// (`tt_kernels::delta_blocks`), which 8- and 16-row chunks never reach. The prompts are 19 to 27
/// tokens, so each chunk has padding rows.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter silicon_tp_qwen4"
)]
fn the_whole_model_in_chunks_of_32_rows_agrees_with_transformers() {
    the_whole_model_agrees(&Shapes::new(64, &[32]).with_prefixes(&[]));
}

/// The same claims, floors and prompts with each prompt one 512-row chunk over a cache of 1,024:
/// from `qwen35::ONLINE_ROWS` rows the full-attention layers run the online attention
/// (`burn_tt::attention_online`, its key blocks combined as they come,
/// `docs/guide/attention.md`), which 32-row chunks never reach. Each chunk is mostly padding rows.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter silicon_tp_qwen4"
)]
fn the_whole_model_in_chunks_of_512_rows_agrees_with_transformers() {
    the_whole_model_agrees(&Shapes::new(1024, &[512]).with_prefixes(&[]));
}

/// burn-flex's emulated model's logits over the prompt set, from the reference cache.
fn emulated_rows(layers: usize, numerics: burn_tt::Numerics) -> Vec<Vec<Vec<f32>>> {
    tt_ttsim::outside_fork(|| {
        let t0 = std::time::Instant::now();
        let (model, _) = Qwen4::<Flex>::qwen4_35b_a3b(layers, Precision::F32, &FlexDevice).unwrap();
        let model = model.emulating(numerics);
        let rows = tt_tests::reference_cache::rows(
            &emulated_key(layers, numerics),
            "qwen4-emulated",
            || teacher(&model),
            // The first prompt's first row afresh, bit for bit the stored one.
            |stored| {
                let fresh = model.forced(CASES[0].prompt, &[], Precision::F32, &FlexDevice);
                let bits = |r: &[f32]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                stored.first().and_then(|c| c.first()).map(|r| bits(r))
                    == fresh.logits.first().map(|r| bits(r))
            },
        );
        eprintln!(
            "burn-flex, emulated: the prompt set in {:.1} s",
            t0.elapsed().as_secs_f64()
        );
        rows
    })
}

/// Teacher-forced logits over the prompt set, from `prefill(prompt)` and `decode(token, position)`,
/// and each prefill's ms.
fn forced(
    prefill: impl Fn(&[i32]) -> Vec<f32>,
    decode: impl Fn(i32, usize) -> Vec<f32>,
) -> (Vec<Vec<Vec<f32>>>, Vec<f64>) {
    let mut got = Vec::new();
    let mut prompts = Vec::new();
    for c in &CASES {
        let n = c.continuation.len();
        let t0 = std::time::Instant::now();
        let mut rows = vec![prefill(c.prompt)];
        prompts.push(ms(&t0.elapsed()));
        for i in 0..n - 1 {
            rows.push(decode(c.continuation[i], c.prompt.len() + i));
        }
        got.push(rows);
    }
    (got, prompts)
}

/// Hold a whole model's rows `got` (`what` ran them) to its recorded floors: against HuggingFace,
/// `silicon_tp_inkling`'s margins on burn-flex's own agreement. The PCC floor is derived from the
/// reference contract's arithmetic on the same stored values (ADR 0006, point 2):
/// `REFERENCE_ARITHMETIC_PCC_MEAN`, less `step269`'s margin.
fn judge(what: &str, got: &[Vec<Vec<f32>>], emulated: &[Vec<Vec<f32>>]) {
    let baseline = agreement(&CASES, emulated, emulated);
    // Each position's correlation with the emulated model, and where the top-1s part: a
    // state carried wrongly grows with the position, rounding does not.
    for ((c, got), want) in CASES.iter().zip(got).zip(emulated) {
        let pcc: Vec<String> = got
            .iter()
            .zip(want)
            .map(|(g, w)| format!("{:.4}", tt_models::prompt_sets::pearson(g, w)))
            .collect();
        // Each parting as (position, the emulated model's lead of its top-1 over the card's,
        // the card's lead of its top-1 over the emulated model's), in logits: near ties part
        // with small leads on both sides.
        let parted: Vec<String> = got
            .iter()
            .zip(want)
            .enumerate()
            .filter(|(_, (g, w))| tt_tests::data::argmax(g) != tt_tests::data::argmax(w))
            .map(|(i, (g, w))| {
                let (gi, wi) = (tt_tests::data::argmax(g), tt_tests::data::argmax(w));
                format!("{i} ({:.3}, {:.3})", w[wi] - w[gi], g[gi] - g[wi])
            })
            .collect();
        eprintln!(
            "{:?} ({} prompt tokens): PCC by position {pcc:?}; top-1 parts from the emulated \
             model's at {parted:?}",
            c.chat,
            c.prompt.len()
        );
    }
    let a = agreement(&CASES, got, emulated);
    println!(
        "MEASURE {what}, against HuggingFace, PCC against the emulated model: {a} (the emulated \
         model's own: {baseline})"
    );
    assert!(a.top1 >= baseline.top1 - 0.02, "top-1: {a}");
    assert!(a.top5 >= baseline.top5 - 0.02, "top-5: {a}");
    assert!(
        a.pcc_mean >= REFERENCE_ARITHMETIC_PCC_MEAN - 0.005,
        "PCC: {a}"
    );
}

/// The whole model on two cards, traced for `shapes`, against HuggingFace and burn-flex's emulated
/// model over the prompt set, on Qwen4's default backend, `burn_tt::Tt` (burn-fusion over
/// `TtBackend`, with its fusers), or on `TtBackend` itself with `TT_GEN_FUSION=0`, as
/// `silicon_bench_models::qwen4_traced_generation` chooses.
fn the_whole_model_agrees(shapes: &Shapes) {
    if std::env::var("TT_GEN_FUSION").is_ok_and(|v| v == "0") {
        the_whole_model_agrees_on::<TtBackend>(shapes, "TtBackend");
    } else {
        the_whole_model_agrees_on::<burn_tt::Tt>(shapes, "Tt");
    }
}

fn the_whole_model_agrees_on<B: tt_models::generate::TracedBackend>(
    shapes: &Shapes,
    backend: &str,
) {
    let layers = QWEN4_35B_A3B.mixer.layers;
    let numerics = burn_tt::Numerics::Performance;
    let emulated = emulated_rows(layers, numerics);
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let d = TtDevice::new(0);
        let _guard = burn_tt::attach_with(d, two_cards()).unwrap();
        burn_tt::startup::reset();
        let t0 = std::time::Instant::now();
        let (model, _) =
            Qwen4::<B>::qwen4_35b_a3b_for_inference(layers, numerics, true, &d).unwrap();
        let free = |what: &str| match burn_tt::gddr_free_bytes(d) {
            Ok((channel, all)) => eprintln!(
                "{what}: GDDR free {:.2} GB, {:.2} GB on the fullest channel",
                all as f64 / 1e9,
                channel as f64 / 1e9
            ),
            Err(e) => eprintln!("{what}: GDDR free unknown ({e})"),
        };
        eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
        free("loaded");
        burn_tt::set_capture_reuse(d, true).unwrap();
        let t0 = std::time::Instant::now();
        let g = TracedGenerator::<_, B>::new(&model, shapes, &d).unwrap();
        eprintln!("traces built in {:.1} s", t0.elapsed().as_secs_f64());
        eprintln!("{}", burn_tt::startup::report());
        free("traced");

        let (got, prompts) = forced(
            |prompt| g.prefill(prompt).unwrap(),
            |token, at| g.decode(token, at).unwrap(),
        );
        let free_run = g.generate_tokens(CASES[0].prompt, 32).unwrap();
        let steps: Vec<f64> = free_run.times[1..].iter().map(ms).collect();
        println!(
            "MEASURE tp qwen4: the whole model on two cards, prompts {prompts:.1?} ms, decode step \
             (performance contract, traced, {backend}, host): median {:.2} ms over {} steps",
            median(&steps),
            steps.len()
        );
        eprintln!("free-running tokens: {:?}", free_run.tokens);
        let what = format!(
            "tp qwen4: the whole model on two cards, chunks of {:?} rows, BFP8 experts dealt by id, \
             on {backend}",
            shapes.chunks
        );
        judge(&what, &got, &emulated);
    }) {
        panic!("{e}");
    }
}

/// The whole model as a layer pipeline (`docs/guide/multi-card.md`), layers 0-19 on card 0 and
/// 20-39 on card 1, held to the same floors as the tensor-parallel model: each prompt one 32-row
/// chunk, which takes the chunkwise delta rule, then teacher-forced steps. One chunk a prompt, so no
/// two overlap: overlapped chunks are `silicon_pipeline_qwen4`'s claim, bit for bit.
#[test]
#[ignore = "pretrained weights; silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
            --filter silicon_tp_qwen4::the_whole_model_as_two_stages_agrees_with_transformers"]
fn the_whole_model_as_two_stages_agrees_with_transformers() {
    let layers = QWEN4_35B_A3B.mixer.layers;
    let numerics = burn_tt::Numerics::Performance;
    let emulated = emulated_rows(layers, numerics);
    let config = tt_tests::burn_device::Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Default::default()
    };
    tt_tests::burn_device::with_mesh_pair(config, |d| {
        let stages = [(0..layers / 2, d[0]), (layers / 2..layers, d[1])].map(|(span, d)| {
            burn_tt::set_capture_reuse(d, true).unwrap();
            let stage = Qwen4::<TtBackend>::stage_for_inference(
                &QWEN4_35B_A3B,
                span,
                QWEN4_35B_A3B_MODEL,
                &QWEN4_35B_A3B_FILES,
                numerics,
                burn_tt::Zeros::Last,
                &d,
            );
            stage.unwrap().0
        });
        let shapes = Shapes::new(64, &[32]);
        let g = TracedPipeline::<_, TtBackend>::new([&stages[0], &stages[1]], &shapes, d).unwrap();
        let (got, prompts) = forced(
            |prompt| g.prefill(prompt).unwrap(),
            |token, at| g.decode(token, at).unwrap(),
        );
        eprintln!("prompts {prompts:.1?} ms");
        judge(
            "pipeline qwen4: the whole model in two stages of twenty layers, chunks of 32 rows",
            &got,
            &emulated,
        );
    });
}

/// The same two stages by rounds of guessed tokens (`crates/tt-models/src/qwen4/README.md`), held to the same floors:
/// after each prompt, passes of three rows with the reference's tokens given, all of them kept, then one
/// to three of them, other tokens in the refused places, whose own number the kept rows do not show.
#[test]
#[ignore = "pretrained weights; silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
            --filter silicon_tp_qwen4::the_whole_models_rounds_agree_with_transformers"]
fn the_whole_models_rounds_agree_with_transformers() {
    let layers = QWEN4_35B_A3B.mixer.layers;
    let numerics = burn_tt::Numerics::Performance;
    let emulated = emulated_rows(layers, numerics);
    let config = tt_tests::burn_device::Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Default::default()
    };
    tt_tests::burn_device::with_mesh_pair(config, |d| {
        let (weights, files) = (QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
        let mut stages = [(0..layers / 2, d[0]), (layers / 2..layers, d[1])].map(|(span, d)| {
            burn_tt::set_capture_reuse(d, true).unwrap();
            let zeros = burn_tt::Zeros::Last;
            let stage = Qwen4::<TtBackend>::stage_for_inference(
                &QWEN4_35B_A3B,
                span,
                weights,
                files,
                numerics,
                zeros,
                &d,
            );
            stage.unwrap().0
        });
        tt_models::qwen4::mtp::Mtp::guess_for(&mut stages, &QWEN4_35B_A3B, weights, files, &d[1])
            .unwrap();
        let shapes = Shapes::new(128, &[32]).with_prefixes(&[]).with_steps(&[]);
        let g = TracedPipeline::<_, TtBackend>::new([&stages[0], &stages[1]], &shapes, d).unwrap();
        let rounds = |kept: &[usize], other: i32| -> Vec<Vec<Vec<f32>>> {
            let of = |c: &tt_models::prompt_sets::Case| {
                let mut rows = vec![g.prefill(c.prompt).unwrap()];
                let (mut at, n) = (0, c.continuation.len());
                for &k in kept.iter().cycle() {
                    let k = k.min(n - 1 - at);
                    if k == 0 {
                        break;
                    }
                    let tokens: Vec<i32> = (0..g.guesses() + 1)
                        .map(|i| if i < k { c.continuation[at + i] } else { other })
                        .collect();
                    let got = g.round_logits(&tokens, c.prompt.len() + at).unwrap();
                    rows.extend(got.into_iter().take(k));
                    at += k;
                }
                rows
            };
            CASES.iter().map(of).collect()
        };
        let what = "pipeline qwen4: the whole model by rounds of three rows";
        let whole = rounds(&[3], 1234);
        judge(&format!("{what}, all kept"), &whole, &emulated);
        let some = rounds(&[2, 1, 3, 1], 1234);
        judge(&format!("{what}, one to three kept"), &some, &emulated);
        assert!(some == rounds(&[2, 1, 3, 1], 777), "by what was refused");
    });
}

/// Fills the reference cache with the rows the whole-model gates read, ~17 minutes of every core
/// (2026-12-20), so that a card run does not compute them while it holds the cards. Opens no card.
#[test]
#[ignore = "host only, pretrained weights: cargo test -p tt-tests --release --test silicon_tp_qwen4 \
            the_reference_rows_are_cached -- --ignored --exact"]
fn the_reference_rows_are_cached() {
    let layers = QWEN4_35B_A3B.mixer.layers;
    let rows = emulated_rows(layers, burn_tt::Numerics::Performance);
    assert_eq!(rows.len(), CASES.len());
}

/// The meter for the whole model's distance from burn-flex's emulation (PCC mean 0.9931, least
/// 0.9518 under the performance contract: runs `1796433171`, `1796434790`): the same stored values
/// (BFP8 experts and matrices) on two cards, the arithmetic under the reference contract
/// (`Qwen4::computing_under`: F32 activations and KV cache, `HiFi4`). Near 1 says the distance is
/// the performance contract's arithmetic; as far says something else differs. A probe, not a gate.
#[test]
#[ignore = "probe, silicon (cards 0 and 1): cargo xtask silicon --release --device 0 --filter \
            silicon_tp_qwen4::probe_reference_arithmetic"]
fn probe_reference_arithmetic_on_the_stored_values() {
    let layers = QWEN4_35B_A3B.mixer.layers;
    let emulated = tt_ttsim::outside_fork(|| {
        let (model, _) = Qwen4::<Flex>::qwen4_35b_a3b(layers, Precision::F32, &FlexDevice).unwrap();
        teacher(&model.emulating(burn_tt::Numerics::Performance))
    });
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let d = TtDevice::new(0);
        let _guard = burn_tt::attach_with(d, two_cards()).unwrap();
        let (model, _) = Qwen4::<TtBackend>::qwen4_35b_a3b_for_inference(
            layers,
            burn_tt::Numerics::Performance,
            true,
            &d,
        )
        .unwrap();
        let model = model.computing_under(burn_tt::Numerics::Reference);
        burn_tt::set_capture_reuse(d, true).unwrap();
        let g = TracedGenerator::<_, TtBackend>::new(&model, &shapes(), &d).unwrap();
        let mut got = Vec::new();
        for c in &CASES {
            let n = c.continuation.len();
            let mut rows = vec![g.prefill(c.prompt).unwrap()];
            for i in 0..n - 1 {
                rows.push(g.decode(c.continuation[i], c.prompt.len() + i).unwrap());
            }
            got.push(rows);
        }
        for (c, (got, want)) in CASES.iter().zip(got.iter().zip(&emulated)) {
            let pcc: Vec<String> = got
                .iter()
                .zip(want)
                .map(|(g, w)| format!("{:.4}", tt_models::prompt_sets::pearson(g, w)))
                .collect();
            eprintln!("{:?}: PCC by position {pcc:?}", c.chat);
        }
        println!(
            "MEASURE tp qwen4 probe: the stored values of the performance contract, the reference \
             contract's arithmetic, against HuggingFace, PCC against the emulated model: {}",
            agreement(&CASES, &got, &emulated)
        );
    }) {
        panic!("{e}");
    }
}
