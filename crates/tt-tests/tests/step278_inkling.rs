//! Inkling 2 Mini, a looped mixture-of-experts decoder (`tt_models::inkling`), on burn-tt against
//! burn-flex. The model is described in `crates/tt-models/src/inkling/README.md`.
//!
//! burn-flex is the oracle: `tt-models`' `inkling_host` holds the pretrained model there to
//! HuggingFace `transformers` (identical top-10, logits within 2.7e-5, the reference's greedy
//! tokens). On the card a layer's experts are three whole matrices; the router's top-k is chosen on
//! the card and each token's products read only its experts' blocks (the routed form,
//! `docs/guide/mixture-of-experts.md`), bit for bit the dense form (every expert computed, the unrouted ones
//! weighted zero), where the host reads only the routed ones from the bank: the agreement is also
//! that of the forms of the MoE.
//!
//! - **The toy model** (`inkling::TOY`, random weights): the whole structure (the prelude, the loop's
//!   three passes and their messages, the block after, sliding and full layers, a prompt past the
//!   window and the log floor) eagerly on the card, teacher-forced top-1 equal to burn-flex's at
//!   every position, under `assert_native_model`; and traced, bit for bit its fixed-shape schedule
//!   run eagerly.
//! - **The pretrained prelude** under the reference contract (F32 experts): top-1 equal to
//!   burn-flex's at every position.
//! - **The whole model, traced, under the performance contract** (BFP4 experts): against
//!   HuggingFace's prompt set, held to its own emulated values; and its decode timed
//!   (`decode_timed`, with the profile mode for where a step goes).
//! - **The routed form is the dense form, bit for bit**: a toy's layers (F32, BFP8, BFP4 experts; one
//!   token and three) and the pretrained model's schedule (BFP4), eagerly; and its traced generator
//!   the eager routed schedule's.
//! - Two probes, printed: `trace_footprint` (the program cache a trace holds as the model grows).
//!
//! Measured results: `docs/learnings/performance-log.md`.
//!
//! Model workload: silicon only (`docs/learnings/test-tiers.md`).

mod ladder_support;

use burn_flex::{Flex, FlexDevice};
use tt_models::inkling::{Inkling, TOY};
use tt_models::llama::Precision;
use tt_tests::burn_device::Config;

/// The seed of the toy's random weights: one model every run. Unseeded, each run drew another, and a
/// draw whose closest top-1 margin fell under the card's rounding difference from Flex failed the
/// teacher-forced comparison by chance (`1796936370`: margin 0.0002, difference 1.6e-2).
const SEED: u64 = 7;

/// `config`'s model with [`SEED`]'s weights, on burn-flex.
fn seeded(config: &tt_models::inkling::InklingConfig) -> Inkling<Flex> {
    <Flex as burn::tensor::backend::Backend>::seed(&FlexDevice, SEED);
    Inkling::<Flex>::new(config, &FlexDevice)
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 1 --filter step278_inkling"
)]
fn the_toy_model_runs_eagerly_on_the_card_as_on_flex() {
    let host = seeded(&TOY);
    let prompt = ladder_support::prompt(14, TOY.unpadded_vocab);
    ladder_support::flex_then_device(
        Config::default(),
        Precision::F32,
        &prompt,
        6,
        || host.copied_to::<Flex>(&FlexDevice),
        |d| host.copied_to(d),
    );
}

/// The toy model's traced generation (`TracedGenerator` over `InklingCache`: 24 slots' keys, values
/// and four convolution states each) is its fixed-shape schedule run eagerly on the card, bit for
/// bit, and agrees with burn-flex's growing state at every prediction. Prompts that pad a chunk of
/// 16 by 2 rows and a chunk of 8 by 3, through one generator (a prompt from position 0 forgets the
/// last one's state).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 1 --filter step278_inkling"
)]
fn the_toy_model_traces_as_it_runs_eagerly() {
    use tt_models::generate::{generate_fixed, EagerDecoder, Shapes};
    const STEPS: usize = 6;
    let host = seeded(&TOY);
    let prompts = [
        ladder_support::prompt(14, TOY.unpadded_vocab),
        ladder_support::prompt(5, TOY.unpadded_vocab),
    ];
    let want: Vec<_> = prompts
        .iter()
        .map(|p| host.generate(p, STEPS, Precision::F32, &FlexDevice))
        .collect();
    let shapes = Shapes::new(64, &[8, 16]).with_prefixes(&[]);
    tt_tests::burn_device::with_device(Config::default(), |d| {
        let model = host.copied_to::<burn_tt::TtBackend>(&d);
        let t0 = std::time::Instant::now();
        // A step's ~10,000 ops would otherwise hold every visit's intermediates (a one-row
        // activation is whole tile rows: the MoE's ~4.7 MB each), more than the card has.
        traces_on(d);
        let g = ladder_support::traced(&model, &shapes, &d);
        eprintln!("built in {:.1} s", t0.elapsed().as_secs_f64());
        for (p, want) in prompts.iter().zip(&want) {
            let got = ladder_support::generate(&g, p, STEPS);
            eprintln!(
                "traced, prompt {}: tokens {:?}, prompt {:.1} ms, then {:.1?} ms",
                p.len(),
                got.tokens,
                got.times[0].as_secs_f64() * 1e3,
                got.times[1..]
                    .iter()
                    .map(|t| t.as_secs_f64() * 1e3)
                    .collect::<Vec<_>>()
            );
            ladder_support::compare(&format!("traced, prompt {}", p.len()), want, &got);
            let fixed = generate_fixed(&model, p, STEPS, &shapes, &d).unwrap();
            ladder_support::assert_same(
                &got,
                &fixed,
                &format!(
                    "prompt {}, traced against its schedule run eagerly",
                    p.len()
                ),
            );
        }
    });
}

/// The toy model traced on `burn_tt::Tt` (burn-fusion over `TtBackend`: its fusers, and burn-tt's
/// custom ops -- the top-k, the routed products, attention with sinks -- in its stream) is its
/// traced generation on `TtBackend` bit for bit, and its own fixed-shape schedule run eagerly
/// (`crates/tt-models/src/inkling/README.md`).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 1 --filter step278_inkling"
)]
fn the_toy_model_traces_on_fusion_as_on_tt_backend() {
    use tt_models::generate::{generate_fixed, Shapes, TracedGenerator};
    const STEPS: usize = 6;
    let host = seeded(&TOY);
    let prompts = [
        ladder_support::prompt(14, TOY.unpadded_vocab),
        ladder_support::prompt(5, TOY.unpadded_vocab),
    ];
    let shapes = Shapes::new(64, &[8, 16]).with_prefixes(&[]);
    tt_tests::burn_device::with_device(Config::default(), |d| {
        traces_on(d);
        let plain = host.copied_to::<burn_tt::TtBackend>(&d);
        let fused = host.copied_to::<burn_tt::Tt>(&d);
        let g0 = TracedGenerator::new(&plain, &shapes, &d).unwrap();
        let g1 = TracedGenerator::new(&fused, &shapes, &d).unwrap();
        for p in &prompts {
            let want = g0.generate(p, STEPS).unwrap();
            let got = g1.generate(p, STEPS).unwrap();
            ladder_support::assert_same(
                &got,
                &want,
                &format!("prompt {}, Tt against TtBackend", p.len()),
            );
            let fixed = generate_fixed(&fused, p, STEPS, &shapes, &d).unwrap();
            ladder_support::assert_same(
                &got,
                &fixed,
                &format!(
                    "prompt {}, Tt traced against its schedule run eagerly",
                    p.len()
                ),
            );
        }
    });
}

/// The routed MoE is the dense form bit for bit (`docs/guide/mixture-of-experts.md`): each layer's
/// experts as whole matrices, a token's products reading only its routed experts' blocks
/// (`burn_tt::top_k_ids`, `burn_tt::matmul_routed`) against every expert computed and the unrouted
/// ones weighted zero, for one token and for three (one routed product each), with the experts
/// F32 (reference contract), BFP8 and BFP4 (performance contract). A toy of 16 experts, 2 routed,
/// two-tile blocks. The routed form ran (its ops in the report), reading the router's ids (no top-k
/// of its own), and the dense did not.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 1 --filter step278_inkling"
)]
fn the_routed_experts_are_the_dense_form_bit_for_bit() {
    use burn::tensor::{Distribution, Tensor};
    use tt_models::inkling::{moe_experts, route, InklingConfig};
    use tt_models::quant::Format;
    let cfg = InklingConfig {
        experts: 16,
        top_k: 2,
        expert_ff: 64,
        ..TOY
    };
    let host = seeded(&cfg);
    tt_tests::burn_device::with_device(Config::default(), |d| {
        for (numerics, experts) in [
            (burn_tt::Numerics::Reference, Format::F32),
            (burn_tt::Numerics::Performance, Format::Bfp8),
            (burn_tt::Numerics::Performance, Format::Bfp4),
        ] {
            let model = host
                .copied_to::<burn_tt::TtBackend>(&d)
                .with_formats(numerics, experts);
            let every = model.clone().computing_every_expert();
            for layer in [0, cfg.layers - 1] {
                let moe = model.moe(layer);
                for t in [1usize, 3] {
                    let what = format!("{experts:?} experts, layer {layer}, {t} tokens");
                    let x = Tensor::<burn_tt::TtBackend, 2>::random(
                        [t, cfg.hidden],
                        Distribution::Normal(0.0, 1.0),
                        &d,
                    );
                    let routing = route(&cfg, moe, x.clone());
                    let bits = |y: Tensor<burn_tt::TtBackend, 2>| -> Vec<u32> {
                        y.into_data()
                            .to_vec::<f32>()
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect()
                    };
                    let (routed, report) = burn_tt::with_report(|| {
                        bits(moe_experts(&cfg, moe, None, x.clone(), &routing))
                    });
                    let ran = |op: &str| report.op(op).map_or(0, |s| s.jobs);
                    // The routed experts read the router's ids: no top-k of their own.
                    assert!(
                        ran("matmul_routed") > 0 && ran("topk/ids") == 0,
                        "{what}: routed"
                    );
                    let (dense, report) = burn_tt::with_report(|| {
                        bits(moe_experts(
                            &cfg,
                            every.moe(layer),
                            None,
                            x.clone(),
                            &routing,
                        ))
                    });
                    assert_eq!(
                        report.op("matmul_routed").map_or(0, |s| s.jobs),
                        0,
                        "{what}"
                    );
                    assert_eq!(routed, dense, "{what}: routed against dense");
                }
            }
        }
    });
}

/// How the model's traces are captured on `d`: reusing their freed tensors' GDDR (a step's ~17,000
/// ops would otherwise hold every visit's intermediates, a one-row activation whole tile rows), and
/// planned for L1 residency as every capture is by default: 143.2 ms a step against 146.2 without
/// (BFP4 experts, routed, card 1, by process ABBA, `docs/guide/l1-residency.md`), at ~165 s more
/// of trace build. The plan holds nothing resident here (its budget is 0: some products' layouts need
/// the whole arena); the gain is its dropped writes, ~2,500 tensors a step made and never read.
/// (Residency was off here while its planner took minutes on these captures.)
fn traces_on(d: burn_tt::TtDevice) {
    burn_tt::set_capture_reuse(d, true).unwrap();
}

/// "What is the capital of France?" in the model's chat template (`tt-models`' `inkling_host`).
const CHAT: [i32; 20] = [
    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 1775, 149884,
    149876, 151451, 149879, 151194, 30, 200010,
];

/// The pretrained prelude (its first block: five sliding layers and the first full-attention layer,
/// with its dynamic convolutions; then the final mix, norm and head) under the reference contract on
/// the card (experts F32, dense, 24.5 GB; the checkpoint's BF16 matrices stored BF16) against
/// burn-flex (experts from the bank, routed only), eagerly: teacher-forced top-1 equal at every
/// position. A prelude because the whole model's F32 experts (98 GB) fit neither the card nor the
/// host.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model inkling-2-mini, then cargo xtask silicon --release --device 1 --filter step278_inkling"
)]
fn the_pretrained_prelude_runs_on_the_card_as_on_flex() {
    use tt_models::inkling::INKLING_2_MINI;
    use tt_models::quant::Format;
    let cfg = INKLING_2_MINI.prelude(6);
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    ladder_support::flex_then_device(
        config,
        Precision::F32,
        &CHAT,
        6,
        || Inkling::<Flex>::pretrained(&cfg, &FlexDevice).unwrap().0,
        |d| {
            Inkling::<burn_tt::TtBackend>::pretrained_for_inference(
                &cfg,
                burn_tt::Numerics::Reference,
                Format::F32,
                d,
            )
            .unwrap()
            .0
        },
    );
}

/// The process's resident memory, in GB.
fn rss_gb() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok())
        .map_or(0.0, |kb| kb / 1e6)
}

/// The whole model on the card as inference runs it, traced, under the performance contract
/// (`Inkling::pretrained_for_inference`: the experts dense BFP4, the projections BFP8, the
/// embedding table and the head the checkpoint's BF16, the KV cache BF16, the router F32),
/// teacher-forced over HuggingFace's prompt set (`tt_models::prompt_sets::inkling_2_mini`: four
/// chat prompts, 32 greedy tokens each).
///
/// BFP4 experts because BFP8's do not fit one card dense: 24 layers' BFP8 experts leave ~611 MB a
/// channel, and the two BF16 tables need ~232 MB a channel each in runs the stored experts leave
/// shorter (card 1, 2026-11-25).
///
/// **Held: the card computes its model.** Its specification is burn-flex on the same values
/// (`Inkling::emulating`: the experts rounded to BFP4, the projections to BFP8, as the card holds
/// them), and the thresholds are the 1.7B's rule (`step269`, the owner's margins, 2026-11-10) with
/// that model as the baseline: top-1 and top-5 against HuggingFace at least the emulated model's
/// less 2 points, mean PCC against the emulated model at least 1 less 0.005.
///
/// **Recorded: what the format costs.** burn-flex F32 (100% top-1 against HuggingFace) and the
/// emulated BFP4 model against HuggingFace: BFP4 re-quantises the NVFP4 experts, which is the
/// format's loss, not the card's (as the 1.7B's BFP4 `gate|up` option is recorded). Decode is timed
/// as the generator runs it, greedy on the card, a token read back a step.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model inkling-2-mini, then cargo xtask silicon --release --device 1 --timeout-secs 7200 --filter step278_inkling"
)]
fn the_model_traced_under_the_performance_contract_agrees_with_transformers() {
    model_traced_agrees::<burn_tt::TtBackend>();
}

/// [`the_model_traced_under_the_performance_contract_agrees_with_transformers`] on `burn_tt::Tt`
/// (burn-fusion over `TtBackend`: its fusers and burn-tt's custom ops in its stream): the same
/// agreement (`crates/tt-models/src/inkling/README.md`).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 1 --filter step278_inkling"
)]
fn the_model_traced_on_fusion_agrees_with_transformers() {
    model_traced_agrees::<burn_tt::Tt>();
}

fn model_traced_agrees<B: tt_models::generate::TracedBackend>() {
    use tt_models::generate::{Shapes, TracedGenerator};
    use tt_models::inkling::INKLING_2_MINI;
    use tt_models::prompt_sets::{agreement, inkling_2_mini::CASES};
    use tt_models::quant::Format;

    let (flex, emulated) = tt_ttsim::outside_fork(|| {
        let (model, _) = Inkling::<Flex>::pretrained(&INKLING_2_MINI, &FlexDevice).unwrap();
        let flex = teacher(&model);
        let model = model.emulating(burn_tt::Numerics::Performance, Format::Bfp4);
        (flex, teacher(&model))
    });
    eprintln!(
        "burn-flex F32 against HuggingFace: {}",
        agreement(&CASES, &flex, &flex)
    );
    let baseline = agreement(&CASES, &emulated, &emulated);
    eprintln!("burn-flex, BFP4 experts and BFP8 projections emulated, against HuggingFace (the baseline): {baseline}");
    eprintln!(
        "  its correlation with burn-flex F32: {}",
        agreement(&CASES, &emulated, &flex)
    );
    eprintln!("after burn-flex: {:.1} GB resident", rss_gb());

    let shapes = Shapes::new(64, &[8]).with_prefixes(&[]);
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    {
        let (label, experts, held) = ("BFP4 experts", Format::Bfp4, true);
        let (flex, emulated) = (&flex, &emulated);
        tt_tests::burn_device::with_device(config, |d| {
            burn_tt::startup::reset();
            let t0 = std::time::Instant::now();
            let (model, _) = Inkling::<B>::pretrained_for_inference(
                &INKLING_2_MINI,
                burn_tt::Numerics::Performance,
                experts,
                &d,
            )
            .unwrap();
            eprintln!(
                "{label}: loaded and stored in {:.1} s, {:.1} GB resident",
                t0.elapsed().as_secs_f64(),
                rss_gb()
            );
            let t0 = std::time::Instant::now();
            // A step's ~10,000 ops would otherwise hold every visit's intermediates (a one-row
            // activation is whole tile rows: the MoE's ~4.7 MB each), more than the card has.
            traces_on(d);
            let g = TracedGenerator::new(&model, &shapes, &d).unwrap();
            eprintln!(
                "{label}: traces built in {:.1} s",
                t0.elapsed().as_secs_f64()
            );
            eprintln!("{}", burn_tt::startup::report());
            let got: Vec<Vec<Vec<f32>>> = CASES
                .iter()
                .map(|c| {
                    let n = c.continuation.len();
                    let mut rows = vec![g.prefill(c.prompt).unwrap()];
                    for i in 0..n - 1 {
                        rows.push(g.decode(c.continuation[i], c.prompt.len() + i).unwrap());
                    }
                    rows
                })
                .collect();
            eprintln!(
                "{label}: against HuggingFace, PCC against burn-flex F32: {}",
                agreement(&CASES, &got, flex)
            );
            let a = agreement(&CASES, &got, emulated);
            eprintln!("{label}: against HuggingFace, PCC against the emulated model: {a}");
            // Greedy decode on the card, a token read back a step.
            let run = g.generate_tokens(CASES[0].prompt, 32).unwrap();
            let steps: Vec<f64> = run.times[1..]
                .iter()
                .map(|t| t.as_secs_f64() * 1e3)
                .collect();
            let mut sorted = steps.clone();
            sorted.sort_by(f64::total_cmp);
            eprintln!(
                "{label}: decode, batch 1, {} steps: median {:.2} ms (min {:.2}, max {:.2}), prompt {:.1} ms",
                steps.len(),
                sorted[sorted.len() / 2],
                sorted[0],
                sorted[sorted.len() - 1],
                run.times[0].as_secs_f64() * 1e3
            );
            if held {
                assert!(a.top1 >= baseline.top1 - 0.02, "{label} top-1: {a}");
                assert!(a.top5 >= baseline.top5 - 0.02, "{label} top-5: {a}");
                assert!(a.pcc_mean >= 1.0 - 0.005, "{label} PCC: {a}");
            }
        });
    }
}

/// The whole model's routed MoE is its dense form, bit for bit, eagerly and traced
/// (`docs/guide/mixture-of-experts.md`): the pretrained model with BFP4 experts under the
/// performance contract, its fixed-shape schedule (a 12-token prompt as a chunk of 8 and one of 4,
/// then decode steps) run eagerly with each token's products reading only its routed experts' blocks
/// and with every expert computed, the same logits at every prediction; and the traced generator's
/// the eager routed schedule's, bit for bit.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 1 --timeout-secs 3600 --filter step278_inkling::the_model_s_routed"
)]
fn the_model_s_routed_experts_are_its_dense_form_bit_for_bit() {
    use tt_models::generate::{generate_fixed, Shapes};
    use tt_models::inkling::INKLING_2_MINI;
    use tt_models::quant::Format;
    const STEPS: usize = 3;
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let t0 = std::time::Instant::now();
        let (model, _) = Inkling::<burn_tt::TtBackend>::pretrained_for_inference(
            &INKLING_2_MINI,
            burn_tt::Numerics::Performance,
            Format::Bfp4,
            &d,
        )
        .unwrap();
        eprintln!("loaded and stored in {:.1} s", t0.elapsed().as_secs_f64());
        let shapes = Shapes::new(64, &[8]).with_prefixes(&[]);
        let prompt = &CHAT[..12];
        let t0 = std::time::Instant::now();
        let (routed, report) =
            burn_tt::with_report(|| generate_fixed(&model, prompt, STEPS, &shapes, &d).unwrap());
        eprintln!(
            "routed, eagerly: tokens {:?} in {:.1} s",
            routed.tokens,
            t0.elapsed().as_secs_f64()
        );
        assert!(
            report.op("matmul_routed").map_or(0, |s| s.jobs) > 0,
            "routed"
        );
        let every = model.clone().computing_every_expert();
        let t0 = std::time::Instant::now();
        let dense = generate_fixed(&every, prompt, STEPS, &shapes, &d).unwrap();
        drop(every);
        eprintln!(
            "dense, eagerly: tokens {:?} in {:.1} s",
            dense.tokens,
            t0.elapsed().as_secs_f64()
        );
        ladder_support::assert_same(&routed, &dense, "routed against dense, eagerly");
        traces_on(d);
        let t0 = std::time::Instant::now();
        let g = ladder_support::traced(&model, &shapes, &d);
        eprintln!("traces built in {:.1} s", t0.elapsed().as_secs_f64());
        let traced = ladder_support::generate(&g, prompt, STEPS);
        ladder_support::assert_same(&traced, &routed, "traced against the eager routed schedule");
    });
}

/// The whole model's decode under the performance contract, timed: greedy on the card, a token read
/// back a step, after the chat prompt. Run with the profile mode (`cargo xtask silicon --profile`)
/// for where a step's time goes by op; `the_model_traced_...` holds its quality.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 1 --profile --filter step278_inkling::decode_timed"
)]
fn decode_timed() {
    decode_timed_on::<burn_tt::TtBackend>();
}

/// [`decode_timed`] on `burn_tt::Tt` (burn-fusion over `TtBackend`), where burn-fusion's fusers
/// see the step (`crates/tt-models/src/inkling/README.md`); the step's tokens are `decode_timed`'s.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 1 --filter step278_inkling::decode_timed_fusion"
)]
fn decode_timed_fusion() {
    decode_timed_on::<burn_tt::Tt>();
}

fn decode_timed_on<B: tt_models::generate::TracedBackend>() {
    use tt_models::generate::{Shapes, TracedGenerator};
    use tt_models::inkling::INKLING_2_MINI;
    use tt_models::quant::Format;
    // BFP4: BFP8's dense experts do not fit one card with the rest (`the_model_traced_...`).
    let experts = Format::Bfp4;
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let (model, _) = Inkling::<B>::pretrained_for_inference(
            &INKLING_2_MINI,
            burn_tt::Numerics::Performance,
            experts,
            &d,
        )
        .unwrap();
        let free = || burn_tt::gddr_free_bytes(d).unwrap();
        eprintln!("loaded: GDDR free (fullest channel, all) {:?}", free());
        let shapes = Shapes::new(64, &[8]).with_prefixes(&[]);
        // A step's ~10,000 ops would otherwise hold every visit's intermediates (a one-row
        // activation is whole tile rows: the MoE's ~4.7 MB each), more than the card has.
        traces_on(d);
        let g = TracedGenerator::new(&model, &shapes, &d).unwrap();
        eprintln!("traced: GDDR free {:?}", free());
        // What burn-fusion's fusers ran while the traces were captured (none on `TtBackend`).
        let fused = burn_tt::fused_counts();
        eprintln!("fused while capturing: {fused:?}");
        let _ = g.generate_tokens(&CHAT, 4).unwrap();
        // Runs of 24 tokens (the cache holds 64 positions). In the profile mode (`TT_PROFILE`, which
        // the silicon runner passes; it passes no other variable of the caller's) seventeen, enough
        // replays for the profile to stamp every op of the step a window at a time.
        let runs = if std::env::var_os("TT_PROFILE").is_some() {
            17
        } else {
            1
        };
        let mut steps = Vec::new();
        let mut run = g.generate_tokens(&CHAT, 24).unwrap();
        steps.extend(run.times[1..].iter().map(|t| t.as_secs_f64() * 1e3));
        for _ in 1..runs {
            run = g.generate_tokens(&CHAT, 24).unwrap();
            steps.extend(run.times[1..].iter().map(|t| t.as_secs_f64() * 1e3));
        }
        let mut sorted = steps.clone();
        sorted.sort_by(f64::total_cmp);
        eprintln!(
            "{experts:?} experts: decode, batch 1, {} steps: median {:.2} ms (p10 {:.2}, p90 {:.2}); tokens {:?}",
            steps.len(),
            sorted[sorted.len() / 2],
            sorted[sorted.len() / 10],
            sorted[sorted.len() * 9 / 10],
            run.tokens
        );
    });
}

/// How much of a unit's program cache a decode step's trace holds as the model grows: the real
/// widths with random weights (16 experts, a 4,096-token head, so the dense matrices are small), the
/// prelude's first `n` layers and then the whole model. A trace must fit the cache whole (no trace
/// segmentation yet, roadmap W8). A probe, printed, not held.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "silicon probe: cargo xtask silicon --release --device 1 --filter step278_inkling::trace_footprint"
)]
fn trace_footprint() {
    use tt_models::generate::{Shapes, TracedGenerator};
    use tt_models::inkling::{InklingConfig, INKLING_2_MINI};
    let base = InklingConfig {
        experts: 16,
        vocab: 4096,
        unpadded_vocab: 4000,
        ..INKLING_2_MINI
    };
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    use tt_models::quant::Format;
    let perf = burn_tt::Numerics::Performance;
    let cases: Vec<(&str, InklingConfig, Option<Format>, usize)> = vec![
        ("16 experts, BFP4, chunk 8", base, Some(Format::Bfp4), 8),
        ("16 experts, BFP4, chunk 32", base, Some(Format::Bfp4), 32),
        (
            "prelude 2, 128 experts, F32",
            InklingConfig {
                experts: 128,
                ..base.prelude(2)
            },
            None,
            8,
        ),
        (
            "prelude 2, 128 experts, BFP4",
            InklingConfig {
                experts: 128,
                ..base.prelude(2)
            },
            Some(Format::Bfp4),
            8,
        ),
        (
            "prelude 2, 16 experts, the 201,024-row head",
            InklingConfig {
                vocab: 201024,
                unpadded_vocab: 200058,
                ..base.prelude(2)
            },
            Some(Format::Bfp4),
            8,
        ),
    ];
    for (label, cfg, format, chunk) in cases {
        tt_tests::burn_device::with_device(config, |d| {
            let model = Inkling::<burn_tt::TtBackend>::new(&cfg, &d);
            let model = match format {
                Some(f) => model.with_formats(perf, f),
                None => model,
            };
            let shapes = Shapes::new(64, &[chunk]).with_prefixes(&[]);
            match TracedGenerator::new(&model, &shapes, &d) {
                Ok(g) => {
                    for set in g.footprint().unwrap() {
                        let (held, size) = set.cache_held_bytes();
                        eprintln!(
                            "{label}: program cache {held} of {size} bytes on the fullest unit"
                        );
                    }
                }
                Err(e) => eprintln!("{label}: the capture failed: {e}"),
            }
        });
    }
}

/// burn-flex's teacher-forced logits over the prompt set: every position of each case in one pass.
fn teacher(model: &Inkling<Flex>) -> Vec<Vec<Vec<f32>>> {
    use tt_models::inkling::INKLING_2_MINI;
    use tt_models::prompt_sets::inkling_2_mini::CASES;
    CASES
        .iter()
        .map(|c| {
            let n = c.continuation.len();
            let mut ids = c.prompt.to_vec();
            ids.extend_from_slice(&c.continuation[..n - 1]);
            let t = ids.len();
            let mut state = model.state(&FlexDevice);
            let all = model
                .logits_all(
                    burn::tensor::Tensor::from_data(
                        burn::tensor::TensorData::new(ids, [1, t]),
                        &FlexDevice,
                    ),
                    &mut state,
                )
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let v = INKLING_2_MINI.unpadded_vocab;
            (c.prompt.len() - 1..t)
                .map(|r| all[r * v..(r + 1) * v].to_vec())
                .collect()
        })
        .collect()
}

/// The whole model with **BFP8 experts** on the card, eagerly, teacher-forced over HuggingFace's
/// prompt set (`Inkling::pretrained_for_inference_in_parts`: the experts stored first, then the
/// embedding table and the head in 64 pieces, ~3.6 MB a channel each, a run the channels still hold
/// beside 27 GB of BFP8 experts; the whole tables, 232 MB a channel, find none, nor do eight pieces'
/// 29 MB, nor the traces' 8.6 GB). Held as
/// the traced BFP4 model is, against burn-flex on its own stored values (the experts rounded to
/// BFP8): top-1 and top-5 against HuggingFace at least the emulated model's less 2 points, mean PCC
/// against it at least 1 less 0.005.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 1 --timeout-secs 7200 --filter step278_inkling::the_model_with_bfp8"
)]
fn the_model_with_bfp8_experts_agrees_with_transformers_eagerly() {
    use tt_models::generate::EagerDecoder;
    use tt_models::inkling::INKLING_2_MINI;
    use tt_models::prompt_sets::{agreement, inkling_2_mini::CASES};
    use tt_models::quant::Format;
    let emulated = tt_ttsim::outside_fork(|| {
        let (model, _) = Inkling::<Flex>::pretrained(&INKLING_2_MINI, &FlexDevice).unwrap();
        teacher(&model.emulating(burn_tt::Numerics::Performance, Format::Bfp8))
    });
    let baseline = agreement(&CASES, &emulated, &emulated);
    eprintln!(
        "burn-flex, BFP8 experts and projections emulated, against HuggingFace (the baseline): {baseline}"
    );
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    let emulated = &emulated;
    tt_tests::burn_device::with_device(config, |d| {
        let t0 = std::time::Instant::now();
        let (model, _) = Inkling::<burn_tt::TtBackend>::pretrained_for_inference_in_parts(
            &INKLING_2_MINI,
            burn_tt::Numerics::Performance,
            Format::Bfp8,
            &d,
            64,
        )
        .unwrap();
        // Storing runs as it is queued: wait for it, so a failure is named here.
        let free = burn_tt::gddr_free_bytes(d).unwrap();
        eprintln!(
            "BFP8 experts: loaded and stored in {:.1} s; GDDR free (fullest channel, all) {free:?}",
            t0.elapsed().as_secs_f64()
        );
        let got: Vec<Vec<Vec<f32>>> = CASES
            .iter()
            .map(|c| {
                let n = c.continuation.len();
                let t0 = std::time::Instant::now();
                let g = model.forced(c.prompt, &c.continuation[..n - 1], Precision::F32, &d);
                eprintln!(
                    "{:?}: {} positions in {:.1} s",
                    c.chat,
                    g.logits.len(),
                    t0.elapsed().as_secs_f64()
                );
                g.logits
            })
            .collect();
        let a = agreement(&CASES, &got, emulated);
        eprintln!("BFP8 experts, eager: against HuggingFace, PCC against the emulated model: {a}");
        assert!(a.top1 >= baseline.top1 - 0.02, "BFP8 top-1: {a}");
        assert!(a.top5 >= baseline.top5 - 0.02, "BFP8 top-5: {a}");
        assert!(a.pcc_mean >= 1.0 - 0.005, "BFP8 PCC: {a}");
    });
}
