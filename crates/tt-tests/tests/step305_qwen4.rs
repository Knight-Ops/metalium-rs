//! Qwen4-35B-A3B (`tt_models::qwen4`) on burn-tt against burn-flex: the one-card bring-up of
//! `docs/plans/qwen4-35b-a3b.md` (phase 4).
//!
//! burn-flex is the oracle: `tt-models`' `qwen4_host` holds the pretrained model there to
//! HuggingFace `transformers` (the first four layers' streams within 6.2e-7, the whole model's
//! top 10 and greedy tokens). On the card a layer's experts are three whole matrices, the router's
//! top 8 is chosen on the card, and each token's products read only its experts' blocks (the
//! routed form, as Inkling's); on the host they are the bank's, expert by expert. The n-gram
//! layer's rows are the host's one lookup (ADR 0007), uploaded each step as creation data.
//!
//! - **The toy model** (`qwen4::QWEN4_TOY`, random weights, a synthetic n-gram table): every part
//!   (DeltaNets, the gated attention, four streams, the n-gram layer, the MoE with a shared expert)
//!   eagerly on the card, teacher-forced top-1 equal to burn-flex's at every position, under
//!   `assert_native_model`.
//! - **The pretrained first four layers**, reference contract (F32 experts): the same claim.
//! - **Traced under the performance contract**, the four layers and the QSA selection past the dense
//!   range, against burn-flex's model holding the stored values: on `TtBackend` and on `burn_tt::Tt`
//!   (burn-fusion with its fusers), Qwen4's default backend.
//!
//! Model workload: silicon only (`docs/learnings/test-tiers.md`).

mod ladder_support;

use burn_flex::{Flex, FlexDevice};
use burn_tt::TtBackend;
use tt_models::llama::Precision;
use tt_models::quant::Format;
use tt_models::qwen4::model::Qwen4;
use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_TOY};
use tt_tests::burn_device::Config;

/// "What is the capital of France?" in Qwen's chat template (`step260_qwen35`'s tokens: Qwen4
/// shares Qwen3.5's vocabulary): 17 tokens.
const PROMPT: [i32; 17] = [
    248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198, 248068,
    198,
];

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 0 --filter step305_qwen4"
)]
fn the_toy_model_runs_eagerly_on_the_card_as_on_flex() {
    let host = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
    let prompt = ladder_support::prompt(14, QWEN4_TOY.mixer.vocab);
    ladder_support::flex_then_device(
        Config::default(),
        Precision::F32,
        &prompt,
        6,
        || host.copied_to::<Flex>(&FlexDevice),
        |d| host.copied_to(d),
    );
}

/// The toy model's traced generation (`TracedGenerator` over `Qwen4Cache`, each replay uploading
/// its tokens' n-gram rows as one more input) is its fixed-shape schedule run eagerly on the card,
/// bit for bit, and agrees with burn-flex's growing state at every prediction. Prompts that pad a
/// chunk of 16 by 2 rows and a chunk of 8 by 3, through one generator (a prompt from position 0
/// forgets the last one's state and its n-gram history).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 0 --filter step305_qwen4"
)]
fn the_toy_model_traces_as_it_runs_eagerly() {
    use tt_models::generate::{generate_fixed, EagerDecoder, Shapes};
    const STEPS: usize = 6;
    let host = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
    let vocab = QWEN4_TOY.mixer.vocab;
    let prompts = [
        ladder_support::prompt(14, vocab),
        ladder_support::prompt(5, vocab),
    ];
    let want: Vec<_> = prompts
        .iter()
        .map(|p| host.generate(p, STEPS, Precision::F32, &FlexDevice))
        .collect();
    let shapes = Shapes::new(64, &[8, 16]).with_prefixes(&[]);
    tt_tests::burn_device::with_device(Config::default(), |d| {
        let model = host.copied_to::<TtBackend>(&d);
        let t0 = std::time::Instant::now();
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

/// The checkpoint's first four layers (three DeltaNets, the n-gram layer on layer 1, the attention
/// on layer 3), every expert F32 on the card: the reference contract's arithmetic on the
/// checkpoint's values, against the bank's experts on burn-flex.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter step305_qwen4"
)]
fn the_first_four_layers_run_eagerly_on_the_card_as_on_flex() {
    const LAYERS: usize = 4;
    ladder_support::flex_then_device(
        Config::default(),
        Precision::F32,
        &PROMPT,
        8,
        || {
            Qwen4::<Flex>::qwen4_35b_a3b(LAYERS, Precision::F32, &FlexDevice)
                .unwrap()
                .0
        },
        |d| {
            let t0 = std::time::Instant::now();
            let (model, _) = Qwen4::<TtBackend>::qwen4_35b_a3b(LAYERS, Precision::F32, d).unwrap();
            let model = model.with_dense_experts(Format::F32, false);
            eprintln!(
                "{} layers of {} loaded, experts dense, in {:.1} s",
                LAYERS,
                QWEN4_35B_A3B.mixer.layers,
                t0.elapsed().as_secs_f64()
            );
            model
        },
    );
}

/// The first four layers under the performance contract (BFP8 experts and matrices, the KV cache
/// BF16), traced on the card (each replay uploading its tokens' n-gram rows), teacher-forced with
/// burn-flex's greedy tokens: top-1 equal at every position to burn-flex's model holding the
/// stored values (`Qwen4::emulating`: the matrices and the experts rounded as the card holds them).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter step305_qwen4"
)]
fn the_first_four_layers_trace_under_the_performance_contract_as_flex_emulates_them() {
    four_layers_traced::<TtBackend>("on TtBackend");
}

/// [`the_first_four_layers_trace_under_the_performance_contract_as_flex_emulates_them`] on
/// `burn_tt::Tt` (burn-fusion over `TtBackend`, with its fusers): Qwen4's default backend, whose
/// joined element-wise ops are bit for bit the ops they stand for (ADR 0005).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter step305_qwen4"
)]
fn the_first_four_layers_trace_on_tt_as_flex_emulates_them() {
    four_layers_traced::<burn_tt::Tt>("on Tt");
}

fn four_layers_traced<B: tt_models::generate::TracedBackend>(backend: &str) {
    use tt_models::generate::{EagerDecoder, Generation, Shapes, TracedGenerator};
    const LAYERS: usize = 4;
    const STEPS: usize = 8;
    let numerics = burn_tt::Numerics::Performance;
    let want: Generation = tt_ttsim::outside_fork(|| {
        let (model, _) = Qwen4::<Flex>::qwen4_35b_a3b(LAYERS, Precision::F32, &FlexDevice).unwrap();
        let model = model.emulating(numerics).unwrap();
        model.generate(&PROMPT, STEPS, Precision::F32, &FlexDevice)
    });
    eprintln!("burn-flex, emulated: tokens {:?}", want.tokens);
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        burn_tt::startup::reset();
        let t0 = std::time::Instant::now();
        let (model, _) =
            Qwen4::<B>::qwen4_35b_a3b_for_inference(LAYERS, numerics, false, &d).unwrap();
        eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
        let t0 = std::time::Instant::now();
        let shapes = Shapes::new(64, &[8, 16]).with_prefixes(&[]);
        let g = TracedGenerator::<_, B>::new(&model, &shapes, &d).unwrap();
        eprintln!("traces built in {:.1} s", t0.elapsed().as_secs_f64());
        eprintln!("{}", burn_tt::startup::report());
        let mut got = Generation {
            times: Vec::new(),
            tokens: want.tokens.clone(),
            logits: Vec::new(),
        };
        let t0 = std::time::Instant::now();
        got.logits.push(g.prefill(&PROMPT).unwrap());
        got.times.push(t0.elapsed());
        for (i, &token) in want.tokens[..STEPS - 1].iter().enumerate() {
            let t0 = std::time::Instant::now();
            got.logits.push(g.decode(token, PROMPT.len() + i).unwrap());
            got.times.push(t0.elapsed());
        }
        eprintln!(
            "traced, teacher-forced: prompt {:.1} ms, then {:.1?} ms",
            got.times[0].as_secs_f64() * 1e3,
            got.times[1..]
                .iter()
                .map(|t| t.as_secs_f64() * 1e3)
                .collect::<Vec<_>>()
        );
        ladder_support::compare(
            &format!("performance contract, traced, {backend}"),
            &want,
            &got,
        );
    });
}

/// Rounds of three tokens of which some are refused, traced on `Tt` over the first four layers under
/// the performance contract.
///
/// - **What a refused token was changes nothing**, bit for bit: the same rounds with other guesses in
///   the refused places give the same logits after every kept token and after the plain step that
///   follows (which settles the last round). The control: another *kept* token changes them.
/// - The logits after the kept tokens are the one-token steps' of the same sequence, as two
///   computations of one model are held to each other (`ladder_support::compare`: a round's sums are
///   grouped otherwise than a step's).
/// - The choices made on the card are the logits' largest, and a round that does not follow the last
///   one or does not fit the cache is refused by name.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter step305_qwen4"
)]
fn what_a_round_refuses_leaves_no_trace() {
    use tt_models::generate::{Generation, Shapes, TracedGenerator};
    const T: usize = 3;
    const PRIMED: usize = 9;
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let numerics = burn_tt::Numerics::Performance;
        let (mut model, _) =
            Qwen4::<burn_tt::Tt>::qwen4_35b_a3b_for_inference(4, numerics, false, &d).unwrap();
        model.set_held_rows(T);
        let shapes = Shapes::new(64, &[8, 16]).with_prefixes(&[]);
        let g = TracedGenerator::<_, burn_tt::Tt>::new(&model, &shapes, &d).unwrap();
        let fed = long_prompt(40);
        let of = |fed: &[i32], logits: Vec<Vec<f32>>| Generation {
            times: Vec::new(),
            tokens: fed[PRIMED + 1..PRIMED + 1 + logits.len()].to_vec(),
            logits,
        };
        g.prefill(&fed[..PRIMED]).unwrap();
        let steps: Vec<Vec<f32>> = (PRIMED..fed.len() - 1)
            .map(|p| g.decode(fed[p], p).unwrap())
            .collect();
        // Every kept token's logits, and those of a plain step after the rounds, the refused places
        // holding the sequence's own tokens moved by `other`.
        let run = |fed: &[i32], rounds: &[usize], other: i32| -> Vec<Vec<f32>> {
            g.prefill(&fed[..PRIMED]).unwrap();
            let (mut p, mut got) = (PRIMED, Vec::new());
            for &kept in rounds {
                let mut tokens = fed[p..p + T].to_vec();
                let vocab = QWEN4_35B_A3B.mixer.vocab as i32;
                tokens[kept..]
                    .iter_mut()
                    .for_each(|t| *t = (*t + other) % vocab);
                let mut rows = g.round_logits(&tokens, p).unwrap();
                assert_eq!(rows.len(), T);
                rows.truncate(kept);
                got.extend(rows);
                p += kept;
            }
            got.push(g.decode(fed[p], p).unwrap());
            got
        };
        let all_bits = |g: &[Vec<f32>]| -> Vec<Vec<u32>> {
            g.iter().map(|v| ladder_support::bits(v)).collect()
        };
        for rounds in [
            vec![1, 1, 1, 1, 1],
            vec![3, 3, 3, 3],
            vec![2, 1, 3, 2, 3, 1],
        ] {
            let got = run(&fed, &rounds, 1);
            let again = run(&fed, &rounds, 1234);
            for (i, (a, b)) in all_bits(&got).iter().zip(all_bits(&again)).enumerate() {
                assert!(*a == b, "{rounds:?}: kept token {i} by what was refused");
            }
            let n = got.len();
            ladder_support::compare(
                &format!("rounds {rounds:?} against steps"),
                &of(&fed, steps[..n].to_vec()),
                &of(&fed, got),
            );
        }
        // Control: the second token of the first round, kept, is another.
        let mut moved = fed.clone();
        moved[PRIMED + 1] += 1;
        let (a, b) = (run(&fed, &[2, 1], 1), run(&moved, &[2, 1], 1));
        let same: Vec<bool> = (all_bits(&a).iter().zip(all_bits(&b)))
            .map(|(a, b)| *a == b)
            .collect();
        assert_eq!(same, [true, false, false, false], "a kept token changed");

        let largest = run(&fed, &[3], 1);
        let largest: Vec<i32> = largest[..T]
            .iter()
            .map(|r| ladder_support::argmax(r) as i32)
            .collect();
        let chosen = {
            g.prefill(&fed[..PRIMED]).unwrap();
            g.round(&fed[PRIMED..PRIMED + T], PRIMED).unwrap()
        };
        assert_eq!(chosen, largest, "the card's choices");
        // With that round pending: past its tokens, past the cache, too few tokens.
        let refused = |tokens: &[i32], at: usize| g.round(tokens, at).unwrap_err().to_string();
        println!("{}", refused(&fed[..T], PRIMED + T + 1));
        println!("{}", refused(&fed[..T], 62));
        println!("{}", refused(&fed[..2], PRIMED));
    });
}

/// QSA past the dense range on the card (`docs/plans/qwen4-35b-a3b.md` phase 6): the checkpoint's
/// first four layers with the indexer's budget cut to 64 tokens (dense up to 67), so a prompt of
/// 100 makes the attention layer (3) choose each query's 16 best groups of 4. The prompt is the
/// prompt set's tokens end to end. Its tokens at once, then 8 steps (each selecting): the reference
/// contract on the card, every expert F32, against burn-flex's, under `assert_native_model`.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter step305_qwen4"
)]
fn past_the_dense_range_the_first_four_layers_select_on_the_card_as_on_flex() {
    let config = sparse_four_layers();
    let prompt = long_prompt(100);
    assert!(prompt.len() > config.dense_limit());
    ladder_support::flex_then_device(
        Config::default(),
        Precision::F32,
        &prompt,
        8,
        || {
            Qwen4::<Flex>::pretrained(
                &config,
                tt_models::qwen4::QWEN4_35B_A3B_MODEL,
                &tt_models::qwen4::QWEN4_35B_A3B_FILES,
                Precision::F32,
                &FlexDevice,
            )
            .unwrap()
            .0
        },
        |d| {
            let (model, _) = Qwen4::<TtBackend>::pretrained(
                &config,
                tt_models::qwen4::QWEN4_35B_A3B_MODEL,
                &tt_models::qwen4::QWEN4_35B_A3B_FILES,
                Precision::F32,
                d,
            )
            .unwrap();
            model.with_dense_experts(Format::F32, false)
        },
    );
}

/// The same four layers and budget under the performance contract, traced: a 128-position cache in
/// chunks of 16 (chunks attending to 64 positions compute no selection, to 128 they do; decode
/// steps attend to 128), the 100-token prompt teacher-forced through 8 steps with burn-flex's
/// greedy tokens, top-1 equal at every position to burn-flex's model holding the stored values.
/// Both ways a chunk reads its chosen keys: their blocks alone, and the cache under a mask.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter step305_qwen4"
)]
fn past_the_dense_range_the_first_four_layers_trace_their_selection_as_flex_emulates_it() {
    selection_traced::<TtBackend>("on TtBackend");
}

/// [`past_the_dense_range_the_first_four_layers_trace_their_selection_as_flex_emulates_it`] on
/// `burn_tt::Tt`, Qwen4's default backend.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter step305_qwen4"
)]
fn past_the_dense_range_the_first_four_layers_trace_their_selection_on_tt_as_flex_emulates_it() {
    selection_traced::<burn_tt::Tt>("on Tt");
}

fn selection_traced<B: tt_models::generate::TracedBackend>(backend: &str) {
    use tt_models::generate::{EagerDecoder, Generation, Shapes, TracedGenerator};
    const STEPS: usize = 8;
    let config = sparse_four_layers();
    let prompt = long_prompt(100);
    let numerics = burn_tt::Numerics::Performance;
    let load = |d| {
        Qwen4::pretrained(
            &config,
            tt_models::qwen4::QWEN4_35B_A3B_MODEL,
            &tt_models::qwen4::QWEN4_35B_A3B_FILES,
            Precision::F32,
            d,
        )
    };
    let want: Generation = tt_ttsim::outside_fork(|| {
        let (model, _) = load(&FlexDevice).unwrap();
        let model: Qwen4<Flex> = model.emulating(numerics).unwrap();
        model.generate(&prompt, STEPS, Precision::F32, &FlexDevice)
    });
    eprintln!("burn-flex, emulated: tokens {:?}", want.tokens);
    let config_tiles = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    tt_tests::burn_device::with_device(config_tiles, |d| {
        let (mut model, _) = Qwen4::<B>::pretrained_for_inference(
            &config,
            tt_models::qwen4::QWEN4_35B_A3B_MODEL,
            &tt_models::qwen4::QWEN4_35B_A3B_FILES,
            numerics,
            false,
            &d,
        )
        .unwrap();
        for (way, from) in [("by block", 0), ("under a mask", usize::MAX)] {
            model.set_blocks_from(from);
            let t0 = std::time::Instant::now();
            let g = TracedGenerator::<_, B>::new(&model, &Shapes::new(128, &[16]), &d).unwrap();
            eprintln!("traces built in {:.1} s", t0.elapsed().as_secs_f64());
            let mut got = Generation {
                times: Vec::new(),
                tokens: want.tokens.clone(),
                logits: Vec::new(),
            };
            let t0 = std::time::Instant::now();
            got.logits.push(g.prefill(&prompt).unwrap());
            got.times.push(t0.elapsed());
            for (i, &token) in want.tokens[..STEPS - 1].iter().enumerate() {
                let t0 = std::time::Instant::now();
                got.logits.push(g.decode(token, prompt.len() + i).unwrap());
                got.times.push(t0.elapsed());
            }
            eprintln!(
                "traced, teacher-forced: prompt {:.1} ms, then {:.1?} ms",
                got.times[0].as_secs_f64() * 1e3,
                got.times[1..]
                    .iter()
                    .map(|t| t.as_secs_f64() * 1e3)
                    .collect::<Vec<_>>()
            );
            ladder_support::compare(
                &format!("performance contract, traced, selecting {way}, {backend}"),
                &want,
                &got,
            );
        }
    });
}

/// The first four layers with a QSA budget of 64 tokens: dense up to 67.
fn sparse_four_layers() -> tt_models::qwen4::Qwen4Config {
    tt_models::qwen4::Qwen4Config {
        indexer_budget: 64,
        ..QWEN4_35B_A3B.with_layers(4)
    }
}

/// The prompt set's tokens end to end, repeated to `n`.
fn long_prompt(n: usize) -> Vec<i32> {
    use tt_models::prompt_sets::qwen4_35b_a3b::CASES;
    CASES
        .iter()
        .flat_map(|c| c.prompt.iter().chain(c.continuation))
        .copied()
        .cycle()
        .take(n)
        .collect()
}

/// The meter for the whole model's distance from burn-flex's emulation on two cards (PCC mean
/// 0.993 under either contract's arithmetic: `silicon_tp_qwen4`'s runs `1796434790`,
/// `1796436451`): the first `TT_QWEN4_PROBE_LAYERS` layers (default 16) with the performance
/// contract's stored values, eagerly on card 0 under the reference contract, over the first
/// prompt of the set; after every layer, each stream's RMS difference from burn-flex's emulated
/// model relative to its RMS, at the prompt's last position and over all of it, and the logits'.
/// Growth from layer 0 says each op's arithmetic; a jump says one layer's. With
/// `TT_EXACT_MATMUL=1` the products are exact F32 (slow: 6 layers in reach). A probe, not a gate.
#[test]
#[ignore = "probe, silicon: cargo xtask silicon --release --device 0 --include-ignored --filter \
            step305_qwen4::probe_streams"]
fn probe_streams_by_layer_against_the_emulation() {
    use tt_models::prompt_sets::qwen4_35b_a3b::CASES;
    let layers: usize = std::env::var("TT_QWEN4_PROBE_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let ids: Vec<u32> = CASES[0].prompt.iter().map(|&t| t as u32).collect();
    let numerics = burn_tt::Numerics::Performance;
    fn record<B: burn::tensor::backend::Backend>(
        model: &Qwen4<B>,
        ids: &[u32],
        device: &B::Device,
    ) -> Vec<Vec<f32>> {
        let mut state = model.state(64, burn::tensor::DType::F32, device);
        let mut seen = Vec::new();
        let last = model.streams_each(ids, &mut state, &mut |_, x| {
            seen.push(x.clone().into_data().to_vec::<f32>().unwrap())
        });
        seen.push(last.into_data().to_vec::<f32>().unwrap());
        // The last position's logits, from a fresh state.
        let mut state = model.state(64, burn::tensor::DType::F32, device);
        seen.push(
            model
                .forward(ids, &mut state)
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
        );
        seen
    }
    let want = tt_ttsim::outside_fork(|| {
        let (model, _) = Qwen4::<Flex>::qwen4_35b_a3b(layers, Precision::F32, &FlexDevice).unwrap();
        record(&model.emulating(numerics).unwrap(), &ids, &FlexDevice)
    });
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let (model, _) =
            Qwen4::<TtBackend>::qwen4_35b_a3b_for_inference(layers, numerics, false, &d).unwrap();
        let model = model.computing_under(burn_tt::Numerics::Reference);
        let got = record(&model, &ids, &d);
        let width = QWEN4_35B_A3B.mixer.hidden;
        let t = ids.len();
        let rel = |g: &[f32], w: &[f32]| -> f64 {
            let (mut d2, mut w2) = (0f64, 0f64);
            for (&a, &b) in g.iter().zip(w) {
                d2 += ((a - b) as f64).powi(2);
                w2 += (b as f64).powi(2);
            }
            (d2 / w2).sqrt()
        };
        let (logits_got, logits_want) = (got.last().unwrap(), want.last().unwrap());
        eprintln!(
            "MEASURE qwen4 probe: {layers} layers' logits at the last position: relative RMS \
             difference {:.3e}, PCC {:.6}, top-1 {} against {}",
            rel(logits_got, logits_want),
            tt_models::prompt_sets::pearson(logits_got, logits_want),
            ladder_support::argmax(logits_got),
            ladder_support::argmax(logits_want)
        );
        let n = got.len() - 1;
        for (i, (g, w)) in got[..n].iter().zip(&want[..n]).enumerate() {
            let streams = w.len() / (t * width);
            let row = (t - 1) * streams * width;
            let at_last: Vec<String> = (0..streams)
                .map(|s| {
                    let r = row + s * width..row + (s + 1) * width;
                    format!("{:.2e}", rel(&g[r.clone()], &w[r]))
                })
                .collect();
            eprintln!(
                "MEASURE qwen4 probe: before layer {i}: relative RMS difference over the prompt \
                 {:.3e}, at its last position by stream {at_last:?}",
                rel(g, w)
            );
        }
    });
}

/// The performance contract's router (one matmul) against the SFPU's products, the reference
/// contract's: the first four layers on card 0 under the performance contract, eagerly, a 512-token prompt in
/// one pass and an 8,192-token prompt in 1,024-token chunks, with `TT_ROUTER_COMPARE=1` printing
/// for each router call the rows whose top-8 expert set the matmul changes and the near ties. A
/// probe, not a gate: on 2026-12-22 (card 1) 101 of 34,816 rows changed (0.29%), the largest
/// logit difference ~6-7e-3.
#[test]
#[ignore = "probe, silicon: TT_ROUTER_COMPARE=1 cargo xtask silicon --release --device 0 \
            --include-ignored --filter step305_qwen4::probe_router"]
fn probe_router_matmul_expert_sets() {
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let (model, _) = Qwen4::<TtBackend>::qwen4_35b_a3b_for_inference(
            4,
            burn_tt::Numerics::Performance,
            false,
            &d,
        )
        .unwrap();
        for (tokens, chunk) in [(512, 512), (8192, 1024)] {
            eprintln!("MEASURE router sets: a {tokens}-token prompt in {chunk}-token chunks");
            let ids: Vec<u32> = long_prompt(tokens).iter().map(|&t| t as u32).collect();
            let mut state = model.state(tokens, burn::tensor::DType::F32, &d);
            for part in ids.chunks(chunk) {
                let logits = model.forward(part, &mut state);
                assert!(logits
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite()));
            }
        }
    });
}
