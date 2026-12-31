//! Tensor parallelism (`docs/guide/multi-card.md`): the 1.7B under the performance contract (BFP8
//! weights, BF16 activations into the products, a BF16 KV cache; ADR 0006), traced, on two cards
//! in the Megatron layout (`Topology::TensorParallel`, `burn_tt::tp::TpEngine`: `q|k|v`
//! and `gate|up` dealt by columns, `q|k|v` by heads; `o` and `down` row-parallel, one cross-card
//! sum after attention and one after the MLP; the KV cache placed by heads, RoPE, `v`'s cast, the
//! cache's writes and attention on each card's heads; everything else replicated) against its
//! one-card oracle (`TT_ROW_PARALLEL=halves` on card 0 alone).
//!
//! The claims, on silicon (cards 0 and 1, every tile):
//! * **bit for bit the oracle**: the chat prompt's prefill (chunks of 32) and `STEPS` greedy
//!   decode steps, every logit row and token equal, bit for bit, to the oracle's on card 0;
//! * **burn-flex at model scale**: the prompt's next token is burn-flex's (F32) top-1 for the
//!   split step and for one card's default, each with its teacher-forced top-1 agreement; the
//!   two orders' logits reported (how many rows the same bits, the largest difference);
//! * **its exchanges**: each decode step's trace holds two exchanges a layer, the dense partials
//!   of `o` and `down`, none an element-wise op's gather (burn-fusion's chains on split tensors);
//! * **negative controls**: card 1's half of the first dealt weight doubled
//!   (`tp::probe_perturb_next_split`) and card 1's `K` half one tile column off
//!   (`tp::probe_k_half_one_tile_off`) each change the logits; a gather withheld (card 1's
//!   receiving E1 parked before exchange 10 of a four-layer model, `tp::probe_park_receiver_at`)
//!   is reported as an error within 10 s of the park, not hung.
//!
//! Model workloads never run on the simulator (`docs/learnings/test-tiers.md`): ignored there, and
//! its routine run is `SMOKE`'s (`xtask/src/silicon/smoke.rs`).
//!
//! `cargo xtask silicon --release --device 0 --filter silicon_tp_decode` (opens cards 0 and 1)

mod ladder_support;

use burn_tt::{TtConfig, TtDevice};
use tt_models::generate::{Shapes, TracedGenerator};
use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};
use tt_tests::compare::bits;
use tt_tests::data::argmax;

/// "What is the capital of France?" in the model's chat template (`step188`'s).
const CHAT: [i32; 37] = [
    1, 9690, 198, 2683, 359, 253, 5356, 5646, 11173, 3365, 3511, 308, 34519, 28, 7018, 411, 407,
    19712, 8182, 2, 198, 1, 4093, 198, 1780, 314, 260, 3575, 282, 4649, 47, 2, 198, 1, 520, 9531,
    198,
];
const STEPS: usize = 16;

type B = burn_tt::Tt;

/// The prompt's prefill and `STEPS` greedy steps on the device `config` attaches as card 0's
/// device: each prediction's logits, and the tokens.
fn generation(config: TtConfig) -> Result<(Vec<Vec<f32>>, Vec<i32>), String> {
    generation_of(config, SMOLLM2_1_7B_INSTRUCT.layers)
}

/// [`generation`] with the model's first `layers` layers.
fn generation_of(config: TtConfig, layers: usize) -> Result<(Vec<Vec<f32>>, Vec<i32>), String> {
    metered_generation_of(config, layers, false).map(|(rows, tokens, _)| (rows, tokens))
}

/// One generation's logit rows, its tokens and, with `meter` (a tensor-parallel device), its
/// traces' exchanges (`burn_tt::tp::probe_exchange_meter`).
type Metered = (Vec<Vec<f32>>, Vec<i32>, Vec<burn_tt::tp::TraceMeter>);

/// [`generation_of`], its traces' exchanges metered where `meter`.
fn metered_generation_of(config: TtConfig, layers: usize, meter: bool) -> Result<Metered, String> {
    let d = TtDevice::new(0);
    let _guard = burn_tt::attach_with(d, config).map_err(|e| e.to_string())?;
    let (model, _) =
        Llama::<B>::smollm2_1_7b_instruct(layers, Precision::F32, &d).map_err(|e| e.to_string())?;
    let model = model
        .for_inference(burn_tt::Numerics::Performance, Default::default())
        .map_err(|e| e.to_string())?;
    let shapes = Shapes::new(128, &[32]);
    let g = TracedGenerator::<_, B>::new(&model, &shapes, &d).map_err(|e| e.to_string())?;
    if meter {
        burn_tt::tp::probe_exchange_meter(d, true).map_err(|e| e.to_string())?;
    }
    let mut rows = vec![g.prefill(&CHAT).map_err(|e| e.to_string())?];
    let mut tokens = Vec::new();
    for i in 0..STEPS {
        let t = argmax(rows.last().unwrap()) as i32;
        tokens.push(t);
        rows.push(g.decode(t, CHAT.len() + i).map_err(|e| e.to_string())?);
    }
    let meters = match meter {
        true => burn_tt::tp::probe_exchange_meter(d, false).map_err(|e| e.to_string())?,
        false => Vec::new(),
    };
    Ok((rows, tokens, meters))
}

fn one_card() -> TtConfig {
    TtConfig::default().topology(burn_tt::Topology::single(0))
}

fn two_cards() -> TtConfig {
    TtConfig::default().topology(burn_tt::Topology::TensorParallel { cards: [0, 1] })
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights, then cargo \
              xtask silicon --release --filter silicon_tp_decode"
)]
fn a_withheld_gather_is_reported_not_hung() {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        // Four layers (two exchanges a layer, the partials of `o` and `down`, and the pick's):
        // exchange 10 lies in the first capture. The time that counts is from the park to the report,
        // not the load before it (run `1795984701`'s 80 s were mostly the whole model's load).
        burn_tt::tp::probe_park_receiver_at(10);
        let started = std::time::Instant::now();
        let got = std::panic::catch_unwind(|| generation_of(two_cards(), 4));
        let failed = match got {
            Ok(Ok(_)) => false,
            Ok(Err(e)) => {
                println!("MEASURE tp withheld gather: reported: {e}");
                true
            }
            Err(panic) => {
                let why = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| {
                        panic
                            .downcast_ref::<&str>()
                            .map(std::string::ToString::to_string)
                    })
                    .unwrap_or_default();
                println!("MEASURE tp withheld gather: raised: {why}");
                true
            }
        };
        assert!(failed, "a gather that never arrived went unreported");
        let parked = burn_tt::tp::probe_parked_at().expect("the receiver was parked");
        let after = parked.elapsed();
        println!(
            "MEASURE tp withheld gather: reported {after:?} after the park ({:?} in all, the \
             load included)",
            started.elapsed()
        );
        // One mover deadline (1 s) a card, the recovery of its units and the teardown.
        assert!(
            after < std::time::Duration::from_secs(10),
            "the withheld gather took {after:?} to be reported"
        );
    }) {
        panic!("{e}");
    }
}

/// The Megatron layout on cards 0 and 1 against its one-card oracle (module docs).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights, then cargo \
              xtask silicon --release --filter silicon_tp_decode"
)]
fn the_megatron_decode_is_the_one_card_oracles_bit_for_bit() {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        burn_tt::tp::set_row_parallel_halves(true);
        let (oracle, tokens) = generation(one_card()).unwrap();
        burn_tt::tp::set_row_parallel_halves(false);
        let (default, default_tokens) = generation(one_card()).unwrap();
        burn_tt::reset_fusion_counters();
        let layers = SMOLLM2_1_7B_INSTRUCT.layers;
        let (two, split_tokens, meters) = metered_generation_of(two_cards(), layers, true).unwrap();
        // burn-fusion's element-wise graphs (main's G2.1/G2.2) on split tensors: each decode
        // step's trace still holds only the Megatron layout's two exchanges a layer, the dense
        // partials of `o` and `down` (`step292`'s meter gate on ttsim), none an element-wise
        // op's gather (and the greedy pick's, where the step captures it).
        println!(
            "MEASURE tp megatron decode: fused {:?}",
            burn_tt::fused_counts()
        );
        only_the_two_partials(&meters, layers);
        assert_eq!(
            split_tokens, tokens,
            "the greedy tokens: Megatron against the oracle"
        );
        for (i, (a, b)) in two.iter().zip(&oracle).enumerate() {
            assert_eq!(
                bits(a),
                bits(b),
                "prediction {i}: Megatron against the oracle"
            );
        }
        println!("MEASURE tp megatron decode: {STEPS} steps bit for bit the one-card oracle");

        // Against one card's default: what the halves order changes (for the later decision).
        let same = oracle
            .iter()
            .zip(&default)
            .filter(|(a, b)| bits(a) == bits(b))
            .count();
        let largest = oracle
            .iter()
            .zip(&default)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0f32, f32::max);
        println!(
            "MEASURE tp megatron oracle against one card's default: {same} of {} logit rows the \
             same bits, the largest difference {largest:e}; tokens {}",
            oracle.len(),
            match tokens == default_tokens {
                true => "the same".to_string(),
                false => format!("{tokens:?} against {default_tokens:?}"),
            }
        );
        against_burn_flex(&[
            ("megatron (the oracle)", &two, &tokens),
            ("one card's default", &default, &default_tokens),
        ]);

        // Negative controls, two layers: card 1's half of the first dealt weight doubled; card
        // 1's `K` half one tile column off.
        burn_tt::tp::set_row_parallel_halves(true);
        let (small, _) = generation_of(one_card(), 2).unwrap();
        burn_tt::tp::set_row_parallel_halves(false);
        burn_tt::tp::probe_perturb_next_split();
        let (doubled, _) = generation_of(two_cards(), 2).unwrap();
        assert_ne!(
            bits(&doubled[0]),
            bits(&small[0]),
            "a corrupted half went unseen"
        );
        burn_tt::tp::probe_k_half_one_tile_off(true);
        let (bad, _) = generation_of(two_cards(), 2).unwrap();
        burn_tt::tp::probe_k_half_one_tile_off(false);
        assert_ne!(
            bits(&bad[0]),
            bits(&small[0]),
            "a K half one tile off went unseen"
        );
    }) {
        panic!("{e}");
    }
}

/// Each decode step's exchanges are the partials of `o` and `down`, two a layer, and at most the greedy pick's.
fn only_the_two_partials(meters: &[burn_tt::tp::TraceMeter], layers: usize) {
    let steps: Vec<_> = meters
        .iter()
        .filter(|m| m.trace.starts_with("Step("))
        .collect();
    assert!(!steps.is_empty(), "no decode step trace metered");
    for step in steps {
        let labels: Vec<&str> = step
            .last
            .exchanges
            .iter()
            .map(|e| e.label.as_str())
            .collect();
        let partials = labels
            .iter()
            .filter(|l| l.ends_with("dense partials, read by the halves' sum"))
            .count();
        // The greedy pick on the tied head's halves, where the step captures it.
        let picks = labels
            .iter()
            .filter(|l| l.ends_with("read by the pick's choice"))
            .count();
        assert_eq!(
            partials,
            2 * layers,
            "{}: two partials a layer: {labels:?}",
            step.trace
        );
        assert!(
            picks <= 1 && partials + picks == labels.len(),
            "{}: an exchange neither a row-parallel product's partials nor the pick's: \
                 {labels:?}",
            step.trace
        );
        println!(
            "MEASURE tp megatron decode: {} holds {} exchanges ({partials} partials, {picks} \
                 pick)",
            step.trace,
            labels.len()
        );
    }
}

/// A run by its name: its logits and its tokens.
type Run<'a> = (&'a str, &'a [Vec<f32>], &'a [i32]);

/// Each run's tokens against burn-flex in F32 fed the same tokens.
fn against_burn_flex(runs: &[Run<'_>]) {
    let (flex, _) = Llama::<burn_flex::Flex>::smollm2_1_7b_instruct(
        SMOLLM2_1_7B_INSTRUCT.layers,
        Precision::F32,
        &burn_flex::FlexDevice,
    )
    .unwrap();
    for &(name, rows, toks) in runs {
        let forced = flex.forced(&CHAT, toks, Precision::F32, &burn_flex::FlexDevice);
        assert_eq!(
            argmax(&forced.logits[0]),
            argmax(&rows[0]),
            "{name}: the prompt's next token against burn-flex"
        );
        let agree = forced
            .logits
            .iter()
            .zip(rows.iter())
            .filter(|(f, t)| argmax(f) == argmax(t))
            .count();
        println!(
            "MEASURE tp megatron, {name}, against burn-flex F32: top-1 equal at {agree} of {} \
                 positions (performance contract)",
            forced.logits.len().min(rows.len())
        );
    }
}
