//! T4 step 5 of `docs/plans/tensor-parallelism.md`: SmolLM2-1.7B under the performance contract
//! (BFP8 weights, BF16 activations into the products, a BF16 KV cache; ADR 0006), traced, on two
//! cards (`Topology::TensorParallel`, `burn_tt::tp::TpEngine`: its projections dealt over the cards
//! by `Llama::place_split`, `q|k|v` by heads, every product split along `N` and held split until
//! read whole; the KV cache placed by heads, RoPE, `v`'s cast, the cache's writes and attention on
//! each card's heads; everything else replicated) against the same model on card 0 alone.
//!
//! The claims, on silicon (cards 0 and 1, every tile):
//! * **bit for bit one card**: the chat prompt's prefill (chunks of 32) and `STEPS` greedy decode
//!   steps, every logit row equal, bit for bit, to card 0's alone, so the tokens too;
//! * **burn-flex at model scale**: the prompt's next token is burn-flex's (F32) top-1, and the
//!   teacher-forced top-1 agreement over the generation is reported;
//! * **negative controls**: card 1's half of one weight scaled by `1 + 2^-8`
//!   (`tp::probe_perturb_next_split`) changes the logits; a gather withheld (card 1's receiving E1
//!   parked before exchange 10 of a four-layer model, `tp::probe_park_receiver_at`) is reported as
//!   an error within 10 s of the park, not hung.
//!
//! * **the Megatron layout** (T4 item 14, `TT_TP_LAYOUT=megatron`: `o` and `down` row-parallel,
//!   one cross-card sum after attention and one after the MLP) is the one-card oracle
//!   (`TT_ROW_PARALLEL=halves` on card 0 alone) bit for bit, every logit row and token; against
//!   one card's default its prompt's next token is burn-flex's top-1, and the two orders' logits
//!   are reported (how many rows the same bits, the largest difference) with their teacher-forced
//!   top-1 agreement: the numbers for the later decision on one card's default. **Negative
//!   control:** card 1's `K` half one tile column off (`tp::probe_k_half_one_tile_off`) changes
//!   the logits.
//!
//! Model workloads never run on the simulator (`docs/learnings/test-tiers.md`): ignored there, and
//! its routine run is `SMOKE`'s (`xtask/src/silicon.rs`).
//!
//! `cargo xtask silicon --release --device 0 --filter silicon_tp_decode` (opens cards 0 and 1)

mod ladder_support;

use burn_tt::{TtConfig, TtDevice};
use ladder_support::{argmax, bits};
use tt_models::generate::{Shapes, TracedGenerator};
use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};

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
    let d = TtDevice::new(0);
    let _guard = burn_tt::attach_with(d, config).map_err(|e| e.to_string())?;
    let (model, _) =
        Llama::<B>::smollm2_1_7b_instruct(layers, Precision::F32, &d).map_err(|e| e.to_string())?;
    let model = model.for_inference(burn_tt::Numerics::Performance, Default::default());
    let shapes = Shapes::new(128, &[32]);
    let g = TracedGenerator::<_, B>::new(&model, &shapes, &d).map_err(|e| e.to_string())?;
    let mut rows = vec![g.prefill(&CHAT).map_err(|e| e.to_string())?];
    let mut tokens = Vec::new();
    for i in 0..STEPS {
        let t = argmax(rows.last().unwrap()) as i32;
        tokens.push(t);
        rows.push(g.decode(t, CHAT.len() + i).map_err(|e| e.to_string())?);
    }
    Ok((rows, tokens))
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
fn the_split_decode_is_one_cards_bit_for_bit() {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let (one, tokens) = generation(one_card()).unwrap();
        let (two, split_tokens) = generation(two_cards()).unwrap();
        assert_eq!(split_tokens, tokens, "the greedy tokens");
        for (i, (a, b)) in two.iter().zip(&one).enumerate() {
            assert_eq!(bits(a), bits(b), "prediction {i}: the logits");
        }
        println!("MEASURE tp decode: {STEPS} steps bit for bit one card, tokens {tokens:?}");

        // burn-flex at model scale, teacher-forced over the same tokens.
        let (flex, _) = Llama::<burn_flex::Flex>::smollm2_1_7b_instruct(
            SMOLLM2_1_7B_INSTRUCT.layers,
            Precision::F32,
            &burn_flex::FlexDevice,
        )
        .unwrap();
        let forced = flex.forced(&CHAT, &tokens, Precision::F32, &burn_flex::FlexDevice);
        assert_eq!(
            argmax(&forced.logits[0]),
            argmax(&two[0]),
            "the prompt's next token against burn-flex"
        );
        let agree = forced
            .logits
            .iter()
            .zip(&two)
            .filter(|(f, t)| argmax(f) == argmax(t))
            .count();
        println!(
            "MEASURE tp decode against burn-flex F32: top-1 equal at {agree} of {} positions \
             (performance contract)",
            forced.logits.len().min(two.len())
        );

        // Negative control: one card's half of one weight corrupted.
        burn_tt::tp::probe_perturb_next_split();
        let (bad, _) = generation(two_cards()).unwrap();
        assert_ne!(bits(&bad[0]), bits(&one[0]), "a corrupted half went unseen");
    }) {
        panic!("{e}");
    }
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights, then cargo \
              xtask silicon --release --filter silicon_tp_decode"
)]
fn a_withheld_gather_is_reported_not_hung() {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        // Four layers (four gathers a layer and the logits'): exchange 10 is the third layer's
        // `gate|up` in the first capture. The time that counts is from the park to the report,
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
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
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
        burn_tt::tp::probe_layout_megatron(true);
        let (two, split_tokens) = generation(two_cards()).unwrap();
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
        let (flex, _) = Llama::<burn_flex::Flex>::smollm2_1_7b_instruct(
            SMOLLM2_1_7B_INSTRUCT.layers,
            Precision::F32,
            &burn_flex::FlexDevice,
        )
        .unwrap();
        for (name, rows, toks) in [
            ("megatron (the oracle)", &two, &tokens),
            ("one card's default", &default, &default_tokens),
        ] {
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

        // Negative control: card 1's `K` half one tile column off, two layers.
        burn_tt::tp::set_row_parallel_halves(true);
        let (small, _) = generation_of(one_card(), 2).unwrap();
        burn_tt::tp::set_row_parallel_halves(false);
        burn_tt::tp::probe_k_half_one_tile_off(true);
        let (bad, _) = generation_of(two_cards(), 2).unwrap();
        burn_tt::tp::probe_k_half_one_tile_off(false);
        assert_ne!(
            bits(&bad[0]),
            bits(&small[0]),
            "a K half one tile off went unseen"
        );
        burn_tt::tp::probe_layout_megatron(false);
    }) {
        panic!("{e}");
    }
}
