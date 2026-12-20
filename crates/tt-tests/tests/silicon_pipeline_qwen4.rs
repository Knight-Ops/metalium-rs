//! Qwen4-35B-A3B as a layer pipeline over the two cards (`tt_models::pipeline::TracedPipeline`,
//! `docs/plans/layer-pipeline.md`): each card holds its own layers whole, a prompt's chunks overlap on
//! the two, and a decode step is the two stages in turn.
//!
//! The first four layers, two a card, give the logits one card holding all four gives, bit for bit:
//! the same products over the same values, the streams copied between the cards unchanged. The test
//! first prints what each slot took ([`SlotTime`]): the two replays, how much they overlapped, how
//! long the shorter one's card waited for the other's, and the hop, both cards idle.

mod ladder_support;

use burn_tt::TtBackend;
use tt_models::generate::{Generation, Shapes, TracedGenerator};
use tt_models::pipeline::{SlotTime, TracedPipeline};
use tt_models::qwen4::model::Qwen4;
use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};
use tt_tests::burn_device::{with_device, with_mesh_pair, Config};

const LAYERS: usize = 4;
const STEPS: usize = 6;

/// Prompts of three chunks (16, 16, 8), of one padded chunk, then of three again, through one
/// generator: a prompt from position 0 forgets the last one's state on both cards.
fn prompts() -> [Vec<i32>; 3] {
    let vocab = QWEN4_35B_A3B.mixer.vocab;
    [40, 5, 37].map(|n| ladder_support::prompt(n, vocab))
}

fn shapes() -> Shapes {
    Shapes::new(64, &[8, 16]).with_prefixes(&[])
}

fn config() -> Config {
    Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    }
}

fn print_slots(what: &str, slots: &[SlotTime]) {
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    for (i, s) in slots.iter().enumerate() {
        let [a, b] = s.replay.map(|r| r.map_or(0.0, ms));
        eprintln!(
            "{what}, slot {i}: card 0 {a:.2} ms, card 1 {b:.2} ms, slot {:.2} ms, overlap at least \
             {:.2} ms, difference {:.2} ms, hop {:.2} ms",
            ms(s.wall),
            ms(s.overlap()),
            ms(s.difference()),
            ms(s.hop)
        );
    }
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter silicon_pipeline_qwen4"
)]
fn four_layers_in_two_stages_are_one_cards_bit_for_bit() {
    // Each run is in its own child process (`fork_scope`): the first's bits go through a file.
    let saved = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("pipeline_qwen4_{}.bin", std::process::id()));
    with_mesh_pair(config(), |d| {
        let model = QWEN4_35B_A3B.with_layers(LAYERS);
        let half = LAYERS / 2;
        let stages = [0..half, half..LAYERS].into_iter().zip(d).map(|(span, d)| {
            burn_tt::set_capture_reuse(d, true).unwrap();
            let stage = Qwen4::<TtBackend>::stage_for_inference(
                &model,
                span,
                QWEN4_35B_A3B_MODEL,
                &QWEN4_35B_A3B_FILES,
                burn_tt::Numerics::Performance,
                burn_tt::Zeros::Last,
                &d,
            );
            stage.unwrap().0
        });
        let stages: Vec<_> = stages.collect();
        let g =
            TracedPipeline::<_, TtBackend>::new([&stages[0], &stages[1]], &shapes(), d).unwrap();
        let mut got = Vec::new();
        for (i, p) in prompts().iter().enumerate() {
            let run = g.generate(p, STEPS).unwrap();
            if i == 0 {
                print_slots("the last step", &g.slot_times());
                g.prefill(p).unwrap();
                print_slots("a prompt of 40 tokens", &g.slot_times());
            }
            eprintln!("two stages, prompt {}: tokens {:?}", p.len(), run.tokens);
            got.extend(bits(&run));
        }
        let bytes: Vec<u8> = got.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
        std::fs::write(&saved, bytes).unwrap();
    });
    let got: Vec<u32> = std::fs::read(&saved)
        .unwrap()
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let _ = std::fs::remove_file(&saved);
    with_device(config(), |d| {
        burn_tt::set_capture_reuse(d, true).unwrap();
        let (model, _) = Qwen4::<TtBackend>::qwen4_35b_a3b_for_inference(
            LAYERS,
            burn_tt::Numerics::Performance,
            false,
            &d,
        )
        .unwrap();
        let g = TracedGenerator::<_, TtBackend>::new(&model, &shapes(), &d).unwrap();
        let mut want = Vec::new();
        for p in &prompts() {
            let run = g.generate(p, STEPS).unwrap();
            eprintln!("one card, prompt {}: tokens {:?}", p.len(), run.tokens);
            want.extend(bits(&run));
        }
        assert!(want.len() == got.len() && want.iter().any(|&b| b != 0));
        let off = want.iter().zip(&got).filter(|(a, b)| a != b).count();
        assert_eq!(
            off,
            0,
            "of {} logits, two stages against one card",
            want.len()
        );
    });
}

fn bits(g: &Generation) -> Vec<u32> {
    g.logits.iter().flatten().map(|v| v.to_bits()).collect()
}
