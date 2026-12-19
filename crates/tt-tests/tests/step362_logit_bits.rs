//! A model change claimed bit for bit, proved on the card: each probe prints one digest of every
//! logit's bits a traced generation (prefill at whole-tile chunks, then greedy decode steps) yields,
//! `BITS <model> <digest>`. Run before and after the change on the same card; the digests must be
//! equal. Probes, not gates: there is no stored digest (a deliberate arithmetic change moves it).
//!
//! First used for the broadcast operands of `docs/plans/compute-bound-prefill.md` Q12 (an explicit
//! `expand` before an element-wise op dropped for the kernel's broadcast read): Inkling's toy (the
//! log scale past its floor, sliding and full layers, the band of the position bias, flash
//! attention's combine), Inkling 2 Mini at 128-row chunks over a 1,016-token prompt, and
//! Qwen4-35B-A3B's first four layers (flash attention's combine, shared).
//!
//! Model workload: silicon only (`docs/learnings/test-tiers.md`).

mod ladder_support;

use burn_flex::{Flex, FlexDevice};
use tt_models::generate::{generate_fixed, Generation, Shapes, TracedGenerator};
use tt_tests::burn_device::Config;

/// FNV-1a over every logit's bits, row by row, and the greedy tokens.
fn digest(g: &Generation) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |w: u32| {
        for b in w.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for row in &g.logits {
        row.iter().for_each(|x| eat(x.to_bits()));
    }
    g.tokens.iter().for_each(|&t| eat(t as u32));
    format!("{h:016x} ({} rows, tokens {:?})", g.logits.len(), g.tokens)
}

/// `n` tokens of `cases`' prompts and continuations end to end, repeated.
fn long_prompt(cases: &[tt_models::prompt_sets::Case], n: usize) -> Vec<i32> {
    cases
        .iter()
        .flat_map(|c| c.prompt.iter().chain(c.continuation))
        .copied()
        .cycle()
        .take(n)
        .collect()
}

/// Inkling's toy (`inkling::TOY`, seeded as `step278_inkling`'s) under the reference contract:
/// traced at 32-row chunks (whole query tiles: the band) over a 100-token prompt (past the window
/// and the log floor), and its fixed-shape schedule run eagerly.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 0 --filter step362_logit_bits"
)]
fn inkling_toy() {
    use tt_models::inkling::{Inkling, TOY};
    <Flex as burn::tensor::backend::Backend>::seed(&FlexDevice, 7);
    let host = Inkling::<Flex>::new(&TOY, &FlexDevice);
    let prompt = ladder_support::prompt(100, TOY.unpadded_vocab);
    let shapes = Shapes::new(128, &[32]).with_prefixes(&[]);
    tt_tests::burn_device::with_device(Config::default(), |d| {
        let model = host.copied_to::<burn_tt::TtBackend>(&d);
        burn_tt::set_capture_reuse(d, true).unwrap();
        let g = ladder_support::traced(&model, &shapes, &d);
        let traced = ladder_support::generate(&g, &prompt, 6);
        eprintln!("BITS inkling-toy-traced {}", digest(&traced));
        let eager = generate_fixed(&model, &prompt, 6, &shapes, &d).unwrap();
        eprintln!("BITS inkling-toy-eager {}", digest(&eager));
    });
}

/// Inkling 2 Mini, performance contract, BFP4 experts (one card): 128-row chunks, a 1,024-position
/// cache, a 1,016-token prompt, then 8 greedy steps.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 0 --filter step362_logit_bits"
)]
fn inkling_2_mini() {
    use tt_models::inkling::{Inkling, INKLING_2_MINI};
    use tt_models::prompt_sets::inkling_2_mini::CASES;
    let prompt = long_prompt(&CASES, 1016);
    let shapes = Shapes::new(1024, &[128]).with_prefixes(&[]);
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let (model, _) = Inkling::<burn_tt::TtBackend>::pretrained_for_inference(
            &INKLING_2_MINI,
            burn_tt::Numerics::Performance,
            tt_models::quant::Format::Bfp4,
            &d,
        )
        .unwrap();
        burn_tt::set_capture_reuse(d, true).unwrap();
        let g = TracedGenerator::new(&model, &shapes, &d).unwrap();
        let run = ladder_support::generate(&g, &prompt, 8);
        eprintln!("BITS inkling-2-mini {}", digest(&run));
    });
}

/// Qwen4-35B-A3B's first four layers (its first attention layer, the fourth), performance
/// contract: 128-row chunks, a 512-position cache, a 500-token prompt, then 8 greedy steps.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --device 0 --filter step362_logit_bits"
)]
fn qwen4_four_layers() {
    use tt_models::prompt_sets::qwen4_35b_a3b::CASES;
    use tt_models::qwen4::model::Qwen4;
    let prompt = long_prompt(&CASES, 500);
    let shapes = Shapes::new(512, &[128]).with_prefixes(&[]);
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let (model, _) = Qwen4::<burn_tt::TtBackend>::qwen4_35b_a3b_for_inference(
            4,
            burn_tt::Numerics::Performance,
            false,
            &d,
        )
        .unwrap();
        let g = TracedGenerator::<_, burn_tt::TtBackend>::new(&model, &shapes, &d).unwrap();
        let run = ladder_support::generate(&g, &prompt, 8);
        eprintln!("BITS qwen4-four-layers {}", digest(&run));
    });
}
