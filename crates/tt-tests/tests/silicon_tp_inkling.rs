//! T5 of `docs/plans/tensor-parallelism.md` (design v2): Inkling 2 Mini on two cards, its experts
//! dealt by expert (`InklingConfig::expert_halves`, `Inkling::place_experts`; experts 0-63 on card
//! 0, 64-127 on card 1, each card's routed products over its own and `down`'s two halves summed
//! card 0's first), everything else replicated, traced, under the performance contract (ADR 0006).
//!
//! The claims, on silicon (cards 0 and 1):
//! * **bit for bit the one-card oracle** (BFP4 experts, which fit one card): every teacher-forced
//!   logit row of the prompt set on two cards equals the oracle's (the same layout on card 0 alone:
//!   each half's experts in turn, then the halves' sum);
//! * **BFP8 experts on two cards** (which do not fit one card beside its traces): against
//!   HuggingFace at least burn-flex's own on the stored values (`Inkling::emulating`, BFP8 experts
//!   and projections) less 2 points of top-1 and top-5, and mean PCC against it at least 0.995
//!   (`step278`'s margins); the decode step timed.
//!
//! Model workloads never run on the simulator (`docs/learnings/test-tiers.md`); its ttsim gates
//! are `step302_tp_experts`. Like `step278_inkling`'s, these stay out of `SMOKE` (a newer model's
//! hours-long gates).
//!
//! `cargo xtask fetch-weights --model inkling-2-mini`, then
//! `cargo xtask silicon --release --device 0 --filter silicon_tp_inkling` (opens cards 0 and 1)

use burn_flex::{Flex, FlexDevice};
use burn_tt::{TtConfig, TtDevice};
use tt_models::generate::{Shapes, TracedGenerator};
use tt_models::inkling::{Inkling, InklingConfig, INKLING_2_MINI};
use tt_models::prompt_sets::{agreement, inkling_2_mini::CASES};
use tt_models::quant::Format;

type B = burn_tt::Tt;

/// The checkpoint with its experts in two halves.
const HALVES: InklingConfig = InklingConfig {
    expert_halves: true,
    ..INKLING_2_MINI
};

fn one_card() -> TtConfig {
    TtConfig::default().topology(burn_tt::Topology::single(0))
}

fn two_cards() -> TtConfig {
    TtConfig::default().topology(burn_tt::Topology::TensorParallel { cards: [0, 1] })
}

/// Teacher-forced logit rows over the prompt set (each prompt's prefill, then its continuation
/// fed back), and a greedy generation's decode steps in ms, on the device `config` attaches.
type Run = (Vec<Vec<Vec<f32>>>, Vec<f64>);

fn run(config: TtConfig, experts: Format, label: &str) -> Result<Run, String> {
    let d = TtDevice::new(0);
    let _guard = burn_tt::attach_with(d, config).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let (model, _) = Inkling::<B>::pretrained_for_inference(
        &HALVES,
        burn_tt::Numerics::Performance,
        experts,
        &d,
    )
    .map_err(|e| e.to_string())?;
    let model = model.place_experts().map_err(|e| e.to_string())?;
    eprintln!("{label}: loaded in {:.1} s", t0.elapsed().as_secs_f64());
    burn_tt::set_capture_reuse(d, true).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let g = TracedGenerator::<_, B>::new(&model, &Shapes::new(64, &[8]).with_prefixes(&[]), &d)
        .map_err(|e| e.to_string())?;
    eprintln!(
        "{label}: traces built in {:.1} s",
        t0.elapsed().as_secs_f64()
    );
    let mut rows = Vec::new();
    for c in CASES.iter() {
        let n = c.continuation.len();
        let mut r = vec![g.prefill(c.prompt).map_err(|e| e.to_string())?];
        for i in 0..n - 1 {
            r.push(
                g.decode(c.continuation[i], c.prompt.len() + i)
                    .map_err(|e| e.to_string())?,
            );
        }
        rows.push(r);
    }
    let gen = g
        .generate_tokens(CASES[0].prompt, 32)
        .map_err(|e| e.to_string())?;
    let steps = gen.times[1..]
        .iter()
        .map(|t| t.as_secs_f64() * 1e3)
        .collect();
    Ok((rows, steps))
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

fn bits(rows: &[Vec<Vec<f32>>]) -> Vec<u32> {
    rows.iter()
        .flatten()
        .flatten()
        .map(|v| v.to_bits())
        .collect()
}

/// burn-flex's teacher-forced logits over the prompt set (`step278`'s).
fn teacher(model: &Inkling<Flex>) -> Vec<Vec<Vec<f32>>> {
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

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              inkling-2-mini, then cargo xtask silicon --release --device 0 --filter \
              silicon_tp_inkling"
)]
fn bfp4_experts_on_two_cards_are_the_one_card_oracles_bit_for_bit() {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        // Two cards first: a refusal there shows before the oracle's load and build.
        let (two, two_steps) = run(two_cards(), Format::Bfp4, "two cards, BFP4").unwrap();
        let (oracle, one_steps) =
            run(one_card(), Format::Bfp4, "one card, BFP4, the oracle").unwrap();
        let (want, got) = (bits(&oracle), bits(&two));
        assert_eq!(got.len(), want.len());
        let first = got.iter().zip(&want).position(|(a, b)| a != b);
        assert!(
            first.is_none(),
            "two cards differ from the one-card oracle at logit {first:?}"
        );
        println!(
            "MEASURE tp inkling: BFP4 experts, {} teacher-forced logit rows bit for bit the \
             one-card oracle",
            oracle.iter().map(Vec::len).sum::<usize>()
        );
        println!(
            "MEASURE tp inkling: BFP4 experts, decode step (performance contract, traced, host): \
             one card's oracle {:.2} ms, two cards {:.2} ms",
            median(&one_steps),
            median(&two_steps)
        );
    }) {
        panic!("{e}");
    }
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              inkling-2-mini, then cargo xtask silicon --release --device 0 --filter \
              silicon_tp_inkling"
)]
fn bfp8_experts_on_two_cards_agree_with_transformers() {
    let emulated = tt_ttsim::outside_fork(|| {
        let (model, _) = Inkling::<Flex>::pretrained(&INKLING_2_MINI, &FlexDevice).unwrap();
        teacher(&model.emulating(burn_tt::Numerics::Performance, Format::Bfp8))
    });
    let baseline = agreement(&CASES, &emulated, &emulated);
    eprintln!("burn-flex, BFP8 experts and projections emulated, against HuggingFace: {baseline}");
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let (got, steps) = run(two_cards(), Format::Bfp8, "two cards, BFP8").unwrap();
        let a = agreement(&CASES, &got, &emulated);
        println!(
            "MEASURE tp inkling: BFP8 experts on two cards against HuggingFace, PCC against the \
             emulated model: {a} (the emulated model's own: {baseline})"
        );
        println!(
            "MEASURE tp inkling: BFP8 experts on two cards, decode step (performance contract, \
             traced, host): median {:.2} ms over {} steps",
            median(&steps),
            steps.len()
        );
        assert!(a.top1 >= baseline.top1 - 0.02, "top-1: {a}");
        assert!(a.top5 >= baseline.top5 - 0.02, "top-5: {a}");
        assert!(a.pcc_mean >= 1.0 - 0.005, "PCC: {a}");
    }) {
        panic!("{e}");
    }
}
