//! DSpark, Inkling 2 Mini's draft, on the host beside the pretrained target: it loads completely,
//! and speculative greedy decoding with it gives the target's own greedy tokens.
//!
//! Needs `cargo xtask fetch-weights --model inkling-2-mini` (the target and `mtp.safetensors`) and
//! about 9 GB of memory. Run alone, with the thread count capped beside other work:
//!
//! ```text
//! RAYON_NUM_THREADS=6 cargo test --release -p tt-models --features weights \
//!     --test inkling_dspark_host -- --nocapture
//! ```

use std::time::Instant;

use burn_flex::{Flex, FlexDevice};
use tt_models::generate::EagerDecoder;
use tt_models::inkling::{Inkling, INKLING_2_MINI};
use tt_models::inkling_dspark::{DSpark, DSparkDrafter, InklingVerifier, INKLING_2_MINI_DSPARK};
use tt_models::llama::Precision;
use tt_models::speculative::speculate;

/// "What is the capital of France?" in the model's chat template, `reasoning_effort="none"`
/// (`inkling_host.rs`'s `CHAT`).
const CHAT: [i32; 20] = [
    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 1775, 149884,
    149876, 151451, 149879, 151194, 30, 200010,
];
/// Its greedy continuation as the reference implementation chose it (`inkling_host.rs`).
const CHAT_ANSWER: [i32; 16] = [
    200001, 200008, 371, 150409, 171960, 149878, 150744, 151231, 1355, 150377, 25, 151451, 149879,
    151194, 13, 170289,
];

/// The first round after `CHAT`, as `crates/tt-models/reference/inkling_dspark_reference.py`
/// computes it (the `transformers` target, DSpark transcribed from SGLang f78939950d; torch
/// 2.14.1+cpu, float32):
///
/// ```text
/// uv run crates/tt-models/reference/inkling_dspark_reference.py \
///     --repo thinkingmachines/Inkling-2-Mini \
///     --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 \
///     --weights vendor/weights/inkling-2-mini/model-00001-of-00001.safetensors \
///     --draft vendor/weights/inkling-2-mini/mtp.safetensors \
///     --chat "What is the capital of France?" --generate 16
/// ```
///
/// The anchor is the target's choice after the prompt (`CHAT_ANSWER[0]`); these are the seven
/// drafts, and each step's ten largest soft-capped logits.
const FIRST_DRAFTS: [i32; 7] = [200008, 371, 150409, 171960, 25, 150721, 149884];
const FIRST_TOP10: [[usize; 10]; 7] = [
    [
        200008, 371, 200001, 200004, 2986, 33131, 40936, 198, 30, 68014,
    ],
    [371, 1072, 1775, 30720, 1896, 4348, 1003, 31450, 368, 32053],
    [
        150409, 151231, 150816, 150893, 150377, 150200, 151666, 151501, 171960, 151290,
    ],
    [
        171960, 149884, 159306, 25, 161646, 151231, 152912, 160243, 151600, 152473,
    ],
    [
        25, 151231, 149878, 149876, 150161, 161646, 149882, 196980, 149887, 150721,
    ],
    [
        150721, 150161, 151451, 196980, 149876, 1775, 149917, 149954, 151231, 198,
    ],
    [
        149884, 151451, 149876, 149879, 149904, 150161, 25, 150081, 150441, 149933,
    ],
];
const FIRST_LOGITS: [[f32; 10]; 7] = [
    [
        17.05054, 5.07505, 4.31633, 3.17193, 0.27371, -0.90934, -1.47709, -1.58855, -1.68916,
        -1.92037,
    ],
    [
        18.10779, 10.15826, 9.61360, 9.06134, 7.42719, 7.30089, 7.05865, 6.76272, 6.54492, 6.15258,
    ],
    [
        11.65166, 4.23985, 1.53154, 1.43002, 0.60953, 0.27248, -0.01611, -0.07673, -0.37356,
        -0.51005,
    ],
    [
        10.12436, 5.50938, 1.07083, 0.88417, 0.77283, -0.21978, -0.42687, -1.04294, -1.11569,
        -1.86549,
    ],
    [
        10.52386, 7.71836, 6.70704, 6.50821, 6.23039, 5.71204, 4.60397, 4.18567, 3.86633, 3.77169,
    ],
    [
        8.43433, 5.24530, 4.41614, 3.60340, 3.39079, 3.07386, 2.91884, 2.85033, 2.42777, 1.86314,
    ],
    [
        6.59549, 4.61668, 3.49980, 3.11580, 2.50482, 2.27543, 1.54385, 1.51581, 0.73283, 0.62730,
    ],
];
/// The drafts the reference accepts in each round of the 16-token greedy run.
const ACCEPTED: [usize; 4] = [4, 2, 2, 5];

fn top10(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order.truncate(10);
    order
}

#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs the weights: cargo xtask fetch-weights --model inkling-2-mini, then --features tt-models/weights"
)]
fn the_draft_loads_and_speculation_gives_the_greedy_tokens() {
    let (target, _) = Inkling::<Flex>::pretrained(&INKLING_2_MINI, &FlexDevice).unwrap();
    let (draft, loaded) = DSpark::<Flex>::pretrained(&INKLING_2_MINI_DSPARK, &FlexDevice).unwrap();
    // Every tensor of the file, every parameter from it.
    assert_eq!(loaded.applied, 54, "{loaded:?}"); // 15 a layer, 6 in the head, and three more
    assert!(loaded.ignored.is_empty());

    // The first round: the drafts equal the reference's, each step's ten most likely tokens too,
    // and their logits are close. The guard catches a wrong layer, tap or constant, which moves a
    // logit by whole units; it is not an error bound (the target's features differ from the
    // reference's by summation order, `inkling_host.rs`, and the draft carries that through).
    let mut verifier = InklingVerifier::new(&target, INKLING_2_MINI_DSPARK.taps, &FlexDevice);
    let mut drafter = DSparkDrafter::new(INKLING_2_MINI_DSPARK, &draft, &target);
    {
        use tt_models::speculative::{Drafter, Verifier};
        let first = verifier.extend(&CHAT);
        drafter.commit(&first.features, CHAT.len());
        let anchor = *first.next.last().unwrap();
        assert_eq!(anchor, CHAT_ANSWER[0]);
        let (logits, drafts) = drafter.walk(anchor, INKLING_2_MINI_DSPARK.drafts());
        assert_eq!(drafts, FIRST_DRAFTS);
        let mut worst = 0f32;
        for (s, row) in logits.iter().enumerate() {
            assert_eq!(top10(row), FIRST_TOP10[s], "step {s}");
            for (&i, want) in FIRST_TOP10[s].iter().zip(FIRST_LOGITS[s]) {
                worst = worst.max((row[i] - want).abs());
            }
        }
        eprintln!("first round: largest step logit difference from the reference: {worst:e}");
        assert!(worst < 2e-3, "{worst}");
    }

    let steps = CHAT_ANSWER.len();
    let t = Instant::now();
    let plain = target
        .generate(&CHAT, steps, Precision::F32, &FlexDevice)
        .tokens;
    eprintln!("plain greedy: {:.1} s", t.elapsed().as_secs_f64());
    assert_eq!(plain, CHAT_ANSWER, "the target's own greedy tokens");

    let mut verifier = InklingVerifier::new(&target, INKLING_2_MINI_DSPARK.taps, &FlexDevice);
    let mut drafter = DSparkDrafter::new(INKLING_2_MINI_DSPARK, &draft, &target);
    let t = Instant::now();
    let s = speculate(
        &mut verifier,
        &mut drafter,
        &CHAT,
        steps,
        INKLING_2_MINI_DSPARK.drafts(),
    );
    eprintln!(
        "speculative: {:.1} s, accepted {:?}, {:.2} tokens a verify",
        t.elapsed().as_secs_f64(),
        s.accepted,
        s.tokens_per_verify()
    );
    assert_eq!(s.tokens, CHAT_ANSWER);
    assert_eq!(
        s.accepted, ACCEPTED,
        "the reference's acceptance, round by round"
    );
}

/// The measurement (not a gate): drafts accepted a round over the performance contract's prompt
/// set (`tt_models::prompt_sets::inkling_2_mini`), greedy, `TT_DSPARK_TOKENS` tokens a prompt (64
/// by default). Prints each prompt's rounds, then the mean tokens a target pass for the full block
/// and, estimated from the same rounds as `min(accepted, k) + 1`, for shorter drafts.
#[test]
#[ignore = "a measurement: needs the weights and --features tt-models/weights, and takes minutes"]
fn dspark_acceptance_over_the_prompt_set() {
    use tt_models::prompt_sets::inkling_2_mini::CASES;
    let tokens: usize = std::env::var("TT_DSPARK_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let (target, _) = Inkling::<Flex>::pretrained(&INKLING_2_MINI, &FlexDevice).unwrap();
    let (draft, _) = DSpark::<Flex>::pretrained(&INKLING_2_MINI_DSPARK, &FlexDevice).unwrap();
    let k = INKLING_2_MINI_DSPARK.drafts();
    let mut all = Vec::new();
    for case in &CASES {
        let mut verifier = InklingVerifier::new(&target, INKLING_2_MINI_DSPARK.taps, &FlexDevice);
        let mut drafter = DSparkDrafter::new(INKLING_2_MINI_DSPARK, &draft, &target);
        let t = Instant::now();
        let s = speculate(&mut verifier, &mut drafter, case.prompt, tokens, k);
        let same = s
            .tokens
            .iter()
            .zip(case.continuation)
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "{:?}: {:.2} tokens a verify over {} rounds, {:.0} s; accepted {:?}; the reference's \
             first {} of {} tokens reproduced",
            case.chat,
            s.tokens_per_verify(),
            s.accepted.len(),
            t.elapsed().as_secs_f64(),
            s.accepted,
            same,
            case.continuation.len().min(tokens),
        );
        all.extend(s.accepted);
    }
    for cut in [k, 4, 3, 2, 1] {
        let mean = all.iter().map(|&a| (a.min(cut) + 1) as f64).sum::<f64>() / all.len() as f64;
        eprintln!(
            "k = {cut}: {mean:.2} tokens a target pass ({} rounds)",
            all.len()
        );
    }
}
