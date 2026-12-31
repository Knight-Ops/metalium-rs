//! Batched decode (`tt_models::batched`, `crates/tt-models/README.md`): `n`
//! sequences decoded together, a token of each a step, every one at one shared position. The
//! sequences are the rows of the step's activations (every product at `m = n`), and their caches
//! are the blocks of one batched cache.
//!
//! The claims:
//! - **Each sequence decodes in the batch as it does alone, token for token and bit for bit,**
//!   under the same contract. The reference is the batch-1 traced generation
//!   (`TracedBatch::single`), itself equal to the eager schedule (`step187`). This holds under
//!   both contracts (ADR 0006): the reference (F32 everything) and the performance one (BFP8
//!   weights, BF16 activations into the products, a BF16 cache).
//! - **The driver is not one model's shape:** it is checked on multi-head attention,
//!   grouped-query 4:1, head widths 32 and 128, untied heads and ragged widths and vocabularies
//!   (`step187`'s synthetic Llamas), at 8 and 32 sequences; and a wide one (`K` 1,024 and 2,816),
//!   whose one-tile-row products may stream `K` in blocks (review D1), at 32: as measured, and
//!   with every product in `[1, 32, 2]` blocks.
//! - **One batch serves several requests:** a shorter batch after a longer one never reads what
//!   the longer one left.
//! - **The prompts are prefilled together** (several prompts in one chunk, W3): a chunk of every
//!   sequence's prompt a replay, each sequence's keys and values written into its own block. The
//!   prompts take a first chunk, a chunk attending to an earlier one's prefix, and a chunk
//!   shorter than the smallest; each sequence's logits after its prompt are its batch-1
//!   prefill's, and the prompts one at a time (`TracedBatch::prefill_each`) give the same.
//!
//! The negative controls:
//! - **Swapped slots:** with two sequences' caches swapped after prefill, each sequence's next
//!   logits leave its own batch-1 run, and equal those of its own token on the other's context.
//!   So the test can tell the sequences' caches apart.
//! - **Too few positions:** a step attending to fewer positions than the step is at diverges.
//!   So the step lengths are tested too.

mod ladder_support;

use burn::tensor::DType;
use burn_tt::{TtBackend, TtDevice};
use ladder_support::assert_same;
use tt_models::batched::TracedBatch;
use tt_models::generate::{FixedShapeDecoder, Shapes};
use tt_models::llama::{Llama, LlamaConfig};
use tt_tests::burn_device::{assert_native_model, with_device, Config};
use tt_tests::compare::bits;

const MAX_LEN: usize = 16;
const BUCKETS: [usize; 2] = [4, 8];
/// Decode steps per prompt (the tokens chosen; one fewer are fed back).
const STEPS: usize = 3;
/// The batches checked: one row group, and a whole tile row.
const BATCHES: [usize; 2] = [8, 32];

/// Every tile, as a model runs by default: a batch's chunk of 8 sequences' prompts holds more
/// programs than one tile's program cache (the capture is refused by name there).
fn grid() -> Config {
    Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    }
}

/// Chunks of `BUCKETS`, decode steps attending to 8 positions or all 16, so a prompt of 9 or more
/// steps through the longer one.
fn shapes() -> Shapes {
    Shapes::new(MAX_LEN, &BUCKETS).with_steps(&[8])
}

/// Sequence `seq`'s prompt of `len` ids below `vocab`: each sequence's different.
fn prompt(seq: usize, len: usize, vocab: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((7 + 31 * i * i + 13 * i + 17 * seq + 5 * seq * i) % vocab) as i32)
        .collect()
}

/// `step187`'s synthetic Llamas: shapes SmolLM2 does not have, each two layers.
fn synthetic_configs() -> Vec<(&'static str, LlamaConfig)> {
    let base = LlamaConfig {
        hidden: 64,
        heads: 2,
        kv_heads: 2,
        head_dim: 32,
        ff: 96,
        vocab: 100,
        layers: 2,
        rope_theta: 10_000.0,
        eps: 1e-5,
        tied_head: true,
    };
    vec![
        ("multi-head, tied, ragged vocabulary", base),
        (
            "grouped-query 4:1, untied",
            LlamaConfig {
                hidden: 128,
                heads: 4,
                kv_heads: 1,
                ff: 160,
                vocab: 64,
                rope_theta: 100_000.0,
                tied_head: false,
                ..base
            },
        ),
        (
            "head width 128, ragged width, untied",
            LlamaConfig {
                hidden: 96,
                heads: 2,
                kv_heads: 1,
                head_dim: 128,
                ff: 200,
                vocab: 77,
                rope_theta: 500_000.0,
                tied_head: false,
                ..base
            },
        ),
    ]
}

/// Build a batch, checking that its captures and warm-up ran natively (as `ladder_support::traced`
/// checks a batch-1 generator's).
fn batched<'m>(
    model: &'m Llama<TtBackend>,
    batch: usize,
    d: &TtDevice,
) -> TracedBatch<'m, Llama<TtBackend>, TtBackend> {
    let (b, report) = burn_tt::with_report(|| TracedBatch::new(model, &shapes(), batch, d));
    let report = burn_tt::Report(
        report
            .0
            .into_iter()
            .filter(|s| !(s.op == "(outside an op)" && s.downloaded == 0 && s.staged == 0))
            .collect(),
    );
    assert_native_model(&report);
    b.unwrap()
}

/// Every sequence of a batch of `batch`, for each prompt length, against its own batch-1 traced
/// generation.
fn check(model: &Llama<TtBackend>, what: &str, batch: usize, d: &TtDevice) {
    let vocab = model.config().vocab;
    let b = batched(model, batch, d);
    // A longer batch first, then shorter ones over what it left in the cache: 9 tokens are a
    // chunk of 8 and one of 4 attending to its prefix, 5 a padded chunk of 8, 3 one of 4.
    for len in [9, 5, 3] {
        let prompts: Vec<Vec<i32>> = (0..batch).map(|s| prompt(s, len, vocab)).collect();
        let refs: Vec<&[i32]> = prompts.iter().map(Vec::as_slice).collect();
        assert!(
            b.prefills_together(len),
            "{what}, batch {batch}: prompts of {len} prefilled one at a time"
        );
        let (got, report) = burn_tt::with_report(|| b.generate(&refs, STEPS));
        for s in &report.0 {
            assert_eq!(
                s.staged, 0,
                "{what}: a batched generation staged ({})",
                s.op
            );
        }
        let got = got.unwrap();
        for (seq, p) in prompts.iter().enumerate() {
            let alone = b.single().generate(p, STEPS).unwrap();
            assert_same(
                &got[seq],
                &alone,
                &format!("{what}, batch {batch}, prompt {len}, sequence {seq}"),
            );
        }
        // The prompts one at a time, then together again: the same logits, so each path leaves
        // the batch's cache as the other does.
        let each = b.prefill_each(&refs).unwrap();
        let together = b.prefill(&refs).unwrap();
        let tokens = b.prefill_tokens(&refs).unwrap();
        for seq in 0..batch {
            let at = format!("{what}, batch {batch}, prompt {len}, sequence {seq}");
            assert_eq!(
                bits(&each[seq]),
                bits(&together[seq]),
                "{at}: one at a time"
            );
            assert_eq!(
                tokens[seq], got[seq].tokens[0],
                "{at}: the token chosen on the card"
            );
        }
    }
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step277_batched_decode"
)]
fn synthetic_llamas_decode_in_a_batch_as_alone() {
    with_device(grid(), |d| {
        for (what, config) in synthetic_configs() {
            let model = Llama::<TtBackend>::new(&config, &d);
            for batch in BATCHES {
                check(&model, what, batch, &d);
            }
        }
    });
}

/// The same under the performance contract (`Llama::for_inference`): a BF16 batched cache, and
/// each sequence's rows bit for bit its own batch-1 steps' under that contract.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step277_batched_decode"
)]
fn a_performance_contract_llama_decodes_in_a_batch_as_alone() {
    with_device(grid(), |d| {
        for (what, config) in synthetic_configs() {
            let model = Llama::<TtBackend>::new(&config, &d)
                .for_inference(burn_tt::Numerics::Performance, Default::default())
                .unwrap();
            assert_eq!(
                model.new_batched_cache(MAX_LEN, 8, &d).unwrap().state()[0].dtype(),
                DType::BF16,
                "{what}: the contract's batched cache"
            );
            for batch in BATCHES {
                check(&model, &format!("{what} (performance contract)"), batch, &d);
            }
        }
    });
}

/// With sequences 0 and 1's caches swapped after prefill, each one's next logits are its own
/// token's on the other's context: not its own batch-1 step's, and bit for bit the step a
/// batch-1 generator takes from the other's prompt.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step277_batched_decode"
)]
fn swapped_slots_decode_each_others_context() {
    with_device(grid(), |d| {
        let (_, config) = synthetic_configs()[1];
        let model = Llama::<TtBackend>::new(&config, &d);
        let b = batched(&model, 8, &d);
        let len = 5;
        let prompts: Vec<Vec<i32>> = (0..8).map(|s| prompt(s, len, config.vocab)).collect();
        let refs: Vec<&[i32]> = prompts.iter().map(Vec::as_slice).collect();
        let tokens: Vec<i32> = (0..8)
            .map(|s: i32| (3 + 11 * s) % config.vocab as i32)
            .collect();

        b.prefill(&refs).unwrap();
        b.swap_slots(0, 1).unwrap();
        let swapped = b.decode(&tokens, len).unwrap();

        // Batch 1: sequence `s`'s token after the prompt `context`.
        let alone = |context: usize, s: usize| {
            b.single().prefill(&prompts[context]).unwrap();
            b.single().decode(tokens[s], len).unwrap()
        };
        for (s, other) in [(0, 1), (1, 0)] {
            assert_ne!(
                bits(&swapped[s]),
                bits(&alone(s, s)),
                "sequence {s}'s step read its own cache after the swap"
            );
            assert_eq!(
                bits(&swapped[s]),
                bits(&alone(other, s)),
                "sequence {s}'s step on sequence {other}'s cache"
            );
        }
        // The sequences not swapped are untouched.
        for (s, logits) in swapped.iter().enumerate().skip(2) {
            assert_eq!(bits(logits), bits(&alone(s, s)), "sequence {s}");
        }
    });
}

/// A batched step attending to 8 positions at position 9 does not see its own token, and
/// diverges from the step attending to 16.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step277_batched_decode"
)]
fn a_batched_step_attending_to_too_few_positions_diverges() {
    with_device(grid(), |d| {
        let (_, config) = synthetic_configs()[0];
        let model = Llama::<TtBackend>::new(&config, &d);
        let b = batched(&model, 8, &d);
        let len = 9;
        let prompts: Vec<Vec<i32>> = (0..8).map(|s| prompt(s, len, config.vocab)).collect();
        let refs: Vec<&[i32]> = prompts.iter().map(Vec::as_slice).collect();
        let tokens = vec![1; 8];
        b.prefill(&refs).unwrap();
        let short = b.decode_within(&tokens, len, 8).unwrap();
        let right = b.decode(&tokens, len).unwrap();
        for (s, (short, right)) in short.iter().zip(&right).enumerate() {
            assert_ne!(bits(short), bits(right), "sequence {s}");
        }
    });
}

/// Streamed blocks (`docs/guide/matmul.md`): a Llama wide enough (`K` 1,024 and
/// 2,816) for a one-tile-row product's `K` to stream in blocks, under the performance contract.
fn wide_config() -> LlamaConfig {
    LlamaConfig {
        hidden: 1024,
        heads: 8,
        kv_heads: 2,
        head_dim: 128,
        ff: 2816,
        vocab: 100,
        layers: 2,
        rope_theta: 10_000.0,
        eps: 1e-5,
        tied_head: true,
    }
}

/// The wide Llama at 32 sequences, each sequence its batch-1 run's, whichever candidate each
/// one-tile-row product's measurement chose (unshared, `A` pulled, or `K` streamed in a block;
/// printed).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step277_batched_decode"
)]
fn a_wide_llama_decodes_in_a_batch_as_alone_whatever_was_measured() {
    with_device(grid(), |d| {
        let model = Llama::<TtBackend>::new(&wide_config(), &d)
            .for_inference(burn_tt::Numerics::Performance, Default::default())
            .unwrap();
        check(&model, "wide (performance contract, measured)", 32, &d);
        for (q, choice, timed) in tt_kernels::tensor::thin_measured() {
            println!(
                "one-tile-row product m={} {:?} on {} units: {choice:?} of {timed:?}",
                q.m, q.tiles, q.units
            );
        }
    });
}

/// The same with every product's `K` streamed in `[1, 32, 2]` blocks
/// (`TT_MATMUL_BLOCK=1,32,2`, read when the session opens): each step's one-tile-row products
/// take the blocked path whether or not a measurement would.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step277_batched_decode"
)]
fn a_wide_llama_in_streamed_blocks_decodes_in_a_batch_as_alone() {
    std::env::set_var("TT_MATMUL_BLOCK", "1,32,2");
    with_device(grid(), |d| {
        let model = Llama::<TtBackend>::new(&wide_config(), &d)
            .for_inference(burn_tt::Numerics::Performance, Default::default())
            .unwrap();
        check(
            &model,
            "wide (performance contract, blocks [1, 32, 2])",
            32,
            &d,
        );
    });
}
