//! T5 of `docs/plans/tensor-parallelism.md` (design v2): Inkling 2 Mini on two cards, its experts
//! dealt by expert (`InklingConfig::expert_halves`, `Inkling::place_experts`; experts 0-63 on card
//! 0, 64-127 on card 1, each card's routed products over its own and `down`'s two halves summed
//! card 0's first), everything else replicated, traced, under the performance contract (ADR 0006).
//!
//! The claims, on silicon (cards 0 and 1):
//! * **bit for bit the one-card oracle** (BFP4 experts, which fit one card): every teacher-forced
//!   logit row of the prompt set on two cards equals the oracle's (the same layout on card 0 alone:
//!   each half's experts in turn, then the halves' sum), both on `TtBackend`. Not on `Tt`: there
//!   Burn's composed `sigmoid` runs as `TtBackend`'s native one only where the chain fuser finds
//!   the whole composition in one block (`step194`), so a run's bits depend on the ops around
//!   each sigmoid, and the oracle's extra ops move them (probes `1796081890`, `1796082099`: two cards on `Tt`
//!   equal both `TtBackend` runs, the oracle on `Tt` differs in 6 of 19 rows by up to 8.7e-4);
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

fn run<
    B: tt_models::generate::TracedBackend + burn_tt::storage::StorageBackend<Device = TtDevice>,
>(
    config: TtConfig,
    experts: Format,
    label: &str,
) -> Result<Run, String> {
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
        type Bk = burn_tt::TtBackend;
        let (two, two_steps) = run::<Bk>(two_cards(), Format::Bfp4, "two cards, BFP4").unwrap();
        let (oracle, one_steps) =
            run::<Bk>(one_card(), Format::Bfp4, "one card, BFP4, the oracle").unwrap();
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
        let (got, steps) =
            run::<burn_tt::Tt>(two_cards(), Format::Bfp8, "two cards, BFP8").unwrap();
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

/// The meter for a two-card difference (`docs/plans/tensor-parallelism.md` T5): the pretrained
/// prelude's first `TT_TP_INKLING_LAYERS` layers (default 1), BFP4 experts in two halves, run
/// eagerly over the first prompt (`Inkling::logits_all`, every position) on card 0 as the oracle
/// and on two cards, each on `Tt` and on `TtBackend`: which rows of each pair differ, and by how
/// much. A probe, not a gate.
#[test]
#[ignore = "probe, silicon (cards 0 and 1): cargo xtask silicon --release --device 0 --filter \
            silicon_tp_inkling::probe_prelude"]
fn probe_prelude_two_cards_against_the_oracle() {
    fn logits<Bk: burn_tt::storage::StorageBackend<Device = TtDevice>>(
        config: TtConfig,
        cfg: &InklingConfig,
    ) -> Vec<f32> {
        let d = TtDevice::new(0);
        let _guard = burn_tt::attach_with(d, config).unwrap();
        burn_tt::reset_fusion_counters();
        let (model, _) = Inkling::<Bk>::pretrained_for_inference(
            cfg,
            burn_tt::Numerics::Performance,
            Format::Bfp4,
            &d,
        )
        .unwrap();
        let model = model.place_experts().unwrap();
        let ids = CASES[0].prompt.to_vec();
        let t = ids.len();
        let mut state = model.state(&d);
        let v = model
            .logits_all(
                burn::tensor::Tensor::from_data(burn::tensor::TensorData::new(ids, [1, t]), &d),
                &mut state,
            )
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        println!(
            "MEASURE tp inkling probe: fused {:?}",
            burn_tt::fused_counts()
        );
        v
    }
    let layers: usize = std::env::var("TT_TP_INKLING_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let cfg = HALVES.prelude(layers);
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let legs = [
            ("one card, Tt", logits::<burn_tt::Tt>(one_card(), &cfg)),
            ("two cards, Tt", logits::<burn_tt::Tt>(two_cards(), &cfg)),
            (
                "one card, TtBackend",
                logits::<burn_tt::TtBackend>(one_card(), &cfg),
            ),
            (
                "two cards, TtBackend",
                logits::<burn_tt::TtBackend>(two_cards(), &cfg),
            ),
        ];
        let v = INKLING_2_MINI.vocab;
        for (i, (a_name, a)) in legs.iter().enumerate() {
            for (b_name, b) in &legs[i + 1..] {
                let rows = (0..a.len() / v)
                    .filter(|r| a[r * v..][..v] != b[r * v..][..v])
                    .collect::<Vec<_>>();
                let largest = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                println!(
                    "MEASURE tp inkling probe: {layers} layers, eager: {a_name} against \
                     {b_name}: rows {rows:?} of {} differ, the largest difference {largest:e}",
                    a.len() / v
                );
            }
        }
    }) {
        panic!("{e}");
    }
}

/// What context a served Inkling 2 Mini can hold (`docs/plans/serving.md`, step 1): the checkpoint
/// loaded once on two cards with BFP8 experts (as `bfp8_experts_on_two_cards_agree_with_transformers`
/// loads it), then, for each cache length in `TT_INKLING_MAX_LEN` (default `512,1024,2048,4096`),
/// a traced generator built over it (`Shapes::for_cache`'s chunks, or `TT_INKLING_CHUNKS`; each
/// chunk attending to the whole cache with `TT_INKLING_PREFIXES=none`, the gates' choice), its
/// build time, program-cache and GDDR footprint and the GDDR left free, a greedy decode step's
/// median, and the first token's time after prompts of 256, 1,024 and 2,048 tokens where they
/// fit (`TT_INKLING_PROMPTS`), and a sampled step's. A length that does not build is reported and
/// the next one tried. A probe, not a gate; under `cargo xtask silicon --profile` it is also where
/// served Inkling's time goes (docs/plans/serving.md).
#[test]
#[ignore = "probe, silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
            --include-ignored --timeout-secs 7200 --filter silicon_tp_inkling::probe_context"]
fn probe_context_capacity_on_two_cards() {
    let list = |key: &str, default: &str| -> Vec<usize> {
        std::env::var(key)
            .unwrap_or_else(|_| default.into())
            .split(',')
            .map(|v| {
                v.trim()
                    .parse()
                    .unwrap_or_else(|_| panic!("{key}: a list of sizes"))
            })
            .collect()
    };
    let lengths = list("TT_INKLING_MAX_LEN", "512,1024,2048,4096");
    let chunks = std::env::var("TT_INKLING_CHUNKS")
        .ok()
        .map(|_| list("TT_INKLING_CHUNKS", ""));
    let whole_cache = match std::env::var("TT_INKLING_PREFIXES").as_deref() {
        Err(_) => false,
        Ok("none") => true,
        Ok(v) => panic!("TT_INKLING_PREFIXES={v}: none, or unset"),
    };
    // A prompt of real tokens: the prompt set's, end to end, repeated.
    let pool: Vec<i32> = CASES
        .iter()
        .flat_map(|c| c.prompt.iter().chain(c.continuation))
        .copied()
        .collect();
    let prompt = |n: usize| -> Vec<i32> { pool.iter().cycle().take(n).copied().collect() };
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let d = TtDevice::new(0);
        let _guard = burn_tt::attach_with(d, two_cards()).unwrap();
        let t0 = std::time::Instant::now();
        let (model, _) = Inkling::<burn_tt::Tt>::pretrained_for_inference(
            &HALVES,
            burn_tt::Numerics::Performance,
            Format::Bfp8,
            &d,
        )
        .unwrap();
        let model = model.place_experts().unwrap();
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let (_, free) = burn_tt::gddr_free_bytes(d).unwrap();
        println!(
            "MEASURE inkling context: BFP8 experts on two cards loaded in {:.1} s, {:.2} GiB \
             GDDR free on card 0",
            t0.elapsed().as_secs_f64(),
            gib(free)
        );
        burn_tt::set_capture_reuse(d, true).unwrap();
        for &max_len in &lengths {
            let mut shapes = match &chunks {
                Some(c) => Shapes::new(max_len, c),
                None => Shapes::for_cache(max_len),
            };
            if whole_cache {
                shapes = shapes.with_prefixes(&[]);
            }
            let t0 = std::time::Instant::now();
            let g = match TracedGenerator::<_, burn_tt::Tt>::new(&model, &shapes, &d) {
                Ok(g) => g,
                Err(e) => {
                    println!(
                        "MEASURE inkling context: max_len {max_len}, chunks {:?}: refused after \
                         {:.1} s: {e}",
                        shapes.chunks,
                        t0.elapsed().as_secs_f64()
                    );
                    continue;
                }
            };
            let build = t0.elapsed().as_secs_f64();
            let (held, cache) = g
                .footprint()
                .map(|f| {
                    f.iter()
                        .map(|s| s.cache_held_bytes())
                        .max()
                        .unwrap_or_default()
                })
                .unwrap_or_default();
            let trace_gddr: u64 = g
                .footprint()
                .map(|f| f.iter().map(|s| s.gddr_bytes()).sum())
                .unwrap_or_default();
            let (_, free) = burn_tt::gddr_free_bytes(d).unwrap();
            println!(
                "MEASURE inkling context: max_len {max_len}, chunks {:?}: built in {build:.1} s; \
                 program cache {held} of {cache} bytes a unit; traces' GDDR {:.2} GiB; {:.2} GiB \
                 free on card 0",
                shapes.chunks,
                gib(trace_gddr),
                gib(free)
            );
            // The decode step, after a short prompt.
            let short = prompt(32);
            match g.generate_tokens(&short, 33) {
                Ok(t) => {
                    let ms: Vec<f64> = t.times[1..].iter().map(|t| t.as_secs_f64() * 1e3).collect();
                    println!(
                        "MEASURE inkling context: max_len {max_len}: decode step after 32 \
                         tokens, median {:.2} ms over {} steps",
                        median(&ms),
                        ms.len()
                    );
                }
                Err(e) => println!("MEASURE inkling context: max_len {max_len}: decode: {e}"),
            }
            // A sampled step (`temperature` 1, `top_p` 0.95): `choose` runs eagerly over the logits
            // the trace left (the nucleus' cut-off by halving, then Gumbel-max).
            let sampler = tt_models::generate::Sampler::Sample {
                temperature: 1.0,
                top_k: None,
                top_p: Some(0.95),
                seed: 7,
            };
            let mut draws = tt_models::generate::Draws::new(7);
            let sampled =
                g.prefill_token_with(&short, &sampler, &mut draws)
                    .and_then(|mut next| {
                        let mut ms = Vec::new();
                        for i in 0..4 {
                            let t0 = std::time::Instant::now();
                            next =
                                g.decode_token_with(next, short.len() + i, &sampler, &mut draws)?;
                            ms.push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                        Ok(ms)
                    });
            match sampled {
                Ok(ms) => println!(
                    "MEASURE inkling context: max_len {max_len}: a sampled decode step (temperature \
                     1, top_p 0.95), median {:.1} ms over {} steps: {ms:.1?}",
                    median(&ms),
                    ms.len()
                ),
                Err(e) => println!("MEASURE inkling context: max_len {max_len}: sampled: {e}"),
            }
            for n in list("TT_INKLING_PROMPTS", "256,1024,2048") {
                if n + 8 > max_len {
                    continue;
                }
                let p = prompt(n);
                let t0 = std::time::Instant::now();
                let first = g.prefill_token(&p, &mut tt_models::generate::Draws::new(0));
                let ttft = t0.elapsed().as_secs_f64() * 1e3;
                let step = first.and_then(|tok| {
                    let mut ms = Vec::new();
                    let mut next = tok;
                    for i in 0..8 {
                        let t0 = std::time::Instant::now();
                        next =
                            g.decode_token(next, n + i, &mut tt_models::generate::Draws::new(0))?;
                        ms.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    Ok(median(&ms))
                });
                match step {
                    Ok(s) => println!(
                        "MEASURE inkling context: max_len {max_len}: {n}-token prompt, first \
                         token {ttft:.1} ms ({:.0} tokens/s), then a step {s:.2} ms",
                        n as f64 / ttft * 1e3
                    ),
                    Err(e) => {
                        println!(
                            "MEASURE inkling context: max_len {max_len}: {n}-token prompt: {e}"
                        )
                    }
                }
            }
            drop(g);
        }
    }) {
        panic!("{e}");
    }
}
