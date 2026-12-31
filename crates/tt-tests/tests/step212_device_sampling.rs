//! A decode step's next token chosen on the card (`tt_models::generate::choose`,
//! `TracedGenerator::generate_tokens`; `docs/guide/kernel-fusion.md`): each step and chunk trace
//! carries its token as a second output, and only the token is read back, not the `[1, vocab]`
//! logits (~0.45 ms a 1.7B step on card 1).
//!
//! The claims:
//! - **Greedy, the token path is the logits path's:** `generate_tokens` equals `generate` (the
//!   host's first maximum over the downloaded logits) on three synthetic Llamas and every prompt
//!   layout the schedule feeds.
//! - **Sampling is the host's f64 oracle's choice, and burn-flex's:** temperature, top-k (ties
//!   kept) and top-p (the fewest whose mass reaches `p`, ties kept), then Gumbel-max over what is
//!   kept, with the same Gumbel noise (`Draws::gumbel`), choose the oracle's token on the card and
//!   on burn-flex, at vocabularies to 200,058 (Inkling 2 Mini's), for every draw that is not
//!   ambiguous by the contract: the two best scores within 1e-4 (f32 rounding of a logit over
//!   temperature plus noise), a token within the cut-offs' resolution of an edge
//!   (`CUT_RESOLUTION`, which the contract keeps as a tie), or a nucleus edge within 1e-5 of `p`
//!   (the card's softmax against f64). Top-k of one is the greedy token, and every draw is one of
//!   the `k` largest.
//! - **A traced sampled generation is the same choices run eagerly** on the card, draw for draw:
//!   each choice captured after its trace at its first sampled pick and replayed after
//!   (`TracedGenerator::sampler_traces`), none of them refused.
//!
//! Negative control: other draws give other tokens.

mod ladder_support;

use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{TtBackend, TtDevice};
use ladder_support::prompt;
use tt_models::generate::{choose, Draws, FixedShapeDecoder, Sampler, Shapes, TracedGenerator};
use tt_models::llama::{Llama, LlamaConfig};
use tt_tests::burn_device::{with_device, Config};

const MAX_LEN: usize = 16;
const BUCKETS: [usize; 2] = [4, 8];
const LENGTHS: [usize; 5] = [1, 3, 4, 8, 9];
const STEPS: usize = 4;

fn shapes() -> Shapes {
    Shapes::new(MAX_LEN, &BUCKETS)
}

fn configs() -> Vec<LlamaConfig> {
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
        base,
        LlamaConfig {
            hidden: 128,
            heads: 4,
            kv_heads: 1,
            ff: 160,
            vocab: 64,
            tied_head: false,
            ..base
        },
        LlamaConfig {
            hidden: 96,
            heads: 2,
            kv_heads: 1,
            head_dim: 128,
            ff: 200,
            vocab: 77,
            tied_head: false,
            ..base
        },
    ]
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step212_device_sampling"
)]
fn greedy_tokens_on_the_card_are_the_logits_path_s() {
    with_device(Config::default(), |d| {
        for (i, config) in configs().iter().enumerate() {
            let model = Llama::<TtBackend>::new(config, &d);
            let g = TracedGenerator::<_, TtBackend>::new(&model, &shapes(), &d).unwrap();
            for len in LENGTHS {
                let p = prompt(len, config.vocab);
                let want = g.generate(&p, STEPS).unwrap();
                let got = g.generate_tokens(&p, STEPS).unwrap();
                assert_eq!(got.tokens, want.tokens, "config {i}, prompt {len}");
            }
        }
    });
}

fn logits(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
        })
        .collect()
}

fn chosen<B: Backend>(v: &[f32], sampler: &Sampler, g: &[f32], d: &B::Device) -> i32 {
    let x = Tensor::<B, 2>::from_data(TensorData::new(v.to_vec(), [1, v.len()]), d);
    let [r, w] = tt_models::generate::sample_layout(g.len(), sampler);
    let mut laid = g.to_vec();
    laid.resize(r * w, 0.0);
    let g = Tensor::<B, 2>::from_data(TensorData::new(laid, [r, w]), d);
    let t: Tensor<B, 2, Int> = choose(x, sampler, Some(g));
    t.into_data().convert::<i32>().to_vec::<i32>().unwrap()[0]
}

/// The sampling contract in f64 (`Sampler::Sample`'s documentation): `widen` keeps tokens that far
/// below each edge too (logits over temperature), `p_shift` moves the nucleus' target.
fn oracle(x: &[f32], s: &Sampler, g: &[f32], widen: f64, p_shift: f64) -> (usize, f64) {
    let Sampler::Sample {
        temperature,
        top_k,
        top_p,
        ..
    } = *s
    else {
        unreachable!("the oracle samples")
    };
    let y: Vec<f64> = x
        .iter()
        .map(|&v| f64::from(v) / f64::from(temperature))
        .collect();
    let mut kept: Vec<usize> = (0..y.len()).collect();
    if let Some(k) = top_k.filter(|&k| k < y.len()) {
        let mut sorted = y.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let edge = sorted[k - 1];
        kept.retain(|&i| y[i] >= edge - widen);
    }
    if let Some(p) = top_p.filter(|&p| p < 1.0) {
        let top = kept.iter().map(|&i| y[i]).fold(f64::MIN, f64::max);
        let z: f64 = kept.iter().map(|&i| (y[i] - top).exp()).sum();
        let mut order = kept.clone();
        order.sort_by(|&a, &b| y[b].total_cmp(&y[a]));
        let (mut mass, mut edge) = (0.0, top);
        for &i in &order {
            edge = y[i];
            mass += (y[i] - top).exp() / z;
            if mass >= f64::from(p) + p_shift {
                break;
            }
        }
        kept.retain(|&i| y[i] >= edge - widen);
    }
    let mut best = (kept[0], f64::MIN, f64::MIN);
    for &i in &kept {
        let score = y[i] + f64::from(g[i]);
        if score > best.1 {
            best = (i, score, best.1);
        } else if score > best.2 {
            best.2 = score;
        }
    }
    (best.0, best.1 - best.2)
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a Burn-level sweep (30 min on ttsim; the sorts are gated by step135/step136), silicon tier: cargo xtask silicon --release --filter step212_device_sampling"
)]
fn sampled_tokens_are_burn_flex_s() {
    with_device(Config::default(), |d| {
        let sample = |temperature, top_k, top_p| Sampler::Sample {
            temperature,
            top_k,
            top_p,
            seed: 0,
        };
        let samplers = [
            sample(0.7, Some(5), None),
            sample(1.0, Some(20), Some(0.9)),
            sample(1.3, None, Some(0.5)),
            sample(1.0, None, None),
            sample(0.9, Some(16), Some(0.95)),
            sample(1.0, Some(200), None),
        ];
        let (mut compared, mut near) = (0, 0);
        // Top-k past 16 and top-p are found by halving; top-k to 16 is one op on the card.
        // 200,058: Inkling 2 Mini's vocabulary.
        for (n, seed) in [(100usize, 3u64), (1000, 5), (3000, 7), (200_058, 9)] {
            let v = logits(seed, n);
            let mut sorted: Vec<usize> = (0..n).collect();
            sorted.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
            let mut draws = Draws::new(seed);
            let res = f64::from(tt_models::generate::CUT_RESOLUTION) * 2.0;
            for _ in 0..if n > 10_000 { 3 } else { 12 } {
                let g = draws.gumbel(n);
                for s in &samplers {
                    let (want, gap) = oracle(&v, s, &g, 0.0, 0.0);
                    let ambiguous = gap < 1e-4
                        || [(res, 0.0), (0.0, -1e-5), (0.0, 1e-5), (res, 1e-5)]
                            .iter()
                            .any(|&(w, dp)| oracle(&v, s, &g, w, dp).0 != want);
                    if ambiguous {
                        near += 1;
                        continue;
                    }
                    let flex = chosen::<Flex>(&v, s, &g, &FlexDevice);
                    assert_eq!(flex as usize, want, "burn-flex: [1, {n}] {s:?}");
                    let tt = chosen::<TtBackend>(&v, s, &g, &d);
                    assert_eq!(tt as usize, want, "the card: [1, {n}] {s:?}");
                    if let Sampler::Sample { top_k: Some(k), .. } = s {
                        assert!(
                            sorted[..(*k).min(n)].contains(&(tt as usize)),
                            "{s:?}: in the top {k}"
                        );
                    }
                    compared += 1;
                }
                // Top-k of one is the greedy choice.
                let one = chosen::<TtBackend>(&v, &sample(0.8, Some(1), None), &g, &d);
                assert_eq!(one, chosen::<TtBackend>(&v, &Sampler::Greedy, &g, &d));
            }
        }
        println!("{compared} draws compared, {near} ambiguous by the contract left out");
        assert!(compared > 120, "too few draws compared: {compared}");
    });
}

/// `steps` tokens chosen by `sampler` with the same draws as `generate_tokens`, each step run
/// eagerly on the card.
fn eager_tokens(
    model: &Llama<TtBackend>,
    p: &[i32],
    steps: usize,
    sampler: &Sampler,
    seed: u64,
    d: &TtDevice,
) -> Vec<i32> {
    let ids = |t: &[i32]| {
        Tensor::<TtBackend, 2, Int>::from_data(TensorData::new(t.to_vec(), [1, t.len()]), d)
    };
    let index =
        |i: usize| Tensor::<TtBackend, 1, Int>::from_data(TensorData::new(vec![i as i32], [1]), d);
    let vocab = model.config().vocab;
    let token = |t: Tensor<TtBackend, 2, Int>| t.into_data().to_vec::<i32>().unwrap()[0];
    let shapes = shapes();
    let mut draws = Draws::new(seed);
    let mut cache = model.new_cache(MAX_LEN, d);
    let mut logits = None;
    for chunk in tt_models::generate::schedule(p.len(), &shapes.chunks) {
        let mut t = p[chunk.start..chunk.start + chunk.n].to_vec();
        t.resize(chunk.c, 0);
        let len = shapes.chunk_len(chunk);
        let (l, state) = model.chunk(ids(&t), index(chunk.start), index(chunk.n - 1), len, &cache);
        cache.set_state(state);
        logits = Some(l);
    }
    let mut out = vec![token(choose(
        logits.unwrap(),
        sampler,
        Some(tt_models::generate::gumbel_tensor(
            &mut draws, vocab, sampler, d,
        )),
    ))];
    for step in 1..steps {
        let position = p.len() + step - 1;
        let (l, state) = model.step(
            ids(&[*out.last().unwrap()]),
            index(position),
            shapes.step_len(position),
            &cache,
        );
        cache.set_state(state);
        out.push(token(choose(
            l,
            sampler,
            Some(tt_models::generate::gumbel_tensor(
                &mut draws, vocab, sampler, d,
            )),
        )));
    }
    out
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step212_device_sampling"
)]
fn a_traced_sampled_generation_is_the_same_choices_eagerly() {
    with_device(Config::default(), |d| {
        let config = configs()[1];
        let model = Llama::<TtBackend>::new(&config, &d);
        let sampler = |seed| Sampler::Sample {
            temperature: 1.5,
            top_k: Some(16),
            top_p: Some(0.95),
            seed,
        };
        let mut seen = Vec::new();
        for seed in [1u64, 2, 3] {
            let g =
                TracedGenerator::<_, TtBackend>::with_sampler(&model, &shapes(), &d, sampler(seed))
                    .unwrap();
            for len in [3usize, 9] {
                let p = prompt(len, config.vocab);
                let got = g.generate_tokens(&p, 6).unwrap().tokens;
                let want = eager_tokens(&model, &p, 6, &sampler(seed), seed, &d);
                assert_eq!(got, want, "seed {seed}, prompt {len}");
                // The choices replayed: captured after the traces, none refused.
                let (captured, refused) = g.sampler_traces();
                assert!(
                    captured > 0 && refused == 0,
                    "{captured} captured, {refused} refused"
                );
                seen.push(got);
            }
        }
        // Other draws, other tokens: the draws reach the choice.
        seen.dedup();
        assert!(seen.len() > 2, "every seed chose the same tokens: {seen:?}");
    });
}

/// What one sampled choice costs on the card at a wide vocabulary (49,152 for SmolLM2,
/// 200,058 for Inkling 2 Mini): `choose` run eagerly over `[1, vocab]` logits, as
/// `TracedGenerator::decode_token_with` runs it after a trace, at SmolLM2's vocabulary and
/// Inkling's, with and without a `top_k`. Printed, nothing asserted; under `--profile`, by op.
#[test]
#[ignore = "probe, silicon: cargo xtask silicon --release --device 0 --include-ignored \
            --timeout-secs 3600 --filter step212_device_sampling::probe_a_sampled_choice"]
fn probe_a_sampled_choice_at_a_wide_vocabulary() {
    // Every tile, as a served model runs (`Config::default()` is one tile).
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| sampling_costs(d, "one card"));
}

/// The same on two cards computing as one (tensor parallelism, `Topology::TensorParallel`): every
/// eager op of the choice run on both.
#[test]
#[ignore = "probe, silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
            --include-ignored --timeout-secs 3600 --filter \
            step212_device_sampling::probe_a_sampled_choice_on_two_cards"]
fn probe_a_sampled_choice_on_two_cards() {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let d = TtDevice::new(0);
        let config = burn_tt::TtConfig::default()
            .topology(burn_tt::Topology::TensorParallel { cards: [0, 1] });
        let _attached = burn_tt::attach_with(d, config).unwrap();
        sampling_costs(d, "two cards");
    }) {
        panic!("{e}");
    }
}

fn sampling_costs(d: TtDevice, cards: &str) {
    let vocabs: Vec<usize> = std::env::var("TT_SAMPLE_VOCABS")
        .unwrap_or_else(|_| "49152,200058".into())
        .split(',')
        .map(|v| v.trim().parse().expect("TT_SAMPLE_VOCABS: a list of sizes"))
        .collect();
    for vocab in vocabs {
        let v = logits(3, vocab);
        let t0 = std::time::Instant::now();
        let _ = Draws::new(1).gumbel(vocab);
        println!(
            "MEASURE sampling ({cards}): vocab {vocab}: the host's Gumbel draws {:.2} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
        for (top_k, top_p) in [
            (None, None),
            (Some(8), None),
            (None, Some(0.95)),
            (Some(50), Some(0.95)),
        ] {
            let sampler = Sampler::Sample {
                temperature: 0.8,
                top_k,
                top_p,
                seed: 1,
            };
            let mut ms = Vec::new();
            // The logits on the card already, as a trace leaves them: what a token costs is
            // its noise (drawn and uploaded), the choice, and the token read back.
            // The logits a trace's output, as `TracedGenerator` reads them (`output_tensor`): on
            // two cards, where the trace leaves them.
            let input =
                Tensor::<TtBackend, 2>::from_data(TensorData::new(v.clone(), [1, vocab]), &d);
            let _ = input.clone().sum().into_data();
            let native = |t: Tensor<TtBackend, 2>| match t.into_primitive() {
                burn::tensor::TensorPrimitive::Float(t) => t,
                burn::tensor::TensorPrimitive::QFloat(_) => unreachable!(),
            };
            let held = native(input.clone());
            let (trace, _) =
                burn_tt::TracedInference::capture(&[&held], || vec![native(input.clone() * 1.0)])
                    .unwrap();
            trace
                .run_outputs(vec![burn_tt::InputPayload::F32(v.clone())], &[])
                .unwrap();
            let x = Tensor::<TtBackend, 2>::from_primitive(burn::tensor::TensorPrimitive::Float(
                trace.output_tensor(0).unwrap(),
            ));
            for i in 0..4 {
                let t0 = std::time::Instant::now();
                let g = tt_models::generate::gumbel_tensor::<TtBackend>(
                    &mut Draws::new(i as u64),
                    vocab,
                    &sampler,
                    &d,
                );
                let _ = choose(x.clone(), &sampler, Some(g))
                    .into_data()
                    .to_vec::<i32>()
                    .unwrap();
                if i > 0 {
                    ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            ms.sort_by(f64::total_cmp);
            println!(
                    "MEASURE sampling ({cards}): vocab {vocab}, temperature 0.8, top_k {top_k:?}, top_p \
                     {top_p:?}: a choice {:.1} ms (median of {}; {ms:.1?})",
                    ms[ms.len() / 2],
                    ms.len()
                );
        }
    }
}
