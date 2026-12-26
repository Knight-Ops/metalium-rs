//! What Muse Glimmer's passes cost on a card (crates/tt-models/src/glimmer/README.md).
//!
//! `glimmer_half_layers` times shard 0 of two alone (`glimmer::sharded::Echo`: the shapes, the
//! arithmetic and the cost of a card of the pair without the other, **not the model's results**), at
//! the first `TT_GEN_LAYERS` layers.
//!
//! `glimmer_on_cards` runs both shards on the two cards, joined by their Ethernet: the model's own
//! results, its greedy answer to the reference's chat prompt compared token by token.

#![cfg(feature = "silicon")]

use std::time::Instant;

use tt_models::generate::{Draws, Sampler};
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::sharded::ShardedGlimmer;
use tt_models::glimmer::traced::{card_storage, Ethernet, Plan, Traced, FIDELITY};
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_tests::bench::{report, Stats};
use tt_tests::burn_device::{with_device, Config};

fn config() -> Config {
    Config {
        tiles: std::env::var("TT_TILES")
            .is_err()
            .then_some(burn_tt::TileChoice::All),
        fidelity: FIDELITY,
        ..Config::default()
    }
}

fn env(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.into())
}

fn list(key: &str, default: &str) -> Vec<usize> {
    env(key, default)
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect()
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// What the environment asks of a model's traces.
fn plan() -> Plan {
    let max_len: usize = env("TT_GEN_MAX_LEN", "8192").parse().unwrap();
    let mut lens = vec![max_len];
    if let Ok(v) = std::env::var("TT_GEN_LENS") {
        lens.extend(v.split(',').map(|s| s.trim().parse::<usize>().unwrap()));
    }
    Plan {
        max_len,
        slots: env("TT_GEN_SLOTS", "1").parse().unwrap(),
        chunks: list("TT_GEN_CHUNKS", "960"),
        lens,
    }
}

/// The traces built, and what they left and fell back on.
fn build<'m>(model: &'m ShardedGlimmer<burn_tt::Tt>, plan: &Plan) -> Traced<'m, burn_tt::Tt> {
    let t = Instant::now();
    let g = Traced::new(model, plan).unwrap_or_else(|e| panic!("{e}"));
    println!("BUILT in {:.1} s", ms(t) / 1e3);
    for &d in g.devices() {
        if let Ok((fullest, all)) = burn_tt::gddr_free_bytes(d) {
            println!(
                "FIT {d}: GDDR free {:.3} GB, {:.3} GB on the fullest channel",
                all as f64 / 1e9,
                fullest as f64 / 1e9
            );
        }
    }
    println!("FALLBACKS {:?}", burn_tt::attention_fallbacks_named());
    g
}

fn pick(draws: &mut Draws) -> (&'static Sampler, &mut Draws) {
    (&Sampler::Greedy, draws)
}

/// As the model's authors advise (crates/tt-models/src/glimmer/README.md).
const ADVISED: Sampler = Sampler::Sample {
    temperature: 1.0,
    top_k: Some(64),
    top_p: Some(0.95),
    seed: 0,
};

fn step(
    g: &Traced<'_, burn_tt::Tt>,
    sampler: &Sampler,
    tokens: &[i32],
    positions: &[usize],
) -> Vec<i32> {
    let mut draws = vec![Draws::new(0); tokens.len()];
    let mut picks: Vec<_> = draws.iter_mut().map(|d| Some((sampler, d))).collect();
    g.step(tokens, positions, &mut picks).unwrap()
}

fn greedy_step(g: &Traced<'_, burn_tt::Tt>, tokens: &[i32], positions: &[usize]) -> Vec<i32> {
    step(g, &Sampler::Greedy, tokens, positions)
}

/// Until every card has done what it was given.
fn settle(g: &Traced<'_, burn_tt::Tt>) {
    for &d in g.devices() {
        <burn_tt::Tt as burn::tensor::backend::Backend>::sync(&d).unwrap();
    }
}

/// Chunks through the cache, then decode steps of every slot, timed.
fn time(g: &Traced<'_, burn_tt::Tt>, plan: &Plan, name: &str) {
    let mut draws = Draws::new(0);
    for &c in &plan.chunks {
        let tokens: Vec<i32> = (0..c as i32).map(|i| 1000 + 7 * i).collect();
        let mut times = Vec::new();
        for start in (0..=plan.max_len - c).step_by(c).take(12) {
            let t = Instant::now();
            g.chunk(&tokens, start, Some(pick(&mut draws))).unwrap();
            times.push(ms(t));
        }
        let key = format!("{name}, chunk of {c}");
        report(&key, "ms", "host", Stats::of(times));
    }
    // A slot's sequence in and out of the staging cache: what it costs to read another prompt between
    // two chunks of one. Read back, so the copy is over.
    let (mut into, mut back) = (Vec::new(), Vec::new());
    for slot in (0..plan.slots).cycle().take(3 * plan.slots) {
        let t = Instant::now();
        g.commit(slot, plan.max_len).unwrap();
        settle(g);
        into.push(ms(t));
        let t = Instant::now();
        g.reload(slot, plan.max_len, plan.max_len).unwrap();
        settle(g);
        back.push(ms(t));
    }
    if plan.slots > 1 {
        report(
            &format!("{name}, a slot written"),
            "ms",
            "host",
            Stats::of(into),
        );
        report(
            &format!("{name}, a slot read back"),
            "ms",
            "host",
            Stats::of(back),
        );
    }
    let mut next = vec![1000; plan.slots];
    let new = env("TT_GEN_NEW", "64").parse().unwrap();
    for (k, (what, sampler)) in [("", Sampler::Greedy), (", every slot sampled", ADVISED)]
        .into_iter()
        .enumerate()
    {
        let mut times = Vec::new();
        for i in 0..new {
            let positions: Vec<usize> = (0..plan.slots)
                .map(|s| 3000 + 17 * s + k * new + i)
                .collect();
            let t = Instant::now();
            next = step(g, &sampler, &next, &positions);
            times.push(ms(t));
        }
        let key = format!("{name}, decode step{what}");
        report(&key, "ms", "host", Stats::of(times));
    }
}

/// `TT_GEN_LAYERS` (4), `TT_GEN_MAX_LEN` (8192), `TT_GEN_SLOTS` (1), `TT_GEN_CHUNKS` (960),
/// `TT_GEN_LENS` (the lengths below the cache's the global layers attend to), `TT_GEN_NEW` (64).
#[test]
#[ignore = "a benchmark; run with cargo xtask bench"]
fn glimmer_half_layers() {
    with_device(config(), |d| {
        burn_tt::set_capture_reuse(d, true).unwrap();
        for depth in list("TT_GEN_LAYERS", "4") {
            let weights = Checkpoint::muse_glimmer_1_5(depth).unwrap();
            let storage = card_storage();
            let config = &MUSE_GLIMMER_1_5;
            let model = ShardedGlimmer::lone(config, depth, &weights, &storage, &d, 2);
            let plan = plan();
            let g = build(&model, &plan);
            let name = format!(
                "glimmer half model, {depth} layers, {} slots, {} positions",
                plan.slots, plan.max_len
            );
            time(&g, &plan, &name);
        }
    });
}

/// "What is the capital of France?" through the chat template, and the reference implementation's
/// greedy answer (`crates/tt-models/tests/glimmer_host.rs`, which has where they come from).
const CHAT: [i32; 159] = [
    200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227,
    101712, 17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 8048,
    4282, 38, 220, 837, 34, 25, 738, 25, 656, 1574, 34956, 300, 9762, 38, 220, 36, 1574, 7533, 290,
    10116, 41712, 393, 1789, 3623, 4568, 25, 392, 2540, 1217, 1566, 35538, 341, 7935, 14479, 335,
    25, 392, 13929, 811, 1217, 1941, 130639, 26001, 18870, 2467, 290, 43910, 917, 6639, 6050, 24,
    4414, 12485, 4298, 328, 290, 1941, 3020, 537, 1867, 7935, 13915, 335, 25, 392, 1556, 1217,
    12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495, 537, 113026, 4097, 511,
    110118, 393, 290, 46103, 22383, 39, 641, 702, 1161, 393, 853, 55985, 18870, 537, 10453, 20276,
    1574, 15, 14757, 73965, 38, 392, 2540, 706, 392, 13929, 811, 706, 392, 1556, 4205, 200008,
    200022, 1556, 200023, 3668, 373, 290, 7963, 323, 11698, 43, 200008, 200022, 140680,
];
const ANSWER: [i32; 12] = [
    328, 19669, 200023, 2991, 1657, 3168, 38, 13796, 26, 97147, 5091, 26,
];

/// Both shards on cards 0 and 1. The environment as [`glimmer_half_layers`]'s; `TT_GEN_LAYERS` is
/// one depth (52), and only the whole model's answer is compared.
#[test]
#[ignore = "a benchmark; run with cargo xtask bench"]
fn glimmer_on_cards() {
    tt_tests::burn_device::with_mesh_pair(config(), |devices| {
        for d in devices {
            burn_tt::set_capture_reuse(d, true).unwrap();
        }
        let depth: usize = env("TT_GEN_LAYERS", "52").parse().unwrap();
        let t = Instant::now();
        let weights = Checkpoint::muse_glimmer_1_5(depth).unwrap();
        let model = ShardedGlimmer::<burn_tt::Tt>::new(
            &MUSE_GLIMMER_1_5,
            depth,
            &weights,
            &card_storage(),
            &devices,
            std::sync::Arc::new(Ethernet),
        );
        println!("LOADED in {:.1} s", ms(t) / 1e3);
        let plan = plan();
        let g = build(&model, &plan);
        let slot = plan.slots - 1;
        let (mut answer, mut draws) = (Vec::new(), Draws::new(0));
        let c = plan.chunks[0];
        for start in (0..CHAT.len()).step_by(c) {
            let end = CHAT.len().min(start + c);
            let last = (end == CHAT.len()).then(|| pick(&mut draws));
            let next = g.chunk(&CHAT[start..end], start, last).unwrap();
            answer.extend(next);
        }
        g.commit(slot, CHAT.len()).unwrap();
        while answer.len() < ANSWER.len() {
            // The other slots hold nothing: their rows are whatever a token at position 0 gives.
            let (mut tokens, mut positions) = (vec![0; plan.slots], vec![0; plan.slots]);
            tokens[slot] = *answer.last().unwrap();
            positions[slot] = CHAT.len() + answer.len() - 1;
            answer.push(greedy_step(&g, &tokens, &positions)[slot]);
        }
        println!("ANSWER {answer:?}");
        let name = format!(
            "glimmer on two cards, {depth} layers, {} slots, {} positions",
            plan.slots, plan.max_len
        );
        time(&g, &plan, &name);
        if depth == MUSE_GLIMMER_1_5.layers {
            assert_eq!(answer, ANSWER, "the reference's greedy answer");
        }
    });
}
