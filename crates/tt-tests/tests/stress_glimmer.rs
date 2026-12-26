//! Stress: Muse Glimmer's prompt chunks and decode steps in turn for `TT_STRESS_SECS` (1200), every
//! chunk's token and every step's the ones it gave the first time. It holds the mover to one
//! multicast at a time from a tile (`docs/learnings/silicon-operating-notes.md`, "A multicast that
//! never ends"): with each request of a weight stream's chunk reserving its own path, half the
//! model jammed card 0's NoC after 2,652 and 3,048 chunks, and multicasts alone did not.
//!
//! `half_the_model_on_one_card` is shard 0 of two on one card (`glimmer::sharded::Echo`): nothing
//! but the card's own work is under way. A hang needs both cards reset, so hold both:
//!
//! `tt-lock.sh all env TT_STALL_DUMP=1 cargo xtask silicon --release --include-ignored --device 0
//! --timeout-secs 3000 --filter stress_glimmer`

#![cfg(feature = "silicon")]

use std::collections::HashMap;
use std::time::{Duration, Instant};

use tt_models::generate::{Draws, Sampler};
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::sharded::ShardedGlimmer;
use tt_models::glimmer::traced::{card_storage, Plan, Traced, FIDELITY};
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_tests::burn_device::{with_device, Config};

const CHUNK: usize = 960;
const CHUNKS: usize = 12;
const LAYERS: usize = 4;
const SLOTS: usize = 3;

#[test]
#[ignore = "a stress run of minutes: cargo xtask silicon --include-ignored"]
fn half_the_model_on_one_card() {
    let secs = std::env::var("TT_STRESS_SECS").map_or(1200, |v| v.trim().parse().unwrap());
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        fidelity: FIDELITY,
        ..Config::default()
    };
    with_device(config, |d| {
        burn_tt::set_capture_reuse(d, true).unwrap();
        let weights = Checkpoint::muse_glimmer_1_5(LAYERS).unwrap();
        let storage = card_storage();
        let model = ShardedGlimmer::<burn_tt::Tt>::lone(
            &MUSE_GLIMMER_1_5,
            LAYERS,
            &weights,
            &storage,
            &d,
            2,
        );
        let plan = Plan {
            max_len: 17_280,
            slots: SLOTS,
            chunks: vec![CHUNK],
            lens: vec![17_280, 4_800],
        };
        let g = Traced::new(&model, &plan).unwrap_or_else(|e| panic!("{e}"));
        let prompt: Vec<i32> = (0..CHUNK as i32).map(|i| 1000 + 7 * i).collect();
        let mut first: HashMap<(bool, usize), Vec<i32>> = HashMap::new();
        let mut turns = 0usize;
        let mut same = |key: (bool, usize), got: Vec<i32>, turns: usize| {
            let kept = first.entry(key).or_insert_with(|| got.clone());
            assert_eq!(
                *kept, got,
                "turn {turns}: (step, index) {key:?} gave other tokens"
            );
        };
        // Every slot holds the prompt, so a step at its end is the same each time.
        for c in 0..CHUNKS {
            g.chunk(&prompt, c * CHUNK, None)
                .unwrap_or_else(|e| panic!("chunk {c} of the prompt: {e}"));
        }
        for slot in 0..SLOTS {
            g.commit(slot, CHUNKS * CHUNK).unwrap();
        }
        let until = Instant::now() + Duration::from_secs(secs);
        while Instant::now() < until {
            let at = turns % CHUNKS;
            let mut draws = Draws::new(0);
            let next = g
                .chunk(&prompt, at * CHUNK, Some((&Sampler::Greedy, &mut draws)))
                .unwrap_or_else(|e| panic!("after {turns} chunks and steps: {e}"));
            same((false, at), next.into_iter().collect(), turns);
            let mut draws = vec![Draws::new(0); SLOTS];
            let mut picks: Vec<_> = draws
                .iter_mut()
                .map(|d| Some((&Sampler::Greedy, d)))
                .collect();
            let got = g
                .step(&[1000; SLOTS], &[CHUNKS * CHUNK; SLOTS], &mut picks)
                .unwrap_or_else(|e| panic!("after {turns} chunks and steps: {e}"));
            same((true, 0), got, turns);
            turns += 1;
            if turns % 1000 == 0 {
                println!("STRESS {turns} chunks and steps");
            }
        }
        println!("STRESS done: {turns} chunks and steps");
    });
}
