# Plan: Muse Glimmer's weight reads under its other work

**Goal.** A round of Muse Glimmer 1.5 (drafting 8 tokens, four users, two cards tensor parallel) nearer its memory floor,
by starting each product's weight reads while the steps before it still compute. Performance contract throughout: BFP8
weights, HiFi2, BF16 keys and values. The mechanism stays generic ([ADR
0001](../adr/0001-llm-support-is-generic-across-architectures-not-model-specific.md)), and Qwen4 must not get slower.

The model: [README](../../crates/tt-models/src/glimmer/README.md). Products and their read-ahead:
[matmul.md](../guide/matmul.md). What was tried and lost: [failed-approaches.md](../learnings/failed-approaches.md).

## Where it stands

The whole model takes **72.5 ms** a round (`1798447842`); its reads, 16.2 GB a card at 487 GB/s, take ~33. What the weights' reads cost, measured
with them made free ([log](../learnings/performance-log.md#a-first-chunk-of-weights-read-under-attention-and-what-read-ahead-can-give-2026-12-28-cards-0-and-1)):

| A round | 4 layers | 12 layers | A layer more | 52 layers, by the slope |
|---|--:|--:|--:|--:|
| No read-ahead | 21.1 ms | 30.8 | 1.21 | ~79 |
| Two chunks read ahead | 20.8 | 29.7 | 1.12 | ~74 |
| Those two chunks free | 18.8 | 26.7 | 1.00 | ~67 |
| Every chunk free | 13.7 | 18.9 | 0.65 | ~45 |

- **Verdict: not converged; it needs a structural change.** The ratio to the floor is 2.2, over 1.8, and 281 small ops take 26.5% of the
  four layers' op time (profile `1798419711`).
- **Read-ahead works, and is short of room.** It is worth ~5 ms. A product reads at most two chunks ahead, what its ring in L1 holds: of
  `gate|up`'s eight, `down`'s six and the head's 26.
- **The present ring is nearly used up.** It could give ~7 ms if its two chunks cost nothing, and `o`, the one product whose read-ahead was
  refused, has had its share (1.1 ms).
- **The rest, ~22 ms, is in later chunks.** A product reads them itself, `gate|up` and the head near the card's full rate already, so only
  reading them under other ops can hide them, and they need a place in L1 until then.

## Work, in order

- [ ] **Size the gain a larger ring could have.** For each product: how long GDDR is idle before it, how much L1 the ops there leave free on
  its units and on others, and so how many more chunks could be read. Take the times from a profile, not from a model of them.
- [ ] **Decide.** Go on only if that is at least 3 ms of the round. Otherwise record the bound in `failed-approaches.md` and delete this plan.
- [ ] **A short design, signed off by the owner before code:** under which ops a product's later chunks may be read, where they
  land in L1, and what proves that nothing in use is overwritten.
- [ ] **Build it in `tt-kernels`** (`Session`'s `busy_start` and `early_start`, `PrefetchAnchor`), with a simulator gate
  whose control overwrites a live buffer. Screen on four layers, then the whole model, then a Qwen4 step.

## How to measure

- `TT_GEN_LAYERS=4 TT_GEN_MAX_LEN=8192 TT_GEN_CHUNKS=128 TT_GEN_ROUNDS=8 TT_GEN_SLOTS=4 cargo xtask bench --release
  --filter silicon_bench_glimmer::glimmer_on_cards`, both cards held. Runs of one build differ by up to 0.3 ms, so
  bracket the arms with the base.
- Pin the products' blocks with `TT_BLOCK_CHOICES`, and search each run's output for `no such blocked`: a block that
  does not fit runs another path, up to three times slower, and the run is not the arm it is named for.
- Reads free: `tt_kernels::tensor::probe_skip_block_gathers`. `probe_skip_weight_reads` does not reach a round's blocked
  products; it only turns their read-ahead off. The tokens are then garbage and the cards draft apart, so the check in
  `glimmer::traced` must let them.
- Name the test file in a filter (`silicon_bench_glimmer::...`). A test's name alone builds every test program while the
  cards are held.

The probes and the arms' scripts are on the development host, `target/glimmer-long/` of the main checkout
(`probe-free-reads-and-heads.patch`, `probe-first-chunks-free.patch` for the first chunks alone, `arms/`). They are not for merging.

## Smaller leads

- Head preparation as one op: its norm, rotation, casts and cache writes free give 0.24 ms over four layers
  (`1798426331`), about 3 ms of a whole round at most. A real op keeps part of that.
- The BF16 casts before the cache's writes, made where the values are packed: about 1 ms, at the 1% line.
- The rest is in the [roadmap](roadmap.md#prefill), under Muse Glimmer 1.5.
