# Plan: Muse Glimmer's weight reads under its other work

**Goal.** A round of Muse Glimmer 1.5 (drafting 8 tokens, four users, two cards tensor parallel) nearer its memory floor,
by starting each product's weight reads while the steps before it still compute. Performance contract throughout: BFP8
weights, HiFi2, BF16 keys and values. The mechanism stays generic ([ADR
0001](../adr/0001-llm-support-is-generic-across-architectures-not-model-specific.md)), and Qwen4 must not get slower.

The model: [README](../../crates/tt-models/src/glimmer/README.md). Products and their read-ahead:
[matmul.md](../guide/matmul.md). What was tried and lost: [failed-approaches.md](../learnings/failed-approaches.md).

## Where it stands

| | Four layers | A layer more | Whole model, 52 layers |
|---|--:|--:|--:|
| A round, as built | 22.7-23.0 ms (`1798427097`, `1798427193`) | 1.13 ms (12 layers: 31.85, `1798437170`) | 73.64 ms (`1798438419`) |
| Its reads at 487 GB/s | 11.7 ms (5.71 GB a card) | 0.66 ms (322 MB) | ~33 ms (16.2 GB a card) |
| Its reads free | 13.9-14.2 ms (`1798429906`, `1798429970`) | 0.56 ms (12 layers: 18.58, `1798437224`) | ~41 ms, from the slope |
| Ratio to the floor | 2.0 | 1.7 | 2.2 |

- **Verdict: not converged; it needs a structural change.** The ratio is over 1.8, and 281 small ops take 26.5% of the
  four layers' op time (profile `1798419711`). Tuning one op at a time will not close the gap.
- **A layer's reads and its other work run almost one after the other.** They need 0.66 and 0.56 ms, 1.22 together, and
  the layer takes 1.13: about 0.1 ms of the reads is hidden.
- **So the ceiling of this plan is ~41 ms a round,** the whole model with every read hidden, against 74. No schedule
  reaches it; it says the lead is large, not how much of it can be had. The slope puts the whole model as built at
  76.9 ms, and it measured 75.9 (`1798424064`).
- The runs of four and twelve layers have the draft's filter composed, which costs about 2 ms a round; the whole
  model's has it as one op.

**What holds the reads back is not proven.** A product reads at most its first two chunks ahead (`BUSY_PREFETCH`), and
those must fit its ring in L1. But a round with no weights read ahead was only about 0.4 ms slower than 22.8
(`1798426369`), so today's read-ahead buys little, and on another model more room for `B` did not help
([failed-approaches.md](../learnings/failed-approaches.md#prefetch-streams-credits-and-overlap)).

## Work, in order

- [ ] **Bound the idea before building it.** Time a round four ways: read-ahead off (`TT_BUSY_PREFETCH=0`), as built,
  every product's first two chunks free, every read free. The third is the most the present ring can give, and the
  fourth the most any ring can. Explain why read-ahead buys only 0.4 ms today.
- [ ] **Decide.** Go on only if a schedule that could be built would gain at least 3 ms of the round. Otherwise record
  the bound in `failed-approaches.md` and delete this plan.
- [ ] **A short design, signed off by the owner before code:** under which ops a product's reads may start, where they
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
(`probe-free-reads-and-heads.patch`, `arms/`). They are not for merging.

## Smaller leads

- Head preparation as one op: its norm, rotation, casts and cache writes free give 0.24 ms over four layers
  (`1798426331`), about 3 ms of a whole round at most. A real op keeps part of that.
- The BF16 casts before the cache's writes, made where the values are packed: about 1 ms, at the 1% line.
- The rest is in the [roadmap](roadmap.md#prefill), under Muse Glimmer 1.5.
