# Inkling 2 Mini: the improvement loop

Status: **in progress** (2026-12-08, branch `inkling-loop`). C1 kept: two cards 90.49 -> 85.38 ms (-5.65%), one card
unchanged (79.7 ms). C2 to the backlog (its lever measured away, the rest under the kill line). C6 killed (-2.47%). C3
kept: a 56-token prefill -12.3% on two cards (2,665.5 -> 2,338.0 ms) and -12.0% on one (2,412.8 -> 2,123.1), decode
unchanged; next card C4.

The optimization skill (`.agents/skills/optimization/SKILL.md`) applied to Inkling 2 Mini's decode and prefill: floors,
a profile of each configuration split into the skill's three buckets, synthetic ablations, a regime classification,
then ranked hypothesis cards and the loop that takes them. Generic across models (ADRs 0001, 0003, 0004): every card
names the second workload it serves.

**Contract with every number.** The performance contract ([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md)):
BFP8 projections, BF16 tables and KV cache, the F32 router; experts **BFP4 on one card** (card 0) and **BFP8 on two
cards** (cards 0 and 1, T5: experts dealt by id, each card's routed `down` a `K` half, the rest replicated). Host-timed
steps are `silicon_bench_models::inkling_traced_generation` (`Tt`, `Shapes::new(64, &[8])`, 32-token greedy runs of
the prompt set's first prompt, medians over 93 steps), release, block choices pinned
(`TT_BLOCK_CHOICES=target/inkling-loop/blocks.tsv`), `TT_PROBE_TRACE_DIGEST=1`, git `d3f9633`. Inside the contract only
bit-equivalent schedules (ADR 0005); a lever that changes order is in [Contract levers](#contract-levers-not-in-the-loop),
not the loop.

## 1. Measurements

### 1.1 Baselines (2026-12-08)

| Configuration | Run A | Run B | Step (ms, A / B) | p10-p90 (A) |
|---|---|---|--:|--:|
| One card, BFP4 | `1796699037` | `1796699831` | **79.685** / 79.672 | 79.655-79.733 |
| Two cards, BFP8 | `1796699269` | `1796700008` | **90.577** / 90.611 | 90.463-90.646 |

The scoreboard's 78.9 (2026-11-30) and 90.75 (2026-12-01) drifted with main since; these are the loop's baselines.
The same 31 greedy tokens in every run of a configuration (one card and two cards differ at the last token).

### 1.2 Floors (bucket A): `crates/tt-models/reference/roofline.py`

What a step must read, per card, from the checkpoint's shapes: 48 layer visits a token (layers 6-17 three times); a
routed expert 7.96 M parameters, 8 of 128 a visit; projections 1.29 B (BFP8), the loop's controllers 57 M, the router
14 M (F32), the head 0.46 B (BF16); KV 4 KB a position a visit (BF16, 1,024-position windows on the sliding layers).
Two cards: each card's share of the routed blocks (the busiest card 5.06 of 8, T5's profile), and 48 exchanges of a
`[1, 2304]` F32 row at 2.63 us a round.

| Configuration | Context | Experts GB (needed / read today) | Rest GB | Floor ms at 470 GB/s (needed / as read) | % of the step |
|---|--:|--:|--:|--:|--:|
| One card, BFP4 | 64 | 1.72 / 1.72 | 2.43 | **8.83** | **11.1%** of 79.69 |
| Two cards, BFP8, mean card | 64 | 1.62 / 3.25 | 2.43 | 8.75 / 12.21 | 9.7% of 90.58 |
| Two cards, BFP8, busiest card | 64 | 2.05 / 3.25 | 2.43 | **9.67** / 12.21 | **10.7%** |
| Two cards, BFP8, busiest card | 1,024 | 2.05 / 3.25 | 2.62 | 10.07 / 12.61 | 8.8% of 113.9 (served) |

Read today: every card reads 8 blocks a visit, an id it does not hold reading its zero block (the index window that
would have read only its own was killed, failed-approaches). The compute floor at batch 1 is negligible (a token's
products are ~11 GFLOP). **About 89-90% of each step is above its floor.**

### 1.3 Ablations

| Arm | Runs | Step (ms) | Against the baseline | What it says |
|---|---|--:|--:|---|
| One card, weights skipped (`TT_PROBE_STREAM=skip`) | `1796699482` | 66.457 | **-13.22 (-16.6%)** | The weight stream (8.8 ms of bytes at 470 GB/s) costs 13.2 ms: 66.5 ms of the step is not weight traffic |
| Two cards, weights skipped | `1796699648` | 74.125 | **-16.47 (-18.2%)** | 16.5 ms against 9.7-12.2 ms of bytes |
| One card, planned residency off (`TT_RESIDENCY=0`) | `1796700222` | 85.140 | **+5.46 (+6.9%)** | What planned L1 residency is worth on one card. Two cards capture plainly: residency is refused on a mesh (`TpEngine::set_residency`, T5 v1's scope) |
| One card, the element-wise ops outside chains freed (`TT_PROBE_FREE_OPS=float_mul,float_add,float_sub,float_div,float_cast,float_mul_scalar,float_add_scalar,float_tanh,float_mask_fill`, timing only) | `1796701649` | 69.046 | **-10.64 (-13.4%)** | The upper bound for folding those ops into their neighbours: 5.76 ms of it is entries made only of them (287 lone `float_mul` 3.47 ms, 104 `float_add` 0.96, 48 `mul + mul` 0.78, 48 casts 0.55), the rest those ops inside mixed entries. `tt_chain` and `rms_norm` cannot be freed by the probe |

The stream skip drops the routed experts' indexed gathers too: their `GATHER`s go through `tensor::probe_gather` (a
packed `A`) before `route_gathers` makes them indexed, so the probe needed no kernel change.

### 1.4 The step on the card (profile mode)

**One card** (`1796700390`, `--profile`, `TT_GEN_SAMPLES=12`): `Step(64)` 3,691 entries, 372 replays, **all 3,691
covered**; 85.35 ms a replay on unit 0 (86.37 ms of spans summed; stamping adds ~5.7 ms over the 79.7 host step).
6,563 MB read and 458 MB written a replay; the products' `B` 3,505 MB.

**Two cards** (`1796700917`, the same, `TT_TOPOLOGY=tp:0,1 TT_INKLING_EXPERTS=bfp8`): `Step(64)` 3,740 entries a card,
403 replays, all covered; **97.01 / 96.82 ms** of spans (chip 0 / chip 1). The host step under `--profile` is 300 ms
on a mesh: the profiled host time is not comparable, the card spans are. The exchange meter (no profile, run
`1796699269`): 48 exchanges a step, 585 KiB a sender, a span of **168 / 172 us a step** (NoC-in 51, wire 8.5, remote
109), the `tp gather` entries 0.67 ms a step.

Where a span goes (`ops.tsv`, `Step(64)`, summed over entries):

| Part | One card ms | % | Two cards ms (chip 0) | % |
|---|--:|--:|--:|--:|
| barrier (waiting for the op's slowest unit) | 16.85 | 19.5 | 14.28 | 14.7 |
| control (the mover's five phases: launch, pair start, patch, fetch, ...) | 8.66 | 10.0 | 9.41 | 9.7 |
| kernels' wait | 7.52 | 8.7 | 7.69 | 7.9 |
| data (moving, of which `CB` credits 7.3 / 7.9, the writer 4.3 / 6.0) | 41.00 | 47.5 | 50.91 | 52.5 |
| entries under 20 us | 2,233 entries, 25.35 ms | 29.4 | 2,249, 27.12 ms | 28.0 |
| median entry | 15.1 us | | 17.7 us | |

By op class (an entry is the ops between two barriers; classes by its labels):

| Class | One card: entries, ms | Two cards (chip 0): entries, ms | Note |
|---|--:|--:|---|
| Lone products (projections, head; packs and padding fills) | 652, 14.94 | 583, 14.64 | 316 product gathers 8.50 ms for 2.98 GB (351 GB/s in span); 147 packed rows 1.02; 93 padding fills 2.32; **96 two-unit streamed products 3.09 ms, 3.01 of it barrier** |
| Norms (and their neighbours) | 693, 11.57 | 685, 11.37 | 473 lone `rms_norm` entries 5.47 ms |
| Routed experts' products | 240, 9.28 | 360, 16.22 | One card: 1.72 GB, 3.66 ms of bytes. Two cards: 4.33 GB read (BFP8, zero blocks), +6.9 ms |
| Attention residual mixes (`q S^T`, scale, max, exp, sum, div, `P S`) | 120, 8.70 | 120, 9.31 | **One unit each**, ~72 us; a padding fill (25 us, 64 units) after each |
| Other element-wise and layout | 576, 7.17 | 678, 9.33 | |
| Short convolutions (cats and chains) | 342, 5.13 | 242, 3.73 | |
| L2 clips (with the q/k products they ride with) | 240, 4.57 | 240, 4.74 | |
| Message gates (products and chain) | 96, 3.53 | 44+, 2.22+ | grouped differently on two cards |
| Attention core (`attention/sinks`) | 96, 3.42 | 96, 4.70 | |
| Router: top-k, gather, normalisation, first routed product | 48, 3.32 | 48, 4.04 | Two cards: the id remap rides in this entry (+0.7 ms) |
| Products with small ops | 172, 3.16 | 261, 5.12 | |
| KV cache writes (`BF16 bit repack + resident row scatter`) | 96, 2.96 | 96, 3.00 | With their casts and norm: ~94 us a visit, **4.5 ms a step** |
| Router scores (`sum_dim + sigmoid + add` chain) | 48, 2.61 | 48, 2.67 | The F32 sum in Flex's order on 4 units |
| Chains | 125, 2.19 | 98, 2.30 | |
| Outside an op | 96, 2.04 | 96, 2.04 | |
| Relative bias rows (`select + expand + mask_fill`) | 48, 1.67 | 42, 1.47 | |
| Exchanges (`tp gather`, with the halves' sum) | | 48, 0.67 | |

Entries group differently on the two configurations (one card's `Step(64)` is residency-planned, the mesh's plain),
so compare classes by their totals.

**After C1** (planned residency on the mesh, 2026-12-08; git `b732a93` + C1). One card is unchanged by construction: its
trace digests equal the baseline's, and P1 again (`1796754853`) is 86.38 ms of spans, 3,691 entries, every part and
class within 0.01 ms of the table above. Two cards (`1796757350`, P2 again): `Step(64)` **90.99 ms a replay on the card**
(95.97 before), 3,731 entries a card, **92.12 / 92.00 ms of spans** (chip 0 / chip 1; 97.01 / 96.82 before), **8,107 MB
read** a replay (9,335 before) and 465 MB written (1,240). `Chunk { c: 8, len: 64 }` 405.2 ms on the card, unchanged
(its planned capture is refused, as on one card: `op 7804's transfer side grows past a batch's room`).

| Part, two cards (chip 0) | Before ms | % | After C1 ms | % |
|---|--:|--:|--:|--:|
| barrier | 14.28 | 14.7 | 16.86 | 18.3 |
| control | 9.41 | 9.7 | 8.49 | 9.2 |
| kernels' wait | 7.69 | 7.9 | 7.69 | 8.4 |
| data (of which `CB` credits / the writer) | 50.91 (7.93 / 6.04) | 52.5 | 46.28 (7.03 / 4.33) | 50.2 |
| entries under 20 us | 2,249, 27.12 | 28.0 | 2,235, 25.04 | 27.2 |
| median entry | 17.7 us | | 15.0 us | |

| Class, two cards (chip 0) | Before: entries, ms | After C1: entries, ms |
|---|--:|--:|
| Routed experts' products | 360, 16.22 | 312, 15.33 |
| Lone products | 583, 14.64 | 640, 14.81 |
| Norms | 677, 11.12 | 693, 11.56 |
| Attention residual mixes | 120, 9.31 | 120, 8.72 |
| Other element-wise and layout | 588, 7.67 | 565, 7.07 |
| L2 clips | 240, 4.74 | 240, 4.57 |
| Chains | 146, 4.96 | 151, 4.53 |
| Cats and convolutions | 323, 4.72 | 331, 4.46 |
| Products with small ops | 180, 4.12 | 150, 2.99 |
| Router (top-k, the remap) | 48, 4.04 | 48, 3.83 |
| Attention core | 96, 4.70 | 96, 3.41 |
| Message gates (`tanh`) | 96, 3.57 | 96, 3.53 |
| KV cache writes | 96, 3.00 | 96, 2.97 |
| Outside an op | 97, 2.06 | 97, 2.07 |
| Relative bias rows | 42, 1.47 | 48, 1.70 |
| Exchanges | 48, 0.67 | 48, 0.59 |

(These classes are a script's, by label, over `ops.tsv`, so a few rows group slightly differently from the table above;
before and after use the same script.) The data bucket fell 4.6 ms; barrier rose 2.6 ms as the waits that the GDDR
round trips had hidden came to the surface, and the two-card step now has one card's shape: the same entries, its
classes within ~0.5 ms of one card's but for the routed products (15.3 against 9.3, BFP8 with zero blocks).

**Cross-checks.** `step278_inkling::decode_timed_fusion --profile` (P4, `1796702436`, card 0): `Step(64)` 85.35 ms a
replay, all 3,691 covered, the same 6,563 MB read: P1 reproduced. `silicon_tp_inkling::bfp8_experts_on_two_cards_agree_with_transformers
--profile` (P3, `1796706941`): top-1 99.22% / top-5 100% against HuggingFace, PCC 0.99937 against the emulated model;
`Step(64)` **95.96 / 95.91 ms** a replay (chip 0 / 1, 2,107 of 3,740 covered in its 155 replays): P2's 97.0 / 96.8
spans reproduced within the stamps' cost.

**What a span waits on** (P5, `TT_PROFILE_DETAIL=pipeline`, one card, `1796701824`; pipeline stamps cover 2,506 of
3,691 entries in 372 replays, shares of the slowest unit's work):

| Entry | Units | Slowest unit us | Issue (B's reads issued) | Starve (a role waiting on its stream) | Kernel | Tail | Reads in span over work |
|---|--:|--:|--:|--:|--:|--:|--:|
| Routed products (`matmul_routed`, `gate`/`up`) | 85-96 | 33.7 | 56% | 65% | 17% | 4% | 2.7 GB/s a unit |
| Routed `down` with its row cat | 72 | 75.7 | 60% | 55% | 22% | 16% | 2.5 GB/s a unit |
| Attention residual mix (seven ops) | **1** | 73.4 | 35% | 40% | 12% | 22% | 4.8 GB/s, 299.5 KB |
| `attention/sinks` | 4-8 | 35.7-60.2 | 30% | 40% | 22% | 15% | 0.7 GB/s |
| Lone products | 60 | 13.5 | 21% | 25% | 10% | 15% | |
| Message gate (`matmul + chain + matmul + tanh + mul`) | 72 | 36.7 | 27% | 37% | 13% | 6% | |

The routed products are now **issue- and read-starved** on one card (65% starving, 17% computing): the condition the
index window's row names for a retry ("the routed products become read-bound") holds on one card's BFP4. It is not
measured on two cards' BFP8 (P5 ran on one card); card C7 measures it first. The residual mix reads 300 KB on one unit
at 4.8 GB/s: its time is one unit's reads and fixed costs, not arithmetic.

**After P0, C8 and C2' as well (2026-12-09, P1 `1796856054`, P2 `1796856509`, `5cdad5c`, the same settings; the
profile image compiles P0's split barriers out, so barrier and control here are ~2 ms a step above the bench's):** one
card `Step(64)` **3,054 entries**, **76.06 ms** of spans; two cards 3,150 / 3,150 entries, **81.27 / 81.16 ms**. The bench:
67.97 / 73.09 ms. Entries rose by 75 against P1 although C8 and C2' each removed some: the profile image's lists differ
from the bench's (no split), and the class script's groups moved (`chains` 175 -> 314, `lone products` 510 -> 420).

| Part | One card ms | % | Two cards ms (chip 0) | % |
|---|--:|--:|--:|--:|
| barrier | 14.24 | 18.7 | 13.96 | 17.2 |
| control | 7.72 | 10.1 | 7.90 | 9.7 |
| kernels' wait | 7.07 | 9.3 | 7.22 | 8.9 |
| data (`CB` credits 6.42 / 6.55, the writer 4.60 / 4.68) | 36.08 | 47.4 | 40.79 | 50.2 |
| entries under 20 us | 1,902, 22.87 ms | 30.1 | 1,994, 23.76 ms | 29.2 |
| median entry | 14.7 us | | 14.6 us | |

| Class | One card: entries, ms | Two cards (chip 0): entries, ms |
|---|--:|--:|
| Lone products | 420, 11.79 | 420, 11.80 |
| Norms | 545, 9.29 | 545, 9.30 |
| Attention residual mixes | 120, 8.80 | 120, 8.78 |
| Routed experts' products | 96, 8.23 | 168, 13.05 |
| Chains | 314, 6.84 | 314, 6.78 |
| Cats and short convolutions | 417, 4.96 | 393, 4.33 |
| L2 clips | 240, 4.79 | 240, 4.79 |
| Other element-wise and layout | 405, 4.96 | 405, 4.97 |
| Message gates (`tanh`), attention core (sinks) | 96, 3.42; 96, 3.42 | 96, 3.42; 96, 3.43 |
| Router | 48, 3.16 | 48, 3.64 |
| KV writes | 96, 2.50 | 96, 2.51 |

**After C1, C6, the slice's first proof, C4, E2' and E1 (2026-12-09, P1 `1796827025`, P2 `1796827487`, the same
settings):** one card `Step(64)` **2,979 entries** (from 3,691), **79.02 ms** of spans (from 86.37); two cards 3,051 /
3,070 entries (from 3,740), **84.39 / 84.16 ms** (from 97.01 / 96.82).

| Part | One card ms | % | Two cards ms (chip 0) | % |
|---|--:|--:|--:|--:|
| barrier | 14.19 | 18.0 | 14.14 | 16.8 |
| control | 7.95 | 10.1 | 8.10 | 9.6 |
| kernels' wait | 7.06 | 8.9 | 7.21 | 8.5 |
| data (`CB` credits 6.65 / 6.75, the writer 4.63 / 4.72) | 38.42 | 48.6 | 43.07 | 51.0 |
| entries under 20 us | 1,631, 20.28 ms | 25.7 | 1,654, 20.37 ms | 24.1 |
| median entry | 16.6 us | | 16.9 us | |

| Class | One card: entries, ms | Two cards (chip 0): entries, ms |
|---|--:|--:|
| Lone products | 510, 14.09 | 510, 14.10 |
| Norms | 545, 9.62 | 545, 9.61 |
| Attention residual mixes | 120, 8.80 | 120, 8.78 |
| Routed experts' products | 96, 8.36 | 168, 13.37 |
| Cats and short convolutions | 377, 5.60 | 353, 4.99 |
| Chains | 175, 5.05 | |
| L2 clips | 240, 4.93 | 240, 4.91 |
| Message gates (`tanh`) | 96, 3.44 | 96, 3.43 |
| Attention core (sinks) | 96, 3.41 | 96, 3.42 |
| Router | 48, 3.17 | 48, 3.65 |
| KV writes | 96, 2.50 | 96, 2.50 |
| Products with small ops | 112, 2.15 | 112, 2.15 |
| Relative bias | 48, 1.68 | 48, 1.68 |
| Exchanges | | 48, 0.86 |

Barrier and control are **28.1%** of one card's spans and 26.4% of two's: inside the coupled-valley band (section 5).
The two-card step's extra is the routed products (+5.0 ms, BFP8 bytes) and the exchanges.

### 1.5 Prefill and context (two cards, the served configuration)

- **Why chunks above 8 tokens outgrow the exchange list.** Each mesh trace's list, now noted at its end
  (`Mesh::end_trace`, the startup report; `1796699269`): `Step(64)` 48 exchanges, 48 entries and 144 pieces a sender
  (3,840 of 49,152 bytes); `Chunk(8)` **384 exchanges**, 384 entries and 1,152 pieces (30,720 bytes). A chunk's
  exchanges are 48 a row: `moe::routed_experts` takes a chunk's rows one at a time, and each row's `down` halves
  cross on their own. Sixteen rows need 768 entries and 2,304 pieces, 61,440 bytes; the refusal serving.md records (615
  entries, 1,845 pieces, 49,200 bytes) is that capture stopped at its 615th exchange. (Derived from the list sizes;
  the chunk-16 run itself was not repeated.)
- **The chunk's capture is not residency-planned.** One card: the planned `Chunk(8)` capture is refused ("op 7048's
  transfer side grows past a batch's room") and kept plain: 19,026 ops, 1,424 MB of GDDR, 43.5 M entries; `Step(64)`
  is planned (6,718 ops, 150 MB). Two cards capture both plainly.
- **A chunk on the card** (`step278` P4 `1796702436`, one card; PF1 `1796702989`, two cards, `--profile`): `Chunk(8)` at
  64 positions **367.0 ms** a replay on one card (10,065 entries), **405.2 ms** on two (10,896); at 1,024 positions
  463.6 ms (two cards, 10,848). A step is 85-96 ms for 3,691-3,740 entries: a chunk of 8 rows costs 4.3x a row's step,
  close to its 2.7x entries at ~36 us each, so the chunk is op-bound as decode is. Its profiles stamp only the first
  692 (one card) and 841 (two cards) entries in their 54 and 64 replays: **a class table of the whole chunk is not
  measured** (C3's first step). What the stamped head shows: **192 state resets a chunk** (`fixed`, `inkling.rs:2800`:
  every layer's four convolution states zeroed at `fresh` by `equal_elem + mask_fill` over an expanded mask, each beside
  an expand), 445 entries, **18.9 ms a chunk (5.2%)**, run for every chunk although only a prompt's first needs it.
- **The decode step at 1,024 positions** (PF1, two cards, profiled card spans): `Step(64)` 96.2 ms, `Step(512)` 100.3
  (3,724 entries, `attention/sinks` still one op), **`Step(2048)` 120.4 ms, 4,325 entries (+601)**: a step after a
  1,024-token prompt takes the 2,048-position trace, and at 2,048 keys a head's job no longer fits one op
  (`attention::fits_with`: a head's keys and values in one unit's L1; BF16 at head_dim 128 fits ~670 positions), so
  attention runs as its composition (`mask_fill + matmul + cast`, `max_dim`, `sub + exp`, `sum_dim`, `div`, `matmul`,
  with broadcast masks) on every visit. That is the served +23 ms (90.9 -> 113.9).
- **4,096 positions** (PF3, `1796705898`, two cards): refused after 959 s, not by the exchange list or a repack: the
  capture of `Chunk { c: 8, len: 2048 }` finds **no 21.6 MB contiguous on channel 0**. Every chunk trace is a plain
  capture of 21,000 ops holding **1.5-2.5 GB of lists** (45.7-77.2 M entries: `Chunk(8)` at 64 positions 1,499 MB, at
  1,024 positions 2,508 MB; a `Step` 175-238 MB), and a 2,048 cache's traces already take 11.34 GiB (1.71 GiB free).
  The context ceiling is the chunk traces' size, which follows from the per-row MoE (C3).

### 1.6 Entry census (2026-12-09, P1 `1796754853`, one card; P2 `1796757350` alike)

Owner, 2026-12-09: the op count is the largest lever, so every turn reports entries a step beside ms, and cards come from
this census. A decode step is **3,691 entries** (two cards 3,731), ~77 a visit over 48 visits; barrier and control
**25.5 ms (29.5%)**, ~6.9 us an entry; the median entry 15 us, 2,234 entries under 20 us (25.4 ms). Rule of thumb: 100
entries taken out ≈ 0.7 ms plus the data they moved. **About 1,930 entries (52%) are glue around the products,
~28 ms (35%):**

| Class | Entries | a visit | Span ms | barrier + control ms | Largest kinds |
|---|--:|--:|--:|--:|---|
| Norm entries | 476 | 9.9 | 9.02 | 2.62 | `rms_norm` rms divide gather 241, `rms_norm + rms_norm` 56, `rms_norm + float_mul + float_cast` 48 |
| Native repacks alone | 429 | 8.9 | 7.85 | 1.54 | `float_reshape + float_scatter_nd` BF16 repack + scatter 96 (C6), `tt_l2_clip` 96 (1.95 ms), `float_cat` 96, `rms_norm` 60 |
| Lone element-wise | 391 | 8.2 | 4.10 | 1.58 | `float_mul` 239, `float_add` 104, `float_cast` 48 |
| Packed rows (a product's `A` packed by itself) | 367 | 7.7 | 2.57 | 1.23 | after `rms_norm` 124, `float_matmul` 147, `matmul_routed` 96 |
| Copy / fill / gather lists alone | 267 | 5.6 | 4.57 | 1.70 | `float_matmul` fill-pad list 93 (C2), `float_cat` row gather list 56 |

Cards from it (ranked in section 3): **E1** a product's packed `A` written by its producer (C4's packed twin, made
generic: 367 entries); **E2** the norm as one entry with its packed row and `γ` (~300 of 476 + 124 packed rows);
**E3** native repacks left to views (429, C6 takes 96); **E4** the lone element-wise into neighbours (C4's lever,
regressed as built); **E5** fill lists into their gathers (C2's remainder, 93).

**The census traced to code (2026-12-09, read-only analysis of P1):** most norms are already one entry (241 `rms divide
gather`s hold their statistic, `γ` and packed twin), so E2 is smaller than counted; the packed rows come from four
producers that write no twin. Cards, ranked by ms over effort (cards 1-3 compose: **~416 entries (11%), ~-5 ms (6%)**
one card):

| Card | Entries, ms | Lever | Second workload | Notes |
|---|---|---|---|---|
| **E1** every one-row result writes its packed twin | ~271, ~-1.7 ms (207 / -1.45 on top of C4) | `repack` / `repack_many` and reducing chains write twins (two face-row writes a tile, declared); a constant's pack made once before capture | the 1.7B's attention output into `o_proj`; any `cat` or row view in front of a product or norm | shares the twin registry with C4: build after C4 lands |
| **E2'** a small multi-row statistic and its apply as one op | ~144, ~-1.5 ms | one job a tile row: statistic, column-broadcast divide or multiply, `γ`, optional BF16 pack (`rms_divide` for up to 32 rows): the v head norm, the q/k L2 clips | Qwen3.5-4B's per-head `q_norm` / `k_norm` and Gated DeltaNet head norms (today 3 entries + a repack) | independent of C4; feeds C6's one-op KV write |
| **E3a** the head split as a spread row move; the vocab narrow as a view | ~145, ~-1.95 ms | `pack_rows` generalised to `split_row(t, w)` over the source tiles (today a 4-unit per-element repack, 2.51 ms for 144); the head's `narrow` of a `[1, 201024]` row an alias (305 us) | every decode head split; any prefix view of a one-tile-row tensor | in materialisation (`to_dram`), not in reshape or the fusers (C4's lesson); copy on repair |
| | **Killed 2026-12-09:** -0.70 ms (-0.88%) one card, BFP4 (`1796790304`-`1796790819`), under the 1% line; branch `worktree-agent-a417e920a8d00d7fa`, not landed; [failed-approaches](../learnings/failed-approaches.md) | | | |
| E2 row views read by norms | ~-0.5 ms after E1 | per-row twins; `rms_divide` reads the packed row | | plus `unit(h)` computed once a visit, ~-0.3 ms, model-local |
| E3b zero-entry head splits | 96-144, ~-0.9 ms | through C4's split alias or C6's head-block scatter | | after C4 and C6 |
| The gate's `cat` without an entry | 96, ~-0.9 ms | packed-`A` pairs from two twins | Inkling only | |

- [x] **E2' built, ttsim only (2026-12-09, not yet on silicon).** `tensor::row_statistic_apply`: a job a tile row and a
  run of its tiles reads the tile row once, computes every row's statistic, divides (RMS) or multiplies (L2 clip) its
  run by it, multiplies by `γ` and packs F32 or BF16; jobs of one tile row each compute the statistic again, so the op
  has no barrier inside. Taken by `Session::rms_norm_as` and the new one-call `Session::l2_clip` for up to 32 rows of 2
  to 256 columns (`session::row_stat_apply_fits`); burn-tt routes those F32 norms to the session
  (`rms_norm_native_as`) and `float_l2_clip` is one call. `TT_ROW_STAT_APPLY=0` restores the old path (temporary
  knob for the A/B). Gate `step311_row_stat_apply`: bit for bit the session's composition at 1/8/24/32 rows and
  16/64/100/128/256 columns (RMS with and without `γ`, F32 and BF16, the L2 clip at three bounds; specials, overflow,
  all-zero rows, NaN-primed L1); a ragged producer then reductions; negative controls (first row group's statistic
  only, `γ` skipped). Toys traced on `Tt`, bit for bit the old path: Inkling's attention norms 7 → 4 trace entries
  (12 → 7 ops), Qwen3.5's head norms 6 → 3 (15 → 7 ops). Silicon: one-card ABBA of `inkling_traced_generation` with
  the knob, and `qwen35_traced_generation` A/B. Not done: v's cache cast folded (`rms_norm_as(.., BF16)` in the model;
  the eager slot stores F32, so not generic yet).
- [x] **E2' kept (2026-12-09)**, the knob deleted (`session::set_row_stat_apply` stays for step311). Performance
  contract, ABBA:
  - one card, BFP4: 78.758 / 79.708 / 79.732 / 78.743 ms (`1796789526`-`1796790039`): **-0.97 ms (-1.22%)**, under the
    -1.5 ms predicted;
  - two cards, BFP8: 84.367 / 85.360 / 85.380 / 84.366 ms (`1796803490`-`1796804367`): **-1.00 ms (-1.17%)**;
  - Qwen3.5-4B (the second workload), card 0: 32.242 / 32.197 against 32.796 / 32.802 ms (**-1.77%**), 1,018 against
    1,082 entries a step (`1796806980`-`1796807609`);
  - SmolLM2-1.7B, card 0: +0.07% / -0.31% / +0.12% at 32 / 128 / 256 prompts (`1796804653`-`1796806427`), unchanged.
  Each measured on its own branch (397d58e base).
- [x] **C4 and E2' gates, on the combined tree (2026-12-09, card 0 and cards 0-1):** step278_inkling 11 of 12
  (its `trace_footprint` probe timed out at the 120 s default; given 1,500 s it passes in 724 s, `1796819652`: the fullest unit's program cache 200,056 of 245,760 bytes with 16 experts and the whole head, from 189,692 before C4 and E2', still a whole trace a unit),
  silicon_tp_inkling 2, silicon_serve::inkling_serves_on_two_cards, step12_mnist 8,
  silicon_tp_qwen4's four layers bit for bit, step310 3, step207 3, conformance 2,975 passed and 50 expected
  failures. step311 5 of 6 on card 0: its RMS-norm case read a BF16 result in BF16 slots as FP32 datums (a test
  bug ttsim cannot show, it packs `Out::Bf16AsFp32`); fixed (`9efe6d2`), 6 of 6 on card 0.
- [x] **E1 kept (2026-12-09)**, the knob deleted (`tensor::set_row_twins` stays for step313): every one-row result
  writes its packed twin (a native repack's, a reducing chain's, a capture's constant `A` packed once outside it).
  Performance contract, ABBA, each on a tree with C6, the slice and C4 but not E2':
  - one card, BFP4: 73.962 / 75.298 / 75.289 / 73.964 ms (`1796808759`-`1796809283`): **-1.33 ms (-1.77%)**,
    near the -1.45 predicted on top of C4;
  - two cards, BFP8: 79.016 / 80.481 / 80.483 / 79.111 ms (`1796815307`-`1796816170`): **-1.42 ms (-1.77%)**;
  - Qwen3.5-4B (the second workload), card 0: 32.540 / 32.549 against 32.672 / 32.631 ms (-0.32%), 1,050 against
    1,074 entries a step (`1796818798`-`1796819439`);
  - SmolLM2-1.7B, card 0: unchanged (within ±0.4% at every prompt, `1796816456`-`1796818241`).
  The combined tree measured for the first time: **75.29 ms one card, 80.48 two** before E1 (against 79.69 / 90.58
  at the loop's start), 73.96 / 79.06 with it, E2' still to add.

### 1.7 Stall dossier (2026-12-10, code at `20d5481`, after the stop rule)

The next loop tracks this dossier and its successors in [inkling-codesign-loop.md](inkling-codesign-loop.md)
(`dossiers.tsv`). The runs' JSONL name `4ed2ab9`, which is `20d5481` plus skill files only.

The optimization skill's probe bundle, run on the stopped loop's tree before the slice is specified. Performance
contract throughout (BFP4 experts on one card, BFP8 on two over `tp:0,1`), `TT_BLOCK_CHOICES=blocks.tsv`, host-timed
medians; the ablations are timing only.

| Arm | One card (BFP4) | Two cards (BFP8) |
|---|--:|--:|
| Step | **64.087** (`1796920567`) | **69.276** (`1796919699`) |
| Weights free (`TT_PROBE_STREAM=skip`) | 53.710 (`1796920784`): **-10.38 (-16.2%)** | 55.690 (`1796920039`): **-13.59 (-19.6%)** |
| Small element-wise ops free (`TT_PROBE_FREE_OPS=float_add,float_mul,float_cast,float_mul_scalar,float_add_scalar,float_div,float_tanh,sigmoid,tt_l2_clip`; `tt_chain`, `rms_norm` and `norm_tail` named but not freeable in decode) | 55.124 (`1796920943`): **-8.96 (-14.0%)** | 61.009 (`1796920294`): **-8.27 (-11.9%)**, 17,415 ops left out |
| Floor (bucket A, `roofline.py`, 470 GB/s) | 8.83 | 9.67 busiest card (12.21 as read) |
| Gap ratio | 7.3x | 7.2x (5.7x as read) |
| The reads' cost above their bytes | 1.55 ms | 3.92 (1.38 as read) |
| **Not the weight stream** | **53.7 ms (83.8%)** | **55.7 ms (80.4%)** |

What the non-stream time is not (profiles `1796922099` one card, `1796921144` two, `TT_PROFILE_DETAIL=pipeline`,
`TT_GEN_SAMPLES=12`; stamping inflates the replay, so shares, not times):

- **Host syncs:** none inside the step; its edges are 0.17 / 0.34 ms of input write and 0.05 / 0.06 ms of output read.
- **Collectives:** 48 exchanges a step, 168-172 us a card (the meter; NoC-in 51, wire 8.5, remote 109 us).
- **Units starved within an op:** `cargo xtask pipeline-report` puts every class's slowest unit against its ideal at
  1.17 / 1.18 ms a step (slowest / mean 1.1-1.3 per op).
- **The MoE alone:** routed, router and exchange are 8.1 / 13.1 ms of 55.4 / 61.5 ms of spans.

What it is: **the op count.** 3,049 / 3,145 ops a step (2,428 / 2,586 stamped), median span 15.3 / 15.2 us, 1,499 /
1,621 entries under 20 us (33.5% / 32.3% of spans); barrier 19.0% / 17.2% and control 10.7% / 10.6% of spans (29.7% /
27.8%); 16.2 / 15.3 ms of the profiled replay in no stamped span. The barrier probe (`TT_PROBE_BARRIERS`, run with the
baselines) finds, in each decode trace's 4,750 lowered ops (one card), 1,492-1,738 full barriers, 1,190-1,556 sparse
and 1,701-1,821 with no dependence behind them, which capture already prunes (`TT_BARRIER_PRUNE`, on by default
since decode-small-ops A1): the lowered ops between kept barriers merge, so 4,750 lowered ops are the ~3,050 the
profile counts. Over 53.7 / 55.7 ms that is ~17.7 us an op, everywhere in the layer: norms
8.0 / 8.3 ms, lone products 6.7 / 6.9, products with small ops 6.4 / 6.7, chains 4.9 / 5.0, cats and convolution
4.3 / 4.1, L2 clips 3.7 / 3.8, tanh gates 3.1 / 3.2.

Not run: the space report (`TT_SPACE_REPORT`). `inkling_traced_generation` did not turn on `probe_space_report`;
it does now with `TT_SPACE_REPORT=1` (wired after this dossier, for the next one). Firmware budget (`cargo xtask fw-size`, no change made): the `profile` set has
252-536 bytes left in each Tensix role and 464 in `dm_b` (the safe set 1.9 KiB and 6.9 KiB), so an L3 slice that
grows firmware is bounded by the profile build.

Escalation triggers: bucket C at or over 25% (barrier and control 27.8-29.7%); small ops paying a full entry
(a third of spans in entries under 20 us); gap ratio over 1.8x. **The first contract to specify is dispatch
density (fewer ops and barriers a layer: `OpDesc::join`), not the stream or MoE batching**: the weights free buy
10-14 ms, unit balance 1.2, collectives and host 0.6, and the rest is ~3,100 ops a step at ~18 us. The section 4
slice (the MoE visit as one joined op) is that contract's first proof, on its largest single class; its upper bound
is the visit's entries at the entry floor, not the 8-13 ms the class spans.

## 2. Regime

| Test (skill, Phase 2) | One card | Two cards | Verdict |
|---|---|---|---|
| Floor against the step | 8.8 of 79.7 ms (11%) | 9.7 of 90.6 (11%) | 89% above the floor |
| Weight stream made free | -13.2 ms (-16.6%) | -16.5 ms (-18.2%) | GDDR is on the critical path for the products only; 83% of the step is not weight traffic. Not shadowed: the products are slower than their bytes, not hidden behind other work |
| Trigger 1, structural tax >= 25-30% | barrier + control 25.5 ms, **29.5%** of spans; entries under 20 us 29.4% | 23.7 ms, 24.4%; 28.0% (after C1: 25.4 ms, **27.5%**; 27.2%) | **Fires** on one card, and on two after C1 |
| Trigger 3, small ops at full per-op cost | 2,233 entries under 20 us (median 15.1 us), 25.4 ms; freeing nine element-wise labels -10.6 ms (-13.4%) | 2,249, 27.1 ms | **Fires** |
| Trigger 4, control flow against static execution | routing chosen on the card (top-k, indexed reads); the loop's passes; the chunk's rows taken one at a time | the same, and the zero blocks every card reads | **Fires** (bounded: the routing is native, the per-row chunk is not) |
| Trigger 2, a proven local win regressing end to end | none measured on today's tree | | No |

**The step as a whole is a coupled valley** (Triggers 1, 3, 4): ~90% of it is per-op structure, not bytes, and the
D3 verdict (a median op's time mostly waiting, no single per-op lever at 3%) stands. Inside it are **greedy sub-spans**:
single entries or small groups that a one-op form removes within today's execution model (one unit to many, four
entries to one), each with its own measured span. The loop takes those; the structural floor is the
[vertical slice](#4-the-vertical-slice)'s.

## 3. Hypothesis cards, ranked

Every card: target span (from section 1, with its run), the second workload it serves (ADR 0001), its numeric
contract, the predicted end-to-end gain on its target configuration, the kill line, the
[failed-approaches](../learnings/failed-approaches.md) row it was checked against, risk and gates. **Kill line for
every card:** a measured gain under **1%** of its target step (or chunk) sends it to the backlog with its row, unless it
unblocks a coupled card; a regression over **0.5%** on Inkling's other configuration or Qwen4's four layers does not land (Qwen3.5-4B and
the 1.7B left the must-run pool 2026-12-09: run them only for a change aimed at them or before the branch merges). **Ranked by expected return on investment**: the predicted gain in ms, times
confidence, over the work left (a built card's ABBA and gates are cheap; a new mover path is not).

*Owner, 2026-12-09:* the kill line moved from 3% to 1%. What is left is mostly taking entries out a few at a time
(stepwise, toward the vertical slice), and such a step need not pay 3% on its own; 1% (~0.8 ms) is still eight times the
ABBA's spread (~0.1 ms). Cards killed or backlogged under the old line between 1% and 3% are reopened (C6, C2's
remainder, the backlog rows predicting 1% or more).

**Re-ranked 2026-12-09 night, after P0, C8 and C2' (67.97 / 73.09 ms; P1 `1796856054`, P2 `1796856509`):** killed or
stopped since the last ranking: shared-input projections (-0.48% / +0.56%), the slice's L1 epilogue (-0.31% / +0.06%),
F3 (bound 0.45-0.59 ms pro rata), P0b the cheaper release (bound 0.56-0.70 ms). Barrier and control are 28.8% / 26.9% of
the profile's spans, inside the stop rule's band, so the loop continues only while a card predicts at least 1%:

| Rank | Card | Target | Predicted gain | State |
|--:|---|---|--:|---|
| ~~1~~ | ~~C7 Zero blocks: each card reads only its experts' blocks~~ | two cards, decode | predicted -3 to -5 ms | **killed 2026-12-09: -0.32 ms (-0.43%)**, 73.144 / 73.146 against 73.461 / 73.460 (`1796857471`-`1796858336`, BFP8, performance contract); the BFP8 corruption's cause recorded (silicon-operating-notes, "GDDR keeps stale bytes") |
| done | ~~C2r The residual mixes' softmax as one op~~ | both, decode | **kept: -3.19% one card, -2.75% two** (65.84 / 71.01 ms) | on by default |
| done | ~~C2s The mixes' scores: `S` read a channel's run a request~~ | both, decode | **kept: -1.19% one card, -1.03% two** (65.07 / 70.14 ms) | on by default |
| stopped | ~~C2t Attention's scale folded into the short softmax~~ | both, decode | bound 0.62 ms (0.95%) with the batch free, ~0.31 ms as a kernel | under the 0.65 ms line (Phase 1) |
| done | ~~C2u A router's picks and their normalisation as one op~~ | both, decode | **kept: -1.54% one card, -1.14% two** (64.11 / 69.29 ms) | on by default. The top-k and id remap as one op: at most ~0.5 ms, not built |

If C7 dies and the residual mix's bound is under 1%, the coupled-valley trigger fires: the vertical slice (section 4)
is next, with the owner.

Re-ranked after C1 (2026-12-08) from the re-profile in section 1.4: the residual mixes are 8.70 / 8.72 ms on the two
configurations, the lone element-wise entries and the KV writes unchanged, and the routed products on two cards 15.3 ms
(16.2), so the order holds; the two-card percentages are now of 85.4 ms.

| Rank | Card | Target | Predicted gain | Risk |
|--:|---|---|--:|---|
| done | ~~C1 Planned residency on mesh traces~~ | two cards, decode | **kept: -5.12 ms (-5.65%)** | |
| backlog | ~~C2 The attention residual mix across units~~ | both, decode | `P S` already on 72 units; the refill's bound -3.34%, a fix -2.0 to -2.5 ms | |
| done | ~~C3 A chunk's rows through the MoE together~~ | both, prefill | **kept: a 56-token prefill -327.5 ms (-12.3%) two cards, -289.7 ms (-12.0%) one** | |
| 1 | C4 Lone element-wise entries folded into neighbours | both, decode | the MoE glue as one chain op: ~-2.7 ms (3.4%) one card, more on two | medium |
| 2 | C7 Zero blocks skipped by the compute roles | two cards, decode | -3 to -5 ms (3.5-5.9%); first step done (read-starved, `1796763260`) | high |
| 3 | C5 Long-context attention as one op | both, decode at 1,024+ positions | -10 to -18 ms at 1,024 positions (9-16%); 0 at 64 | high |
| killed | ~~C6 The KV write as one op~~ | both, decode | **-1.97 ms (-2.47%), under 3%** | |

Re-ranked after C3 (2026-12-08): decode's traces have the same ops and entries as before C3 (one row is the same ops),
so section 1.4's decode tables stand and P1/P2 were not re-run; C7's first step moved it above C5, which gains nothing
at the bench's 64 positions.

**Re-ranked by return on investment (2026-12-09, the 1% line):**

| Rank | Card | Target | Predicted gain | Work left | Risk |
|--:|---|---|--:|---|---|
| 1 | C6 The KV write as one op (reopened) | both, decode | **measured -1.97 ms (-2.47%) one card** (`1796762440`-`1796762984`) | built (`97236f0`): rebase onto C3, two-card ABBA, gates | low |
| 2 | C4 The MoE glue as one chain op | both, decode | -2.0 to -2.5 ms one card (built, ttsim) | ABBA running; the 1.7B / Qwen3.5-4B unchanged (the fuser change reaches every model) | medium |
| 3 | The prefill's planned capture refused (backlog row, promoted) | both, prefill | unknown, possibly large: the plain chunk trace has 2.8x the planned one's entries | first step: the refusal's cause; plain against planned chunk | medium |
| 4 | C2's remainder, a row gather's padding declared zero | both, decode | -2.0 to -2.5 ms (2.5-3.1%) | a fast row-only `FILL` in the mover (ttsim, mover gates) | medium |
| 5 | The short convolution as one op with its state in place (backlog) | both, decode | -1.5 to -2.5 ms | new op; Qwen3.5/Qwen4's Gated DeltaNet convolution as second workload | medium |
| 6 | C7 Zero blocks skipped | two cards, decode | -3 to -5 ms | find the BFP8 multi-slot corruption first; compute roles | high |
| 7 | Smaller backlog rows over 1% (router logits as a native F32 product ~1.7 ms span, relative bias rows into attention 1.67 ms span, the two-card MoE glue ~1.1 ms, shared-input projections after C4) | decode | ~0.8-2 ms each | each its own small card | low-medium |
| - | C5 Long-context attention as one op | decode at 1,024+ | 0 at the bench's 64 positions | high | high |
| new | P0 Per-entry barrier and control: a split-phase barrier | both, decode (every traced multi-unit workload) | bound -1.99 ms (2.5%) one card, -1.98 / -2.00 ms a chip on two; expect -1.2 to -1.6 | built, ttsim only (`TT_SPLIT_BARRIER=1`): step315 on card 0, then the ABBA | medium (hang, stale read) |

**Re-ranked 2026-12-09 (after P1 `1796827025` / P2 `1796827487`, kill line 1%, the owner's lighter gates):**

1. **P0, per-entry barrier and control** (~22 ms a step on both configurations): being built on ttsim (a worktree
   agent; Phase 1 decomposes and bounds before it builds). The coupled-valley lever.
2. **The slice's L1** (the routed op's epilogue and its packed `h`): being built on ttsim; ~96 entries, ~-0.7 ms plus
   the glue's bytes.
3. **C2's remainder, a row gather's padding declared zero** (backlog row): predicted -2.0 to -2.5 ms (2.5-3.1%) on
   both, now over the 1% line; small code, Qwen4's hyper-connections the second workload. **Next on the card.**
4. ~~Shared-input projections as one product~~: **killed 2026-12-09** (projections first -0.48%, joined +0.56%, `1796838662`-`1796839537`; failed-approaches).
5. ~~The short convolution as one op~~: **kept as C8 2026-12-09** (-1.88% one card, -1.73% two).
6. C7 (two cards, zero blocks skipped): the routed products' +5.0 ms; blocked on the BFP8 multi-slot fill corruption.

### C1. Planned residency on mesh traces

- **Span:** the whole two-card `Step(64)`: every mesh trace is a plain capture (`TpEngine::set_residency` refuses a
  nonzero region, `tp.rs:4252`, T5 v1's scope). One card's planned residency is worth **5.46 ms (6.9%)**
  (`TT_RESIDENCY=0` 85.14 against 79.68, `1796700222`).
- **Second workload:** every tensor-parallel model: the 1.7B (T4) and Qwen4 on two cards.
- **Contract:** bit for bit (residency moves where an operand lives, not what is computed; the one-card gates already
  hold it). The `tp gather` inputs and the halves' sum stay in GDDR (the exchange reads them) until a later step.
- **Lever:** each card plans its own residency over its own capture; the plan is per card, but the exchange's source
  and destination entries are pinned out of the region, so both cards' plans may differ.
- **Predicted:** -4.0 to -5.5 ms on two cards (one card's 5.46 ms, less the routed products' extra entries that are
  already in GDDR on both).
- **Checked:** no failed-approaches row. The G0b row (joined products blocked by residency's barrier pruning) is
  unrelated: no op joins here.
- **Risk:** medium-high. A placement the mesh's exchange reads stale would be wrong, not slow: `silicon_tp_inkling`'s
  bit-for-bit BFP4 halves oracle is the gate.
- **Gates:** the standard set (section 5), and the 1.7B's `silicon_tp_*` gate.
- [x] **Result (2026-12-08): kept.** Two cards, performance contract, BFP8 experts, ABBA B1 85.318 (`1796742967`),
  A1 90.529 (`1796743356`), A2 90.460 (`1796743552`), B2 85.432 ms (`1796743800`): **-5.12 ms (-5.65%)**, bench-diff
  0.942 / 0.944, the same greedy tokens. The step's trace planned on both cards: entries 5.15M -> 4.51M words, its
  GDDR 174.7 -> 154.0 MB. One card (BFP4) 79.673 ms (`1796744298`), its digests the baseline's (`Step` `708081f2c5ea18ea`):
  untouched. `TT_RESIDENCY=0` on two cards (`1796744102`) 90.574 ms with the baseline's digests: the new code alone
  changes nothing. Build 98 -> 202 s on two cards (each trace a plan pass and a planned capture, and the chunk's
  refused plan a third capture): build time is not a target. What it took:
  - `Mesh::begin_trace_planning`, `begin_trace_planned`, `begin_trace_cached` and `TpEngine`'s overrides: each card
    plans its own capture; a card whose plan is refused captures plainly, and an error on one card releases the
    others.
  - **Agent-moved tensors stay in GDDR** (`residency::Tensor::agent`, `Reason::Agent`): an op with `OpDesc::agent`
    (the mesh's exchanges, `moved_by("E1")`) marks every tensor it declares, and every planner keeps those in GDDR;
    `Plan::check` refuses a plan that drops one (G0b's open "the plan must refuse agent-moved tensors"). Unit test
    `tensors_an_agent_moves_stay_in_gddr`.
  - The exchange's signal-only list notes `DATA.base` as its L1 top (`plan_of` refuses `l1_top == 0`).
  - TpEngine's gather reserve is allocated unlogged (`DramAlloc::unlogged`): grown inside a plan pass, it was logged as
    that capture's tensor, and the planned capture stopped at op 0 and timed out.
  - A planned capture that has stopped (`Session::plan_stopped`), or whose next op is not the exchange the plan holds
    (`Session::plan_takes_signal`, asked of both cards before any list is loaded), skips the exchange on both cards
    instead of loading lists one card never runs.
  - Gate `step292::a_planned_mesh_capture_keeps_what_the_exchanges_move_in_gddr` (ttsim, two cards): a plan pass, a
    planned capture and a cached one replay the host's product bit for bit; **negative control:** card 0's plan with
    its resident tensors at one offset replays wrong bits.
  - Gates: `silicon_tp_inkling` BFP4 halves bit for bit and BFP8 against HuggingFace (`1796744502`),
    `silicon_serve::inkling_serves_on_two_cards` (`1796749281`), the 1.7B's `silicon_tp_decode` (`1796750119`),
    `step278_inkling` 12/12 (`1796750635`), `step12_mnist` 8/8 (`1796754384`), conformance 2,975 passed, 50 expected
    failures, nothing unexpected. The context probe in the same run failed on the known exchange-list overflow at
    2,048 positions (roadmap, 615 entries, unchanged by C1).

### C2. The attention residual mix across units

- **Span:** 120 entries a step, each `matmul + mul_scalar + max_dim + chain + sum_dim + div + matmul` plus its padding
  fill on **one unit**: **8.70 ms** on one card, 9.31 ms on two (P1, P2). Each reads 300 KB (`S`, the stacked block
  outputs, F32, one tile row of 72 tiles) at 4.8 GB/s; 35% issuing, 40% starving, 12% computing (P5).
- **Second workload:** ~~Qwen4's hyper-connections' read (80 a token), the same `softmax(q Sᵀ) S` over a short
  stack.~~ Corrected 2026-12-09 (C2r): `qwen4/hyper.rs` mixes its streams with sigmoids and a mean, no softmax and no
  stacked product; it shares only the stacked row gather. A router's softmax over its experts is C2r's second workload.
- **Contract:** bit for bit. Only the second product, `P S` (`[1, n] x [n, 2304]`, `K = n`), is split, by its 72 output
  column tiles over units; each column's accumulation order is unchanged. The scores (`K = 2304` into one tile) stay on
  one unit, because splitting their `K` changes the sum's order (a contract lever, not this card). The padding fill is
  replaced by declaring the output's padding (`OpPadding`).
- **Lever:** `tt_kernels::attention::attention_rows` generalised to an unclamped softmax, fewer than 32 keys, and
  values 72 tiles wide dealt over several units, the scores computed once and multicast. Or, with less code, the
  composition's last product run as its own multi-unit op (one entry more, measured first in isolation).
- **Predicted:** the second product's half of the one unit's reads and its fill go: -3.0 to -5.5 ms on both
  configurations.
- **Checked:** no failed-approaches row for it. Flash-decode (parked "revisit") changes a sum's order; this card does
  not.
- **Risk:** medium: a new op or a generalised one, with `new-op-definition-of-done.md`'s gates.
- **Gates:** the op's own ttsim gate (an oracle from the composition on burn-flex, a negative control with a wrong
  column), card 0, then the standard set.
- [x] **Result (2026-12-08): to the backlog, not built.** The span was misread. In the profile (`1796754853`, one
  card; `1796757350`, two the same) a visit is three entries, not one: the one-unit entry (69-82 us, 312 KB read) is
  the scores `q Sᵀ` (`K` = 2304 into one tile) and the softmax with `P`'s own padding fill; **`P S` already runs on 72
  units** (its own entry, ~12 us, `matmul gather`), after a **refill of `S`'s padding on 64 units** (~25 us,
  `fill-pad list`, `Session::meet` before a product whose `K` is `S`'s ragged rows). The one-unit work is what the
  card keeps on one unit for the sum's order; only the refill is left. `S` is the stacked states' row gather
  (`tensor::gather_rows`), whose padding rows are left as the staging slot held them (`Pad::Undefined`), so each `P S`
  refills them: 120 a step, 93 alone (2.32 ms) and 27 inside other entries. **Upper bound measured** (one card, BFP4,
  performance contract, a temporary probe leaving every one-tile-row in-place refill undone, tokens validated):
  79.684 (`1796759720`) against 77.025 ms (`1796759542`), **-2.66 ms (-3.34%)**, more than `S`'s fills alone. The fix
  (each edge tile's slot zeroed by an `op::FILL` in the gather, the output declared `Pad::Zero`) pays the mover's
  per-datum fill (all 1,024 datums tested a tile) on the gather's critical path: predicted -2.0 to -2.5 ms (2.5-3.1% /
  2.3-2.9%), under the kill line. Backlog row below.
- **Full gate set after P0, C8 and C2' (2026-12-09, `5cdad5c`, owner's cadence):** step318 4/4 (card 0),
  step278_inkling 12/12, silicon_tp_inkling 2/2 (BFP4 halves bit for bit, BFP8 against HuggingFace),
  silicon_serve::inkling_serves_on_two_cards, step12_mnist 8/8, silicon_tp_qwen4's four layers, conformance 2,975 passed /
  50 expected / 0 unexpected. Measured together: **67.969 ms one card** (BFP4, `1796855561`), **73.086 ms two cards**
  (BFP8, `1796855732`), performance contract. The serve gate's long-context trace still refuses its residency plan on
  card 0 ("transfer side grows past a batch"), as in every serve run since `1796770050`: pre-existing, backlog.
- [x] **C2' kept (2026-12-09), on by default**, `TT_GATHER_PAD_ZERO` deleted (`tensor::set_gather_pad_zero` stays
  for step316). Performance contract, ABBA (on a base with P0, without C8):
  - one card, BFP4: 69.287 / 71.167 / 71.161 / 69.405 ms (`1796844350`-`1796844863`): **-1.82 ms (-2.55%)**;
  - two cards, BFP8: 74.426 / 76.302 / 76.311 / 74.330 ms (`1796845037`-`1796845923`): **-1.93 ms (-2.53%)**;
  - at the -2.0 to -2.5 ms prediction. `step316` is a ttsim gate (5 of 5); the full gate set runs now (third kept card).
  - **Landing fix (ttsim):** as built, the zero reads were made only where every source's padding was claimed zero, so
    along a ragged width the gather's layout followed its sources' claims. A step's state is claimed zero when its
    plan pass begins and not after the pass's own write-back, so the second run of the step laid the gather out with
    fewer reads, and the planned capture was refused ("op 0 is laid out unlike the plan pass's", surfacing as "the
    capture ran no device work"): C8's composed short convolution at 40 columns (`step318_short_conv`). Now the
    padding rows are zeroed by the shape alone (ragged rows, no hole, not packed), and only the claim follows the
    sources' column padding; `step316`'s `padding_rows_are_zeroed_whatever_the_sources_claim` holds it (and fails
    with the old condition). The models' gathers (2304 / hidden-wide, whole column tiles) laid out alike before
    too: their claims never depended on the sources.
- **Built (ttsim):** A ragged row gather
  (`Session::gather_rows`, every caller) zeroes its padding rows and declares its output `Pad::Zero`
  (`tensor::gather_pad_zero`, temporary knob `TT_GATHER_PAD_ZERO`, default on; gate setter
  `tensor::set_gather_pad_zero`). No `op::FILL` and no new entry: each edge tile's padding rows
  are two or three contiguous ranges (rows `n..16` of two faces and, for `n < 16`, the lower two
  faces whole), read as that many plain GDDR reads (at most 2 KB each) from the session's kept zero
  row (`Session::zero_row`, made outside a capture in progress so no replay writes it) into the
  slot the tile is built in, before its whole-tile write; with rows dealt (fewer tiles than
  units), one slot a unit takes the zeros and each edge tile's ranges are written into place. The
  claim is made only where the rest of the padding is zero too (no hole; the columns whole, or
  every source's padding zero). Mover, firmware and arithmetic untouched. Gate
  `step316_gather_pad_zero` (ttsim): seven ragged shapes over both paths, padding datums zero, `P S`,
  `S^T S` and a sum over rows bit for bit the old path and burn-flex, `P S` queues no refill (0
  transfer packets against 2-8); a toy residual mix traced over 3 and 5 states drops `S`'s
  `fill-pad list` (2 refills to 1: `P`'s own, the softmax's, stays; on ttsim's 12 units the old
  refill was merged into `P S`'s entry, so the entry count is 3 both ways); negative control (the
  zeros skipped, the claim kept, dirty slots) breaks `S^T S`. On ttsim `P S` itself is immune to
  dirt in `S`'s padding (`P`'s zero `K` padding hides it, infinities and NaNs included).
  Predicted on the card: most of the measured bound (-2.66 ms), the zero reads (~1k mover cycles an
  edge tile) instead of the refill's entry.

### C2r. The residual mixes' softmax as one op (C2's remainder, 2026-12-09)

Bounded from P1 (`1796856054`, one card, BFP4) and P2 (`1796856509`, two cards, BFP8), performance contract, and
P5's batch timeline (`1796701824`, `pipeline.tsv`). No card was touched for this card.

- **Span:** 120 entries a step (`matmul + mul_scalar + max_dim + sub_exp + sum_dim + div + fill-pad`), sums 8.797 ms
  (P1) and 8.782 ms (P2): span 73.3 us an entry (barrier 1.0, kernels 9.8, control 6.8, data 44.7, push 34.0,
  overlapping); 324 KB read (78 reads), 16 KB written.
- **Decomposition (an entry, P1; P2 the same per entry):**

  | Part | us an entry | ms a step | How |
  |---|--:|--:|---|
  | Unit imbalance | 0 | 0 | the entry runs on one unit: slowest = median (72.3 us), `skew.tsv` |
  | Release latency (barrier) | 1.0 | 0.12 | ops.tsv `barrier` |
  | Start (reserve to first issue) | 1.4 | 0.17 | P5 batch 0 |
  | The scores `q Sᵀ` (300 KB on one unit, issue-bound) | ~23 | ~2.8 | P5 batch 0, reserve 1.4 to T0 pop 24.7 us; `K` = 2304 into one tile, kept on one unit for the sum's order |
  | Five one-tile ops (`mul_scalar`, max, `SUB_EXP`, sum, `DIV`) | ~28 | ~3.4 | P5 batches 1-5, ~5.6 us apart; each a GDDR round trip (NC write, B read) and a kernel switch; arithmetic under 0.5 us each |
  | Tail: `P`'s padding refill, the write and drain | ~16 | ~1.9 | the refill alone ~10-12 us (an eager `fill-pad list`: 14.4 us span, 12.0 data, median of 1,061) |

  Control and data are not separate levers here: the entry is a serial chain of one-tile batches on one unit, so
  their time is the batches' round trips.
- **Lever (bit for bit, ADR 0005):** Burn's plain softmax over short rows as one op
  (`tt_kernels::tensor::softmax_short_rows`, `Session::softmax_short`): one job a tile row reads the row once and
  runs the four programs the separate ops run (the maximum, `SUB_EXP` by it, the sum, `DIV` by it) on L1 slots, as
  `row_statistic_apply` (E2') does; where the tile row has padding, the stock `MASK_WHERE` then takes `DIV`'s raw
  words where a kept `[rows, cols]` mask of `1.0` is non-zero and the mask's `+0.0` elsewhere, and the output claims
  `Pad::Zero`, so `P S` refills nothing. Four of the entry's batches and the refill become one batch with four or
  five kernel switches. **Bound: -1.5 to -2.6 ms (2.2-3.8% of 67.97 one card, 2.1-3.6%
  of 73.09 two cards)**, over the 0.7 ms stop line. Not taken: the scale folded in too (~0.67 ms more, its own
  card), the scores' `S` reads spread over units (~1.2-1.8 ms, high work), the scores split over `K` (a contract
  lever).
- **Second workload:** a router's softmax over its experts (rows of up to 256 columns, 8 tiles): step321's toy
  router over 256 experts traces 5 entries with the knob off and 2 with it on.
- [x] **Built (ttsim), knob off until the silicon ABBA.** `TT_SOFTMAX_SHORT=1` or `burn_tt::set_softmax_short`
  (`#[doc(hidden)]`). Eagerly `activation::softmax` routes a plain F32 softmax over rows of 2 to 256 columns there;
  on `Tt`'s fusion stream the pattern `fusion::chain::SOFTMAX` (`max_dim`, `sub`, `exp`, `sum_dim`, `div`, burn's
  default softmax) runs it, passing over one leading `mul_scalar` (attention's scale), whose block would otherwise
  run as operations with the softmax inside it. Where the row does not fit (or the matrix element-wise mode is on)
  the five operations run as before. The `Tt` mesh engine runs it as a row op. Gate `step321_softmax_short` (ttsim,
  7 tests): 18 shapes (decode rows of 2-32 columns of every special pattern, ragged tile rows, rows of up to 8 tiles)
  bit for bit the four separate ops over NaN-primed slots, every padding datum `+0.0`; `P S` and the product of two
  short softmaxes along `K` bit for bit with 0 transfer packets (1 and 3 with the refill); eager `TtBackend` bit for
  bit the knob off (5 one-op jobs) and within step32's burn-flex bound; the residual mix over 3 and 5 states and a
  router over 32 and 256 experts traced on `Tt` bit for bit `TtBackend` and the knob off, **the mix's entry 12 parts
  to 8, its refill gone**; on ttsim's two-card mesh (`TpEngine`) the replicated one op is the composition bit for
  bit; negative control (`tensor::probe_softmax_short_unzeroed`: the zeros skipped, the claim
  kept) leaves the padding non-zero and breaks the product. Neighbours step310, step311, step313,
  step315, step316, step318 pass.
- [x] **First ABBA refused at build (2026-12-10, run `1796861221`, one card, knob on; host-side, no fault):** the
  chunk capture beside the step trace filled unit NoC0(1, 2)'s program cache (245,600 of 245,760 bytes held, an
  `argmax row` list's 3,584 bytes left out). Cause: the first build zeroed the padding with an SFPU fragment whose
  rows and columns were immediates, so every `[rows, n]` (the step's and the chunk's queries over each block's
  states) compiled its own `DIV`-and-zero program (~2 KB each), and its element-wise kernels followed the separate
  ops' row-limited variants, each count of live rows its own unpack, pack and joined-list script. Measured on ttsim
  over 46 such shapes (step321's footprint check): **186,080 bytes in 141 programs on the unit against the
  composition's 71,104 in 72**, 104 KB of it the zeroing programs. **Fixed:** the shape is data, a kept mask
  (`Session::softmax_mask`, made outside a capture as the gathers' zero row is) read by the gather and applied by the
  stock `MASK_WHERE`; `SUB_EXP` and `DIV` run their whole-tile programs (the row-limited ones compute the live rows
  bit for bit the same). Now **66,672 bytes in 66 programs** on that unit (nothing on units 1-7, where the
  composition keeps 7,088 each); only the reductions' masked columns specialise a program, as the composition's do.
  Cost: one more tile read a job and, where the tile row has padding (every decode row), a fifth kernel; the
  element-wise kernels compute 32 rows where the composition computed the live ones.
- [x] **Kept (2026-12-10), on by default**, `TT_SOFTMAX_SHORT` deleted (`burn_tt::set_softmax_short` stays for the
  gates). Performance contract, ABBA, from `a6516e1` (the mask fix; the first build's ABBA `1796861221` was refused at
  capture, the program cache full):
  - one card, BFP4: 65.851 / 68.019 / 67.993 / 65.828 ms (`1796862542`-`1796863059`): **-2.17 ms (-3.19%)**;
  - two cards, BFP8: 70.808 / 72.987 / 73.062 / 71.215 ms (`1796863231`-`1796864094`): **-2.01 ms (-2.75%)**;
  - at the bound's middle (-1.5 to -2.6). Gates: step321 7/7 with it on by default (ttsim), step310/311/316/318;
    conformance with it on (2,975 passed / 50 expected / 0 unexpected); the next full gate set at the owner's cadence.

### C2s. The residual mixes' scores: `S` read a channel's run a request (2026-12-10)

- **Target:** the scores `q S^T` at the head of each residual mix's entry (120 a step, one unit each): `S` is the
  stacked states, `[n, 2304]` FP32 (`n` up to 31), 72 tiles, 299,520 bytes read as `op(B)` transposed by the
  unpacker, beside a packed `q`. The pipeline detail on two cards (P5 `1796763260`, 86 mixes on card 0, medians):
  the batch is granted at 1.72 us, **its reads issued by 20.46 us and landed 0.40 us later**, T0's pop at 24.87:
  **18.7 us of issue a mix**, 78 requests (72 of `S`) at ~0.24 us each, ~16 GB/s. P1's one-card entries
  (`1796856054`: 69-72 us, 324,480 bytes in 78 reads, `b_bytes` 299,520) are the same entry; C2r took ~18 us of its
  softmax, not the read, so the read is now ~18.7 of ~52 us.
- **Why so slow:** a packed-`A` product's `B` reads are a weight stream (`record::GATHER_STREAM`), two requests in
  flight (`dm::STREAM_CAP_DEFAULT`), a tile a request: each pays its own latency, the scoreboard's "~0.33 us an entry
  at any size or depth". Not GDDR, not the unit's link (16 KiB entries reach 25-45 GB/s a unit,
  `decode_unit_read_rate`, `1796009645`).
- **Lever (bit for bit, ADR 0005):** `S` is interleaved, so each of its 8 channels holds every 8th tile of the row in
  consecutive slots: the row is 8 runs of 9 tiles (37,440 bytes), which the gather can read in 24 requests of up to
  16 KiB as it reads a weight laid by column (`record::BSpan`), with no mover or firmware change: an interleaved
  tensor over `n` channels *is*, slot for slot, a tensor laid by column over a grid `n` wide. The runs land
  channel-major in L1, and the kernel names the same pairs in the same `K` order at the runs' slots (its pairs are
  explicit addresses), so the sum's order is unchanged. Neither spreading `S`'s reads over units nor a `K` split was
  needed: the floor is one unit's NoC rate, which several units' deliveries into the same L1 would share anyway.
- **Bound: -0.8 to -1.4 ms one card (1.2-2.2% of 65.84), about the same two cards.** 300 KB at the unit's 16 KiB
  rate (25-45 GB/s) is 6.7-12 us against 18.7 (two in flight, as the stream cap keeps it), -6.7 to -12 us a mix, 120
  mixes. Over the 0.7 ms stop line.
- **Second workload:** a tied head's `last @ table^T` (SmolLM2-1.7B, Qwen3.5-4B, Gemma 4) reads its BF16 table
  transposed a tile at a time, each output column `K` consecutive tiles, so the same runs over every unit; it already
  reads at 453-479 GB/s (scoreboard), so it gains a few percent of its read at most, and needs one record a column
  (a unit's gather of several columns is not one `BSpan`): not built. Any `A X^T` with `X` an activation of one tile
  row (attention over a short stack or cache row with a long `K`) takes it as built.
- [x] **Built (ttsim), knob off until the silicon ABBA.** `TT_CHANNEL_RUNS=1` or `tt_kernels::tensor::set_channel_runs`
  (`#[doc(hidden)]`). `tile_op::matmul`'s `Mma::b_runs`: with the knob on, a transposed `B` the unpacker transposes,
  beside a packed `A`, `K` whole in `Dst`, one output column, interleaved, its first tile on a channel boundary and its
  `K` a whole number of runs; the lowering (`tile_op::lower::channel_runs`) then names `B` as the same tiles laid by
  column (`REF_L1_BY_COLUMN`, the run's count, `n` columns) and refuses any gather the body's order does not fit.
  Elsewhere (a ragged or short `K`, whose `A` is not packed; a streamed `K`; `K` not whole runs) nothing changes. Gate
  `step322_channel_runs` (ttsim, 5 tests): `q S^T` over 1-32 states and `K` of 32 and 72 tiles, NaN, infinities,
  subnormals, signed zeros and extremes, bit for bit the knob off with its gathers read by runs, and four shapes
  read a tile as before; the residual mix over 3 and 5 states traced on `Tt` bit for bit `TtBackend` and the knob
  off, its scores by runs, the same entries; the scores eagerly bit for bit the knob off and within step68's derived
  TF32 bound of burn-flex (worst 0.028 of it); negative control (`tensor::probe_channel_runs_unpermuted`: runs read,
  pairs in `K` order): 31 of 31 scores wrong. **Programs:** over 2-32 states the same 6 programs on the unit, one of
  them 864 -> 1,088 bytes: the unpack steps both bases in runs of evenly spaced pairs (`matmul::even_runs`), a packed
  `A`'s runs a face's 16 rows, and `B`'s slots now wrap every 8 pairs, so 9 runs for 72 tiles against 5. A constant
  224 bytes, not a program a shape (the unit that refused C2r's first ABBA now holds ~4 KB less than before C2r).
- [x] **Kept (2026-12-10), on by default**, `TT_CHANNEL_RUNS` deleted (`tensor::set_channel_runs` stays for the
  gates). Performance contract, ABBA from `45e300b`:
  - one card, BFP4: 65.063 / 65.861 / 65.856 / 65.085 ms (`1796866783`-`1796867299`): **-0.78 ms (-1.19%)**;
  - two cards, BFP8: 70.178 / 70.839 / 70.898 / 70.100 ms (`1796867472`-`1796868330`): **-0.73 ms (-1.03%)**;
  - at the bound's low end (-0.8 to -1.4). Gates with it on by default: step322 5/5, step321, step310/311/316/318
    (ttsim), tt-kernels' 421 unit tests (job goldens unchanged).
- [x] **The full gate set with C2r and C2s (2026-12-10, `f3fa0c2`):** step278_inkling 12/12, silicon_tp_inkling 2/2,
  silicon_serve::inkling_serves_on_two_cards, step12_mnist 8/8, silicon_tp_qwen4's four layers bit for bit,
  conformance 2,975 / 50 expected / 0 unexpected. Combined, performance contract: **65.11 ms one card** (BFP4,
  `1796875628`), **70.04 ms two** (BFP8, `1796875798`), from 79.69 / 90.58 (-18.3% / -22.7%).
  Profiles after them (performance contract, `TT_GEN_SAMPLES=12`; the profile image compiles split barriers out):
  P1 `1796876120`, one card: 3,045 entries, 73.22 ms of spans, barrier 14.27 + control 7.47 = **29.7%**; lone
  products 420 / 11.81 ms, norms 545 / 9.35, routed 96 / 8.26, router 48 / 3.17. P2 `1796876578`, two cards: 3,141
  entries, 78.35 ms, barrier 14.21 + control 7.72 = **28.0%**; routed 168 / 13.12, lone products 420 / 11.84, norms
  545 / 9.36, router 48 / 3.89. The residual mixes no longer form their own class (C2r's one op). Next: C2u (the
  router, -0.7 to -1.0 ms); nothing else predicts 1%.

**The stop rule fired (2026-12-10, after C2u).** Barrier and control are 29.7% (one card) / 28.0% (two) of the
profile's spans, inside the coupled-valley band, and no remaining card predicts the 1% kill line (0.64 ms of 64.11):
C2t stopped at 0.62 ms with its batch free, the router's top-k and id remap is at most ~0.5 ms, and the latest
ranking's other cards are kept (C2r, C2s, C2u) or killed (C7). The greedy loop ends at **64.11 ms one card (BFP4)** and
**69.29 ms two (BFP8)**, performance contract, from 79.69 / 90.58 (-19.6% / -23.5%). Next: the vertical slice (section
4: one MoE visit as a joined op via G0b `OpDesc::join`, proven on one layer through L0-L3), started with the owner.

### C3. A chunk's rows through the MoE together (prefill)

- **Span:** a two-card chunk of 8 tokens, 405 ms on the card (P3), 10,896 entries against a step's 3,740.
  `moe::routed_experts` (`moe.rs:307`) takes a chunk's rows one at a time: 8 routers, 8 x 3 routed products and 8
  exchanges a visit. Hence 384 exchanges a chunk (30,720 of the list's 49,152 bytes; 16 rows need 61,440), and plain chunk
  captures of 1.5-2.5 GB that end the context at 2,048 (section 1.5).
- **Second workload:** Qwen4's prefill (the same `routed_experts`, the same exchange list) and every MoE model's
  batched decode.
- **Contract:** bit for bit. Each (row, expert) product keeps its own accumulation; the rows share one op's launch and
  one read of each chosen expert's block. Each row's halves cross once a visit, as one exchange of `[c, 2304]`.
- **Lever:** the routed product takes `[c, k]` ids and reads each distinct expert once for the rows that chose it
  (`matmul_routed` over a chunk); the halves' exchange carries the chunk's rows at once. The 192 state resets a chunk
  (18.9 ms, section 1.5) become one `select` a state on a prompt's first chunk only (`fresh` is per chunk), a sub-card
  measured alone.
- **First step:** a whole-chunk class table (a `--profile` chunk run with enough replays, about 800, to stamp
  10,896 entries). The prediction below is derived from the entry counts, not measured by class.
- **Predicted:** a chunk -100 to -200 ms (25-50%), prefill ~16 -> 21-32 tokens/s. Chunks of 16 rows then fit the list
  (48 exchanges a chunk), and smaller chunk traces lift the 4,096 ceiling. Decode is unchanged (one row).
- **Checked:** the roadmap's "exchange list over several loaded lists" (L661) is the other way to chunk 16; this
  card removes the cause. No failed-approaches row.
- **Risk:** medium-high: a routed product of several rows is a new shape for `matmul_routed`.
- **Gates:** `step280` (routed against dense, ttsim then card 0) with several rows; `silicon_tp_inkling`'s context
  probe (`TT_INKLING_CHUNKS=8,16`, `TT_INKLING_MAX_LEN=4096`); `silicon_serve::inkling_serves_on_two_cards`; the
  standard set.
- [x] **First step (2026-12-08): the whole chunk by class** (`1796760175`, two cards, BFP8, performance contract,
  `--profile`, `TT_GEN_PREFILLS=120`: 846 chunk replays, all 10,895 entries stamped). `Chunk { c: 8, len: 64 }` 405.2 ms
  a replay on the card, 407.1 ms of spans; barrier 9.0%, control 8.4%, kernels' wait 6.9%, **data 63.5%**; **44.5 GB
  read** a chunk (a step 8.1). The routed products: 2,400 entries, **120.6 ms** (barrier 7.6, control 12.0, kernels 4.1,
  **data 88.3**), **31.7 GB**; their `gate`/`up` entries 27.1 MB each (a row's 8 blocks) at 286 GB/s in span: the
  chunk's MoE is bound by bytes, not entries. About half of each card's routed bytes are its zero block (a row's ids
  on the other card each read this card's zero block): ~16 GB a chunk, ~2 GB a step (C7). Other large kinds: `native
  repack` reshapes 432 entries 33.1 ms, row-gathered product pairs 240 / 32.1 ms, the state resets' chains, the
  exchanges 384 / 2.6 ms.
  **What it changes.** "Each distinct expert read once for the rows that chose it" cannot be a trace's static list (the
  ids are chosen on the card each replay; how many distinct experts there are varies). **The dense form instead**
  (every expert of a card's half read once a visit, as many bytes as the 8 rows' routed reads on two cards, by streamed
  products in 3 ops a visit instead of 24) was measured where it is only a switch: one card, BFP4, a temporary probe,
  prefill of 56 tokens **3,473.5 ms against 2,412.7 routed (+44%)** (`1796761812` against `1796762069`; decode 79.68 /
  79.71, unchanged), its extra 13.7 GB at ~90 GB/s: not faster per byte than the routed reads, so on two cards (equal
  bytes) at best even, and it needs the tensor-parallel engine to take a dealt matrix in a plain product. Dropped.
  **What is left** is one routed op over the chunk's rows (each row its own ids row, its output row placed by the
  `SCATTER` record's row offset): the routed entries' overhead (23.7 ms) mostly, 336 of 384 exchanges (~2.3 ms) and
  the per-row cats and packs (~5 ms). **Predicted now: a chunk -20 to -27 ms (5-7%)**, from 25-50%; chunks of 16 then
  fit the exchange list. Above the kill line: still the top card, at a smaller gain.
- [x] **Built, ttsim only (2026-12-08, worktree branch off `inkling-loop`; silicon ABBA pending).** One routed op over
  a chunk's rows: `Session::matmul_routed` takes an `A` of 2..=32 rows (`tensor::matmul_routed_rows`), row `i` of the
  `[t, N]` result row `i` of `A` against ids row `row + i`, **by the jobs the one-row product of that row makes** (the
  same tile op, schedule, `K` chains, fidelity: bit for bit `t` one-row products, ADR 0005). The rows' jobs follow one
  another round-robin over the same units the one-row product takes (each row's jobs continue a unit's halves); each
  row's `A` is its own packed row of one `tensor::pack_rows` op; each row's `SCATTER`s become two face-row `WRITE`s a
  tile (row 0 of its output slots into row `i`'s face rows), so rows sharing an output tile never write each other's
  rows; rows `t..32` stay undefined. **Found on ttsim:** a streamed product holds its row's `A` in one slot a job
  (`GATHER_A_RESIDENT`), which the next job on the unit overwrites while the job before still reads it (the run's
  slot-reuse waits cover the halves only): harmless in a one-row product (the same bytes), a wrong earlier row here;
  so a unit's next job from another row starts a new run of blocks (an empty list step), whose reader waits for the
  last run's kernels. burn-tt: `burn_tt::matmul_routed` takes `[t, K]` with ids rows `row..row + t` (fusion custom op,
  server, `TpEngine`: on two cards `down`'s `[t, N]` halves cross as **one** exchange, at most 16 rows,
  `burn_tt::routed_rows_max`). tt-models: `moe::routed_experts` takes up to `routed_rows_max` rows at once (Qwen4's
  prefill and any batched decode take the same path); decode (one row) is the same ops, and **one-row traces' digests
  are unchanged** (ttsim, `TT_PROBE_TRACE_DIGEST=1`, a decode-shaped routed layer's plan pass and planned capture,
  against `a437d81`). **Temporary A/B knob `TT_ROUTED_ROWS=0`**: a token at a time, as before (to delete with the
  ABBA's verdict). Gates (ttsim): `step280` (several rows against each row alone and the dense oracle, 2/5/8/20 rows,
  FP32/BF16/BFP8, short and streamed `K`, shared experts and the zero block; mirrored rows caught; a planned trace
  replaying new ids), `step302` (five tokens on two chips: one exchange against five, bit for bit each alone and the
  one-card oracle; the model's MoE layer at once against a token at a time, one card and two). **ttsim traces of the
  toy MoE layer, 5 tokens:** one card 18 ops / 565 entries against 72 / 944; two cards (card 0) 12 ops / 403 entries
  against 47 / 590; routed products 3 a visit on two cards against 15. **Expected on Inkling's chunk (8 rows, two
  cards):** per visit and card 6 routed-product entries (3 packs, 3 products) against 48, 1 exchange against 8 (384 ->
  48 a chunk), no per-row narrows/cats. Not yet: the profiled ABBA (`TT_ROUTED_ROWS=0` against default),
  `silicon_tp_inkling`'s context probe at chunks of 16. **Found beside it (pre-existing, `a437d81` too):** a one-row
  routed product whose `K` streams (ttsim: `[1, 1024]` against BFP8 `gate`) is refused in a planned capture ("op 1 is
  laid out unlike the plan pass's"); whether several rows or Inkling's shapes meet it, and why, is not examined here.
- [x] **Kept (2026-12-08, release silicon, performance contract, `TT_GEN_PREFILLS=10`, block choices pinned,
  `TT_PROBE_TRACE_DIGEST=1`).** ABBA, one binary, `TT_ROUTED_ROWS` the switch:
  - **Two cards, BFP8:** prefill of 56 tokens (seven chunks of 8) **2,338.3 / 2,337.7 ms** against 2,665.4 / 2,665.6
    a row at a time (`1796765301`, `1796766265` against `1796765608`, `1796765936`): **-327.5 ms (-12.3%), ~-47 ms a
    chunk**, twice the prediction. Decode 85.49 / 85.30 against 85.39 / 85.47: unchanged.
  - **One card, BFP4:** prefill **2,122.9 / 2,123.2 ms** against 2,412.7 / 2,412.9 (`1796766659`, `1796767247`
    against `1796766849`, `1796767048`): **-289.7 ms (-12.0%)**. Decode 79.680 / 79.686 against 79.654 / 79.716.
  - The same tokens in all eight runs. Decode's `Step` traces: the same ops and entries (two cards 7,102 / 4,508,738;
    one card 6,718 / 4,406,642), but their digests differ between arms, stable within each: the digest covers each
    program's store address, and the chunk's eager warm-up runs before the `Step` capture, so it loads the
    several-row programs first. The ttsim digests of a one-row routed layer, with nothing before it, are equal.
  - Knob deleted on landing; `step302`'s comparison now runs the layer on each token alone.
  - Gates: `silicon_tp_inkling` 4/4 (BFP4 halves oracle bit for bit, BFP8 against HuggingFace),
    `silicon_serve::inkling_serves_on_two_cards`, `step12_mnist` 8/8, conformance 3,025 run (0 unexpected), `step280`
    and `step302` on ttsim. `step278_inkling` 4/4 after its timeouts were fixed (`decode_timed` and `the_model_traced_on_fusion_agrees_with_transformers`
    had run at the default 120 s without `--include-ignored`; given 600 and 1,200 s in xtask's `LONG`: 183.1 s, 709.6 s,
    `1796774961`, `1796775484` and its rerun).
  - A prefill chunk on two cards: ~381 -> ~334 ms host-timed. Those chunks replay a plain trace, not a planned one,
    in both arms (backlog row "The prefill's planned capture refused").

### C4. Lone element-wise entries folded into their neighbours

- **Span:** 287 lone `float_mul` entries (3.47 ms), 104 `float_add` (0.96), 48 `mul + mul` (0.78), 48 casts (0.55):
  **5.76 ms** of entries with nothing else in them (P1). Freeing those labels everywhere bounds the card at -10.6 ms
  (A2).
- **Second workload:** every model: the same lone multiplies follow products in Qwen3.5-4B and Qwen4.
- **Contract:** bit for bit. An element-wise op becomes a product's or a norm's epilogue in the same F32 dest,
  rounded once where its consumer needs it.
- **Lever:** the L2 graph (G0) finding a lone op's producer below burn-fusion, not a burn-fusion fuser held open (the
  G2.2 lead, deleted).
- **Predicted:** -2.5 to -4.0 ms (half to 70% of the 5.76 ms).
- **Checked:** the G2.2 lead's row (-7.3 ms, deleted 2026-11-30); its retry condition is "the graph is found below
  burn-fusion (the L2 graph, G0)", which this card is. If only a fuser change is possible, this card is that row's
  retry and is killed by it.
- **Risk:** medium.
- **Gates:** conformance (burn-tt routing), `step12_mnist`, the standard set.
- **Analysis (2026-12-08, P1 `1796754853`, before code):** the 487 lone entries (5.75 ms) are mostly a MoE visit's
  glue, 48 a step each. One visit on one card (entries 42-56): the MoE norm (`rms_norm`, 16 us) then its `γ` multiply
  run as a **block copy** (21.7 us, 1.0 ms a step); the router's F32 scores (`x·W` element-wise, then the column sum in
  Flex's order: deliberate); and **between the routed `up` and `down` five entries, 77.6 us a visit, 3.7 ms a step**:
  the activation chain (23.6), `mul + mul` with two native repacks (15.7), a lone `mul` (13.1), a reshape's native
  repack (16.2) and `down`'s packed row (9.0) -- the activation, then `act.reshape([t, k, ff]) * w.reshape([t, k, 1])`
  (each expert block's tiles scaled by its weight: `ff` = 36 tiles, so every tile has one scalar) and the reshape back.
  A narrower, generic lever than the L2 epilogue: the weight scale as a chain operand (a scalar a tile, chosen by the
  tile's block), so activation, scale and `down`'s `A` are one chain op writing the packed row: ~-2.7 ms (3.4%) one
  card, more on two. `moe::routed_experts` serves Qwen4 the same. Built after C3, which changes the same function.
- [x] **Built, ttsim only (2026-12-08, worktree branch off `inkling-loop`; silicon ABBA pending).** The MoE glue
  between routed `up` and `down` as one element-wise op. **Why the five entries existed** (a toy trace, ttsim): the
  dag fuser closed at the `reshape` (the chain the activation alone); `act.reshape([t, k, ff]) * w.reshape([t, k, 1])`
  ran natively, both operands strided views of other stored matrices (`[t, k ff]` and `[t, k]` stored as `[t k, ff]`
  and `[t k, 1]`), so each was materialized by a native repack (`mul + mul`), then a column-broadcast SFPU product (the
  lone `mul`); the reshape back to `[t, k ff]` is no view of `[t k, ff]` (the reshape's repack); and
  `Session::matmul_routed` always packed its `A` (`down`'s packed row). **The lever, generic** (any graph that splits
  its last dimension into blocks and scales each block by an outside value: every MoE's weighted experts, Qwen4's
  the same function): (1) `burn_tt::fusion::dag` takes a reshape that splits the graph's last dimension (`[.., c]` to
  `[.., k, w]`), or joins it back, as an alias, and an operand `[.., k]` reshaped to `[.., k, 1]` as a **column-block
  operand** of an add, sub or mul on the split view (relative shapes; `k w = c`, `w` whole tiles, are checked at
  execution, which otherwise runs each link as the ops it stands for: the old path); (2) at execution the operand is
  **spread** on the card (`tensor::spread_cols`: `[rows, k]` to `k` tiles a tile row, each row's value in every column
  of its block's tile: B mover `COPY_WORDS` with a zero source stride, no firmware change), and the chain runs with it
  as its last operand read by `tile_op::Dim::Blocks { by }` (item `(i, j)` reads the operand's tile row
  `i (ct/by) + j/by`: the existing `READ_RUN_COL_AS_IT_LIES` record, its column count `by`) --
  `Session::eltwise3_spread`: the same SFPU program over a same-shaped operand, so **bit for bit** the separate ops
  (act first, then `* w`, ADR 0005); (3) the chain's one-row result writes its packed twin (`Session::new_twin`, `k ff`
  >= 32 tiles), which `matmul_routed` now reads instead of packing `A` (any one-row F32/BF16 `A` with a twin). In a
  trace the spread (it reads only the router's `w`) rides in `up`'s entry. **Temporary A/B knob
  `TT_COLUMN_BLOCKS=0`**: the old ops (to delete with the ABBA's verdict). **Toy traces (ttsim, MoE layer, 8 experts,
  top 2):** 1 token 8 entries -> 5 (`ff` 64 and 512); 5 tokens 9 -> 6 (`ff` 64), 8 -> 6 (`ff` 512); `down`'s packed
  row gone at one row with `k ff` = 32 tiles (3 packed rows -> 2); two chips (experts dealt, card 0's trace) 1 token
  10 -> 7, 5 tokens 12 -> 9, no repack. The glue's entries at decode: `tt_chain` (now act and scale) alone, the spread inside
  `up`'s entry, no product, reshape or packed row. **Expected on silicon:** the 54 us a visit of the four removed
  entries (2.6 ms a step) less the chain's third operand and the spread's cost inside `up`'s entry: ~-2 to -2.5 ms
  (2.5-3.1%), **near the 3% kill line**. Gates (ttsim): `step308_moe_glue_chain` (the op against the specification
  model over the host-spread operand at 1/5/32/40 rows, blocks of 1-4 tiles, `MUL` and `MUL_ADD`, special values; the
  layer on `Tt` eagerly and traced against `TtBackend` bit for bit, 1 and 5 tokens, `ff` 64 and 512, and against
  `TT_COLUMN_BLOCKS=0`; two chips against one card's `TtBackend`; the spread one block off caught, a bad block width
  refused by name).
- [x] **First silicon ABBA (2026-12-08, one card, BFP4): +1.20 ms (+1.5%), a regression** -- on 80.952 / 80.871 ms,
  off 79.695 / 79.723 (`1796775580`-`1796776145`). The profile (`1796780216` against `1796754853`): the glue worked
  (3,691 -> 3,394 entries; 96 packed rows -0.74 ms, 143 lone `mul`s -1.49, the repacks gone; the spread inside
  `up`'s entry 4.94 ms where its gathers alone were 5.06), but taking **every** split reshape as an alias broke the
  QK L2 clips (`tt_l2_clip` 2 x 48 entries lost, ~+4 ms net of new `float_sum_dim`, `greater`, `mask_fill`
  entries). **Why:** a query's `p * scale` (one link, no ready graph) then `.reshape([1, t, heads, hd])`: the dag
  fuser, open past the split, either took the clip's square into its own graph or, closing one op later with no
  fuser ready, made burn-fusion run the explored ops (the square included) as themselves -- the L2 clip fuser,
  which begins at the square, never saw it. failed-approaches G2.2's pattern.
- [x] **Fixed, ttsim only (2026-12-09).** A split is taken only (1) when the dag's graph
  before it is already a ready (paying) optimization, so the block still ends on the same ready graph if nothing
  follows, and (2) when the next operations read the split as column blocks (the operand's `[.., k, 1]` reshape, then
  a link reading it; drops allowed); until then the graph is not recorded as the fuser's best, so a split with no
  column block ends the block exactly where it ended before. Gate `step308::other_graphs_fuse_as_without_column_blocks`:
  Inkling's query and key L2 clips (`p * scale` then split; split alone), a Llama/Qwen attention's heads split with a
  per-head RMS norm and RoPE, and a softcap (a ready graph) then split and clipped trace the same entries (label and
  lists) and bits with `TT_COLUMN_BLOCKS` on as off, 1 and 5 tokens; it failed on the first version with the
  profile's very entries (`float_sum_dim + ... + tt_chain + float_greater_elem + float_mask_fill`). The MoE glue's toy
  counts are unchanged. **Limitation:** Qwen4's glue (`silu(g) * u`, one recognised pattern link: not a ready graph by
  itself) is not taken; widening `DagFuser::paying` to a lone pattern link would change how the dag competes with the
  SiLU chain fuser (the same risk), so it is a follow-up. Not yet: the re-ABBA on one card BFP4 (expected ~-2.6 ms)
  and two cards BFP8 (`TT_TOPOLOGY=tp:0,1 TT_INKLING_EXPERTS=bfp8`), `TT_COLUMN_BLOCKS=0` against default.
- [x] **Kept (2026-12-09)**, the knob deleted (`tensor::set_column_blocks` stays for step308's comparisons).
  Performance contract, ABBA:
  - one card, BFP4: 77.186 / 79.746 / 79.704 / 77.192 ms (`1796788735`-`1796789261`): **-2.54 ms (-3.18%)**;
  - two cards, BFP8: 82.355 / 85.333 / 85.333 / 82.396 ms (`1796799166`-`1796800045`): **-2.96 ms (-3.46%)**;
  - SmolLM2-1.7B, card 0: 7.664 / 8.067 / 8.546 against 7.633 / 8.046 / 8.536 ms at 32 / 128 / 256 prompts (+0.41%,
    +0.26%, +0.12%; `1796800331`-`1796802105`), inside 0.5% and within its own runs' spread;
  - Qwen3.5-4B, card 0: 32.83 against 32.79 ms (+0.11%), 1,082 entries either way (`1796802652`-`1796803288`).
  Each measured on its own branch (C3 base, before C6 and the slice).

- [x] **First silicon verdict (2026-12-09): a regression, diagnosed.** Built on ttsim by a parallel agent (branch
  `worktree-agent-a6166c91f707d6a32`: column-block operands, a spread operand read by the chain, a routed product reading
  its `A`'s packed twin; gate `step308_moe_glue_chain`; knob `TT_COLUMN_BLOCKS`). One card, BFP4, performance contract:
  **80.952 / 80.871 ms on against 79.695 / 79.723 off (+1.20 ms, +1.5%)**, `1796775580`-`1796776145`. Profiled on
  (`1796780216`) against P1: entries **3,691 -> 3,394**, the MoE glue as designed (`up` + spread + chain 4.94 ms where
  the routed gathers were 5.06; 96 packed rows, 143 lone muls and the repacks gone), but the split-reshape alias also
  took the QK L2 clip from its fuser (new `float_sum_dim` / chain / mask entries +7.3 ms against the fused clips' 3.3):
  ~+4 ms, failed-approaches G2.2's pattern. Fix in progress: the alias only where a column-block operand uses it.
  Predicted after it: ~-2.6 ms one card.

### C5. Long-context attention as one op

- **Span:** at 1,024 positions a step takes the 2,048-position trace, whose attention runs as its composition (+601
  entries, **+24.2 ms** a replay: 120.4 against 96.2, PF1). Served: 113.9 against 90.9 ms.
- **Second workload:** every model past ~670 positions at head_dim 128 (Qwen3.5-4B's full layers, the 1.7B).
- **Contract:** bit-equivalent to the composition only if the softmax's max, its sum of exponentials and `P V` keep
  the composition's tile order: a head's keys streamed through L1 in three passes (max, sum, product) in the order the
  composition reduces them. The specification model proves the order before any silicon run; if it cannot, this is
  flash-decode, a contract lever.
- **Predicted:** -10 to -18 ms at 1,024 positions (9-16% of 113.9); 0 at 64 positions.
- **Checked:** flash-decode's row ("revisit" under the performance contract at 8K+): this card is not that lever unless
  the order proof fails. `long-context.md` owns the design.
- **Risk:** high (three passes read the keys three times; the composition reads them about as often).
- **Gates:** `silicon_probe_attention_rows`, step273 at 2,048 positions, the context probe.

### C6. The KV write as one op

- **Span:** 96 entries a step, `BF16 bit repack + resident row scatter` with their casts and norm: ~94 us a visit,
  **4.5 ms** a step (P1).
- **Second workload:** every model with a BF16 cache.
- **Contract:** bit for bit (the same cast, written in place).
- **Lever:** K and V cast and scattered into their rows by one op a visit.
- **Predicted:** -2.0 to -3.0 ms (2.5-3.8%), at the kill line; it lands only if it measures 3% or more.
- **Risk:** low-medium. **Gates:** step273, the standard set.
- [x] **Result (2026-12-08): killed, under the (then 3%) kill line.** Built on ttsim by a parallel agent (`step308`,
  now `step309`, bit for bit, negative controls; branch `worktree-agent-aa6558d64bdc65705`, not merged): the two
  repacks a visit written away by one segment scatter each. One card, BFP4, ABBA 77.771 / 79.736 / 79.748 / 77.767 ms (`1796762440`-`1796762984`):
  **-1.97 ms (-2.47%)**; two cards not run (the class is the same, ~2.3% of 85.4). failed-approaches row.
- [x] **What was built (2026-12-08, worktree branch off `inkling-loop` at `56ba619`).** What the span is: a
  visit's `k` and `v` leave their norms (`l2_clip`, `unit`) a head a stored row (`[kv_heads, head_dim]`), and
  `FixedWrite::write` reshaped each, cast, to the cache's `[1, kv_heads head_dim]` row: a `BF16 bit repack` (32 jobs,
  one an output tile, halfword copies) before each row scatter, 30.5 us an entry (P1 entries 22 and 24), K and V each.
  The lever as built: the write names the cache's rows as a `[positions, kv_heads, head_dim]` view
  (`tt_models::kv_cache`), so the cast keys or values go as they lie, and burn-tt writes a one-row write from values
  stored `[g, S]` (`g` 2-32 rows, `S` whole tiles) into a cache the capture writes in place by **one segment scatter**
  (`Session::scatter_row_segments_into`, `tt_kernels::index::scatter_row_segments_jobs`): each job reads its tile
  columns of the values whole with the index, B copies the index into the first `g` words of its slot
  (`COPY_WORDS`), and NC writes segment `k` by its own `SCATTER_ROWS` record (count `k + 1`, range `k`), the existing
  record and firmware unchanged. No repack; the same bytes in the same addresses (bit for bit, no rounding involved:
  the casts are as before). Several rows (a chunk, a batch), an eager write's copy and values already one row (a
  projection's) take the row scatter as before. Gate `step309_kv_write_segments` (ttsim): BF16 and F32, 8x128,
  4x64 and 3x32 heads, 64 and 40 positions (ragged), five positions carried over replays, bit for bit against the
  host's write and against the repack path, residency-planned capture taken, two repack entries a write gone (the
  segment scatter joined the op before it, no barrier); negative controls in the gate (the next position, heads
  reversed) and host-only in `tt_kernels::index::tests` (all counts: only the last segment lands; no index copies:
  `DOMAIN`). **A/B knob `TT_KV_WRITE_FUSED=0`** (the repack and row scatter; its traces are the baseline's), deleted
  with the verdict. Re-predicted: the two repack-plus-scatter entries a visit (61 us) become two segment scatters of 4
  jobs (hd 128: four tile columns, 16 face-row writes each), ~5-10 us each if they keep entries of their own, less if
  they join the casts' entries: **-1.9 to -2.6 ms (2.4-3.3%)** one card, at the kill line. Second workloads: Qwen3.5's
  keys (`k_norm` then RoPE, `[kv_heads, head_dim]`) take it; the 1.7B's keys and values (projection rows) do not,
  unchanged.
- [x] **Kept (2026-12-09), under the 1% line, rebased onto C3** (`step309_kv_write_segments`; the knob deleted, a hidden
  `burn_tt::set_kv_write_fused` left for the gate's comparison). Performance contract, ABBA:
  - two cards, BFP8: 83.403 / 85.385 / 85.435 / 83.475 ms (`1796777631`-`1796778529`): **-1.97 ms (-2.31%)**;
  - one card, BFP4 (before the rebase): **-1.97 ms (-2.47%)** (`1796762440`-`1796762984`);
  - Qwen3.5-4B, card 0: 32.67 against 32.81 ms a decode step (-0.43%), 1,074 against 1,082 entries
    (`1796786130`-`1796786792`);
  - SmolLM2-1.7B, card 0: 7.643 / 8.036 / 8.506 against 7.625 / 8.048 / 8.529 ms at 32 / 128 / 256 prompts (+0.24%,
    -0.15%, -0.26%; `1796781174`-`1796784987`), inside 0.5%.
  - Gates on the combined tree (C6 and the slice's first proof, 2026-12-09, card 0 and both cards): `step309`, `step310`,
    `step280`, `step283` (`TT_PROBE_L2_GRAPH=1`), `step278_inkling` (5 of 6; the BFP8 eager test timed out at the 120 s
    default, given 1,500 s and run again), `silicon_tp_inkling`, `silicon_serve::inkling_serves_on_two_cards`,
    `step12_mnist`, `silicon_tp_qwen4` (four layers bit for bit; the whole model top-1 94.53%, PCC 0.993, decode
    75.98 ms against 82.02 on 2026-12-08), conformance (2,975 passed, 50 expected, 0 unexpected).

### C7. Zero blocks skipped by the compute roles (two cards)

- [x] **Killed 2026-12-09.** Rebuilt as an index window with datums-only zeros (branch `c7-zero-blocks`, `6ad6fc8`,
  never merged; gate `step320` on ttsim; `step280` 6/6 on card 0): bit for bit, but two cards BFP8, performance
  contract, ABBA 73.144 / 73.461 / 73.460 / 73.146 ms (`1796857471`-`1796858336`): **-0.32 ms (-0.43%)**. The multi-slot
  fill's BFP8 corruption was ours: the zero tiles' 16-byte headers and 48-byte pads are never written and hold stale
  GDDR on silicon (ttsim starts zeroed); read whole, they landed as datums (silicon-operating-notes, "GDDR keeps stale
  bytes"; ttsim-divergence row 108). A second bug found on the way: the barrier analysis sampled an indexed gather from
  id 0, outside card 1's window, so its joined routed ops were refused at capture (fixed on the branch; moot with it).
  With the skip on, `silicon_tp_inkling` passed on cards 0 and 1 (BFP4 halves bit for bit, BFP8 against HuggingFace):
  the datums-only window is correct on silicon, only not faster.

- **Span:** the routed products on two cards: **16.22 ms**, 4.33 GB read, against one card's 9.28 ms (P2). Every card
  reads 8 blocks a visit, the ids it does not hold reading zero blocks (3.25 GB where 1.62 GB are needed).
- **Second workload:** Qwen4 on two cards (T5's layout).
- **Contract:** bit for bit (a zero block's product is zero; skipping it must leave the dest's accumulation order
  unchanged for the blocks that remain).
- **First step:** P5 on two cards. The index window's retry conditions are "the routed products become read-bound" (met
  on one card's BFP4, 65% starving, P5; unmeasured on two cards' BFP8) and "the compute roles can skip a block".
  Before any code, find the multi-slot fill's BFP8 corruption.
- **Predicted:** -3 to -5 ms on two cards if P5 shows them read-starved; nothing if not.
- **Checked:** the index window's row (+1.8 ms, deleted 2026-12-01).
- **Risk:** high. **Gates:** `silicon_tp_inkling` (BFP4 halves oracle, BFP8 against HuggingFace), the mover's read
  gates if `mover.rs` changes, the standard set.
- [x] **First step, P5 on two cards (2026-12-08, `1796763260`, BFP8, performance contract, after C1):** the routed
  products are **read-starved on two cards**: `gate`/`up` entries' slowest unit 49.6 us, **73% issuing, 76% starving,
  12% kernel** (one card's BFP4: 33.7 us, 56% / 65% / 17%); the routed `down` with its row cat 88.3 us, 57% / 61% /
  19%. The index window's first retry condition ("the routed products become read-bound") is met on two cards. About
  half of each card's routed bytes are its zero block (C3's whole-chunk profile: ~16 of 31.7 GB a chunk; ~2 of 4.3 GB a
  step). Prediction kept: -3 to -5 ms a step on two cards, and a share of each chunk's 120.6 ms of routed products.
  Still open before code: the multi-slot fill's BFP8 corruption (the deleted window's, `335b064`/`9819c83`), and
  whether a zero block's skip can keep each dest's order (a zero block's product adds signed zeros).

### P0. Per-entry barrier and control

- **Span (Phase 1, profile `1796827025`, one card, BFP4 experts, performance contract):**
  79.02 ms of spans over 2,979 entries: **barrier 14.19 ms**, control 7.95 ms (of it `cb` 6.65 ms, mostly the data's
  credit waits; `launch` 1.30), and the phases outside it: `read_ahead` 4.36, `writer` 4.63, `fetch` 1.12, `patch` 1.05,
  `pair_start` 0.71 ms. The barrier splits (from `skew.tsv`, each unit's work and wait per entry) into **imbalance**
  (the slowest unit's work over the median unit's: 9.16 ms, op-specific: the two-unit `[64, 4608]` products' 3.09 ms
  of barrier, the relative-bias rows, the residual mixes = C2) and the **release latency** (each entry's smallest wait:
  median 1.42 us, p10 0.97, p90 1.70; ~4.2 ms a step at the median, 6.09 ms summed with the tails): ~0.98 us when unit
  0 arrives last, ~1.5 us for entries on more than eight units.
- **Mechanisms, ranked by bound (ms a step, one card; two cards per chip in brackets):**
  1. **Split-phase barrier** (the next entry's control before its first data -- the pair start, the reader chunk's
     fetch and patch, the roles' pokes and launch -- run under the release latency): its control is 2.28 ms a step,
     **capped by each entry's release latency 1.99 ms (2.5%)** [1.98 / 2.00 ms]. The stamps inflate the phases they
     time, so expect ~1.2-1.6 ms. Generic (every traced multi-unit workload: Qwen4's four layers on two cards and the
     1.7B's decode as second workloads), bit for bit by construction (ADR 0005: the same lists, only when B waits moves).
     **Chosen.**
  2. **A cheaper release** (unit 0's poll and multicast): ~4.2 ms of latency, but how much is the multicast's flight
     and how much each unit's poll is not measurable without a meter on the card: measure first (extend
     `profile_mode`).
  3. **The writer's drain off the critical path** (F3): ceiling 2.61 ms (3.3%), pro rata 1.50 ms; NC's writes would
     outlive the barrier, the highest stale-read risk here. Re-bounded after (1) landed: 0.06-0.59 ms, stopped
     (card F3 below).
  4. **Cheaper control** each under the line and mostly inside (1): the read-ahead's scan resumed (<=0.33 ms
     unhidden), the outer chunk double-buffered (<=0.58 ms), the patch at execution (~0.6 ms).
  5. **Killed or tiny:** edge credits (H4/X6, killed for decode; prefill only), A2/A3 (<=0.2 / 0.36 ms scaled), W9
     (per replay, killed).
- [x] **Kept (2026-12-09), on by default**, the knob deleted (`Session::set_split_barriers` stays for step315).
  Performance contract, ABBA, equal trace digests on and off (`ac27866acd92ffdd`, ...):
  - one card, BFP4: 71.227 / 73.167 / 73.199 / 71.143 ms (`1796834142`-`1796834828`): **-2.00 ms (-2.73%)**, at the
    1.99 ms bound (predicted 1.2-1.6);
  - two cards, BFP8: 76.371 / 78.365 / 78.421 / 76.267 ms (`1796835016`-`1796835911`): **-2.07 ms (-2.64%)**;
  - step315 3 of 3 on card 0 (its negative control ignored on silicon, as step208's); step12_mnist 8 of 8 with it on.
  - The `profile` image compiles it out: a profile's barrier and control are ~2 ms a step above the bench's.
  The full gate set runs with the next batch (owner's cadence).
- **Built (2026-12-09, worktree branch, ttsim only):** `TT_SPLIT_BARRIER=1` (temporary, off by default until the card
  ABBA) and `Session::set_split_barriers` (`#[doc(hidden)]`). B arrives at an `op::BARRIER` at once and waits only
  before the first later entry outside `dm::split_early` (`LAUNCH`, `POKE`, `POKE_RUN`, a `WAIT` without the prefetch,
  `PAIR_CALL`); a pair started under the barrier tells NC its `SEQ` only once B has waited, so NC's writes never
  outrun the release. Unit 0 releases at once when its own arrival was the last, and otherwise checks its counter
  before each early entry, before a chunk's fetch (it waits first unless the chunk was read ahead) and after its
  patch. The `profile` image compiles it out (1,008 bytes left in its `dm_b`; its stamps would time the next op's
  start as the barrier's), so the ABBA is by bench, not profile. `dm_b` +640 bytes (6,844 left), `dm_nc` unchanged.
- **Gate:** `step315_split_barrier` (ttsim): step208's slow-op-then-reader case ordered eagerly and in replays with it
  on; entries run under barriers on (`dm::SPLIT_EARLY`) and none off; a toy decode step (two layers of residual
  stream, RMS norm, product and residual add), plain and planned for residency (resident tensors read and written
  across units), captured once and replayed off and on: the same bits, the ops' fresh bits; negative control: split
  on with the release forged early (`break_barrier_release`), the reader runs ahead.
- **Risk:** a kernel that writes L1 before any input reaches it (none today: every kernel waits for a B-pushed or
  credited input) would race another unit still reading that L1; an early entry that waits on another unit would hang
  (none in the list); unit 0's release delayed by a long early entry (the list is short entries); error paths forget
  the pending wait (the host resets the tile after a failed region).
- **Status: built, ttsim only.** Next, on the cards: `step315_split_barrier` on card 0, then the one-card ABBA of
  `inkling_traced_generation` with `TT_SPLIT_BARRIER=1` against unset (equal trace digests: the traces do not change),
  then two cards (`TT_TOPOLOGY=tp:0,1 TT_INKLING_EXPERTS=bfp8`), and `step12_mnist` (execution order).
### C8. The short convolution's state shifted in place

- **Span (Phase 1, 2026-12-09, P1 `1796827025` one card / P2 `1796827487` two, performance contract):** every short
  convolution (Inkling's four a layer's block: the message, `k`, `v` and output convolutions) ends its traced step with a
  write-back of its new state, `cat(state, x).narrow(1, t, k - 1)` copied into the donated state's buffer: **96 entries
  a step, 2.08 ms one card (barrier 0.23 ms), 2.07 ms two**, each `native repack + copy_into list`. The convolutions' own
  window and sum (168 / 144 entries, 3.13 / 2.66 ms) are left as they are.
- **Bound:** the 96 entries leave, their rows moved inside an entry the step already has: **-1.5 to -1.8 ms one card**
  (the entries' 2.08 ms less the moved rows, 3 rows of F32 a convolution), about the same on two. Over the ~0.8 ms stop
  line.
- **Second workload:** Gated DeltaNet's convolution (Qwen3.5-4B, Qwen4's GDN layers) and Qwen4's PLE dilated
  convolution, through the same helper (`tt_models::short_conv`).
- **Contract:** bit for bit in both contracts: the op moves rows and computes nothing (ADR 0005).
- **Built (2026-12-09, ttsim only, worktree `agent-afb4c838467b0e8d1`):**
  - `tt_kernels::tensor::write_row_runs` / `Session::write_row_runs`: runs of whole rows from one GDDR tensor into
    another in place, face rows through one staging slot a tile (`l1::Requirements`), padding by `RowRunWrite`
    (`OpPadding`); refuses rows written twice, a packed dtype, out-of-range runs, a non-owned destination.
  - `burn_tt::conv_state_shift(state, window, from)`: writes `window[:, from..from + k - 1]` over a donated F32 state
    in place (`server::write_row_runs_into`, a new write generation; one card, mesh, and two cards' replicated state on
    `TpEngine`); a fusion custom op on `Tt`. `None` (the caller composes) where it does not apply: knob off, not
    donated, not plain GDDR F32, a state split over two cards.
  - `tt_models::short_conv::{window, advance, residual, silu}`: Inkling's convolutions, Gated DeltaNet's (Qwen3.5,
    Qwen4) and Qwen4's PLE convolution now share one helper; `advance` takes the shift and falls back to the slice.
  - **Knob (temporary, removed after the ABBA):** `TT_CONV_ONE_OP=0` composes as before; on by default (bit for bit);
    `burn_tt::set_conv_one_op` (`#[doc(hidden)]`).
- **Gate `step318_short_conv` (ttsim, 5 tests):** kernels 2, 4 and 5, channels 40 to 8,192 (ragged), five tokens and
  one, a batch of two sequences, the first steps from a zero state; eager and traced with planned residency (the plan
  taken); burn-flex's states (and outputs for the plain sum) and the composition's outputs and states bit for bit; on
  `Tt` and `TtBackend`; two cards (`TpEngine`); special values moved exactly; negative controls (a shift one row off, a
  skipped write) differ; a `SMOKE` entry (its one-card tests on silicon). **Toy blocks (MEASURE):** an Inkling block (4 convolutions, half Inkling's widths) **7 -> 5
  runs on `TtBackend`, 5 -> 3 on `Tt`**, no write-back left; a Gated DeltaNet block **4 -> 3 / 5 -> 4**.
- **Predicted:** -1.5 to -1.8 ms one card (1.9-2.3%), the same on two. **Kill line:** 1%.
- **Risk:** low-medium: the face-row moves are the transfer records `copy_into` already sends; the shift writes the
  buffer the step's window read earlier (the barrier analysis orders it by its moves, ttsim bit for bit). **Gates:**
  `step318_short_conv`, `step278_inkling`'s toys, the standard set.
- [x] **Kept (2026-12-09), on by default**, `TT_CONV_ONE_OP` deleted (`burn_tt::set_conv_one_op` stays for step318).
  Performance contract, ABBA, measured before P0 landed (the branch's base):
  - one card, BFP4: 71.722 / 73.118 / 73.091 / 71.737 ms (`1796839942`-`1796840504`): **-1.38 ms (-1.88%)**
    (bound 1.5-1.8);
  - two cards, BFP8: 76.875 / 78.319 / 78.206 / 76.948 ms (`1796840675`-`1796841525`): **-1.35 ms (-1.73%)**;
  - `step318_short_conv` 4 of 4 on card 0. The traces change (one card's `Step` 3.81M -> 3.68M words), as expected.

### F3. The writer's drain off the critical path

- **Span (Phase 1, 2026-12-09, P1 `1796827025` one card / P2 `1796827487` two, profile image, performance
  contract):** the F3 meter's ceiling 2.52 ms (3.2%) and pro rata 1.44 ms (1.8%) on each barrier's last unit to
  arrive (unit 0: 2.61 / 1.50 ms); two cards 2.58-2.61 / 1.47-1.50 ms a chip. Of the step's 2,979 entries, 998 have
  a last unit any of whose merged ops leaves its writes to the next op alone, and only 337 one all of whose do.
- **What split barriers already took:** the profile image compiles them out, so its writer wait sits in series
  before an arrival that is followed by the next entry's control and the release latency. Per entry, from
  `skew.tsv` and `ops.tsv`: `W` the last unit's writer wait, `R` its barrier wait (the release latency), `C` the
  next entry's control (poke, launch, pair start, patch, fetch: unit 0's stamps), each weighted by the unit's share
  of free merged ops (pro rata) or whole where any is free (upper bound). The model gives split barriers 2.57 ms
  (`sum min(C, R)`) against their measured 2.00, so the stamps inflate `C` by ~1.3x; the ranges below scale `C`
  0.5-1.0x.
  - **The smallest design** (B arrives without waiting for NC; the next pair's start still waits for NC to be idle,
    since `dataflow::initialize` resets the counters NC's last pop moves, and the next op's first data may land on
    the L1 NC is still sending from): saves `min(W, R - C)`, and split barriers have filled `R` with `C`:
    **0.06-0.16 ms pro rata, 0.07-0.23 ms upper bound** (one card; 0.05-0.07 two cards).
  - **The full design** (NC's last pop sent without its acknowledgement wait, the next entry's whole control under
    NC's drain, B draining NC's transaction ID on both NIUs before its first data): saves `min(W, max(R, C))`:
    **0.45-0.59 ms pro rata (0.57-0.74%), 1.0-1.24 ms upper bound** one card; 0.59-0.61 / 1.27-1.29 ms two cards.
    The upper bound counts a whole merged run's wait where any of its ops is free and the meter's "next" is one op,
    not the next barrier's run, so both are optimistic.
- **Second workload:** the Inkling prefill chunk (`Chunk { c: 8, len: 64 }`, 464 entries, 19.25 ms): 0.11 ms pro
  rata (0.56%), 2 entries whose last unit's ops are all free. The 1.7B and Qwen3.5-4B decode were 0.6-1.1% pro rata
  before split barriers (performance-log F3), less now.
- **Verdict: stopped at Phase 1, not built (2026-12-09).** Under the card's 0.75 ms a step stop line on one card in
  every variant's pro rata, and the only variant over it as an upper bound is the full design, which carries the
  section's highest stale-read and L1-reuse risk (NC's writes and its last slot's L1 outliving the barrier).
  Failed-approaches row "F3" updated. No knob, no gate.
- [ ] Retry only with a meter on the card that splits NC's writer wait into issue and acknowledgement and times
  the last unit's pair start against its drain, if a later profile shows the full design's pro rata over 1% (a
  workload with independent successors: wide parallel branches, a mixture's experts as separate ops).


### P0b. The barrier release's latency

- **Span:** the release latency, each entry's shortest wait: median 1.42 us, ~4.2 ms a step at the median (P0's
  Phase 1, profile `1796827025`, one card). P0's mechanism #2. The profile image has no split barriers, so its
  barriers wait whole and its barrier and control overstate the shipped step by ~2 ms. The shortest wait also
  counts drains, imbalance and the NoC's flight: the part firmware can cut is 1.54 ms gross (below).
- **Status: killed on its bound (2026-12-09).** The meter stays (profile mode only).
- **Phase 1, the meter (built 2026-12-09):** `TT_PROFILE_DETAIL=release`
  (`profile_mode::Detail::Release`, `dm::trace_mode::RELEASE`). B stamps each stamped barrier's phases
  (`mailbox::trace::RELEASE`): its arrival issued and acknowledged; on unit 0 its sight of the count (with its check
  before's age, the most the sight lagged), its last release's acknowledgements in and its multicast issued; on
  every other unit its sight of the release (with its lag). The host takes each op's release apart on the last unit
  to arrive and on unit 0, each on its own clock (`ReleaseSample`, `release.tsv`, a table in `summary.md`): the last
  unit's drain (its moves landing), its arrival's round trip, its sight, its lag and its tail, which sum to its wait;
  unit 0's detection lag, acknowledgement wait and multicast; and the multicast's flight, estimated. Compiled out of
  the safe image (`dm_b` byte for byte the same) and of NC; the profile `dm_b` +588 bytes (420 left). Gate:
  `silicon_profile_mode::a_barriers_release_is_taken_apart` (the last unit's parts sum to its wait exactly in every
  sample; the ops detail takes nothing apart).
- **What the code shows before the numbers:** every wait loop (unit 0's on its counter, the others' on their release
  words) issues up to one queued prefetch read between checks (`pump(PUMP_TURN)`, ~0.27 us an issue on silicon), so
  each sight may lag by up to one issue; the meter's lag columns measure it.
- **The meter's run (profile `1796847968`, one card, BFP4, `TT_PROFILE_DETAIL=release`, release-meter `708256d`;
  gate passed on card 0 with `--features tt-tests/profile`).** Step(64), ms a replay, each op's median, last unit:
  2,252 ops with another unit last: wait 3.761, drain 0.777, arrival 0.794, sight 1.938 (lag 0.239), tail 0.264;
  unit 0's detection lag 0.173, acknowledgement wait 0.177, multicast issue 0.820; flight ~1.126. 727 ops with unit
  0 last: wait 2.804, sight 1.997.
- **Unit 0's 2.0 ms of sight was the meter's, not the release's.** 1.947 ms of it is 124 ops where fewer units
  arrived in the op than ran a share of it (74 with unit 0 alone). For example, a gather matmul fed by prefetch
  (op 20, 12 units, 11.2 us of barrier): only unit 0 has B entries in it, the others arrive outside its entries,
  so unit 0 counted as last and its wait for their work read as sight. The other 603 unit-0-last ops have 0.065 ms
  of sight in all. Fixed: such replays are left out and counted (`TraceSamples::release_incomplete`, named in the
  summary), and the gate requires none in its chain.
- **Phase 2, bounded and stopped (2026-12-09; nothing built).** The coordinator-side release (multicast issue
  1.084 ms, acknowledgement wait 0.235, half of each poll lag 0.22: 1.54 ms a step gross) is the only part firmware
  can cut; flight is the NoC's. The split barrier already hides part of it behind the next op's pre-data control.
  The hiding model, calibrated to split's measured -2.0 ms (the next op's launch, poke and pair start, ± its patch:
  1.62-2.20 ms hidden), leaves each cut only where a barrier's latency exceeds its next op's control. Nets a step,
  one card: the multicast's registers precomputed once a list (the cheapest release: the NIU's MMIO is ~25 of a
  rect's ~125 cycles, so at most 3/4 of the issue) **0.56-0.70 ms**; a stateful command buffer 0.50-0.62; no issue
  at all 0.72-0.91; adding no pump in the waits (which trades prefetch progress) or no acknowledgement wait (which
  breaks the release word's reuse) still only 0.70-0.99. Under the 0.75 ms line, and these are generous: the
  issue interval includes the meter's own stamp, and ops with units missing count as fully exposed.
  Recorded in [failed-approaches](../learnings/failed-approaches.md#firmware).

### C2t. Attention's scale folded into the short softmax (2026-12-10): bound under the line, not built

- **Target:** the `mul_scalar(h^-0.5)` before each residual mix's softmax (`tt_models::inkling::attention_residual`,
  `fusion::chain::SOFTMAX` passes over it as a lead op). In the decode step only the 120 residual mixes have a plain
  scaled softmax (the step's attention composes no `mul_scalar` before one). The product is its own batch in the
  mix's entry: **5.14 us** (P5 `1796763260`, median reserve to reserve, batch 1 to 2, 86 mixes on card 0).
- **Bound:** the batch gone at no cost, **0.62 ms one card** (0.95% of 65.07), about the same on two (0.88% of
  70.14). Under the 0.65 ms line before any cost is charged. Realistically, as a kernel in the one op's job (the same
  `MUL_SCALAR` program on the same F32 tile, bit for bit, ~2.6 us as C2r's kernels): ~0.31 ms.
- **Folding it into `SUB_EXP`** (the scale inside the exponent's program): a different instruction order, bit for bit
  only by a monotone-rounding argument (for `s > 0`, `max(round(s x)) = round(s max x)`) and an instruction-for-
  instruction equivalence; its ceiling is the same 0.62 ms. Not a loop card.
- **Second workload:** any short scaled softmax; none other in the step. **Stopped (Phase 1).**

### C2u. A router's picks and their normalisation as one op (2026-12-10)

- **Target:** the router's tail in each MoE layer's router entry (48 visits a step): after `top_k_ids`, the gather
  (`Session::pick_columns`, `index::pick_many_jobs`, one transfer batch) and four one-tile ops (`sum_dim`,
  `add_scalar(1e-20)`, the division by that column, `mul_scalar(route_scale)`). P1 (`1796754853`, one card): 48 router
  entries, 65.7 us each, 3.16 ms; two cards 3.6 ms. In the pipeline detail (P5 `1796763260`): the top-k batch ~10 us,
  the pick's transfer batch ~30-35 us (55 B entries at ~0.3 us for `[1, 128]` and `k` 8, plus a `FILL` of a zero tile
  and a **1,024-word `COPY_WORDS`** zeroing the output, ~4.6 us at the measured ~4.5 ns a word: performance-log,
  B copy 1034.6 against 301.2 us / 128), and the four ops ~5.3 us each (~21 us). The reads are 4 tiles: nearly all of
  the tail is entries and batches.
- **Lever (bit for bit, ADR 0005):** the pick and the four kernels in one job: the mover picks into a tile where it
  lies in L1, zeroing its padding with one `FILL` of it (`fill::param(rows, k)`: every datum but the picks, which the
  column copies write; the same tile the separate op writes), then the reduction's programs, `ADD_SCALAR`, `DIV` by
  the column and `MUL_SCALAR` (the programs `Session::eltwise` builds, over whole tiles) run on it in L1, each
  intermediate raw FP32, and the mover writes the result. Five batches become one; the 1,024-word copy and the
  intermediates' GDDR round trips go.
- **Bound: -0.7 to -1.0 ms one card (1.1-1.5% of 65.07), about the same two cards (1.0-1.4% of 70.14).** A visit:
  the copy (~4.6 us) and an entry, plus four batches (~21 us) replaced by four in-L1 kernels (~11 us at C2r's ~2.75 us
  a kernel) and the pick's own batch boundary: -15 to -20 us, 48 visits. Over the 0.65 ms line.
- **Not taken:** `INDEX_PICK` straight at an index column (dropping the 16 one-word column copies, ~4.8 us a visit)
  needs a firmware field: its decode refuses a base not 64-byte aligned (`dm::Entry::decode`). A follow-up if the
  ABBA keeps C2u near its low end.
- **Second workload:** a softmax router's renormalisation (`tt_models::moe::softmax_routing`, Qwen3/Qwen4 MoE:
  `probs.gather(1, ids)`, `/ sum`), the pattern `PICK_RENORMALIZE`; any `k`-index gather normalised over its picks.
- [x] **Built (ttsim), knob off until the silicon ABBA.** `TT_PICK_NORMALIZE=1` or `burn_tt::set_pick_normalize(true)` (`#[doc(hidden)]`; off
  by default). `tensor::pick_normalize_rows`, `Session::pick_normalize` (`pick_normalize_takes`: F32 scores, I32
  indices, 2 to 16 picks, up to 16 tiles a row, `DIV`/`ADD_SCALAR`/`MUL_SCALAR` precise in the session's math mode),
  `Engine::pick_normalize` (`TpEngine`: replicated, as the pick); burn-tt's fusion stream matches
  `fusion::chain::PICK_NORMALIZE` (gather, sum, `+ eps`, division, optional `* scale`) and `PICK_RENORMALIZE`
  (gather, sum, division), new `chain::Step::Gather`; where the shape is not taken, the chain's operations run as
  recorded. Gate `step323_pick_normalize` (ttsim, 6 tests): `[1, 128]` `k` 8 with and without `eps` and `scale`,
  2 to 16 picks, ragged columns, 40 rows (two tile rows), NaN, infinities, signed zeros, subnormals, all-zero picks,
  overflowing sums, negative values and repeated indices, bit for bit the five ops with NaN-primed units; an
  Inkling-shaped router (`t` 1 and 5) and a softmax router (`t` 1 and 3) traced on `Tt` bit for bit `TtBackend` and
  the knob off, the pattern ran, **the Inkling router's trace parts 9 -> 5** (the softmax router's 6 -> 4), the same
  entries; two cards bit for bit; refusals by name; **programs:** over `t` 1-40 the busiest unit keeps 15 programs,
  5,888 bytes against the composition's 30, 9,216 (all units 30 / 11,776 against 48 / 14,448; a chunk's second tile
  row puts the op's whole set on a second unit, 656 bytes over the composition's share there); negative control
  (`tensor::probe_pick_normalize_scale_first`: the scale applied to the picks before the division): 71 of 256 datums
  differ. Neighbours step322/321/316/310/311/313/315/318 and step237 (column picks), burn-tt's unit tests.
- [x] **Kept (2026-12-10), on by default**, `TT_PICK_NORMALIZE` deleted (`burn_tt::set_pick_normalize` stays for the
  gates). Performance contract, ABBA from `adf4417`:
  - one card, BFP4: 64.125 / 65.117 / 65.113 / 64.095 ms (`1796877505`-`1796878016`): **-1.01 ms (-1.54%)**;
  - two cards, BFP8: 69.266 / 70.050 / 70.129 / 69.318 ms (`1796878187`-`1796879084`): **-0.80 ms (-1.14%)**;
  - at the bound's top (-0.7 to -1.0). Gates with it on by default: step323 6/6, step322/321/310/311/316/318 and
    step237_column_picks (ttsim), burn-tt's 64 unit tests, conformance with it on (2,975 / 50 expected / 0
    unexpected). The next full gate set: after two
    more kept cards or tomorrow.

### Backlog (under 3% on today's data; each with its promotion condition)

| Item | Measured span | Why backlog | Promote if |
|---|---|---|---|
| A row gather's padding declared zero (C2's remainder) | 120 refills of `S` a step before `P S`: 2.32 ms alone + part of 27 merged entries; upper bound -2.66 ms (-3.34%, `1796759542` against `1796759720`) | **Done: kept as C2' (2026-12-09, -1.82 / -1.93 ms).** The softmax's own refill of `P` and its four one-tile ops: C2r | C2r's ABBA |
| Two-card MoE glue: the id remap and the halves' sum fused | remap +0.7 ms in the router entry, exchanges 0.67 ms, ~1.4 ms in all (P2, meter) | Predicted 4.7 ms; measured 1.4; after C1 ~1.1 (router entry 3.83 against one card's 3.32, exchanges 0.59, `1796757350`) | A later re-profile shows it larger |
| Shared-input projections as one product | -2 to -3 ms | Borderline | C4 lands and the barriers are what remains |
| Relative bias rows into the attention op | 1.67 ms | Under 3% | |
| The router's logits as a native F32 row-by-matrix product | 1.7 ms (inkling-speed 1d) | Under 3% | |
| The message gates' second halves, casts | ~0.5 ms each | Under 3% | C4's graph covers them for free |
| The routed `gate`, `up` and `down` as one op | -1 to -2 ms | Blocked (G0b row) | The vertical slice (section 4) |
| The prefill's planned capture refused (found with C3, pre-existing: `a437d81`'s `1796762069` too) | every `TT_GEN_PREFILLS` run: the 56-token prompt's chunk capture falls back to a plain trace ("op N's transfer side grows past a batch's room", one card and two), **40.7 M entries against the planned chunk's 14.5 M** (`1796766659`) | Prefill, not the loop's decode step; not yet measured | A prefill card: first step, the plain chunk against the planned one in time; fix the plan's batch room, Qwen4's prefill as the second workload |

### Contract levers (not in the loop)

Each changes an order or a format, so each is a named contract with an oracle gate, decided by the owner:

- **Split-K for thin products:** the two-unit `[64, 4608]` controller products (96 entries, 3.09 ms, 3.01 of it
  barrier) and the routed `down` (split-K row, "revisit" for `K >> N`). Oracle: top-1/top-5 and PCC against HuggingFace.
- **The residual mix's scores split over units** (C2's other half).
- **Flash-decode** for C5 if its order proof fails.
- **The head in BFP8** (-1.5 to -2.8 ms; 0.93 GB BF16 today).
- **The router as an FPU F32/TF32 product.**
- **BFP4 experts on two cards** (a quality trade: BFP4 one card 92.19% top-1 against BFP8's 99.22%).

## 4. The vertical slice

The design, its L2 and its first L3 proof: [inkling-vertical-slice.md](inkling-vertical-slice.md).

- [x] **L3's first proof kept (2026-12-09):** a visit's routed `gate` and `up` as one joined op
  (`burn_tt::matmul_routed_pair`), on by default, the knob deleted. Bit for bit (`step310_joined_ops`). Performance
  contract, ABBA: one card BFP4 78.378 / 78.397 against 79.717 / 79.716 ms (`1796779397`-`1796779986`): **-1.67%**; two cards BFP8 83.912 / 83.869 against 85.464 / 85.366 ms
  (`1796786996`-`1796787937`, before C6 landed): **-1.53 ms (-1.79%)**, the 56-token prefill -0.33%. The dense models
  are untouched (the change is inside `moe::routed_experts`); Qwen4's MoE takes it. Gates: as C6's, on the same tree.

Triggered by the stop rule (section 5), not before. The coupled valley's floor is per entry: a median entry is 15-18
us, mostly barrier, control and credits, at ~3,700 entries a step (29.5% of one card's spans barrier and control).
No single local card reaches that floor. The slice is **one MoE visit as one joined op domain**: the router's top-k
with card-local ids, the routed `gate`, `up` and `down` as ordered sub-ops of one op (G0b `OpDesc::join`), and the
halves' sum. Layers:

- **L3:** `moe::routed_experts` emits one joined op a visit.
- **L2:** residency and barrier pruning hold a joined op's products in order (the G0b row's blocker).
- **L1:** the routed tile op takes its sub-ops' order.
- **L0:** the mover's entry path unchanged.

**Headroom:** the visit's MoE entries today (router 1, routed 5, exchange 1 on two cards) at the measured entry floor;
the slice must first show a one-layer gate under each layer before the model. The second workload is Qwen4's MoE visit.

## 5. The loop

Take the top card and run it through this checklist. A card is one change: one variable, one ABBA.

- [x] C1 (2026-12-08): kept, -5.65% on two cards (section 3).
- [x] C2 (2026-12-08): to the backlog, its first measurement under the kill line (section 3).
- [x] C6 (2026-12-08): killed, -2.47% on one card (section 3).
- [x] C3 (2026-12-08): kept, a prefill -12.3% on two cards and -12.0% on one, decode unchanged (section 3).
- [ ] C8 (2026-12-09): built on ttsim (section 3), bound -1.5 to -1.8 ms; the ABBA on silicon is the owner's.
- [ ] Pick the top-ranked card (C4). Re-read its failed-approaches check.
- [ ] Isolate it: its op's own gate (`stepNNN`) on ttsim when it adds mover or firmware behaviour, then card 0; for
  C1, C3 and C7, cards 0 and 1.
- [ ] Change one variable behind no knob longer than the ABBA (a knob that loses is deleted with its row).
- [ ] ABBA on release silicon: `inkling_traced_generation` (one card, and `TT_TOPOLOGY=tp:0,1
  TT_INKLING_EXPERTS=bfp8` for two), the same `TT_BLOCK_CHOICES=target/inkling-loop/blocks.tsv`,
  `TT_PROBE_TRACE_DIGEST=1`; compare with `cargo xtask bench-diff`. A change meant to leave traces unchanged shows equal
  digests.
- [ ] Keep (3% or more on its target, nothing else over 0.5% worse) or kill: a killed card's row in
  failed-approaches, with its knob and code deleted in the same commit.
- [ ] Run the gates (below), then update the scoreboard row and a performance-log section.
- [ ] Profile again (P1 and P2), re-derive section 1.4's class table, re-rank the remaining cards.

*Owner, 2026-12-09 (gate cadence):* per card, only what proves the card itself: its op's own gate (ttsim, then
card 0 where it runs there), the ABBA on one and two cards with equal trace digests where traces should not change,
and `step278_inkling`'s toy and routed-expert tests when they are quick. **The full set below runs once every three
kept cards or once a day, whichever comes first**, and before the branch merges; a failure there is bisected over the
cards since the last full run. Qwen3.5-4B and the 1.7B are not in the must-run pool. **The card is kept busy:** the
next card is built in a worktree (ttsim, no cards) while the current one measures or gates.

**The full gate set:** `step278_inkling` (card 0); `silicon_tp_inkling` (BFP4 halves oracle bit for bit
on `TtBackend`, BFP8 against HuggingFace); `silicon_serve::inkling_serves_on_two_cards`; `step12_mnist` on card 0;
`cargo xtask conformance --release` for burn-tt changes; the mover's read gates for `mover.rs`; firmware lints with and
without `profile` for firmware changes. The gates run **without `--include-ignored`** (2026-12-08, the owner's call, for
iteration time): that skips only the probes (`silicon_tp_inkling::probe_context_capacity_on_two_cards`, ~1 h, and
`probe_prelude_two_cards_against_the_oracle`); every correctness gate above still runs. The probes run after a
significant improvement: when the loop stops, after 10% or more on a configuration since their last run, and before
the branch merges.

**Stop rule.** Stop the greedy loop when either holds:

- the step minus its floor (70.9 ms on one card, 75.7 on two after C1) is less than the next card's kill line in ms; or
- a coupled-valley trigger fires on the re-ranked breakdown: barrier and control at least 25-30% of the spans with no
  remaining card predicting 1% or more (3% before 2026-12-09), or a card that wins in isolation regresses end to end (Trigger 2).

Then start [the vertical slice](#4-the-vertical-slice). On today's numbers the first condition is far off, and the
second is expected after C1, C2 and C4: their removed entries leave the per-entry floor as the largest bucket.
