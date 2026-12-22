# Qwen4-35B-A3B: the improvement loop

Status: **in progress** (2026-12-15, branches `qwen4-loop` / `qwen4-dev`). The owner narrowed the loop to the code
Inkling does not share: the Gated DeltaNet's recurrence and the PLE n-gram path ([section 6](#6-loop-2-the-recurrence-and-the-n-gram-path-2026-12-15)).
Sections 1-5 are the 2026-12-09 baseline and its ranked cards, kept for their measurements.

The optimization skill (`.agents/skills/optimization/SKILL.md`) applied to Qwen4-35B-A3B's decode and prefill on two
cards. It covers floors, a profile split into the skill's three buckets, synthetic ablations, a regime
classification, then ranked hypothesis cards and the loop that takes them. Two aims, in the owner's words: generic
improvements, and **fewer ops for the whole model**. Every card therefore states the entries it takes out of a step
(or a chunk) beside its milliseconds, and names the second workload it serves (ADRs 0001, 0003, 0004). It follows
[inkling-loop.md](inkling-loop.md), whose census, kill line and vertical slice it shares: Qwen4's MoE visit is that
slice's second workload.

**Contract with every number.** Every number here is under the performance contract
([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md)):

- every matrix BFP8;
- the routed experts BFP8 on two cards (cards 0 and 1, T5: experts dealt by id, each card's routed `down` a `K`
  half), everything else replicated;
- the router and the shared expert's gate F32, the embedding BF16;
- the DeltaNet state and the streams F32;
- the PLE n-gram table on the host (ADR 0007).

**Bench setup.** Host-timed steps are `silicon_bench_models::qwen4_traced_generation` run as
`cargo xtask bench --device 0`:

- on `TtBackend` unless a row says `Tt`, `TT_TOPOLOGY=tp:0,1`;
- `Shapes::new(64, &[8, 16])`, 32-token greedy runs of the prompt set's first prompt, medians over 93 steps;
- release, block choices pinned (`TT_BLOCK_CHOICES=target/qwen4-loop/blocks.tsv`), `TT_PROBE_TRACE_DIGEST=1`.

Inside the contract only bit-equivalent schedules (ADR 0005). A lever that changes order is in
[Contract levers](#contract-levers-not-in-the-loop), not in the loop.

**Trees.** Section 1's profile and ablations are on `c68c980` (inkling-loop C3). The baseline pair B3/B4, the
pipeline profile P2 and `Tt`'s profile P3 are on `2c1d744`, which adds Inkling's C6 (the KV write as one segment
scatter) and the slice's first proof (a visit's routed `gate` and `up` as one joined op). Both of those reach Qwen4.

## 1. Measurements

### 1.1 Baselines (2026-12-09)

| Run | Tree | Backend | Decode step ms (p10 / p90) | 56-token prefill ms | Ops a step (card 0 / 1) | Run |
|---|---|---|--:|--:|--:|---|
| B1 | `c68c980` | `TtBackend` | **76.853** (76.747 / 81.766) | 1,484.2 | 6,426 / 6,466 | `1796774213` |
| F1 | `c68c980` | `Tt` | 77.468 (77.235 / 82.351) | 1,473.2 | 5,700 / 5,740 | `1796776327` |
| B2 | `c68c980` | `TtBackend` | **76.725** (76.653 / 81.750) | 1,483.1 | | `1796778817` |
| F2 | `c68c980` | `Tt` | 77.500 (77.181 / 87.904) | 1,475.1 | | `1796780686` |
| B3 | `2c1d744` | `TtBackend` | **75.893** (75.707 / 80.606) | | 6,336 | `1796828335` |
| B4 | `2c1d744` | `TtBackend` | **75.994** (75.859 / 81.015) | | 6,336 | `1796841809` |

- **On `2c1d744`:** **75.94 ms** (B3/B4), -0.85 ms (-1.1%) and 90 fewer ops from Inkling's C6 and the joined routed
  `gate` / `up`. Every later card is measured against B3/B4.
- **Decode, ABBA:** `TtBackend` 76.79 ms, against 81.9-82.06 on 2026-12-05 (residency planned on mesh traces since
  Inkling's C1). `Tt` is **+0.70 ms (+0.9%)** with **726 fewer ops (-11%)** a step; section 1.7 has why.
- **Tokens:**
  - `Tt`'s 32 tokens are HuggingFace's continuation exactly.
  - `TtBackend` takes the near tie at token 27 the other way: HF's top two there are 7172 and 10919, and it picks
    10919.
  - Both are inside the prompt set's top-5.
- **Prefill:** 56 tokens in 1,484 ms, **37.7 tokens/s** (three `Chunk(16)` and one `Chunk(8)`).
- **Startup:** load 140-152 s, build 326-386 s (both host-timed, the page cache warm or not).
- **Traces:** all three are planned captures (residency on), on both cards. GDDR a card is 171 MB for `Step(64)`,
  997 MB for `Chunk(8)` and 1,779 MB for `Chunk(16)` (P1).

### 1.2 Floors (bucket A): `crates/tt-models/reference/roofline.py`

Per card, at 470 GB/s (measured) and 488 (ceiling):

- the routed experts: 0.53 GB needed, 1.07 GB read, because every card reads 8 blocks a visit, its absent ids' zero
  blocks too;
- every other matrix: 1.772 B parameters BFP8, replicated;
- the router: 21.1 M F32;
- the head: 0.509 B BFP8;
- the DeltaNet state: 126 MB read and written;
- Ethernet: 40 exchanges, 0.11 ms.

| Context | Floor ms at 470, needed / as read | at 488 | % of 76.8 ms |
|---|--:|--:|--:|
| 64 positions | 6.85 / 7.99 | 6.60 | 8.9-10.4% |
| 1,024 | 6.89 / 8.03 | 6.64 | 9.0-10.5% |
| 2,048 | 6.94 / 8.07 | 6.68 | 9.0-10.5% |

**The step is about 69-70 ms above its floor.** The weight-free step (1.3) is 64.8 ms on its own.

### 1.3 Ablations (two cards, `c68c980`)

| Ablation | Decode step ms | Against B1/B2 | Reads as | Run |
|---|--:|--:|---|---|
| A1: weight stream free (`TT_PROBE_STREAM=skip`) | 64.783 | **-12.0 ms (-15.6%)** | 84% of the step is not weight traffic. The products are slower than their bytes (bucket B), not hidden behind other work | `1796788240` |
| A2: eleven element-wise labels free (`TT_PROBE_FREE_OPS`: `float_mul`, `float_add`, `float_sub`, the scalar forms, `sigmoid`, `float_sqrt`, `float_recip`, `float_exp`, `float_cast`) | **unrun: refused at load** | | The probe frees ops at load too. Dealing the experts (`[2048, 132096]` BFP8 by expert) then stalled ("descriptor 1 did not finish", load 1,365 s), and the step refused. A probe gap: the free-op probe must arm only inside captures. The census (1.4, 1.5) bounds the family instead | `1796828979` (`2c1d744`) |
| Exchanges (the TP meter, both runs) | 0.126 ms a step a card | 0.16% | 40 exchanges, 3.2 us each, 325 KiB; not a lever | B1, F1 |

### 1.4 The step on the card (profile mode, P1 `1796797437`, two cards, `c68c980`)

`Step(64)`:

- 775 replays, every op stamped;
- **82.10 ms a replay on the card** (profiled; host-timed unprofiled 76.8);
- **3,209 entries a step** on each card (6,426 / 6,466 ops: planning merges ops into entries);
- barrier and control **20.53 ms (24.8% of spans), 6.40 us an entry**;
- the median entry 16.7 us; **1,975 entries under 20 us, 22.84 ms**.

Card 1 is the same within 0.1 ms.

**By kind of entry** (card 0):

| Class | Entries | Span ms | % | barrier + control ms |
|---|--:|--:|--:|--:|
| Entries with a product | 785 | 41.02 | 49.5 | 9.20 |
| Reductions, softmax, top-k, attention, exchange | 592 | 15.88 | 19.2 | 2.74 |
| Element-wise alone (1-2 ops) | 624 | 9.73 | 11.8 | 3.67 |
| Native repacks alone | 460 | 5.97 | 7.2 | 1.84 |
| Copy / gather lists alone | 253 | 4.01 | 4.8 | 1.33 |
| `rms_norm` entries | 267 | 3.73 | 4.5 | 0.73 |
| Element-wise chains (3+ ops) | 74 | 1.47 | 1.8 | 0.52 |
| Packed rows alone (a product's `A`) | 154 | 0.99 | 1.2 | 0.51 |

**Glue around the products is 1,832 entries (57%), 25.9 ms (31%).**

### 1.5 Entry census by repeated component (the owner's census, 2026-12-09)

A decode step is 40 layers, each with two hyper-connection reads and writes (one before the mixer, one before the
MoE), then the final mixer's read and the head. Grouped by component (card 0; card 1 equal within 0.03 ms):

| Component | Blocks | Entries | a block | Span ms | % | barrier + control ms | us a block |
|---|--:|--:|--:|--:|--:|--:|--:|
| **Hyper-connection reads** | 81 | **756** | 9.3 | **26.34** | **31.8** | 5.19 | 325 |
| Gated DeltaNet + its write | 30 | 1,103 | 36.8 | 26.03 | 31.4 | 6.55 | 868 |
| MoE + its write | 40 | 1,038 | 25.9 | 23.20 | 28.0 | 6.63 | 580 |
| Attention + its write | 10 | 272 | 27.2 | 4.53 | 5.5 | 1.14 | 453 |
| The last MoE, the final read, the head | 1 | 35 | | 2.50 | 3.0 | 0.93 | |
| Embedding, PLE inputs | 1 | 5 | | 0.20 | 0.2 | 0.10 | |

**Inside a hyper-connection read and write** (81 reads; the write is the 3-4 product-free entries before each read):

| Part | Entries | Span ms | us a read | Floor |
|---|--:|--:|--:|---|
| `GroupedNorm`: repack, statistic, `1 + w`, scale | 405 | **9.04** | 112 | 32 KB of streams |
| `down` (`[8192, 256]`) + `/ s` + silu, **8 units** | 81 | 3.85 | 48 | 2.2 MB at 470 GB/s: 4.7 us |
| `up` (`[256, 8192]`), sigmoid, `× xn` | 189 | 3.04 | 38 | 2.2 MB: 4.7 us |
| The tail: the streams' mean, `inject` (`[8192, 4]`) `/ s`, sigmoid, `× 2` (+ the next block's first op) | 81 | **10.42** | 129 | 0.28 MB |
| The write `x + w y` over 4 streams | 294 | 4.26 | 53 | 64 KB |
| **Read and write** | **1,050 (33%)** | **30.6 (37%)** | 378 | ~10 us |

**A Gated DeltaNet layer**: 36.8 entries, 868 us. Its weight and state floor is ~100 us: ~40 MB of projections and
2 MB of state read and written. One layer (entries 130-167 of P1), with the hyper-connection read in front of it
counted above:

| Part | Entries | us |
|---|--:|--:|
| `in_proj` (q, k, v, z, b, a as one product, 28.5 MB) | 1 | 88 |
| Convolution, silu, the gates (`softplus`, decay, `beta`): one chain | 2 | 95 |
| q and k: L2 norms, then widened to 32 heads (`repeat_dim`, `expand`) | 11 | 180 |
| **The delta rule:** decay, `k S`, `v - k S`, `β`, `S + kᵀ δ`, `q S` | 13 | **~300** |
| Gated output norm | 4 | 80 |
| `out_proj` (9.4 MB) | 2 | 51 |
| Write | 3 | 33 |

**A MoE visit**: 25.9 entries, 580 us, against ~40 us of floor (~19 MB a card: routed blocks, shared expert,
router). One visit (entries 176-201):

| Part | Entries | us |
|---|--:|--:|
| Router: `x · W` element-wise into a 2 MB F32 `[2048, 256]`, then its column sum | 2 (one shared with the read's tail) | ~65 |
| Routing softmax | 4 | 37 |
| Top-k, weights, the routed products' first gather | 1 | 91 |
| Routed `gate`, `up` (9.4 MB each, ~250 GB/s; **barrier 20 us each**) | 3 | 82 |
| Activation, weight scale, reshape (Inkling C4's glue) | 4 | 47 |
| Routed `down`, exchange, halves' sum, shared `gate` / `up` | 4 | 100 |
| Shared expert's gate (`[2048, 1]` F32 on **1 unit**), its sigmoid, the sum | 3 | 56 |
| Write | 4 | 63 |

### 1.6 Pipeline detail (P2 `1796836281`, `2c1d744`, `TT_PROFILE_DETAIL=pipeline`)

3,119 entries a step (90 fewer than P1: C6 and the joined `gate` / `up`), 84.89 ms of spans (pipeline detail adds
~2.5%), barrier and control 24.4%. Per label, from `summary.md`'s pipeline table (slowest unit, its shares):

| Entry | Units | Slowest unit us | Mean unit us | Reads as |
|---|--:|--:|--:|---|
| **A read's tail** (stream means, `inject`, `/ s`, sigmoid, `× 2`), 40 + 40 | 64 | **147 / 121** | 52 / 23 | **One unit does `inject`**: unit 0 runs 9 batches, every other unit 2. The tail is `inject`'s 256 `K` tiles in series after the means. Q2's lever |
| `down` + `/ s` + silu (81) | 8 | 48 | 47 | issue 38%, starve 31%, kernel 31%: 2.2 MB at ~46 GB/s, read-issue bound on 8 units. Q6, partly |
| Routed products (joined `gate` / `up` 40, alone 80) | 64-77 | 60 / 31 | 55 / 20 | starve 50-68%, readers' output wait 68-78%: GDDR-bound, the expected limiter |
| Delta rule `float_mul + float_matmul` (31) | 96 | 56 | 34 | **tail 90%**: units wait at the end for the slowest; `float_sub + float_mul` tail 73% |
| Shared expert's gate (`float_matmul + float_cast + sigmoid`, 40) | 1 | 29 | 29 | issue 38%, starve 45%: one unit's `K` stream |
| The column sum (`float_sum_dim`, 41) | 10 | 39 | 31 | kernel 48%, starve 37% |

- **The tail is the biggest single fix in a read:** spread over units as `down`'s columns are, it would be ~25 us
  instead of ~129 (P1), about **-100 us a read, ~-8 ms of spans**.
- **`down` and the shared gate starve on few units.** A bit-equivalent fix needs more reads in flight on one unit's
  `K` stream (Q6); split-K is the contract lever.

### 1.7 `Tt` against `TtBackend` (P3 `1796846224`, `2c1d744`)

`Tt` has 726 fewer ops (5,700 against 6,426; fused at build: 6,822 `tt_chain` with 10,185 ops in them, 720
`tt_silu_mul`, 270 `tt_sigmoid`, 180 `tt_silu`) and is +0.9% slower (B1/F1, B2/F2). P3: **2,887 entries** (5,610
ops on `2c1d744`), 82.13 ms of spans, barrier and control 27.1%.

| Component (card 0) | `TtBackend` P1 us a block | `Tt` P3 us a block | Step ms |
|---|--:|--:|--:|
| Hyper-connection read (81) | 325 | 288 | -3.0 |
| Gated DeltaNet + write (30) | 868 | **1,034** | **+5.0** |
| MoE + write (40) | 580 | 525 | -2.2 (part the tree's) |
| Attention + write (10) | 453 | 409 | -0.4 |

**`Tt` loses in one place: the DeltaNet's q / k widening.** The two entries `float_repeat_dim + rms_norm` and
`float_repeat_dim + float_expand` (row gather lists on 32 units) take **122 and 117 us** on `Tt` against 28 and 17
on `TtBackend`. On `Tt` they write nothing (`writes` 0), their writer waits 38-43 us, and they wait 65-67 us at
their barrier. Over the step's 61 such entries: **7.44 ms against 1.26 (+6.2 ms)**. Everywhere else the fusers win
about 6 ms (the reads -3.0, the MoE, attention and the rest of the DeltaNet). So `Tt` without this loss would be
about **-6 ms (-7%)** against `TtBackend`: Q8.
Cause unproven. The outputs probably stay resident for the fused chain that follows, and the entry waits for that
L1 range's earlier reader.

### 1.8 Prefill (P1)

| Trace | Ops | Entries | GDDR a card | On the card a replay | Stamped |
|---|--:|--:|--:|--:|--:|
| `Chunk(8)` | 11,580 | 7,061 | 997 MB | 279.1 ms | 930 (13%) |
| `Chunk(16)` | 16,380 | 10,436 | 1,779 MB | 434.1 ms | 2,027 (19%) |

- **A chunk's entries grow with its rows:** 10,436 for 16 rows against decode's 3,209. Two per-row loops in the model
  cause it:
  - the router, `(0..t).map(|i| x_i · W).sum_dim(0)` (`qwen4::model::moe`): three ops a row a visit, about 1,900 ops
    a `Chunk(16)`;
  - the delta rule's recurrence (`qwen35::GatedDeltaNet::forward`): about 13 entries a token a layer, about 6,200
    a `Chunk(16)`.
- The stamped 13-19% show `broadcast/expand` lists (166 entries, 9.4 ms of `Chunk(8)`'s stamped 43.9), masks
  (`broadcast/expand + float_mask_fill`, 45 entries, 4.6 ms) and products.
- A full chunk census needs more replays: `TT_GEN_PREFILLS` well above 40.
- Qwen4's chunk captures are planned. They do not hit Inkling's "op N's transfer side grows past a batch's room"
  fallback.

### 1.9 Four layers on card 0 (the loop's fast proxy)

`TT_QWEN4_LAYERS=4 TT_GEN_SAMPLES=6`, card 0, performance contract, `2c1d744` plus this plan's bench changes, one
run each (not ABBA). Four layers are three DeltaNet layers and one attention layer, 8 hyper-connection reads and
the final mixer read, plus the full head (248,320 × 2048 BF16, ~1 GB, ~2.2 ms at 470 GB/s). A run takes ~50 s
against ~8 min for 40 layers.

| Run | Backend | Residency | Decode step ms (p10-p90) | `Step(64)` ops | entries | Run |
|---|---|---|--:|--:|--:|---|
| L4B | `TtBackend` | planned | **10.69** (10.62-11.13) | 714 | 685,193 | `1796808611` |
| L4F | `Tt` | planned | **10.41** (10.30-11.58), -2.6% | 636 (-11%) | 646,682 | `1796815257` |
| L4R | `TtBackend` | off (`TT_RESIDENCY=0`) | **11.15** (11.03-11.28), +4.3% | 714 | 792,055 | `1796820377` |

- **The proxy works for the loop.** A card's first timing is a 50 s run. The full step on two cards confirms it.
  The proxy over-weights the head (~2.2 ms of 10.7) and has one attention layer in four, as the model does.
- **`Tt` wins on one card at four layers** (-2.6%, one run each, its p90 wide), where it lost 0.9% on 40 layers on
  two cards (B1/F1, B2/F2). The fusers take out the same 11% of ops in both. So the loss is the mesh's or the
  depth's, not the fusers'. P3 profiles `Tt` on two cards to find it (Q8).
- **Residency is worth 4.3%** on the four-layer step (entries -13.5%). It is on by default. Cards that change an op's
  outputs must keep residency on them (step278's `trace_footprint` style check).

## 2. Regime

| Test (skill, Phase 2) | Measured | Verdict |
|---|---|---|
| Floor against the step | 8.0 of 76.8 ms (10.4%) | 90% above the floor |
| Weight stream made free | -12.0 ms (-15.6%) | GDDR is on the critical path only inside the products; 84% of the step is not weight traffic. Not shadowed |
| Trigger 1, structural tax >= 25-30% | barrier + control 24.8% of spans; glue entries 31% of spans, 57% of entries | **Fires** |
| Trigger 2, a proven local win regressing end to end | `Tt`'s fusers take out 11% of the ops and the step is 0.9% slower: the fused DeltaNet's q / k widening entries wait 65 us each (+6.2 ms, P3) | **Fires** |
| Trigger 3, small ops at full per-op cost | 1,975 of 3,209 entries under 20 us (22.8 ms); a hyper-connection read is 9.3 entries and 325 us for 32 KB of activations and 4.7 MB of weights | **Fires** |
| Trigger 4, control flow against static execution | multi-stream residuals (four streams, 80 reads and writes a token); routing chosen on the card; the PLE's host lookups; a chunk's per-row router and per-token recurrence | **Fires** |

**The step as a whole is a coupled valley** (all four triggers). It is Inkling's valley, with one difference: a third
of Qwen4's step is the hyper-connection reads and writes, which are **small, regular, and repeated 81 times**. That
makes them the greedy loop's best ground. Each card below takes out a fixed group of entries per read, layer or
visit, inside today's execution model, measured alone. The per-entry floor (6.4 us an entry, ~25% of spans) is the
[vertical slice](#4-the-vertical-slices)'s.

## 3. Hypothesis cards, ranked

Every card states:

- its target span, from section 1 with its run;
- **entries a step it takes out**;
- the second workload it serves (ADR 0001);
- its numeric contract;
- the predicted end-to-end gain on two cards (replicated work gains the same on one);
- the kill line;
- the [failed-approaches](../learnings/failed-approaches.md) row it was checked against;
- risk and gates.

**Kill line** (owner, 2026-12-09, shared with Inkling):

- A measured gain under **1%** of the target step or chunk sends the card to the backlog with its row, unless it
  unblocks a coupled card.
- A regression over **0.5%** on any other default does not land. The other defaults are Inkling one card and two,
  Qwen3.5-4B, the 1.7B, and Qwen4's prefill when the card targets decode (or decode when it targets prefill).

**Ranking.** Cards are ranked by expected return on investment: predicted ms × confidence ÷ work left.

**Rule of thumb from the census:** 100 entries taken out ≈ 0.64 ms, plus the data they moved.

| Rank | Card | Target | Entries a step | Predicted gain | Work | Risk |
|--:|---|---|--:|--:|---|---|
| 1 | Q2 The read's `down` and `inject` as one product | decode, prefill | -80 to -160 | **-5 to -7.5 ms (7-10%)**, P2: the tail is `inject` on one unit | low (model-level concat) | low-medium |
| 2 | Q1 `GroupedNorm` as one op, `1 + w` made once | decode, prefill | -240 to -330 | -5.5 to -7.5 ms (7-10%) | low-medium: 2D `γ` in `rms_norm` | low-medium |
| 3 | Q5 The DeltaNet's q / k norms and widening as one op each | decode, prefill | -200 to -270 | -2 to -3 ms (2.5-4%) on `TtBackend`; also takes out `Tt`'s 6.2 ms loss (Q8) | medium (Inkling's E2'; the widening a view) | medium |
| 4 | Q8 Qwen4 on `Tt` | decode, prefill | -726 ops | -4 to -6 ms (5-8%) once the widening's wait is gone (P3) | medium: Q5's view, or the wait's cause | medium |
| 5 | Q3 The hyper write as one chain op | decode, prefill | -160 to -240 | -2.5 to -3.5 ms (3-4.5%) | low once Inkling's C4 lands | medium |
| 6 | Q4 The router as one F32 row-by-matrix op | decode, **prefill** | -40 a step; **~-1,900 a `Chunk(16)`** | -1.5 to -2.5 ms decode (2-3%); prefill 10-20% | medium: a new op (shared with Inkling) | medium |
| 7 | Q7 The delta rule as one joined op | decode, **prefill** | -360 a step; ~-6,000 a `Chunk(16)` | -6 to -9 ms decode (8-12%); prefill 25-40% | high | high |
| 8 | Q6 Thin products read faster (`down`, the shared gate, the column sum) | decode | 0 | -1.5 to -3 ms (2-4%): P2 shows them partly starving | medium-high (mover) | medium-high |
| 9 | Q9 The routing softmax as one entry | decode | -120 | -0.8 to -1.1 ms (1.0-1.4%) | low | low |

Q1, Q2, Q3 and Q5 compose to about **-900 entries (28%) and -15 to -21 ms (20-27%)** if each lands near its
prediction; Q8 adds `Tt`'s fusers on top (-726 ops). Q7 is the largest single card, and the riskiest.

### Q1. `GroupedNorm` as one op, `1 + w` made once

- **Span:**
  - The norm of every read: a repack into `[4, 2048]`, the statistic in five ops, `w + 1` **computed every step**, a
    reshape's repack, the scale. That is **405 entries, 9.04 ms, 112 us a read** (P1, 81 reads, plus the PLE's own
    norm).
  - `hyper::GroupedNorm::forward` composes it: `x · x`, `mean_dim`, `+ eps`, `sqrt`, `recip`, `×`, `w + 1`, `×`.
- **Lever:**
  1. The norm is a row norm of `[4, 2048]` with a `γ` that differs by row (the four streams' `1 + w`). Give
     `burn_tt::rms_norm` a `γ` over the last two dimensions (rows × width), so it is one op: one statistic job a
     row, column-broadcast scale, `γ` per row.
  2. Hold `1 + w` in F32 from load, as `qwen35::CenteredNorm::shift` does (the same F32 addition, made once).
- **Entries:** 5 a read to 1-2: -240 to -330.
- **Predicted:** a native multi-row norm of 4 × 64 tiles at ~20-30 us, against 112. That is **-5.5 to -7.5 ms
  (7-10%)**, on one card the same. Prefill: the same per row.
- **Second workload:** every hyper-connection model; Qwen3.5-4B's and Inkling's per-head norms (rows × `γ`), with
  Inkling's E2' (a small multi-row statistic and its apply as one op). Q1 and E2' are one op.
- **Contract:** bit for bit only if two things hold:
  - the native statistic sums each row in `mean_dim`'s order;
  - its divide is the composition's `recip` then multiply. `rms_norm`'s doc says it is bit for bit Burn's
    `RmsNorm` (`x / sqrt(…)`); `GroupedNorm` multiplies by `recip(sqrt(…))`.

  The first gate (ttsim, then card 0) compares the two bit for bit. If they differ, the native op takes the
  composition's form, or the card is a contract lever.
- **Checked:**
  - "Residual add + RMSNorm as one op" (deleted: every unit needs the whole sum). This card fuses no add.
  - "RMS statistic reading rows thin" (a row costs per read).
  - "RMSNorm's statistic in groups of rows". The rows here are whole and few (4).
- **Risk:** low-medium.
- **Gates:** a new `stepNNN` (the grouped `γ` against the composition, bit for bit, ragged rows); `silicon_tp_qwen4`;
  `step305_qwen4`; Qwen3.5-4B's and Inkling's decode unchanged (0.5%); conformance for the burn-tt change.

### Q2. The read's `down` and `inject` as one product

- **Span:**
  - `down` (`[8192, 256]`, 8 output tiles, so 8 units each reading all of `K` = 256 tiles): 48 us a read, 3.85 ms.
  - The tail entry: the stream mean, then `inject` (`[8192, 4]`: **one** output tile on one unit, 256 `K` tiles in
    series), `/ s`, sigmoid, `× 2`: **128.6 us a read, 10.42 ms**.
  - Both products take the same `A` (`xn`) and the same `/ s`.
- **Lever:**
  - Concatenate `inject`'s columns onto `down`'s at load (`[8192, 260]`, the precedent `qwen35`'s `in_proj`
    `concat`). One product of 9 output tiles on 9 units runs `inject`'s column alongside `down`'s instead of after it.
  - Then split: columns `0..256` to silu and `up`, `256..260` to sigmoid and `× 2`. The split is at a tile boundary,
    so it is a view.
- **Entries:** the tail loses its product job; about -80 entries, more if the mean then joins `up`'s entry.
- **Predicted:** **-5 to -7.5 ms (7-10%)**. P2 shows the tail is `inject`'s serial `K` on one unit: unit 0 runs 9
  batches, the other 63 units 2 each, the slowest unit 121-147 us against a mean of 23-52. As `down`'s ninth column
  it runs beside the other eight (~48 us, already paid). The tail then keeps the means and the SFPU tail, ~25 us:
  about -100 us a read, 81 reads.
- **Second workload:** every pair of products sharing `A` and format: Inkling's shared-input projections (backlog,
  -2 to -3 ms), the 1.7B's `q | k | v` (already one). The mechanism is `tt_models::quant`'s `concat`, model-level.
- **Contract:** bit for bit. Each output column is the same `K`-ordered dot product, under the block choices'
  bit-equivalent set (ADR 0005).
- **Checked:** no row. The split-K row is not this (no `K` split).
- **Risk:** low-medium (`down`'s nine columns on nine units must not slow `down`'s 48 us). **Gates:**
  `silicon_tp_qwen4`, `step305_qwen4`.

### Q3. The hyper write as one chain op

- **Span:** `x + (y ⊗ w)`. `y` (`[2048]`) is spread over four streams; `w` (`[4]`) is a scalar a stream, so a scalar
  per 64-tile block of the `[8192]` row. Today 3-4 entries a write: **294 entries, 4.26 ms**.
- **Lever:** Inkling C4's chain operands:
  - a **spread operand** (`y` read once a stream);
  - a **column-block operand** (`w_s` chosen by the tile's block);
  - the add.

  That is one chain op a write, built in C4 for the MoE glue's `act × w_expert`.
- **Entries:** -160 to -240. **Predicted:** -2.5 to -3.5 ms (3-4.5%).
- **Second workload:** C4 is the generic lever; this is its second workload, and multi-stream residuals generally.
- **Contract:** bit for bit (the same F32 multiply and add an element).
- **Checked:** C4's first verdict (+1.5% as built, its split-reshape alias took the QK L2 clip from its fuser;
  fix in progress); G2.2's lead row. **Built after C4 lands**, on its operands.
- **Risk:** medium. **Gates:** as C4's, plus `silicon_tp_qwen4`.

### Q4. The router as one F32 row-by-matrix op

- **Span:**
  - Decode: the router's `x · W` written as a 2 MB F32 `[2048, 256]`, then read back by its column sum (40 us on 8
    units). About 65 us a visit, **~2.6 ms a step**.
  - Prefill: the same three ops **a row** (`narrow`, multiply, `sum_dim`), about 1,900 ops a `Chunk(16)`.
- **Lever:** one op computes `t` rows' F32 logits, each column's products summed on the SFPU in `sum_dim`'s order (the
  order the model's doc keeps, so the 8th and 9th experts never swap). It reads `W` once (2 MB, 4.5 us) and writes
  nothing between.
- **Entries:** -40 a step; about -1,900 a `Chunk(16)`.
- **Predicted:** -1.5 to -2.5 ms decode (2-3%). A chunk: -10 to -20% (P1's chunk coverage is too thin to say more).
- **Second workload:** Inkling's router (backlog, 1.7 ms span), the same model code.
- **Contract:** bit for bit, if the column sums keep `sum_dim`'s order. The specification model proves the order
  first.
- **Checked:** "the router as an FPU F32/TF32 product" is a contract lever (Inkling), not this.
- **Risk:** medium. **Gates:** a new `stepNNN` against `sum_dim` bit for bit; `silicon_tp_qwen4`;
  `silicon_tp_inkling`.

### Q5. The DeltaNet's q / k norms and widening as one op each

- **Span:**
  - q and k's L2 norms: `rms_norm` in three entries each (repack, statistic, apply), each with its scale.
  - q and k widened from 16 to 32 heads (`repeat_dim`, `expand`, 5 entries).
  - Together 11 entries, ~180 us a layer, **~5.4 ms**.
- **Lever:**
  - Inkling's E2', a small multi-row statistic and its apply as one op (shares Q1's op).
  - The widening made a read view (a head read twice) instead of a copy.
- **Entries:** -200 to -270. **Predicted:** -2 to -3 ms (2.5-4%).
- **Second workload:** Qwen3.5-4B (the same `GatedDeltaNet`), Inkling's E2'.
- **Contract:** bit for bit (as Q1's).
- **Checked:** E2' (Inkling, ranked, not built); "RMS statistic reading rows thin".
- **Risk:** medium. **Gates:** `step305_qwen4`, Qwen3.5-4B's gates, `silicon_tp_qwen4`.

### Q6. Thin products read faster

- **Span:** products with few output tiles read `K` in series on few units:
  - `down` (8 units, 2.2 MB in 48 us, ~6 GB/s a unit; P2: issue 38%, starve 31%, kernel 31%);
  - the shared expert's gate (1 unit, 29 us; issue 38%, starve 45%);
  - the router's column sum (10 units, 39 us; kernel 48%, starve 37%).

  Together ~5.5 ms a step. `inject` (1 unit) goes to Q2.
- **Lever, in the contract:** a unit's `B` stream for a `K`-serial product read further ahead (more reads in flight,
  larger entries). The order is unchanged. P2: they starve a third of the time, so about a third is this card's.
- **Entries:** 0.
- **Predicted:** -1.5 to -3 ms (2-4%).
- **Second workload:** every GEMV with few output tiles: Inkling's two-unit `[64, 4608]` controller products (96
  entries, 3.09 ms), LoRA-style low-rank pairs, gates.
- **Contract:** bit for bit.
- **Checked:**
  - R1a (a lower in-flight cap helped batched attention's reads). This is the opposite case, one unit's stream.
  - "More units for Inkling's routed products" (columns, not `K`).
  - Split-K (parked, "revisit for `K >> N`"): the contract lever below.
- **Risk:** medium-high (mover). **Gates:** the mover's read gates if `mover.rs` changes, `silicon_tp_qwen4`.

### Q7. The delta rule as one joined op

- **Span:** a DeltaNet layer's state update and read-out: decay, `k S`, `v - k S`, `β`, `S + kᵀ δ`, `q S`. About 13
  entries and ~300 us a layer (barriers of 24-26 us on two of them), **~9-11 ms a step**. In a chunk, the same
  **once a token**: about 6,200 entries a `Chunk(16)`.
- **Lever:** one op a layer, each head's `[128, 128]` F32 state (64 KB) through L1 once:
  - read, decay, `k S`, the correction, the rank-1 update, `q S`, write back;
  - 32 heads on 32 units;
  - in a chunk, the tokens in order inside the op.

  Built as a joined op of the same sub-ops in the same order (Inkling's L2 "a joined op keeps its parts ordered",
  `1b6963d`).
- **Entries:** -360 a step; about -6,000 a `Chunk(16)`.
- **Predicted:** -6 to -9 ms decode (8-12%); prefill -25 to -40%.
- **Second workload:** Qwen3.5-4B (roadmap: "the delta-rule step in fewer ops", ~25 non-product ops a layer; tt-metal
  ~10).
- **Contract:** bit for bit as a joined op of the same sub-ops. A chunkwise (WY) form changes order: a contract
  lever.
- **Checked:** no row; the roadmap item is open.
- **Risk:** high (products inside a joined op, L1 state, a new op). **Work:** high. A slice-sized card; see section 4.
- **Gates:** a new `stepNNN` against the composition bit for bit (decode and a 16-row chunk), `step305_qwen4`,
  Qwen3.5-4B's gates, `silicon_tp_qwen4`.

### Q8. Qwen4 on `Tt`

**Done 2026-12-22: `Tt` is Qwen4's default** (bench, plans, whole-model agreement gates; `TT_GEN_FUSION=0` gives
`TtBackend`). The 4-layer 1,024-row chunk on the card, A B B A on card 1: 152.88 -> 149.07 / 148.95 ms a replay
(-2.5%), the same tokens; the composed hyper injection sigmoid made native (`burn_tt::sigmoid`, step425).
[log](../learnings/performance-log.md#qwen4-35b-a3b-on-tt-burn-fusion-by-default-four-layers-a-1024-row-chunk-kept-2026-12-22-card-1).
The December text below is history.

- **Span:** the whole step. `Tt` takes out 726 ops (-11%) but measures +0.9%. P3 (section 1.7): its fusers win ~6
  ms, and the DeltaNet's q / k widening entries lose 6.2 ms (122 / 117 us against 28 / 17, a 65 us barrier and a
  40 us writer wait each, nothing written).
- **Lever:** either remove the entries (Q5's widening as a read view: the loss goes with them), or find the wait. A
  resident output handed to a fused chain probably waits for that L1 range's earlier reader. First step: `Tt`'s
  four-layer proxy with `TT_PROFILE_DETAIL=pipeline` and `TT_PROBE_BARRIERS=<dir>` (which producer each of those
  two entries waits for).
- **Second workload:** every model on `Tt`.
- **Contract:**
  - `Tt`'s bits differ from `TtBackend`'s: the roadmap's sigmoid item (burn-fusion hands `Tt` Burn's composed
    sigmoid, native only where a chain sees the whole composition).
  - Q8 lands only with that item fixed, or with `Tt` gated against HuggingFace as today's whole-model gate does.
- **Predicted:** -4 to -6 ms (5-8%) against `TtBackend`. The four-layer proxy already shows `Tt` -2.6% on card 0
  (section 1.9). **Risk:** medium.

### Q9. The routing softmax as one entry

- **Span:** 4 entries a visit (two reductions, two SFPU passes on 1-8 units): 160 entries, 1.51 ms.
- **Lever:** one entry a visit (a 256-wide row on one unit).
- **Predicted:** -0.8 to -1.1 ms (1.0-1.4%).
- **Checked:** "softmax as one op a tile row" (`TT_SOFTMAX_ROWS`, slower on long prefill rows). A decode row of 256
  is a different case; that row has no retry condition, so this card says why it differs.
- **Second workload:** Inkling's router.
- **Risk:** low.

### Backlog (each with its promotion condition)

| Item | Measured span | Why backlog | Promote if |
|---|---|---|---|
| The stream layout's repacks (`[8192]` ↔ `[4, 2048]`) | part of 460 repack entries (5.97 ms) | Q1 takes the norm's; the rest is in Q2's tail | after Q1-Q3, the census still shows them |
| Parameter-only subexpressions made once at capture (generic constant folding) | Q1's `1 + w` (82 entries); others not found in P1 | model-level `prepare` covers today's cases | a second model shows one |
| The non-expert matrices split across the two cards (column splits, bit for bit) | floor 7.99 → ~5.3 ms | the step is op-bound (A1: -15.6%) | the products dominate after the slices |
| A third, longer chunk (`Chunk(32)`) | 2.1 GB at 16 rows; 7.5 GB free | build time and GDDR for a per-row-bound chunk | after Q4 and Q7 |
| The routed products' 20 us barriers | 2 × 40 a step, ~1.6 ms | Inkling's slice joins them | the slice stalls |

### Contract levers (not in the loop)

Each changes an order or a format, so each is a named contract with an oracle gate (top-1 / top-5 and PCC against
HuggingFace, `silicon_tp_qwen4`), decided by the owner:

- **Split-K for thin products:** the read's `down` and `inject` (`K` = 8192, `N` = 256 and 4), the shared gate. The
  split-K row's retry condition, "revisit for `K >> N`", is met. Predicted -5 to -9 ms. Q6 first.
- **The chunkwise (WY) delta rule** for prefill.
- **The router as an FPU product:** refused by the model's own reason (TF32 operands swap the 8th and 9th experts).
- **BFP4 experts on two cards** (a quality trade).

## 4. The vertical slices

The coupled valley's floor is per entry: 6.4 us of barrier and control an entry, at 3,209 entries. No local card
reaches it. Two slices, triggered by the stop rule (section 5), not before:

- **Inkling's MoE visit as one joined op domain** ([inkling-vertical-slice.md](inkling-vertical-slice.md)). Qwen4 is
  its second workload: the joined `gate` and `up` already reach `moe::routed_experts`.
- **Qwen4's own: one layer's streams resident in L1.** The four streams (32 KB F32) stay in L1 across a read, the
  block and its write, and the read and write become sub-ops of one domain. The headroom:
  - the read and write are 37% of the step;
  - their bytes are ~10 us a read;
  - after Q1-Q3 the remaining entries times the entry floor give the slice's prize.

  The slice must first show a one-layer gate (bit for bit) before the model.

## 5. The loop

Take the top card and run it through this checklist. A card is one change: one variable, one ABBA.

- [ ] Pick the top-ranked card. Re-read its failed-approaches check.
- [ ] Isolate it: its op's own gate (`stepNNN`) on ttsim when it adds an op, mover or firmware behaviour, then card 0.
  Use the four-layer proxy (section 1.9) on card 0 for a first timing.
- [ ] Change one variable behind no knob longer than the ABBA (a knob that loses is deleted with its row).
- [ ] ABBA on release silicon:
  - `qwen4_traced_generation` with `TT_TOPOLOGY=tp:0,1` and `TT_GEN_PREFILLS=3` (prefill cards: `TT_GEN_PREFILLS`
    and the chunk's own ABBA);
  - the same `TT_BLOCK_CHOICES=target/qwen4-loop/blocks.tsv`, `TT_PROBE_TRACE_DIGEST=1`;
  - compare with `cargo xtask bench-diff`.

  Report **entries a step** beside ms (the profile's `Step(64)` section). A change meant to leave traces unchanged
  shows equal digests, but digests include programs' store addresses, so compare op and entry counts too.
- [ ] Keep (1% or more on its target, nothing else over 0.5% worse) or kill: a killed card's row in failed-approaches,
  with its knob and code deleted in the same commit.
- [ ] Run the gates (below), then update the scoreboard row and a performance-log section.
- [ ] Profile again (P1's settings), re-derive sections 1.4-1.5, re-rank.

**Card time.** Every silicon run takes `flock /mnt/nvme/tt-cards.lock` (shared with the Inkling loop). A two-card
Qwen4 bench is ~8-10 min plus the wait; a profile ~30 min.

**Gates for each landed change:**

- `silicon_tp_qwen4`: four layers bit for bit against the oracle on `TtBackend`; the whole model's top-1 and PCC
  against HuggingFace;
- `step305_qwen4` on card 0;
- `step12_mnist` on card 0 (arithmetic or routing changes);
- `cargo xtask conformance --release` for burn-tt changes;
- the mover's read gates for `mover.rs`; firmware lints with and without `profile` for firmware changes;
- the 0.5% guard: Inkling's two configurations (`inkling_traced_generation`), Qwen3.5-4B and the 1.7B decode benches
  on card 0, for changes outside `qwen4/`.

Gates run without `--include-ignored` (probes after a 10% gain or at the loop's end). Never alongside conformance or
another model gate on the 62 GB host.

**Stop rule.** Stop the greedy loop when either holds:

- the step minus its floor (~69 ms today) is less than the next card's kill line in ms; or
- a coupled-valley trigger fires on the re-ranked breakdown: barrier and control at least 25-30% of the spans with no
  remaining card predicting 1% or more, or a card that wins in isolation regresses end to end (Trigger 2).

Then start the [vertical slices](#4-the-vertical-slices). On today's numbers the first condition is far off. The
second needs Q1-Q5 taken first, because the per-read glue is where the greedy cards are.

## 6. Loop 2: the recurrence and the n-gram path (2026-12-15)

Scope (owner, 2026-12-15): only what Inkling does not share, so the two loops never touch the same code:

- the Gated DeltaNet's recurrence (`qwen35::GatedDeltaNet::forward`; second workload Qwen3.5-4B);
- the PLE n-gram path (`qwen4::ple`, `Qwen4::host_input`, the generator's host rows; ADR 0007).

The tree is `qwen4-loop` merged with `inkling-loop` `3867187` (C4-C8, E1/E2', P0, slices 1-5): `21e9d34`.

**Measurement (2026-12-15):** every silicon run goes through Inkling's loop tool with this loop's workload file,
[`qwen4-codesign-loop/`](qwen4-codesign-loop/) (`loop.toml`, the pinned `blocks.tsv`, the `runs.tsv` ledger), under
the same verification protocol ([`PROMPT.md`](qwen4-codesign-loop/PROMPT.md)): two cards decide; B A first, A B only
within 0.3 ms of a line; the 56-token prefill in the same runs; batched items behind knobs, one ABBA a batch.

### 6.1 Baselines on `21e9d34`

| Run | What | Decode step ms (p10 / p90) | Run |
|---|---|--:|---|
| L4M | four layers, card 0, `TtBackend`, warm rows | **9.946** (9.837 / 10.441), against L4B's 10.687 on `2c1d744`: -6.9% | `1797294458` |
| B5 | 40 layers, two cards, `TtBackend` | **72.983** (72.712 / 78.053) | `1797295719` |
| B6 | the same | **73.068** (72.860 / 78.419) | `1797297036` |

**On `21e9d34`: 73.03 ms a step on two cards (13.7 tokens/s), -3.8% against B3/B4's 75.94** (Inkling's C4-C8, E1/E2',
P0, slices 1-5). Load 134.6 s, build 331.8 s (B5).

### 6.2 The n-gram lookup on the host (`qwen4_host::the_cold_probe_evicts_the_rows_and_times_the_lookups`)

A step's rows depend on the token the step before chose, so the lookup sits between two replays on the critical
path. The bench repeats one prompt, so its rows were always in the page cache; a served sequence's new n-grams are
not. The probe `TT_PROBE_NGRAM_COLD=1` (`NgramRows::probe_evict`) drops the table's rows from the page cache (unmapped
from the process with `MADV_DONTNEED`, then `POSIX_FADV_DONTNEED`; `mincore` shows 1,284 -> 10 resident pages) before
every generation. Host-timed, release, 64 tokens of the prompt set, 2026-12-15 (other work on the host; medians):

| Lookup | a step's 16 rows, cold | warm | a 16-token chunk's 256 rows, cold |
|---|--:|--:|--:|
| As built (readahead, one fault after another) | **4.47-4.94 ms** (p90 4.8-11 ms) | 22 us | 27-68 ms |
| `MADV_RANDOM` | 1.29-1.38 ms | 22 us | 6-16 ms |
| `MADV_RANDOM`, 4 threads a step | 0.48 ms | 144 us (spawns) | 8-11 ms |
| **`MADV_RANDOM`, every row `MADV_WILLNEED` first, then read in order** (kept) | **0.17-0.18 ms** (p90 0.22-0.28) | **31-44 us** | 7.8 ms |

- **N1, the hash made once** (`Qwen4::hash`): `NgramHash::new` is 16 prime searches from 10^7, **97 us**, and ran on
  every step. Kept; the same ids.
- **N2, the table read at random with every row's read issued first** (`NgramTable::open` / `lookup`): a cold step
  **~25x** faster (4.5 -> 0.18 ms, about 6% of a 76 ms step), a warm one +9-22 us. Kept; the same bytes. The card
  measures it in 6.3.
- **N0, the meter:** profile mode's replay table has a `host inputs ms` column (`burn_tt::profile::host_inputs_took`,
  noted by `generate::host_rows`): the host's time making the rows a replay waits for.

### 6.3 Slice B's bound (the rows as a late input)

After N1 and N2 the host's part is ~0.03 ms warm and ~0.2 ms cold a step. What a late input would hide is that plus
the rows' input write (one `[1, 1, 2048]` F32 upload). The window is the embedding and layer 0 (~1.5-2 ms). Its
build waits for the profile's `host inputs` and `input write` columns and the cold arm on the card (`l4c`, `p4`):
under 1% of the step cold, it is reported to the owner and not built (plan rule).


### 6.4 Slice A: the delta rule as one op, its state in L1 for the layer's whole recurrence

**Keeping the state in L1 across steps is out (2026-12-15).** Nothing keeps a tensor in L1 from one replay to the
next:

- `tt_isa::l1::TRACE_ARENA` is per replay;
- planned residency leaves out tensors read first or read and written (`residency.rs`);
- `tensor::Placement` is GDDR only.

It would not fit either. 30 layers × 2 MB F32 is 60 MB a card (the DeltaNet is replicated on both cards), about
512 KiB a unit, against the ~100 KB a unit that products can give up without narrowing (`planned-l1-residency.md`,
`residency-region.md`). And it would win little: Qwen3.5's state traffic is ~0.2 ms a step (`new-architectures.md`).
The cost is the recurrence's entries.

**Retry if** a session-wide L1 region, an L1 tensor type and in-place operand reads exist, and the state fits in it
(fewer recurrent layers a card, or a split of heads over cards).

**The op.** `tt_kernels::delta_rule`, built like `attention::attention_rows` (one job a head, a chain of kernel steps
over L1 slots, B gathering on NoC0, NC writing on NoC1). Each head's `S` (`[kd, vd]` F32, 64 KB at 128 × 128) is read
once, kept in an L1 slot through every token of the call, and written once. For each token, in the composition's
order:

1. `S = S × decay` (SFPU `MUL`, column broadcast);
2. `p = k S` (`matmul_kernel_with`, `LiveRows::Eight`);
3. `d = (v - p) × β` (SFPU `SUB`, then `MUL`);
4. `S = S + kᵀ d` (a `K` = 1 product, then SFPU `ADD`);
5. `o = q S`.

`o` is written as each token's row.

- **Inputs:**
  - the state `[vh, kd, vd]`, in place: in the op's reads and writes, as `short_conv`'s state is;
  - q and k `[t, kh, kd]` **unwidened**: v-head `h` reads k-head `h / (vh / kh)`, so `widen`'s `repeat_dim` copies
    go;
  - v `[t, vh, vd]`;
  - decay and β `[t, vh]`.
- **Bit for bit with the composition by construction:**
  - the same kernel builders: products in `MatmulMode::Fast` (`Tf32FromFp32`, HiFi4, F32 Dst, F32 pack), A to SrcB
    and B to SrcA as `matmul.rs` routes them, `K` ascending; element-wise SFPU `SFPMAD` with the same broadcast
    kinds;
  - the same operands, because a widened head and a column broadcast carry the same values;
  - both contracts compute this identically today (`Numerics` changes no op).
- **Gate.** `stepNNN_delta_rule` (ttsim, then card 0) compares the op against the composition with the op off, bit
  for bit, for:
  - decode (t = 1);
  - a 16-row chunk with padding rows (decay 1, β 0);
  - Qwen4's and Qwen3.5-4B's head shapes;
  - signed zeros and subnormals in `S`.

  Negative control: a decay one ulp off must differ.
- **Routing.** `burn_tt::delta_rule(..) -> Option<..>` dispatches by backend as `burn_tt::rms_norm` does: `TtBackend`
  directly, `Tt` through a `CustomOpIr`. Elsewhere it gives `None`, and `GatedDeltaNet::forward` keeps its
  composition (burn-flex's oracle). No host fallback.
- **Entries.** A decode layer's ~13 recurrence entries plus the widening's ~5 become one. A `Chunk(16)` loses ~13
  entries a token a layer (~6,000).
- **Predicted:** -6 to -9 ms a decode step on two cards, and -25 to -40% a chunk. 6.1's profile (`p4`) re-derives the
  recurrence's span on `21e9d34` before the build.
- **Kill line, second workload and guard:** ≥1% on the two-card step; Qwen3.5-4B decode (card 0) not worse than 0.5%;
  Inkling's guard only if shared `tt-kernels` code changes.

**Status (2026-12-15).** Built on `qwen4-dev`: `tt_kernels::delta_rule`, `Session::delta_rule_with`, the engines'
`delta_rule` (one card, two cards replicated, the simulator), `burn_tt::delta_rule` (`TtBackend`, `Tt` as a custom op;
in place where the capture owns the state), called by `GatedDeltaNet::forward` for a decode step, the composition
extracted as `qwen35::delta_rule_composed`. Gate `step325_delta_rule`, on ttsim and card 0 (`1797297845`): the state
bit for bit the exact model and the composition, signed zeros and subnormals included; the outputs within the group
adder's bound; `Tt` equal to `TtBackend`; traced, in place, **2 ops a step against the composition's 12-16**. The
negative control (one head's decay one ulp off) moves that head alone.

**Found on the way:** after traces are captured and dropped, Inkling C2''s ragged row gather can read padding it
claims zero from a stale kept zero row (`step325_delta_rule::the_composition_is_right_after_dropped_traces`,
ignored, reported to inkling-loop): the composition's `k^T d` wrong in 2,123 of 18,432 values. The one op takes no row
gather.

**The chunk form (2026-12-15, `qwen4-chunk`):** a prompt chunk's tokens run in order inside the one op, each head's
state in L1 across them (a token's gather waits for the previous token's kernels within a job:
`Session::execution_groups`, `op::RELEASED`). `GatedDeltaNet::forward` takes it for every chunk (padding rows decay
1 and write 0, as the composition's). `step325` on ttsim: chunks of 4 and 3 tokens bit for bit the composition; the
state the exact model's with `k S` the card's plain product (over five tokens the group adder's model, a few ulps off
`k S`, moved one column of one head by up to 294 ulps); traced, **a 4-token chunk 2 ops against the composition's
36-48**.

### 6.5 Slice B: the n-gram rows as a late input (spec, 2026-12-15; not built, 6.6)

**What it can win.** After N1 and N2 the host's part of a step's rows is ~31 us warm and ~0.18 ms cold; the rest is
their input write (the host tilizing `[1, 1, 2048]` F32 into the pinned ring, 64 tile slots for 8 KB) and the upload
landing before the replay's `CALL`. A late input moves all of it after the replay starts, behind the embedding and
layer 0. **Its bound is read from the `l4` profile's replay table** (`host inputs` + `input write` columns) and the
cold arm; under 1% of the two-card step it is reported to the owner before it is built.

**The mechanism (no firmware change: every op exists).**

- **On the card, captured once** (`Session::late_input`, a new `tt-kernels` op): one `Step::Transfer` on a unit other
  than 0, before the PLE's first reader:
  - B: `WAIT_CREDIT` on `credit_word(7)` with target 1 (word 7 is the mesh's on unit 0 only, and the one
    `linked_groups` does not treat as a linked op); `HOST_READ` of the rows from a fixed pinned slot into `DATA` (2
    tile slots in the packed-row form a product's `A` takes, `tensor::pack_row`); `CREDIT` -1 on the word, as the
    mesh's exchange resets its own.
  - NC: `WRITE_RUN` of the slots to the rows' GDDR buffer.
  - The op notes its `DATA` top (`l1::note_planned`, as `mesh::signal_op`), and `barriers` classes its credit as
    `Agent` and the host read as `Unknown`: full barriers on both sides.
- **The pinned slot:** a tail of the 1 GiB staging hugepage that `staging_region` never wraps into (the ring is reused
  by every sync and by trace stores today), one slot a late input, its IOVA baked into the trace's stream.
- **On the host:** `run_generic_trace` split into `launch` (sync, write the early inputs, replay; no sync) and
  `finish(late)` (the rows into the pinned slot, `sfence`, `write32_fenced` of 1 into the flag word on each card, then
  sync and read the outputs), on one card (`DramBuffers`) and two (`TpEngine`, the flag on both cards; `Mesh::replay`
  already issues both with `defer_sync`). The flag is written only after the previous replay synced (the posted-write
  hazard, silicon-operating-notes). A finish that never comes is ended by `channel::cancel` (the abort word, read on
  every poll).
- **The generator:** `TracedGenerator::decode_token_with` launches with the token and position, then computes the
  host rows (`Qwen4::host_input`) while the card runs, then finishes. A chunk trace the same.

**Gates.** A new `stepNNN_late_input` on ttsim: a captured trace whose late input arrives after the replay starts (the
rows the consumer read are the late ones, bit for bit); negative controls: the flag never set (the abort ends it) and
the flag set before the rows are written (the gate reads the stale rows: the order matters). Then card 0, then two
cards; `step305_qwen4`, `silicon_tp_qwen4`; the DP pair's MNIST and transformer benches inside 0.5% (the killed "card's
go" regressed them +15-26%: failed-approaches, replay-start.md).

### 6.6 Slice A kept; slice B replaced by a prompt prefetch (2026-12-15)

Through the loop tool on `e08d521` (two cards, three 56-token prefills a run; `runs.tsv`):

| Run | Result |
|---|---|
| `step325_delta_rule`, card 0 (`1797304746`) | 5/5 |
| ABBA `delta-rule`, two cards (`1797305357`-`1797306694`) | **62.689 / 62.664 against 72.471 / 72.568 ms: -9.843 ms (-13.57%)**, apart; prefill 1,273 against 1,397 ms (-8.9%); the same tokens |
| the same, four layers, card 0 | 8.775 / 8.800 against 9.758 / 9.858 ms (-10.40%) |
| cold n-gram rows (`1797310948`) | decode +0.06 ms (62.744), prefill +28.6 ms (1,301.8) |
| profile, four layers (`1797312659`) | a decode replay's host inputs 0.055 ms, input write 0.374; a 16-token chunk's 1.000 / 0.461 |
| Qwen3.5-4B, card 0, one op / composed (`1797313049` / `1797313235`) | decode 26.61 / 29.18 ms (-8.8%); prefill -22% (32 and 256 tokens); 491 / 851 ops a step |

- **Slice A is kept**, on by default (`TT_DELTA_RULE` deleted; `burn_tt::set_delta_rule_one_op` stays for gates).
  Predicted -6 to -9 ms; measured -9.8. The prefill gains less than predicted (-8.9% against -25-40%): a chunk's
  other per-row loops (the router, Q4) stay.
- **Slice B is not built** (failed-approaches): its decode bound is ~0.25 ms, 0.4%. The owner's choice (2026-12-15):
  prefetch the prompt's n-gram rows on the host when a prefill starts, so chunks after the first find them warm (on
  the host, the prompt's 896 cold rows take 42-62 ms chunk by chunk, 13-20 ms in four threads, and a chunk is ~300 ms
  on the cards).
- The tool on `e08d521` predated inkling-loop's B-A-first change, so this ABBA ran BAAB on both configurations; merged
  since (`ec2ff8b`).
- **Landing gates** (`perfloop gates slice`, then `full --only conformance,step12_mnist`, on `baa8e57`):
  - passed: Qwen4's four layers on two cards bit for bit (`1797347779`), `step263_qwen35_traced` (`1797348000`),
    `step12_mnist` 8/8 (`1797352340`), Burn conformance (no unexpected result);
  - failed at first: `step305_qwen4` and `step260_qwen35`, under `assert_native_model`. The models' zero initial
    states went up inside `delta_rule_tt` before it entered the report, so they were counted as "(outside an op)"
    (96 MiB on Qwen3.5-4B); the composition had uploaded them inside its first `float_mul`. Fixed (`c56de69`): the op
    enters the report before its operands move.
  - A rerun without a card reset failed again, because the card was left stuck: a weights upload's DMA descriptor
    never finished, then a hang. After a reset, with the fix: `step305_qwen4` 4/4 (`1797358919`), `step260_qwen35`
    2/2 (`1797359106`).

### 6.7 The prompt prefetch kept (2026-12-15)

When a prefill starts, `Qwen4::prefetch_host_rows` hashes the prompt's n-gram ids and four detached host threads read
those rows (`NgramTable::prefetch`), so each chunk's lookup finds them in the page cache. The bytes uploaded are
unchanged; only when they are read changes. ABBA on two cards on `5bb5363` (B A first, cold rows in both arms,
`TT_PROBE_NGRAM_COLD=1`; `runs.tsv`):

| | B (prefetch) | A (none) | delta |
|---|--:|--:|--:|
| 56-token prefill, cold rows (`1797350656`-`1797351910`) | 1,283.8 / 1,284.0 ms | 1,303.2 / 1,304.1 ms | **-19.8 ms (-1.52%)**, spreads 1-4 ms, apart |
| decode step | 59.624 / 59.179 ms | 59.378 / 59.067 ms | +0.18 ms (+0.30%), spreads overlap: under the 0.5% line |

- **Kept**, on by default (`TT_NGRAM_PREFETCH` deleted). It recovers ~20 ms of the cold prompt's ~30 ms; the rest is
  the first chunk's own rows, which its lookup reads before the threads get ahead.
- With warm rows the prefetch reads resident pages only (896 rows); not A/B'd separately.
- The decode step in both arms is ~59.2 ms against slice A's 62.68 on `e08d521`: the tree has inkling-loop's slices 6
  and 7 since (`ec2ff8b`). The difference was not taken apart.

### 6.8 Q4: the router's rows as one op (2026-12-15; built, not yet measured on the card)

Owner's choice while the cards were busy: the long-prefill lever. After slice A, the router is the last per-row loop in
a chunk (3 ops a row a visit, about 1,900 a `Chunk(16)`). Its op count grows with chunk rows, so bigger chunks did not
pay.

- **Found:** the one-row fused op already existed (`Session::sum_products_rows`, Inkling loop 2 slice 1, held bit for
  bit by `step324_route`). Qwen4 never reached it: it was matched only on `Tt`'s fusion stream, and Qwen4 runs on
  `TtBackend`.
- **Built:**
  - The products kernel takes `x`'s column `j` (`accumulate_products_of_column`): lane `j % 16 / 2` of its load held
    through the seven rotations. Each product reads only the broadcast bits, so a column's sums are bit for bit column
    0's. Column 0's program is unchanged word for word.
  - `tensor::sum_products_columns`: one job a run of (column, output tile column) pairs, `x` the hidden rows
    transposed; column `j`'s sums are row `32 j` of `[32 n, e]`.
  - `burn_tt::row_products(x, w)`: on `TtBackend`, and on `Tt` as a custom op. The router's `t` rows are 3 ops a visit
    (the transpose, the products, a row select) instead of `3 t`. It reuses the existing `sum_products` engine method
    (no new `Engine` method), and Qwen4's `moe` calls it.
- **Gates on ttsim (`step324_route`):**
  - every column's sums against its own composition bit for bit: NaN, infinity, subnormal and overflow patterns,
    Qwen4's `[2048, 256]` by 16 columns, Inkling's shape, ragged shapes, and 34 columns (`x`'s second tile column);
  - the Burn-level op against the row-at-a-time composition, 16 rows and 1, on `TtBackend` and `Tt`;
  - negative control: lane 0 held whatever the column, 4 of 6 columns caught;
  - the existing router gates, two cards included, unchanged.
- **Next:**
  1. `step324_route::products` on card 0, `step305_qwen4`, and Qwen4's four layers on two cards.
  2. ABBA on two cards with the temporary `TT_ROW_PRODUCTS=0` A arm, read for decode and the 56-token prefill.
  3. Chunks of 32 or 64 for long prompts, once the router's ops no longer grow with the rows.

### 6.9 Spec (owner sign-off 2026-12-15, built after option (a)): ops dealt from a hashed start unit, not always unit 0

**Problem.**
- `Session::enqueue_work_inner` deals every op's jobs to the first `spread` units (`queues[j % spread]`).
- Unit 0 therefore runs a part of every op. It holds every distinct program of a trace in its 245,760-byte cache and
  carries the most trace entries.
- Measured refusals on NoC0(1, 2):
  - Qwen4's two-card `Step(4096)` with QSA (240,512 B held);
  - the four-layer QSA `Chunk(16, 128)` with the router op (245,504 B);
  - Inkling's flash `Chunk(8)` at 4,096 (245,616 B; the flash kernel's variants were cut since).
- It also costs speed. Inkling's flash decode at 64 positions raised the busiest unit's entries from 88.5k to 144.2k,
  and the step rose 16.5 ms (metalium-rs-77's sweep).
- `long-context.md:45` already notes "unit 0 holds the most, 232 of 240 KB".

**Change.**
1. In `enqueue_work_inner`, an op's queue `q` runs on unit `(start + q) % W`:
   - `start` is a deterministic hash of the op's program set, so every repeat of a layer deals identically, which
     planned residency's period detection and `holders()` require;
   - `W` is `weight_units` where the prefetch cap applies, so the prefetch tail stays free; else `n`.
2. `start = 0`, as today, for:
   - linked ops, and ops built with reuse or multicast tiles (their entries carry partner tiles' coordinates);
   - products, prefetching or dealt;
   - mesh ops (`submit_jobs_on_first`: the E1 ring reads unit 0's words);
   - ops that span every unit.
3. Unit-indexed uses mapped through `unit(q)`:
   - in `enqueue_work_inner`: `behind`, `trace_behind`, `folded`, `per_unit`, `busy_moves`, `prefetch_lists`, and
     `arriving` (sorted, with unit 0's insert deduplicated);
   - `shape_of` and `apply_plan` (`touches`, `rewrite`).
4. `ensure_unit(0)` whenever there are several units: unit 0 stays the barriers' coordinator, and its counter must be
   initialised even for an op that skips it.
5. A process-wide switch for the A/B, deleted with the verdict.

**Not changed:** barrier release (counted arrivals; the release rectangles are the session's, fixed), replay and
`restore_programs`, recovery, the mesh.

**Risks, each measured before judging:**
- fewer barriers pruned, where a consumer no longer shares its producer's units (`last_barrier_prune()`);
- planned residency's hits;
- weight prefetch stalls if a small op lands on the tail.

Mitigation: an element-wise consumer takes its producer's start (`last_runs`).

**Gates:**
- `step12_mnist` (execution order);
- the residency and barrier gates (`step310_joined_ops`, the planned-residency and trace gates);
- `silicon_tp_qwen4` four layers bit for bit, `step305_qwen4`, `step278_inkling`, `silicon_tp_inkling`;
- conformance.

Bits are unchanged by construction: the same programs on other units.

**Measurement:**
- B A B A on Qwen4 two cards and Inkling two cards (metalium-rs-77 reviews the branch);
- per unit: program bytes (the program meter) and trace entries;
- the long-context traces (Qwen4 4,096 and 8,192, the router's chunk traces) capture where they were refused.

**Kill:**
- step time worse by 0.5% or more on either model with nothing gained in room;
- or room gained but a step worse by 1% or more: then option (a), shrinking the culprits' programs, stays the only
  lever, and the mid-replay restore (c) is next.

### 6.10 6.9 measured: spread kept, but only for a capture refused for room (2026-12-16)

**As built** (`7385a4d`, then `d65279e`): per segment, not per op. Products, attention, mesh, linked, joined and
dense-packing ops stay at unit 0 and each seeds a segment. The ops up to the next such op start at one unit, a hash of
the seeding op, inside the last product's units. A segment's ops so share their units, which keeps their barriers
prunable. Hashing each op separately broke barrier pruning and prefetch on ttsim.

**Room.** The four-layer QSA `Chunk(16, 128)` with the router op, refused at 245,504 B dealt from unit 0, fits dealt
spread: step305 traced selection PASS (run `1797379190`, card 0). Inkling's flash `Chunk{c:8,len:4096}` beside
`[Step(64), Step(4096), Fresh]`, refused with 238,864 B of its own programs on NoC0(1, 2) (meter run `1797382910`),
fits too: run `1797384041`, tokens unchanged, decode at 4,096 90.13 ms, 4,080-token prefill 205.5 s (metalium-rs-77;
no switch-off arm, since that one cannot build).

**Speed** (ABBA `deal-hashed`, B = spread for every capture, Qwen4 two cards, performance contract, router op on):

| | B (spread) | A (unit 0) | delta |
|---|--:|--:|--:|
| decode step (ms) | 59.398 / 59.074 | 58.939 / 58.851 | +0.341 (+0.58%), spreads overlap |
| prefill of 56 tokens (ms) | 1157.5 / 1155.5 | 1159.5 / 1159.7 | -3.1 (-0.27%) |
| decode trace, unit 0's entries (max a unit) | 73,742 | 83,184 | -11% |
| decode trace, programs max | 232 | 334 | -31% |

Runs `1797380944`, `1797381482`, `1797381986`, `1797382409`. By the kill line it survives (room gained, step < 1%
worse), but it costs where traces fit anyway. The likely cause is the streamed and busy weight prefetch: they assume
the ops between products sit on the first units, and lose units the moved ops now occupy.

**Kept as:** `Session::set_spread_capture`, off by default (the env switch is deleted). A capture whose own programs
fill a unit is refused typed (`TraceError::ProgramsCrowded` / `TtError::ProgramsCrowded`).
`TracedInference::capture_pass_packed` takes it again spread, as it takes a `ProgramsScattered` capture again cleared,
and remembers the graph's key, so its cached and planned passes start spread. Traces that fit (Qwen4 decode, Inkling's
56-token and 64-position schedules) keep today's schedule exactly, so no speed ABBA applies to them.

**Fixed on the way:** an op with fewer jobs than its spread, dealt past unit 0, now spans only its jobs' units. Before,
`first + spread > n` sent it back to unit 0, so the prototype moved fewer ops than intended (and fewer than Inkling's
probe 2 measured).

**Gates:**
- `step340_spread_capture` (ttsim, new): unit 0's cache is cut between the two footprints. Dealt from unit 0, the
  capture is refused as crowded; dealt spread, it is kept, bit for bit. It was watched failing on the width bug.
- step177, step235, step324, step34 and step205 pass on ttsim (step205 with metalium-rs-77's `f021426`, a stale count).
- step216 `a_bf16_rows_products_read_their_b_under_the_ops_before_it` and step310
  `the_models_moe_layer_with_gate_and_up_joined_is_the_unjoined_layer_bit_for_bit` fail on ttsim already on `978bb39`
  (the inkling-loop merge), before the router op and 6.9. metalium-rs-77 fixed both as stale claims (test-only,
  `5540ac9`, cherry-picked as `f47036f`); they pass on ttsim.
- Card 0, on `7c88784`: step305 6/6 (run `1797393718`). The traced selection was refused as crowded dealt from unit 0 (200,480 B of its own programs there when `argmax/row` was refused), captured again spread, and passed. step324 products 5/5 (run `1797394121`).

**Next:** the two-card long-context baseline (8,192 cache; 1,024 / 3,968 / 8,000 prompts; 128 new). Its `Step(4096)`
and `Step(8192)` captures should now retry spread instead of failing. If a spread capture still refuses, the meter
names the fixed ops that fill unit 0, and (a), shrinking those programs, or (c), restoring programs mid-replay, is
next.

### 6.11 The long-context baseline: where 4,096 and 8,192 positions go (2026-12-16)

The owner's question: prefill and long-context decode, not 56 tokens. Two cards, performance contract, router op on,
`qwen4_traced_generation` with `TT_GEN_CONTEXTS` (a prompt of each length cycled from the prompt set, then 128 greedy
tokens), on `qwen4-router` `85e6cc7`.

**Two bugs first** (both met by the first two attempts, both shared code):
- `b9f5f45`: a sort's memoised layout noted nothing on a memo hit, so the second capture of QSA's top-k below a
  persistent region was refused (`TraceError::IntoRegion`, top 0; run `1797414185`). Gate: step135
  `a_sort_captured_again_below_a_region_is_kept`, watched failing without the fix.
- `85e6cc7`: `From<MeshError>` / `From<MeshTraceError>` made a card's `ProgramsScattered` / `ProgramsCrowded` refusal
  `TtError::Device` text, so on two cards neither was ever taken again (`Step(4096)`, run `1797415011`). They stay
  typed now (burn-tt's error test). With it, run `1797417458` captured every trace up to `Step(8192)` and
  `Chunk{16, 4096}` after a clear, then spread; only `Chunk{16, 8192}` was refused, crowded even spread: its own
  programs fill NoC0(10, 5) (244,736 of 245,760 B), so spreading cannot help it.

**The numbers** (host-timed medians; `1797418553`: 4,096 cache, chunks of 16; `1797419455`: 8,192 cache, chunks of
8, where `Chunk{8, 8192}` fits after two spread retries):

| Context | Decode step (128 tokens) | Prefill | Per chunk |
|---|--:|--:|--:|
| 32 (the 64-position step) | 59.47 ms | | |
| 1,024 | 60.71 ms | 20.50 s | 320 ms (16 rows) |
| 3,968 | 119.36 ms | 84.80 s | 342 ms (16 rows) |
| 8,000 | 194.35 ms | 337.94 s | 338 ms (8 rows) |

Builds 649 s and 460 s, load ~107 s. Up to 2,048 positions (dense attention) the step grows ~1.2 us a cached position;
past QSA's switch ~19 us. Prefill is ~21 ms a token at 16 rows and ~42 at 8: a fixed cost per chunk.

**Where it goes** (profile `1797420472`, 4,096 cache, 3,968 prompt; profiled times inflate, and the stamps covered
1,292 of `Step(4096)`'s 2,862 ops and 825 of `Chunk{16, 4096}`'s 3,691, so shares are of what was covered):
- **Decode past the switch: QSA's pooled keys.** On the card a `Step(4096)` replay is 123.1 ms against `Step(64)`'s
  64.2. Per attention layer: the group mean's reduce 1,474 us (6.0 MB read) and its repack 545 us (14.7 MB read), the
  top-k 258 us, the cumsum 180 us on one unit: ~2.5 ms a layer, ~25 ms of the 59 ms added. `unselected` reshapes the
  raw keys `[len, d]` to `[groups, 4, d]` and means the 4: each group's 4 rows pad to a 32-row tile (8x the bytes), and
  every step redoes it over the whole cache, though a group's pooled, normed, rotated key never changes once complete.
  The rest of the added time lies in ops the stamps did not cover (the attention over 4,096 masked positions, the
  `[t, len]` masks).
- **Decode, host:** the profile's `host inputs` (the n-gram hash and row lookup, `host_rows`) is 6.55 ms a
  `Step(4096)` replay against 0.13 ms a `Step(64)` one (whose 32 tokens repeat each sample, rows warm). After a long
  prompt each new token's n-grams are new rows. This disagrees with 6.7's cold probe (+0.06 ms a decode step), so
  it is to be measured unprofiled before it is acted on.
- **Prefill: the delta rule runs a chunk's tokens in turn.** 3.69 ms a layer a 16-row chunk (~230 us a token, a decode
  step's), 30 layers: ~110 ms of a 340-386 ms chunk. Larger chunks amortise the products' weight reads, not this.
  The chunkwise (WY) form is the lever, and it changes the arithmetic: the owner's decision (ADR 0006 amendment).
- **Prefill: chunk size** is held at 16 (8 at 8,192) by unit 0's program room: QSA's reduces (`float_mean_dim` lists
  of 57-73 KB in one op), the top-k (24 KB) and list scripts (37 KB).

**Candidate cards, by expected gain at 4,096-8,192:**
1. *QSA pooled-key cache* (Qwen4 only): keep each attention layer's normed, rotated group keys as state; a step or
   chunk computes only the groups it completes (gather its 4 raw keys, mean, norm, rotate, scatter). Removes ~2 ms a
   layer at 4,096 (~4 at 8,192) and the reduce programs that crowd the chunk. A cheaper first step: pool without the
   padded reshape (`[len, d]` as `[groups, 4 d]`, three adds of column slices), still a pass over the cache a step.
2. *The delta rule chunkwise* (WY, prefill): ~110 ms of each chunk; needs the owner's arithmetic sign-off.
3. *Larger prefill chunks* (32/64) once programs shrink: 77's `5fcf953` (narrow reduces loop their outputs) first.
4. *The host's n-gram lookup at long context:* measure unprofiled first.

**Records:** runs in `qwen4-codesign-loop/runs.tsv`; scoreboard and performance log updated. Quality past 2,051
positions is not checked against HuggingFace (the prompt set's references are short); the long prompts' first tokens
continue the cycled turns (`<|im_end|>`, then the repeated case's continuation at 8,000).

### 6.12 Card 1 of 6.11: the QSA pooled-key cache (spec and verdict, 2026-12-16: kept, with the guard's fallback)

**What changes.** Each attention layer's indexer keeps its groups' keys (the mean of a group's 4 raw keys, normed by
`k_layernorm`, rotated at the group's first position) as cache state, `[1, 1, max_len / 4, dim]` F32, kept whole on
each card as the raw keys are. A fixed-shape pass of a long cache (`max_len > dense_limit`), dense or sparse, computes
only the groups whose last row it writes, and writes them over the cache's:
- of the pass's rows `s .. s + t`, those are at most `ceil(t / 4)` groups from `s / 4` on, at any alignment (1 for a
  step, 4 for a 16-row chunk), and all lie below the cache's end; the pass gathers their raw keys (`4 ceil(t / 4)` rows
  from `4 (s / 4)`, after it wrote its own), means each 4, norms and rotates them (rotary rows `4 (s / 4 + j)`), and
  scatters them at rows `s / 4 + j`;
- the scores then read the cache's first `len / 4` rows in place of a pool of the whole prefix.

A written group may still be partial (its later rows not yet written): no query of this pass counts it complete
(`g < visible / 4`), so its score is masked to -1 before the threshold, and the pass that writes its last row writes it
again whole. The eager model keeps pooling the whole prefix, with the same function: it is the oracle.

**Contract: bit for bit with today.** The same ops on the same values: a group's mean is the same 4-row reduce, the
norm and the rotation are row-wise, and the scores' product reads the same `[groups, dim]` values. Gates: the flex
tests `the_fixed_schedule_computes_what_the_eager_model_does` and
`past_the_dense_range_the_fixed_schedule_selects_as_the_eager_model_does` (fixed against eager, tokens and logits),
plus the new flex test `unaligned_chunks_leave_the_cached_group_keys_the_prefixs_pool_bit_for_bit` (chunks of 7, so
starts at every offset in a group, a padded last chunk, then steps: tokens and logits against eager, and every complete
group's cached key the prefix's pool bit for bit). Its negative control, the first group taken one later
(`(s + 1) / 4`), fails both it and the sparse schedule test; on the card,
step305 (card 0, the traced selection against flex) and `silicon_tp_qwen4` (two cards).

**Predicted.** At 4,096 the group mean's reduce and repack (~2.0 ms an attention layer, 10 layers) go: ~-20 ms of
`Step(4096)`'s 119 ms, more at 8,192, and the same per prefill chunk past the switch. The chunk's reduce programs
(57-73 KB) go with them, which may let `Chunk{16, 8192}` fit. Cost: ~8 small ops an attention layer in every pass of a
long cache, dense steps included (~80 entries, est. 0.5-1 ms). **Guard:** the 64-position step in the 8,192 cache. If
it is more than 0.5% worse, the dense passes stop writing groups and the generator pools the prefix once, eagerly, on
the first pass past the switch.

**Measured on:** `TT_GEN_CONTEXTS` at 1,024 / 3,968 (4,096 cache, chunks of 16) and 8,000 (8,192 cache), A = 7e44907,
B = this card, decode and prefill, tokens equal.

**Measured: kept, with the guard's fallback** (2026-12-16, two cards, performance contract, router op on, 128 new
tokens, each prompt's first 16 tokens the same in every arm).

The cache as specified (`0fe8d06`: `51ae3f0` plus the refusal fix below), single order B then A:

| | B `0fe8d06` | A `7e44907` | delta |
|---|--:|--:|--:|
| decode after 3,968 tokens (ms) | 94.79 | 113.06 | **-16.2%** |
| decode after 8,000 tokens (ms) | 159.65 | 188.34 | **-15.2%** |
| prefill 3,968 tokens, chunks of 16 (s) | 83.12 | 84.82 | -2.0% |
| prefill 8,000 tokens, chunks of 8 (s) | 306.97 | 337.52 | -9.1% |
| decode after 1,024 tokens (ms) | 61.22 | 60.40 | +1.4% |
| short step, 4,096 / 8,192 cache (ms) | 60.10 / 60.20 | 59.22 / 59.62 | **+1.5% / +1.0%** |

Runs `1797438293`, `1797439108` (B), `1797439975`, `1797440834` (A). The guard tripped: the dense passes' group writes
cost ~0.6-0.9 ms a step, and nothing there reads them.

**The fallback** (`a6d2d61`): only a pass past the dense range writes its touched groups; a dense pass carries the
cache's as they are. `FixedShapeDecoder` gains `catch_up_past` / `caught_up` (default: none). Before the first pass
past `catch_up_past` after a shorter one (or after the start), `generate_fixed` runs `caught_up` and
`TracedGenerator` replays its `Key::CatchUp` trace (one per trace set, captured last, 5.2 s). Qwen4's `caught_up` pools
every group a dense pass can write a row of (`ceil(dense_limit / 4)` = 513 groups) from the raw keys: what selecting
passes would have left there, bit for bit; it runs once a request, not a step. The flex test
`unaligned_chunks_leave_the_cached_group_keys_the_prefixs_pool_bit_for_bit` now crosses from dense to selecting passes
in the prompt (21, 38, 45 tokens: chunks attend to 7, then 14 and 28) and in the decode (5 tokens: steps attend to 8,
then 28); with the catch-up switched off its group keys differ (watched failing). The earlier 6.12 tests never ran a
dense pass in a long cache (every length was the cache's 56 or 64).

| | B' `a6d2d61` | A `7e44907` | delta |
|---|--:|--:|--:|
| short step, 4,096 cache (ms) | 59.39 | 59.45 | -0.1% (guard holds) |
| short step, 8,192 cache (ms) | 59.59 | 59.62 (`1797440834`) | -0.05% |
| decode after 1,024 tokens (ms) | 60.57 | 60.60 | 0 |
| decode after 3,968 tokens (ms) | **94.75** | 113.21 | **-16.3%** |
| decode after 8,000 tokens (ms) | **159.58** | 188.34 (`1797440834`) | **-15.3%** |
| prefill 1,024 / 3,968 tokens (s) | 20.48 / 82.94 | 20.49 / 84.88 | 0 / -2.3% |
| prefill 8,000 tokens, chunks of 8 (s) | 306.97 | 337.52 (`1797440834`) | -9.1% |

Runs `1797443466`, `1797444257` (B'), `1797445101` (A). Gates on `a6d2d61`: step305 6/6 (`1797443050`, card 0),
`silicon_tp_qwen4` 4/4 (`1797445957`: four layers bit for bit, the whole model against transformers); on `51ae3f0`,
`silicon_tp_qwen4` 4/4 (`1797435093`); all 20 Qwen4 flex tests.

**`Chunk{16, 8192}` fits now** (run `1797441802`, `0fe8d06`): the 8,000-token prefill in chunks of 16 takes **211.6 s**
against 307.0 s in chunks of 8 (**-31%**), decode 153.2 ms.

**Fixed on the way** (`0fe8d06`, `tt-kernels`): a capture refused for room was typed `ProgramsScattered` whenever other
traces held programs, so `capture_pass_packed` cleared and retried, was refused again with the run it lacked now
present (step305's `Chunk{16, 128}`: largest run 10,912 B >= 10,864 needed, run `1797434871`), and never tried spread.
`room_refusal` now calls a refusal scattered only where packing makes the run it lacks (`needed <= region - protected`
and `largest < needed`), else crowded. Unit test `a_refusal_is_scattered_only_where_packing_makes_the_run`; step305
6/6 after it (`1797437794`). metalium-rs-77 carries it on `opt/slice-8-fw` as `95e7d6f`.

**Seen, not explained:** a ~6 ms two-level step in the B arms only. Decode after 1,024 tokens has p90 66.8 ms (B and
B'; both A runs p90 <= 60.7), and after 8,000 tokens p10 153.1 against a median of 159.6 (B and B'). Run C, the same
code with 16-row chunks captured, decodes at 153.2 ms throughout. The fast level is ~4% of the 8,000-token step, so
it is the next meter: which trace placement or program restore makes the 159.6 level (profile `Step(8192)` in both
captures).

**Next:** 16-row chunks as the 8,192 cache's default; the 6 ms level above; QSA's top-k / cumsum at long context; the
chunkwise (WY) delta rule, pending the owner (ADR 0006 amendment).

### 6.13 Prefill that scales: the per-row costs first, then large chunks (plan, 2026-12-16)

**The owner's ask** (2026-12-16): 211.6 s for 8,000 tokens is unusable; prefill needs much larger chunks. **Owner
decision, same day:** the chunkwise (WY) delta rule is approved, as long as it roughly matches the burn-flex
implementation (ADR 0006 amendment: an arithmetic change in the performance contract, approved, researched and
written up here).

**Why chunk size alone does not do it.** At 8,192 positions a chunk costs 337 ms at 8 rows (`1797440834`-era runs,
`1797444257`) and 423 ms at 16 (`1797441802`): **~250 ms fixed + ~10.75 ms a row**. With unbounded chunks 8,000
tokens would still take ~86 s. The per-row cost, from 6.11's profile and the 4,096 / 8,192 chunk times:

| Per-row cost at 8,192 positions | ms a row | Why it is per row | Lever |
|---|--:|---|---|
| Delta rule | ~7 | the one-op rule runs a chunk's tokens in turn, ~230 us a token a layer, 30 layers | **6.13a** the chunkwise (WY) form |
| Attention + QSA | ~2.5 | each row's scores, masks and top-k over the whole cache (+81 ms a 16-row chunk from 4,096 to 8,192) | flash-style attention with QSA's mask (the planned adoption); at 512 rows it also avoids ~270 MB of scores a layer |
| Routed experts | ~1.3 (est.) | `routed_experts` reads each row's 8 experts' blocks for that row: ~13 MB a card a row a layer | **6.13b** expert-grouped products: an expert's blocks read once a chunk for all its rows, each row's bits unchanged |

Then **program room** (6.13c): a chunk trace must fit 245,760 B a unit; `Chunk{16, 8192}` just fits, Inkling's
`Chunk{128}` is refused by the mesh exchanges. Eager large chunks are no way round it (an eager step is 3-4 s in the
warm-ups against 60 ms traced). The meter at 64 / 128 / 256 rows names what grows with rows; shrink those programs,
or restore programs mid-replay (6.10's (c)).

**6.13c (c) built, 2026-12-18 (tt-kernels only, unmerged worktree; ttsim and dummy plans, no card run yet):**
program segments (`Session::set_program_segments`, on by default). Where a capture's own programs fill a unit, the
capture unprotects them and begins a segment instead of refusing; from there on, each program a kernel runs that a
replay will not have left in the cache at that point is copied back by a B-mover `READ` in the unit's stream, from
the trace's program store, before the list that runs it (every earlier kernel there has finished: a list ends with
a `KERNEL` or a region's `KERNEL_WAIT`; `LAUNCH`/`KERNEL` wait for B's reads). A replay restores the first segment's
programs before it begins, and the host's cache model then takes the stream's copies in order
(`ProgramCache::restore_queued`: what they evict is fenced until the unit drains). Traces that fit are entry for
entry as before (digests of step39 and of Qwen4 `Step(64)`, `Step(2048)`, `Chunk{32}` unchanged). Qwen4 four
layers, `Chunk{128, 2048}` on the dummy cards: kept unspread after one scattered retake, 64 copies of 55,032 B a
replay on units 0-3 (15-19 copies, 13-16 KB a unit), `entries_max` 262,484. Gate: `step354_program_segments`.
Open: silicon (card 0), the copies' cost a replay, and whether crowded captures that fit spread (6.9) should still
be taken spread first (with segments on they are kept segmented instead).

**Target, revised the same day** (the owner: 20 s before a response is absurd in any use case). The floor is
compute: ~3B active parameters a token, ~48 TFLOP for 8,000 tokens; at our measured 25-70 TFLOPS a card for prefill
products (tt-metal-parity.md W1), two cards, ~0.4-1 s. **Milestone: 8,000 tokens in ~2-3 s (>= 3,000 tokens/s, the
1.7B's prefill rate today), then ~1 s.** That means chunks of 1,024-4,096 rows (a few passes a prompt, so the ~250 ms
fixed cost a pass counts a few times, not 500), each per-row cost below ~0.1 ms, and products near their compute
bound.

**Prior art, tt-metal** (2026-12-16):
- `ttnn.transformer.chunk_gated_delta_rule` is one device op: "chunked Gated Delta Rule forward (flash-linear-attention
  algorithm)", chunk 32 or 64 ("32 is what the models use"), the WY inverse by Horner or forward substitution, "every
  path runs HiFi4 with fp32 destination accumulation", q / k / v in BF16, the state F32. 6.13a follows it.
- Their LLM demos (tt_transformers) prefill a prompt in one pass up to a per-model chunk of thousands of tokens,
  eagerly with the program cache, and trace only decode. Each op is large, their dispatch runs on the card, and kernel
  binaries are written to the cores op by op, not held resident (from the demos' design, not re-read this session:
  the README moved). Our traces hold every program of a pass resident in 245,760 B a unit, which is what caps a chunk;
  an eager step here costs 3.4-4.0 s (warm-ups, ~0.6 ms an op), too slow to run large chunks eagerly as they do.

**Order, revised:**
1. 6.13a, the delta rule chunkwise, as one op like ttnn's (the composition first, as its oracle on the card).
2. 6.13c, programs restored mid-replay from GDDR (6.10's (c), tt-metal's per-op binaries), so a chunk trace of 1,024+
   rows need not hold its programs at once; the meter first names what grows with rows.
3. 6.13b, routed experts grouped by expert.
4. Flash-style attention with QSA's mask: at 2,048 rows against 8,192 positions the scores are ~1 GB a layer.
5. Products at prefill shapes toward their bound (tt-metal-parity W2: 2-D multicast).

#### 6.13a The delta rule chunkwise (WY form) (spec)

**Form**, per value head, for a block of `C <= 64` rows of a chunk (a longer chunk runs its blocks in order, the state
carried between them), with `g` the log decay (`decay = exp(g)`, today's `g` before its `exp`), `G` its running sum in
the block, `Kb = beta * K` (row-wise):
1. `A = strictly_lower((Kb K^T) * exp(G_i - G_j))`, the exponent masked to the strictly lower triangle **before** the
   `exp` (so every `exp` argument is <= 0: no overflow);
2. `T = (I + A)^-1` by doubling: with `N = -A` (nilpotent), `T = (I + N)(I + N^2)(I + N^4)...`, `log2 C` squarings and
   products, each `[C, C]` batched over the 32 heads (no per-row loop; forward substitution would be `C` ops);
3. `W = T (Kb * exp(G))`, `U = T (beta * V)`;
4. `V' = U - W S`; `O = (Q * exp(G)) S + lower_incl((Q K^T) * exp(G_i - G_j)) V'`;
5. `S <- exp(G_last) S + (K * exp(G_last - G))^T V'`.

This is `torch_chunk_gated_delta_rule` (HuggingFace's own prefill, blocks of 64) with the inverse by doubling; the
flex gate decides the signs, not this text. A padding row (`g = 0`, `beta = 0`) adds nothing and leaves `G` flat, so
padded chunks stay exact.

**Where.** `GatedDeltaNet::forward` for `t > 1` when the model's delta form is chunkwise: set at load under the
performance contract, Qwen4 first (Qwen3.5-4B keeps its form; not must-run). Decode (`t = 1`) keeps the one-op rule;
the reference contract keeps the token-at-a-time rule bit for bit. First version composed of existing Burn ops
(products, `cumsum`, `exp`, `mask_fill`), batched over `[n, heads]`: ~25 + 2 log2 C ops a block a layer, whatever `C`.
A kernel only if the profile says the composition's op count matters.

**Oracle and bound.** The oracle is flex's `delta_rule_composed` (token at a time, F32). No guessed tolerance: the gate
computes a componentwise a-posteriori bound beside the result, the composition run again on absolute values with each
product's rounding `gamma_K |A| |B|` (flex: `u = 2^-24`; the card's performance-contract products round their inputs
to BF16, `u = 2^-8`, plus the `exp` approximation's bound from the SFPU interpreter). Cases: Qwen4's head shape and the
toy's; padding rows; a decay near 0 (`g` very negative); `beta` 0 and 1; `C = 1` (the sequential rule); a chunk not a
multiple of the block. **Negative controls:** two adjacent rows' decays swapped (a decay a row out of step) exceeds the
bound; the inverse with one doubling step fewer fails.

*Built on flex* (2026-12-16): `qwen35::delta_rule_chunkwise` and `tt_models::delta_bound` (the bound as described,
in f64, independent of Burn). Test `the_chunkwise_delta_rule_is_the_token_at_a_time_rule_within_its_bound`: blocks of
1, 7, 16, 64 at the toy's heads and Qwen4's head shape (kd = vd = 128), padding rows, a decay of `exp(-30)`, write
strengths 0 and 1: worst 0.33-0.75% of the bound. Controls: one doubling short 154-1,556x the bound (keys alike, so
the inverse's high powers count; on random keys with decays in [-2, 0] they vanish and no control can see them), two
decays swapped 7-10x. The bound is worst-case componentwise, ~130x the observed rounding (it cannot see
cancellation): at Qwen4's head shape it resolves one row's decay moved by ~3e-3, at the toy's by ~1e-2. A first
version swapped Burn's mask convention (`triu_mask` is true *outside* the upper triangle) and failed by the output's
own size even at blocks of 1.

*Wired and on ttsim* (2026-12-16): `GatedDeltaNet::forward` takes the block; Qwen4 sets 64 with the performance
contract (the card's model and flex's emulation of it); decode and the reference contract keep the token-at-a-time
rule. Flex: the toy's eager and fixed-schedule tokens equal the token-at-a-time model's, logits within 3e-7. Gate
`step341_chunkwise_delta_rule` (ttsim): every op routes (masks and identity from `arange`, no upload in a capture), and
the card's result lies within the rigorous bound with the card's units (`Units::CARD_HIFI4`, from the measured group
adder) at 1-3% of it. **That bound has no resolution on the card:** the group adder's worst case (`2^-8` of a
product's term sum) compounded through ~10 chained products with cancellation puts its median at 1-4x the value,
while the card's error is ~0.1%, so no perturbation short of a gross one exceeds it. The form is established instead
by the flex test's tight bound and controls (the algorithm), each op's own gate (ADR 0008, per-op bounds), and the
whole model against HuggingFace on the card (`silicon_tp_qwen4`). Card timing and that check wait for the cards.

**Gates:** the flex test (WY against sequential, bound); card 0, a DeltaNet layer's chunk against flex within the
card's bound (step305's four layers include three DeltaNets); `silicon_tp_qwen4` whole model against HuggingFace, top-1
not below today's 94.53% (its references come from HF's own WY prefill); conformance and step12_mnist only if
`burn-tt` changes.

**Predicted:** the delta rule's ~110 ms of a 16-row chunk becomes ~10-20 ms (op count, not rows): `Chunk{16, 8192}`
423 -> ~320 ms, the 8,000-token prefill 211.6 -> ~160 s at 16 rows, and the slope ~10.75 -> ~3.8 ms a row, so 6.13b
and 6.13c then pay. **Kill:** < 1% on the 8,000-token prefill, or top-1 below today's. **Measured on:** 8,000 tokens
(8,192 cache, chunks of 16) and 3,968 (4,096 cache), A = `c206282`, decode unchanged (the guard).

*Measured, blocks of 64* (2026-12-16/17, two cards, performance contract, chunks of 16, so blocks of 16; B = `ae3eae8`,
A = `e457027` the token-at-a-time op; one prefill a context, `TT_GEN_SAMPLES=2`):

| prefill | A | B (WY) | change |
|---|--:|--:|--:|
| 8,000 tokens, 8,192 cache | 211.60 s (1797465109) | 188.78 s (1797463477) | -10.8% |
| 3,968 tokens, 4,096 cache | 82.93 s (1797465891) | 71.70 s (1797464271) | -13.5% |
| 1,024 tokens, 4,096 cache | 20.48 s | 17.57 s | -14.2% |

Decode unchanged: 59.44 against 59.85 ms (64 cache), 94.85 against 95.22 (3,968), 159.6 against 153.2 (8,000, the
~6 ms two-level step of 6.12 landing on the other level). Half the predicted gain: the per-row slope fell less than the
op count suggested. step341 and step305 pass. **The whole model fails its floor:** PCC mean against HuggingFace
0.987045 against 0.98734 (`REFERENCE_ARITHMETIC_PCC_MEAN - 0.005`), top-1 96.88% (from 94.53%), top-5 100%
(`silicon_tp_qwen4`, 1797466694); the loss is in the first positions (prefill): 0.9983 -> 0.9541 at the first of
"What is 17 multiplied by 24?", 0.9518 -> 0.8885 for "What is the capital of France?".

*Why: the block on the card* (2026-12-17, ttsim, `step341::probe_the_card_error_of_each_form`, Qwen4's head shape, 16
tokens). Error over the largest exact value, keys alike to cos 0.5-0.95 (outputs / state): token op 1.4-1.7e-3 /
1.9-2.3e-3; blocks of 4 1.9-2.6e-3 / 3.2-4.5e-3; of 8 0.9-1.2e-2 / 2.2-2.7e-2; of 16 0.30-0.32 / 0.69-0.72. With
unrelated keys every form is within 1-3e-3. Not the operands: splitting each product (`hi + lo`, 3 products) at 16
only brings it to 0.04-0.13, at 8 to the token op's. It is the products' accumulation (each group of 8 terms aligned
to 10 bits below its largest) against `T = (I + A)^-1`, whose entries grow with the block for alike keys (flex's F32
does not see it). So Qwen4's block is 4 (`91db4b1`); a larger block needs `T` and the products of it computed in F32
(SFPU forward substitution, as tt-metal's Horner/forward substitution may), not the Matrix Unit. Blocks of 4 on the
card: below.

*Measured, blocks of 4* (2026-12-17, `91db4b1`, two cards, performance contract, chunks of 16): the whole model passes
its floor, PCC mean against HuggingFace **0.991374** (floor 0.98734; the token op's 0.993082), top-1 96.09% (the
emulated model's 96.09%), top-5 100%, decode 58.94 ms (`silicon_tp_qwen4`, 1797470365). **But the 8,000-token prefill
is 247.61 s** against the token op's 211.60 s (**+17.0%**) and blocks of 64's 188.78 s (1797472780); decode 59.58 ms
(64 cache), 159.6 ms (8,000). A 16-row chunk is four blocks of the ~25-op form, against one op of 161 entries.

**Verdict: killed** (2026-12-17). The composed WY form on the Matrix Unit has no block both within the floor and
faster than the token op: 16 (blocks of 64 in 16-row chunks) is -10.8% and fails PCC, 4 passes and is +17%. Qwen4's
prefill is the token op again: `GatedDeltaNet::forward`'s block and Qwen4's `delta_block` are deleted (failed-approaches,
"Prefill"). `qwen35::delta_rule_chunkwise`, `delta_bound` and `step341` (its gate and the card-error probe) stay: the
oracle and the evidence for the retry, a WY **op** whose `T = (I + A)^-1` and the products with it are F32 on the SFPU
(forward substitution), at blocks of 16-64, one op a chunk. Even then blocks of 64's measured gain caps the delta rule's
share near 11% of the prefill: the per-chunk costs are elsewhere, so 6.13c (larger chunks) and 6.13b (grouped experts,
slice 9) come first.

*The dummy device's view* (`dummy-device` at `ae3eae8`, Qwen4's four layers, 8,192 cache, `--blocks none`): WY
**added** entries, +16.9% a 16-row chunk (5.09 -> 5.95 M; ops 434 -> 660), +6.4% a 64-row chunk (16.1 -> 17.1 M),
while the card ran it 11% faster. The token op is one op of 161 entries whose cost is its in-L1 loop over the tokens;
entries do not price it. So the dummy decides structure (fit, entries, programs, bytes) but not time until `est_us` is
fitted to a profile (`cargo xtask plan-fit`), with a per-op compute term.

**After 6.13a's runs (blocks of 64 and of 4): the dummy device predicts time** (owner, 2026-12-17; `dummy-device`
branch, its roadmap entry):
- [x] one profiled card run of the prefill at the plans' commit, and `cargo xtask plan-fit` to it (profile
  `1797485680`; digests equal on all four traces against the unprofiled run `1797486194`; `plan-fit` joins ops by
  sequence, since a profiled build merges one barrier run differently);
- [x] a per-op compute term in `est_us`: each op class fitted by itself (intercept, entries, GDDR and L1 KB on the
  busiest unit, MFLOPs), the delta rule and attention reporting their products' FLOPs, which carry their inner loops.
  R^2 0.978 against 0.18 for one pooled fit; a 16-row chunk 43.1 ms fitted against 44.0 ms on the card;
- [x] held out (2026-12-17, `dummy-device` `51f6afa`): the fitted dummy ranks them as the card did. A 16-row chunk at
  four layers is 39.46 / 46.37 / 50.02 ms (-14.9% / +7.9%), against the card's -10.8% / +17.0%: each ratio within 8%.
  Refit with every entry slot and in-L1 copy as features (`3959a993`): R^2 0.995, and 46.26 / 50.80 / 57.53 ms
  (-8.9% / +13.2%), each ratio within 3.5%. Details: `crates/tt-dummy/README.md`, "Fitted and held out".
- [x] **Found by the fit: the QSA top-k's sort is ~2.15 ms an op, three a four-layer trace** (~6.4 ms of a decode step
  at an 8,192 cache), measured by no profile: its 3,118 stamps overflowed every window. Cost derived from the replays'
  walls (`plan-fit`). The profile mode now times a replay that overflowed on units other than unit 0 from unit 0's
  stamps (`103e6472`): the chunk's three sorts measured at 2.51 ms each (`1797524429`). Still blind: an over-window op
  that runs on unit 0 itself (decode's sorts: one problem, one column block, unit 0).
- [x] **The sort one op a stage, a stage's passes spread** (`sort-spread` `d8ff868`): decode after 8,000 tokens
  18.14 -> 11.68 ms (**-35.6%**), prefill 25.07 -> 21.71 s (-13.4%), decode at 64 unchanged; bit for bit (step305's
  QSA gates, step279, step136 on card 0). Kept. The dummy shows the cost: the 16-row chunk's capture is refused once at
  unit (1, 2) for program-cache room and captured spread (more units hold sort programs): pressure
  6.13c must budget for. The dummy could not predict the gain (the sort class was an intercept from walls): refit after
  structural changes.

#### 6.13b Routed experts grouped by expert for chunks (outline; spec after 6.13a)

A chunk's rows grouped by expert on the card (each expert's rows gathered, its `gate` / `up` / `down` blocks read
once, the outputs scattered back and summed in today's ascending order): each row's products the same `K` order, so
bit for bit (ADR 0005, a schedule). At 256 rows nearly every expert is touched: ~17 GB a card a chunk (~45 ms) instead
of ~13 MB a row a layer.
