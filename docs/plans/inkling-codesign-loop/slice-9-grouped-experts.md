# Slice 9: prefill experts grouped by expert, and chunks of hundreds of rows (spec, 2026-12-16)

Status: **approved 2026-12-16** (owner: "I approve the spec"). D1 is resolved in favour of (A), and the owner dropped
bit-for-bit exactness under the performance contract the same day ([ADR 0008](../../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)):
results are held to the base model (teacher-forced top-1/top-5, PCC) and stay deterministic run to run; (B) is not
built. Was: spec, awaiting the owner's sign-off. The owner asked for it on 2026-12-16 ("until we can have acceptable
prefill, the system is totally useless"). Crates: `tt-kernels` (one new op, one mover record, the mesh exchange's
capacity), `burn-tt` (routing), `tt-models` (`moe.rs`'s prefill path). One numeric decision is the owner's (D1).

## Why

Measured: two cards, BFP8 experts, performance contract, a 1,024-position cache, commit `95e7d6f`.

| Rows a chunk | Run | Prefill 56 / 504 / 1,016 tokens | ms a chunk at 1,016 |
|--:|---|---|--:|
| 8 | `1797453217` | 2.46 / 22.06 / 44.28 s | 349 |
| 16 | `1797429538` (`3ced3e9`) | 2.39 / 18.91 / 37.64 s | 588 |
| 32 | `1797453933` | 1.96 / 15.46 / 30.74 s | 960 |

- **A chunk costs ~145 ms plus ~25.5 ms a row.** Making chunks bigger only spreads the 145 ms.
- **The ~25.5 ms a row is the problem.** That is about 33 tokens/s. A 4,080-token prompt took ~205 s at 8 rows (slice 8's
  runs). An 8,000-token prompt would take minutes.
- **The reference point** is Lottolabs' tt-metal runtime for the same model, on one P150 with BFP4 experts. It prefills
  8K tokens in 2.08 s, about 3,950 tokens/s (its README; reviewed 2026-12-16, code under
  `runtime/inkling2/tt/`, read and not run).
- **Their lever was the experts** (`moe_prefill.py`, `fast/NOTES-moe.md`). A device-side route step counts each
  expert's tokens and writes an expert-major map in 32-token pages. Each expert's weights then stream once for up to
  96-192 tokens. An FP32 combine sums each token's 8 picks in a fixed order and rounds once. At 2,048 rows, the
  experts went from 30.5 to 5.8 ms a layer, bitwise the same as their previous pipeline.
- **Ours stream each row's experts separately.** `moe::routed_experts` feeds a chunk's rows to `matmul_routed_rows`
  (at most 16 rows an op on two cards, `DENSE_ROWS_MAX`; 32 on one, `ROUTED_ROWS_MAX`). Each row gets the one-row
  product's own jobs, reading its own 8 experts' blocks. Weight traffic and job count grow linearly with rows: at
  1,024 rows a layer visit streams 8,192 expert blocks, where the grouped form streams ~250-400 pages' worth.

**What is not yet known: the experts' share of the 25.5 ms a row.** The bytes alone do not explain it. 33.8 MB of
expert weights per row per card at the ~350 GB/s slice 8 measured is ~0.1 ms a visit, ~4.6 ms of the 25.5 ms over
48 visits. But routed products are entry-bound, not byte-bound (failed-approaches C7), so their real share may be
larger. **Step 0 below measures it before anything is built.** If the experts are not the main per-row cost, the slice
is re-ranked behind what is (attention's per-row bias gather and masks, the glue's op count), and this spec is revised
rather than carried out.

## Step 0: the profile (queued, needs no approval)

A profiled 504-token prefill in 32-row chunks, two cards, at `95e7d6f`. Script:
`/tmp/claude-1000/s/972350080362/scratchpad/s8-prefill-profile.sh`. It is queued behind slice 8's bench queue.

It splits a chunk's 960 ms into:
- the routed products and their glue (`gate`/`up`, the activation, `down`, the halves' exchange);
- attention (the bias gather, masks, scores, softmax);
- everything else.

The result goes into this file and sets the predictions below.

### Step 0 result (run 1797468048, 2026-12-17; two cards, BFP8 experts, performance contract, profile build)

- **A 32-row chunk takes 1,035 ms on the card** (median of 51 replays, unit 0), 1,438 ms host-timed with the stamps'
  read-back. Unprofiled it is ~960 ms. The profiled bench reports 22.9 s for 504 tokens, and the build took 34 min.
- **Coverage is thin.** The stamp windows reached only ops 0-372 of the trace's 9,512, i.e. the first two layer
  visits. The routed `gate | up` gather of the first visit (op 160) overflowed its unit and is unstamped; it is taken
  as op 170's 2.4 ms, its twin for the visit's other 16 rows (`DENSE_ROWS_MAX`).
- **One full visit (ops 54-220, the chunk's 32 rows through one layer): ~20.3 ms, spans summed.** A chunk makes 48
  visits (layers 6-17 run three passes), and 48 x ~20 ms is the ~1 s chunk, so the visit is representative.

| share of a visit | us | % | what |
|---|--:|--:|---|
| routed experts | ~7,550 | 37 | `gate \| up` gathers 2 x 2.4 ms, `down` streamed 2 x 1.0 ms, the halves' exchange 0.25 ms, glue |
| attention glue | 6,491 | 32 | `float_mask_fill` 1.9 ms, `float_reshape` 1.76 ms, `float_select` 0.78 ms, `float_sum_dim` 0.87 + 0.29 ms: native repacks over rows x cache |
| dense matmuls | 2,591 | 13 | the projections' row-gather pairs (0.5 ms each) |
| `tt_sum_products` | 1,838 | 9 | 64 ops of ~43 us, a row each |
| other | 1,176 | 6 | element-wise chains, norms |
| K/V scatter | 604 | 3 | two BF16 bit repacks a visit |

- **Reading.** The routed experts are the largest single share, but a minority (~37%). Attention's glue is nearly as
  large, and it scales with rows x cache length, so it grows at long prompts. The `tt_sum_products` ops (one a row)
  and the native repacks are per-row work that big chunks do not amortise.
- **The bias is banded.** It is zero at or past `rel_extent` (1,024) and sliding layers see a 1,024 window, yet the
  bias is built as a dense `[heads, t, len]` table (24 heads), transposed and masked. At a 1,024-row chunk of an
  8K prompt that is ~200M F32 elements a visit. Building only the band, and no bias for flash blocks outside it, is
  the next slice's first candidate.
- **Consequence for this slice.** Grouping can remove at most ~37% of a 32-row chunk's time. At 1,016 tokens that is
  30.7 s -> ~20 s at best, short of the slice's 15 s target. The rest of the target needs bigger chunks (S9.5) plus
  the next slice: attention's repacks and `tt_sum_products`. The direct measure is the grouped A/B (run queued).

## Progress (2026-12-17)

- **S9.1-S9.3 and S9.4's refusal handling built** on `opt/slice-9-grouped` (`357d1c3`); ttsim gates `step350`-`step352`
  pass, eager and traced, one card and two.
- **First measure, 32-row chunks** ([log](../../learnings/performance-log.md#inkling-2-mini-slice-9-prefill-experts-grouped-by-expert-first-measure-2026-12-17-cards-0-and-1)):
  prefill -7.1% at 1,016 tokens (28.56 s against 30.74 s), decode unchanged, tokens identical; agreement within the
  floor. A third of the predicted ≥18%.
- **The grouped build takes 6.5x as long** (114 min), almost all of it the barrier analysis's `Dependencies`
  (5,792 s against 67 s). Chunks of 128-512 rows (S9.4) would not build within a run's limit, so their runs wait
  for this to be found and fixed; it is being reproduced on dummy cards (`tt-dummy`).
- **Fixed** (`627d925`): every page of `matmul_grouped` recorded its whole source again on each unit (~1,650
  accesses a unit an op), and `Dependencies` walked each copy. `barriers::footprint` now merges a unit's ranges of
  one kind within an op before the walk; `the_analysis_is_the_reference_field_by_field` (400 random captures against
  the unmerged walk) passes, and fails when reads are merged into writes. On dummy cards at 6 layers, `Dependencies`
  takes 5.8 s instead of 77.8 s (per row: 4.8 s), and a 512-row chunk builds.
- **Chunks of 128-512 rows do not fit as one trace each** (runs `1797488434`, `1797491022`, `1797493909` at
  `627d925`: each stopped by the host-memory guard at ~5.5 GB free while capturing). A trace holds one 32-byte entry
  a tile move, and the entries per prompt row do not fall with the chunk:

  | where | chunk | entries | GDDR a card | per prompt row |
  |---|--:|--:|--:|--:|
  | dummy, 6 layers | 32 | 21.0M | 0.68 GB | 656k |
  | dummy, 6 layers | 512 | 315.5M | 10.1 GB | 616k |
  | silicon, 24 layers (`1797473792`) | 32 | 178.7M | 5.76 GB | 5.6M |

  At 24 layers a 128-row chunk would take ~23 GB a card and 256 or 512 rows more than a card's GDDR. The capture
  keeps a card's entries on the host until it is stored (`UnitCapture::stream`, `pending_sections`), so the build
  process peaks at 14.1 GB with 32-row chunks and 34.8 GB with 32 and 512 (dummy, 6 layers, two cards). Bytes per row
  do fall (483 MB to 138 MB): bigger chunks pay in bytes, not in entries.
- **What the entries are** (each op's section entries counted, dummy, 6 layers, a 32-row chunk; corrected the same
  day: a first count by moves alone credited the block attention residual's gathers to the position bias). One visit
  of a full-attention layer, 3.09M entries:

  | part | entries | share | what they are |
  |---|--:|--:|---|
  | position bias: the `[t, heads, extent]` table reshaped to `[t * extent, heads]`, rows selected, the far mask | 1,729k | 56% | `COPY_WORDS`, one a ~48-byte piece (12 heads a card, F32) |
  | flash combine (`sum_dim` over the blocks, swaps) | 632k | 20.5% | `COPY_WORDS` |
  | block attention residual (`attention_residual`: a `[nq, h] x [h, n]` product a position) | 339k | 11% | row-gather reads of ~62 bytes |
  | MoE (`route_pages`, `matmul_grouped`, combine) | 108k | 3.5% | `GATHER` records, many tiles each |
  | K/V scatter (BF16 bit repacks) | 69k | 2.2% | `COPY_WORDS` |

  Over the whole trace, `COPY_WORDS` from native repacks are 63% of the entries. By moves (tile reads and writes),
  the residual's per-position products are 27% at 32 rows and 51% at 512 (115k a row either way); the grouped
  experts fall from 151k to 17.7k a row. The bias, the flash combine and the residual all do work per (row, key)
  or per row in pieces smaller than a tile; the experts' and projections' `GATHER` records do not. Slice 10
  ([spec](slice-10-trace-entries.md)) takes these on. Even then, a chunk past ~128 rows needs a trace that does not
  grow with rows (a chunk trace replayed at a row offset, or a layer's trace replayed per layer); that is a design
  change for the owner, not part of S9.4 as approved.
- **Landed 2026-12-17 at 32-row chunks** (`2bc8c960`): `TT_GROUPED_ROWS` became `moe::GROUPED_ROWS` (32; gates set
  it with `set_grouped_rows`), `TT_PROBE_FLASH_PAST` deleted. Gates: host suite, firmware lint with and without
  `profile`, step187 (`1797524353`), and the full set (step278 12/12 `1797525096`, silicon_tp_inkling 2/2
  `1797528557`, silicon_serve two cards `1797529667`, step12_mnist 8/8 `1797530737`, Qwen4's four layers
  `1797530753`, conformance 0 unexpected). Bigger chunks wait for slice 10.

## Design

### S9.1 The route table: a new op, exact integer work

Input: a chunk's `ids` `[rows, k]` (I32, on the card) and the card's expert window (two cards hold 64 experts each).

Output: the card's page table.
- A **page** is up to 32 tokens routed to one expert. It holds the expert's block index, the 32 token rows (or
  "none"), and each token's pick slot.
- Pages are counting-sorted by expert, ascending, and tokens within a page ascend.
- The table has a **fixed capacity**: `ceil(rows k / 32) + experts_on_card` pages, the worst case when every pick
  lands on one card. A trace's programs therefore never depend on the routing.
- Unused pages name the card's **zero block**, which the halves layout already keeps.

There is no arithmetic, so no numeric contract applies. The oracle is a host model of the sort. The op will be built
from existing ops (one-hot against an arange, a cumulative sum, a scatter) if those fit in a few ops; otherwise as a
small data-movement-core kernel. Firmware rules apply in that case (fences, no compressed instructions).

### S9.2 Grouped `gate | up`: bit for bit

Each page is one job group. It does three things:
1. **Gathers its tokens' rows of `x`** into one tile row of `A`.
2. **Reads its expert's `gate` and `up` blocks once** (`GATHER_INDEXED` by the page's expert, as `Routed::Columns`
   does today).
3. **Runs the plain product.** The activation (softcapped SwiGLU) and the pick's weight are applied by the existing
   element-wise ops, or by the epilogue where one exists.

**Bit for bit:** every output element is one token's sum over `K` for one expert. The page must use the routed
product's own `K` schedule (block, order, fidelity, packer partials), which this item pins with a gate against
`matmul_routed` row by row.

**The row gather is the open engineering question.** In tile layout a row is 2 face-row runs a tile: 72 tiles ×
2 × 32 rows = 4,608 pieces a page, and our mover pays ~0.33 us an entry. Options, chosen by a ttsim-then-card
microbenchmark before building the rest:
- (a) a new B-mover record, `GATHER_ROWS`: one entry walks an index tile and issues the face-row reads with many
  in flight;
- (b) keep a row-major twin of `x` and gather 32 contiguous 4.6 KB rows, then tilize on the unit;
- (c) the producing norm scatters rows straight into pages.

A mover change runs step172 and step173, and its refusals are checked on ttsim before silicon.

### S9.3 Grouped `down` and the combine: the numeric decision (D1)

Today a token's routed `down` is **one `K` chain over its 8 picks**, experts in ascending id. On two cards there is one
chain per card's half, then the halves are summed with card 0's first. Grouping by expert breaks that chain into
per-expert pieces. Two forms:

- **(A) Fixed-order combine (recommended).** Each page's `down` writes FP32 partials, `[token, pick]`, each summed from
  zero. A combine op then adds a token's partials in ascending expert id, FP32, and rounds once. This is what the
  reference runtime does.
  - It stays deterministic and still independent of chunk size, batch and card count.
  - It is bit for bit a new specification model, but not today's chain, so it changes results: an arithmetic change
    under the bit-exact-override rule (ADR 0006 amendment).
  - Decode takes the same form, so a token's bits stay the same whether it was prefilled or decoded. Its decode cost
    is measured in the ABBA, and is part of the decision.
  - **(A) changes decode's bits too (one row), for both models.** Its specification model keeps today's halves:
    - within each half of the experts (ids below `experts / 2`, then the rest), the partials are added in ascending id;
    - then half 0's sum plus half 1's.

    Two cards (one half each, the exchange adding card 0's first) and the one-card oracle (the halves layout) give
    the same bits. So the two-card gates that compare against the one-card oracle bit for bit (`silicon_tp_inkling`,
    `silicon_tp_qwen4`'s four layers) change on both sides in the same commit. The whole-model checks against
    Hugging Face (teacher-forced top-1/top-5, PCC) are re-run and their thresholds re-derived, not carried over.
- **(B) Today's chain, kept exactly.** A token's `down` must continue from its running sum over the lower-id experts
  (`Reload { prior }`). So `down` runs in **8 dependent waves**, wave `j` taking each token's `j`th pick.
  - Each wave has its own pages: up to `8 × (rows/32 + 64)` page slots against (A)'s `rows/4 + 64`.
  - It adds 8 barriers a layer and a regather of `down`'s `A` rows between the waves.
  - No approval is needed, but `down` streams up to ~2.4x more pages than (A), and its pages are mostly near-empty
    below ~2,048 rows.

**Estimate (not measured):** (B)'s routed MoE at 1,024 rows is ~1.5-2x (A)'s. Both are far below today's cost.

**Proposal:** build (A). (B)'s machinery (waves and a regather) is extra code that exists only to keep an order no
gate needs beyond our own oracle. If D1 says no, build (B).

### S9.4 Chunks of 128-1,024 rows

The grouped experts pay off only when pages fill: at 32 rows, a chunk touches ~112 of the 128 experts.

Today's refusals at 128 rows:
1. **The mesh exchange's descriptors.** Card 0's sender would hold 474 entries and 2,133 pieces at exchange 237,
   past its 49,152 bytes. The exchange is split into pieces that fit, or its descriptor region is sized from the
   trace.
2. **The program cache** (240 KB a unit). It is already eased by spread on refusal (`d65279e`, `95e7d6f`). The
   grouped form makes the experts' job count independent of rows.
3. **A second bug on the same path.** After the refusal, burn-fusion panics with "Should have handle for tensor"
   (`handle.rs:97`) on the capture's error path. It gets fixed and gated here.

Then `generate::schedule` buckets the prompt into the largest chunk sizes that fit: 1,024 / 512 / 256 / 128 / 32 /
8, as measured.

### S9.5 One mechanism for Inkling and Qwen4

The Qwen4 session adopts this mechanism rather than building its own. Its plan is `qwen4-loop.md` §6.13 on
`qwen4-router`.

| | Inkling 2 Mini | Qwen4-35B-A3B |
|---|---|---|
| experts, top-k | 128, 8 | 256, 8 |
| hidden, expert ff | 2,304, 1,152 | 2,048, 512 |
| routing | sigmoid + bias | softmax |
| per card on two | 64 | 128 |
| chunks | 128-1,024 | 1,024-4,096 |

- Nothing in S9.1-S9.4 depends on the model: pages take ids, whatever made them, and any `ff` of whole tiles.
- The entry point stays `moe::routed_experts`.
- Gates cover both shapes: `silicon_tp_qwen4` joins the silicon list.
- **The owner's stated target** (relayed by the Qwen4 session) is an 8,000-token prefill in 2-3 s. Qwen4 takes 211 s
  today.

### S9.6 Where the grouped form applies

At or above a row threshold set from the ABBA (likely 32 or 64), `routed_experts` takes the grouped path; below it,
today's routed products. Decode (one row) keeps today's routed products, with D1's form for `down`. The threshold
is a fixed rule, not a knob, once measured.

## Gates (new-op definition of done)

- **Route table:**
  - ttsim gate against the host model;
  - skewed routings (every pick on one expert; every pick on one card) and empty experts;
  - a negative control: a token dropped or duplicated is caught.
- **Grouped `gate | up`:**
  - ttsim gate, bit for bit `matmul_routed` row by row, on BFP8 and BFP4;
  - the zero-block pages write nothing a token reads.
- **`down` + combine:**
  - (A): bit for bit its specification model (per-expert FP32 partials, then ascending-id sums). The negative
    control is today's chain, which must differ somewhere in the gate's data.
  - (B): bit for bit `matmul_routed` row by row.
- **Silicon:**
  - card 0 one card (BFP4);
  - two cards (BFP8, `tp:0,1`) for the mesh path;
  - `step278_inkling` and `silicon_tp_inkling`;
  - teacher-forced top-1/top-5 and PCC unchanged within the stated thresholds (A changes bits, so they must be
    re-derived, not guessed);
  - the smoke entry.
- **Others:**
  - step172 and step173 if the mover changes; firmware clippy with and without `profile`;
  - conformance only if burn-tt's routing of existing ops changes.
- **The slice's full gate set** before merging.

## Measurement, prediction and the kill line

- **ABBA on two cards, BFP8, performance contract.** At 56 / 504 / 1,016 / 4,080 tokens, plus the 8,000-token target
  once chunks of 512 or more fit. Decode in the same runs.
- **Prediction (from step 0):** the routed experts are ~37% of a 32-row chunk. Grouped at 32 rows, prefill at 1,016
  tokens falls by at least half of that share, i.e. ≥18% (30.7 s -> ≤25 s); bigger chunks are measured separately.
- **Kill:** prefill not ≥1% better end to end, or decode worse by more than 0.5%.
- **Target for the slice:** 1,016 tokens in ≤ 15 s (today 30.7 s), and 512-row chunks fitting.
- **Beyond this slice:** a usable 8K prefill (≤ 10 s) needs later slices: attention's per-row work and the glue's op
  count. Both are ranked from the same profile.

## Risks

- **Step 0 may show the experts are a minority** of the per-row cost. Then the slice is re-ranked first.
- **The row gather (S9.2) may be entry-bound** like the killed RMSNorm row groups (failed-approaches). This is why it
  is benchmarked before anything else is built.
- **Fixed-capacity pages compute ~20-40% zero-block pages.** A run-time skip in the compute roles would remove them;
  it is a firmware feature of its own, deferred until measured.
- **Build time grows with the larger chunks' traces.** This is not a target (owner rule), but it is recorded.

## Owner decisions

- **D0:** sign-off on this spec.
- **D1:** the `down` arithmetic. Recommended: (A), the fixed-order combine, deterministic and independent of chunk
  size, with decode moved to the same form. The alternative is (B), today's chain kept in 8 waves.
  - The Qwen4 session's plan assumes today's bits per row. (A) would change Qwen4's results too, so D1 is one
    decision for both models.
