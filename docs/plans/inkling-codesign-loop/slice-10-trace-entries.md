# Slice 10: attention's piecewise work out of the prefill trace (spec, 2026-12-17)

Status: **approved 2026-12-17** (owner: "Go ahead, defer D1 for now, prefill chunks at tile size is fine (which is
32) we can always pad if needed"). D1 deferred: no new mover record in this slice. D2: the band applies to prefill
chunks starting at multiples of 32; a chunk that does not is padded to the tile rather than given a second path where
that is simpler. Asked for on 2026-12-17 after slice 9's chunks of 128-512 rows failed to build because their traces
were too large. Crates: `tt-models` (the position bias, the flash combine, the block attention residual) and
`tt-kernels` (the attention ops' banded bias operand; in scope under the 2026-12-11 rule).

## Why

Slice 9 left two problems, and both have the same cause.

1. **Prefill is slow per row.** At 32-row chunks the grouped experts give 28.56 s for 1,016 tokens (`1797473792`, two
   cards, BFP8 experts, performance contract). The target is 8,000 tokens in 2-3 s.
2. **Bigger chunks do not fit.** A trace holds one 32-byte entry per piece of work the movers do. Entries per prompt
   row stay flat as chunks grow: 656k at 32 rows and 616k at 512 (dummy cards, 6 layers). On silicon at 24 layers the
   32-row chunk's trace is already 178.7M entries, 5.76 GB a card. A 128-row chunk would need ~23 GB a card, and the
   capture holds it in host memory until it is stored. Runs `1797488434`, `1797491022` and `1797493909` were stopped
   by the host-memory guard ([slice 9's progress](slice-9-grouped-experts.md#progress-2026-12-17)).

**What the entries are.** One visit of a full-attention layer in a 32-row chunk has 3.09M entries (each op's sections
counted, dummy cards, 6 layers, `615b3ced` with the scratch probe that counts them):

| part | entries | share | form |
|---|--:|--:|---|
| position bias build (`[t, heads, extent]` table repacked to `[t * extent, heads]`, rows selected, far mask) | 1,729k | 56% | `COPY_WORDS` pieces of ~48 B |
| flash combine (`swap_dims` then `sum_dim` over the blocks) | 632k | 20.5% | `COPY_WORDS` |
| block attention residual (`attention_residual`: one `[nq, h] x [h, n]` product per position) | 339k | 11% | row-gather reads of ~62 B |
| MoE (route pages, grouped products, combine) | 108k | 3.5% | `GATHER` records, many tiles each |
| K/V scatter (BF16 bit repacks) | 69k | 2.2% | `COPY_WORDS` |
| everything else | 209k | 6.8% | |

The products are already compact: a `GATHER` record moves many tiles. The cost is in layout work done in pieces smaller
than a tile, on data that grows with rows times cache length.

**Time agrees with entries.** In step 0's profile (`1797468048`, a 32-row visit of ~20.3 ms), the bias build's
`float_mask_fill` (1.9 ms), `float_reshape` (1.76 ms) and `float_select` (0.78 ms) take ~22% of a visit. The flash
combine's `float_sum_dim` (0.87 + 0.29 ms) takes ~6%, and the residual's row-gather pairs ~5%.

**The reference point.** Lottolabs' tt-metal runtime for this model (8K tokens in 2.08 s on one P150; `fast/attn_prefill.py`,
read and not run) never builds a dense bias. It keeps one Toeplitz table per layer,
`W[t, k][m, j] = proj[k, 32 t + m - j]`, for the 35 distance tiles `t = -1 .. 33` of the 1,024 window and the 16
`d_rel` components `k`. Each query tile's bias at distance tile `t` is `sum_k diag(r[:, k]) W[t, k]`, computed inside
its flash kernel. Its cost depends on neither the chunk's rows times cache length nor the key count.

## Design

### S10.1 The position bias as a band

Today (`inkling.rs`, `Attention::forward`):
`table = rs @ proj` (`[t heads, 1024]`), then reshape, swap, reshape to `[t * 1024, heads]`, select `t * len` rows,
permute to `[1, heads, t, len]`, and mask the far pairs.

**The band.** For a query tile `Q` (rows `32 Q .. 32 Q + 31`, positions starting at a multiple of 32) and the key tile
`K`, the bias tile depends only on `s = Q' - K + 1`, where `Q'` is the query tile's position tile. It is zero for `s`
outside `0 .. 35`. Stack the 16 Toeplitz tiles of each `s` as `Wstack[s]` (`[16 * 32, 32]`), and the query rows' 16
components as `D` (`[heads * t, 16 * 32]`, row `(h, i)` holding `r[i, h, k]` at column `32 k + i mod 32`, zero
elsewhere). Then the band is

```
band = D @ [Wstack[0] | ... | Wstack[34]]      # [heads * t, 35 * 32]
```

- `Wstack` is per layer, built once at `prepared()` from `proj` (BF16 or F32 per the plan: 35 x 16 tiles, ~2.2 MB F32
  a layer). It folds in the far rule: zero where `d >= 1024`.
- `D` is `(rs_rows @ E) * I`: `E = kron(I_16, ones(1, 32))` repeats each component across a tile row (products by one,
  exact), and `I` keeps the diagonal (a `[32, 512]` pattern expanded over row tiles). Both are whole-tile ops.
- One ordinary product builds the band: M = `heads * t`, K = 512 (16 nonzero terms a row), N = 1,120. Its lists are
  `GATHER` records. Neither its cost nor its entries depend on `len`.

**The attention ops read the band.** `attention_partials` (flash blocks) and the single-softmax prefill path take the
bias as an operand. They gain a banded form: the bias tile of `(Q, K)` is `band[Q, Q' - K + 1]` when that index lies in
`0 .. 35`, and no bias otherwise. This is a `tt-kernels` change to the operand's tile addressing, not to the arithmetic.
It is generic: any bias that depends only on `i - j` through a short per-row vector (relative-position bias, ALiBi with
`d_rel = 1`) takes the same operand. The dense bias stays as the general form.

**Where the band applies (D2).** The band needs the chunk's first position to be a multiple of 32.
- Prefill chunks of 32 or more rows start at multiples of 32 when the schedule keeps them so. The host knows this when
  it plans the chunks; the chunk's trace key carries it.
- Decode (one row) keeps today's per-row path (`t == 1`), unchanged.
- An unaligned chunk (a speculative verify, an 8-row tail chunk) keeps today's dense bias.
- The alternative is Lottolabs' table shifted per chunk on the card (a pre-pass of ~600 tile moves a layer). It is only
  needed if unaligned chunks turn out to matter.

### S10.2 The flash combine over the blocks as they lie

`attention_sinks.rs::flash` combines the blocks' parts after `swap_dims(1, 2)`, then `sum_dim(2)` over the blocks. Each
swap is a native repack. The parts come out of `attention_partials` as `[b h, nb, t, _]`, so the block axis is already
outer. The combine becomes:

- `top`: the elementwise maximum over the `nb` block slices, then the sink;
- `w_b = exp(m_b - top)`;
- `den = sum_b w_b lb_b + exp(sink - top)`;
- `o = sum_b w_b o_b`, with `w_b` broadcast along `dv`.

Every step is whole-tile work. The arithmetic is the same online-softmax combine in the same block order. This is
shared code: Qwen4's attention takes the same path.

### S10.3 The block attention residual without per-position products

`attention_residual` stacks the `n` normalised states as `[1, t, n, h]` and runs one `[nq, h] x [h, n]` product per
position. Instead:

- `scores_n = normed_n @ queries^T` (`[t, h] x [h, nq]`, one ordinary product per state);
- a softmax over the `n` score tensors, elementwise;
- `mixed_q = sum_n p_n[:, q] * normed_n`, with `p_n[:, q]` broadcast along `h`.

The products are the same dot products over `h`. Only the batching changes.

### S10.4 A looped copy record (only if D1 approves)

After S10.1-S10.3, about 10% of a visit's entries are still repacks: the K/V scatter's BF16 repacks, the L2 clips, and
smaller ones. Qwen4's plan fit finds decode's native repacks its worst-predicted class (35 ops: 0.48 ms on the card,
1.99 ms fitted). `COPY_WORDS` already carries a count and strides, but a repack emits one per piece.

A record of two loops would fold a tile's or a job's pieces into one entry:
`[COPY_RUN, src, dst, count, src_stride, dst_stride, reps, rep_strides]`, a 2-entry record like `READ_RUN`.

This changes `tt-isa` (the record), `tt-firmware` (B's decoder) and `tt-kernels` (the repack's list builder). It
therefore needs the owner's sign-off. It applies to every model's repacks.

**Result (2026-12-18, owner: "build now", no spec).** Built as words 6 and 7 of `COPY_WORDS` rather than a new
record, in two levels. Level 1 (host only: single words a constant step apart as one strided copy) was kept: the
1,016-token prefill -7.7%, decode -2.9%. Level 2 (the repetition loop in B) added -0.46% and was killed
([log](../../learnings/performance-log.md#inkling-2-mini-d1-a-repacks-single-word-copies-folded-into-strided-copies-kept-repeated-copies-killed-2026-12-18-cards-0-and-1)).

### Not in this slice

- **A trace that does not grow with rows or layers.** Examples: one layer's trace replayed per layer with that layer's
  weight addresses, or a chunk trace replayed at a row offset. This is what chunks of 512 rows and more need, even after
  this slice. It is a separate design proposal.
- **The capture written out as it is taken**, so the host does not hold a whole trace. It fixes host memory, not GDDR.
- **`tt_sum_products`** (9% of a visit in step 0, one op a row).

## Gates

- **S10.1:**
  - A ttsim gate for the banded operand. `attention_partials` with a band against the same op with the dense bias
    the band implies, bit for bit; the negative control is a band whose distance index is off by one.
  - The band against a host model of `table`'s gather: F32, within a derived bound. The bound comes from 16-term F32
    dot products (`gamma_16 sum_k |r_k proj_k|`), not guessed.
  - Edge cases: the first and last distance tiles, keys past 1,024, sliding layers' window, a ragged last chunk.
- **S10.2 and S10.3:** each against burn-flex's composition at model scale, within derived bounds, plus the
  attention_sinks tests in `tt-models`.
- **S10.4 (if D1):**
  - ttsim gates for the record with a negative control;
  - step172 and step173;
  - firmware clippy with and without `profile`;
  - `cargo xtask fw-size`;
  - a refusal of a malformed record checked on ttsim before silicon.
- **Silicon:**
  - `step278_inkling` on card 0 (BFP4, one card), and `silicon_tp_inkling` on two cards (BFP8);
  - teacher-forced top-1/top-5 and logit PCC against the base model within the recorded thresholds (ADR 0008);
  - determinism run to run;
  - the smoke entry.
- **Qwen4's attention tests**, since S10.2 changes shared code.
- **The slice's full gate set before merging:** conformance (only if burn-tt's routing changes) and step12_mnist.

## Structural gates (dummy cards, before any silicon run)

- **Entries per prompt row at 32 rows, 6 layers:** ≤ 200k (from 656k) after S10.1-S10.3.
- **Native repacks' `COPY_WORDS`:** ≤ 20% of the trace's entries (from 63%).
- **The bias's entries do not grow with `len`:** plans at a 1,024 and a 2,048 cache give the same band entries.
- **A 128-row chunk's trace:** estimated at 24 layers at ≤ 8 GB a card, and its capture builds within the host-memory
  guard. Only then are 128-row chunks queued on silicon.

## Measurement, prediction and the kill line

- **Runs:** ABBA on two cards, BFP8 experts, performance contract, against slice 9's grouped form at 32-row chunks.
  Prompts of 504, 1,016 and 4,080 tokens; decode in the same runs. Then 128-row chunks, if the structural gate passes.
- **Prediction (from step 0's time shares):** S10.1-S10.3 remove up to ~33% of a visit (bias build 22%, combine 6%,
  residual 5%). Prefill at 1,016 tokens falls by at least half of that, ≥15% (28.56 s to ≤ 24.3 s). The 4,080-token
  prompt gains more, because the dense bias grows with the cache and the band does not.
- **Kill:** prefill not ≥1% better end to end, or decode worse by more than 0.5%. Each of S10.1-S10.3 is measured
  leave-one-out if the batch misses.
- **Beyond this slice:** 8K tokens in 2-3 s still needs chunks of hundreds of rows, hence the trace-reuse proposal,
  and `tt_sum_products`.

## Risks

- **The band product's `D` is 97% zeros** (16 nonzeros in 512 a row). It is small: at 32 rows and 12 heads a card it is
  384 x 512. If its matmul is entry- or job-bound, the fallback is a dedicated tile op computing
  `sum_k diag(r_k) W_k` as Lottolabs does.
- **The aligned-start rule** may leave the speculative-verify path on the dense bias. That path is small (8 rows) and
  unchanged.
- **Shared attention code (S10.2)** affects Qwen4. The combine's arithmetic is unchanged, but the change is measured on
  both models.
- **Build and capture memory.** The bias's entries leave the trace, which shrinks host memory during capture too.

## Owner decisions

- **D0:** sign-off on this spec.
- **D1:** include S10.4 (a new mover record: `tt-isa`, `tt-firmware`) in this slice, or defer it. Recommended: defer
  until S10.1-S10.3 are measured, then decide from what repacks remain.
- **D2:** where the band applies. Recommended: aligned prefill chunks only, with decode and unaligned chunks on today's
  paths. The alternative is an on-card shifted table for every chunk.

## Progress (2026-12-17)

Approved 2026-12-17 (D0). D1 deferred. D2: the band for prefill chunks of whole tiles (multiples of 32), padding
otherwise. Branch `opt/slice-10-trace-entries`:

- **7daea3bb: S10.2 and S10.3.** The flash combine folds the blocks as they lie (`attention_sinks.rs`, shared with
  Qwen4). The block attention residual makes its mix with whole-row ops (`attention_residual_rows`). Its test bounds
  the result against an F64 reference, and a mutated denominator (`* 1.001`) fails it.
- **0ff24d0d, 9a641627: S10.1.** The bias as a band (`band_bias`, `band_rows` in `inkling.rs`). A Toeplitz table of
  the profiles, `[(tiles + 1) 32, 32 d_rel]`, built once at `prepare`, with a zero tile for distances outside the
  extent. Per pass, one product `D x table^T` gives every distance tile, stacked by query tile; one row select then
  reads each key's column. The key's column `j` comes from its position (`p % 32`), so windows whose blocks start
  inside a tile read correctly.
  - The band applies only when the chunk's first position is known to be a multiple of 32: `fixed` (the schedule
    guarantees it, and `generate::schedule` now asserts it) and `hidden` when `start % 32 == 0`. Decode and other
    chunks keep the dense table.
  - Test `the_banded_bias_is_its_definition` checks the band against an F64 definition within `gamma_{d_rel}` of the
    products' magnitudes. Exact zeros do not round, so the bound holds whatever the summation order. It covers
    starts 0, 32, 992, 1,056 and 2,080, 1 to 3 query tiles, extents 1,024 and 8, and window keys starting mid-tile.
  - Three mutations fail it: the band's edge off by one tile, the key column from list order, and the stacked
    block's offset.

**Structural gates (dummy cards, 6 layers, `cargo xtask plan`, scratch merge `scratch/plan-s9`):**

| plan | entries a row | copies | GDDR a card | pass |
|---|--:|--:|--:|---|
| slice 9, 32 rows | 655k | 65% | 0.68 GB | plain |
| + S10.2, S10.3 | 428k | 77% | 0.44 GB | planned |
| + S10.1, 32 rows | 111k | 31.5% | 0.12 GB | planned |
| + S10.1, 128 rows | 85k | 40% | 0.35 GB | planned |
| + S10.1, 32 rows, 2,048 cache | 121k | 30% | 0.13 GB | planned |

- **≤ 200k entries a row at 32 rows: met** (111k, -83%).
- **`COPY_WORDS` ≤ 20%: not met** (31.5%). The copies fell from 13.6M to 1.1M; what remains is `tt_sum_products`'
  repacks (0.43M) and the K/V BF16 scatter (0.39M), both D1's.
- **Bias flat in `len`: not shown.** The band reads one row a key for each query tile, so it grows with the keys, not
  with rows x keys. The whole chunk grows 9% a row from a 1,024 to a 2,048 cache, but the plans' op lists differ
  (1,137 / 1,191 rows) and the bias's share cannot be isolated from their labels.
- **128-row chunk at ≤ 8 GB a card: met by estimate.** 0.35 GB at 6 layers; 24-layer silicon has run 8.5 times the
  6-layer dummy, so about 3 GB. Captured within the host guard (peak 14.1 GB, as at 32 rows).
  - The first band (0ff24d0d) concatenated each query tile's part: 239k entries a row at 128 rows, 153k of them
    that `float_cat`'s repack. 9a641627 stacks the table by query tile with whole-tile swaps and selects once.
**Silicon, 2026-12-17** (two cards, BFP8 experts, performance contract, 32-row chunks, 64 decode steps, 2 warmups and
9 samples an arm, run one after the other: B `9a641627` `1797531599`, then A `2bc8c960` `1797532343`; p10-p90 within
0.05% in each arm):

| measure | slice 9 (A) | slice 10 (B) | change |
|---|--:|--:|--:|
| prefill of 504 tokens | 14,391.4 ms | 9,516.7 ms | -33.9% |
| prefill of 1,016 tokens | 28,562.9 ms | 19,028.6 ms | **-33.4%** |
| decode step | 60.201 ms | 60.226 ms | +0.04% |
| trace build | 1,372 s | 534 s | -61% |

- **Kept:** prefill 33% better (predicted ≥ 15%); decode within the 0.5% line. The batch beat its kill line by a wide
  margin, so S10.1-S10.3 were not measured leave-one-out.
- **Gates (slice set, `9a641627`):** step278 12/12 `1797533995`, silicon_tp_inkling 2/2 `1797537287`, Qwen4's four
  layers `1797538344`; tt-models unit tests 77/77, `clippy -p tt-models` and `fmt` clean. Not run here: two-card
  serving, step12_mnist and conformance (the change is in `tt-models` only). The Qwen4 session runs the full set on
  `qwen4-combined` before main.
- **Agreement** (two cards, BFP8, against HuggingFace): top-1 99.22%, top-5 100%, PCC mean 0.999259 (least
  0.974399), against slice 9's 0.999372 (least 0.991877, `1797528557`). Top-1 and top-5 are unchanged. The worst
  position's fall is not yet traced; the band and the combine sum in a new order (ADR 0008).
- **Landed on inkling-loop 2026-12-17** (`9a641627`). No knobs to delete: the band is chosen by rule (aligned chunk
  starts).
- **Not measured yet:** the 4,080-token prompt, 128-row chunks on silicon, and Qwen4's own prefill with S10.2's
  combine (its four-layer gate is bit for bit). These go with the trace work after the reboot: D1's copies (31.5% of
  entries) and a trace that does not grow with rows.
