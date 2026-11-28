# Batched decode, laid out on Blackhole's tiles

**Status: P1 judged (2026-11-21): rule 1 met, the batch-32 step 20.9 ms against the 15.4 ms kill line (1,530 tokens/s, 1.19x tt-metal's 1,289 at short context). Several prompts a prefill chunk (2026-11-23): batch 32 end to end 1,375 tokens/s at 32-token prompts. P0 done; P1's first measurement 46.9 ms; with RoPE and the greedy pick at `B` rows 24.0 ms; the products' `A` pulled 22.5 ms; attention's repacks gone 20.9 ms; RMSNorm's statistic in groups lost. P2-P5 wait on the owner.** Promoted from `docs/proposals/` on 2026-11-19 (the proposal of 2026-10-18 is this
file's history). Roadmap W3 ([roadmap](roadmap.md), [tt-metal-parity.md](tt-metal-parity.md) §5 W3).

Batched decode decodes `B` sequences in one step, the sequences being the rows of one tile row (batches of 8, 16 and 32).
Its first measurement (P1) is the 1.7B at batch 8 and 32 against batch 1, all sequences at one position. It
decides whether the rest (per-sequence positions, a paged cache, slots) is built, and in which order.

## Why

**It is the largest gap to tt-metal, and the one goal 1 names.** On the same card and model (card 1, 2026-11-09,
[log](../learnings/performance-log.md#tt-metal-on-the-same-card-smollm2-17b-and-its-products-2026-11-09-card-1)),
tt-metal decodes 32 users at **24.82 ms a step, 1,289 tokens/s** (40.3 a user). We decode one, at 7.68 ms (~130
tokens/s, the performance contract). Our batch-1 lead does not close a 10x throughput gap.

**A decode step reads every weight once whatever the batch.** The 1.7B's BFP8 weights are 1.81 GB (a 3.9 ms floor at
~470 GB/s).
- **At batch 1:** the step makes one token.
- **At batch `B`:** the same bytes make `B` tokens, for the cost of the arithmetic and the per-sequence work (each
  sequence's attention and cache write).
- **The bound we have:** `silicon_probe_performance_contract::decode_products`, the 1.7B's products summed into a
  step (24 layers and the head), BF16 `A` x BFP8 `B` at HiFi2: 6.99 ms at `m` = 1, **10.67 ms at `m` = 32** (card 1,
  `1794332034`; [scoreboard](../learnings/performance-scoreboard.md)). The products take 1.53x for 32x the tokens.

## Why tiles decide the shape

A matmul is 32x32 tiles. Each `MVMUL` multiplies 8 rows of `SrcB` (one half of a 16-row face of `A`) by a 16x16 face
of `B` into 8 rows of `Dst`.
- **The rows a product computes come in steps of 8** ([`LiveRows`](../../crates/tt-kernels/src/matmul.rs),
  `step203`):
  - 1-8 rows cost 16 `MVMUL`s a tile pair at HiFi4;
  - 9-16 rows cost 32;
  - 17-32 rows cost 64 (both faces of `A`'s tile row).
- **The weights' bytes are the same for 1 row or 32:** a weight tile is read once and multiplied into every row of
  the tile row.
- **The per-pair compute at 32 rows:** measured at ~0.23 us a pair at HiFi4 (profile `1792298755`). A batch of up to
  32, one tile row, stays near the weight stream; lower fidelity (HiFi2/LoFi) moves the balance point up. At `m` = 32
  fidelity counts (BF16 `A`: 15.3 HiFi4 -> 14.3 HiFi2 -> 14.1 LoFi ms of products, an earlier tree; the
  [log](../learnings/performance-log.md)), where at `m` = 1 it moves nothing.
- **Batch sizes are therefore 8, 16 and 32** (then multiples of 32). A batch of 5 costs a batch of 8's arithmetic.
- **`Dst` holds 512 FP32 rows,** eight 32x32 FP32 output tiles, whatever `m` is.

## Goals

1. **Bit for bit with batch 1, per sequence, under the same contract.**
   - Each row's products keep their `K` order, and each sequence's attention is its own.
   - A sequence decoded in a batch gives the logits it would alone (ADR 0005: a batch is a schedule choice, not a
     contract change).
   - This is the main gate, as `step185`/`step187` are for batch 1. A divergence is a defect to find, never a
     tolerance.
2. **One trace per (batch bucket, attended-length bucket).** Shapes are fixed, as `TracedGenerator`'s are today.
   Sequences join and leave by slot (P4), with empty slots masked; no re-capture when a sequence ends.
3. **The weight stream is shared.** Every product reads each weight tile once a step for the whole batch. No product
   path may scale its `B` bytes with the batch.
4. **Per-sequence work scales with the sequence, not the batch's maximum** (P3, if measured worth it): a sequence at
   position 40 in a batch with one at 500 does not pay for 500 positions.
5. **No host round trip a step** beyond the token ids in and the sampled ids out.
6. **Batch 1 does not slow** (the 0.5% rule): batch 1 is the same path at `B` = 1.

## Decision rules (fixed 2026-11-19, before any measurement)

The workload is SmolLM2-1.7B under the performance contract (BF16 activations into the products, BFP8 weights, the
BF16 cache), card 0, short context (32-256-token prompts), host-timed medians (`cargo xtask bench`).

1. **Kill** if the batch-32 step is above **2x the batch-1 step** (> 15.4 ms against 7.68) once the three ops that
   only run one row natively (RMSNorm, the greedy pick, the fused attention's output) take `B` rows. Then the
   profile by op class names what scales per sequence, and attention's per-sequence items come first (roadmap).
2. **Fidelity:** products move to HiFi2 at every `m` under the performance contract only if P0 shows HiFi4 -> HiFi2
   saving at least 3% of the predicted batch-32 step. It changes batch 1's bits too (one contract, one fidelity), so
   `step269` is re-run and reviewed with the owner.
3. **The batch-1 default** through the generalized path is within 0.5% of `traced_generation`'s (ABBA by process).
4. A verdict two runs disagree on is not reproducible: re-run, then report both.
5. Every number states its contract.

**Prediction:**
- the batch-8 step 8.5-9.5 ms;
- **the batch-32 step 12.5-14 ms**, ~2,300-2,560 tokens/s (tt-metal 1,289). It is built from:
  - the products at ~10.7 ms;
  - the other ops at about their batch-1 cost (one tile row either way; ~0.7 ms);
  - attention at 32x the items (the unknown, 1-3 ms).

## Design

### Activations: sequences are rows of one tile row
- **Layout:** a step's activations are `[B, 1, hidden]` (Burn's batch dimension), so every product sees `m = B` and
  every element-wise op is today's op on `B` rows.
- **What already takes `m`** (2026-11-19):
  - `LiveRows` (8/16/32);
  - the thin products' unit cap and `thin_runs` deal (keyed on `mt == 1`, not `m == 1`);
  - row-limited SFPU programs (`tensor::eltwise_rows`);
  - `SCATTER_ROWS` / `SCATTER_ROWS_BF16` (up to 32 indices a record);
  - `Rope::at(positions [n])`;
  - the embedding's `select`.
- **What is `m == 1` only:**
  - the packed row `A` (`tensor::pack_row`), and with it the weight prefetch, busy prefetch, streamed `K` and the
    output's packed twin. At `m` > 1, `A` is read as whole tiles and a long `K` is blocked (`down`: 4 blocks of 64,
    against 2 of 128). P0 prices this;
  - the fused RMSNorm and `add_rms_norm`. The fallback, `sfpu_rms`, runs one job a tile row, so a `[B, 2048]` norm
    runs on one unit;
  - the greedy pick (`argmax_partials` refuses `rows != 1`; burn-tt's native route is `[1, cols]` only);
  - the fused attention (`attention::attention_rows`): its output is one row, `[1, items * m * dv]`.

### The cache
- **P1 (one position):** `[B, 1, max_len, w]`, sequence `b`'s rows at `b * max_len`.
  - A step writes `B` rows, `b * max_len + position`, in one `SCATTER_ROWS`.
  - Attention reads `[B, 1, 0..len, w]`, an item a (sequence, kv head), one length and one mask row for all.
  - Each sequence is prefilled through today's batch-1 chunk traces into its own cache, and the caches are
    concatenated when the batch joins.
- **P3 (if measured worth it): a pool of position-major pages,** 32 positions a page (one tile row of `[32, kv d]`).
  - Each sequence has a page table, so attention reads only its own pages (goal 4).
  - Prefill fills whole pages, and a step writes one row of its current page with `SCATTER_ROWS` and `B` indices
    built on the card.
  - A page is exactly the tile row `qk`/`pv` read: a head's keys in a page are a tile-aligned column block, read in
    place and transposed by the unpacker.

### How many sequences fit: the cache bounds concurrency
Every sequence in flight needs its own cache ([sram-residency-and-multi-card-decode.md](../proposals/sram-residency-and-multi-card-decode.md)).
- **A position costs** `layers x 2 x kv_heads x d x bytes`. For the 1.7B (24 layers, 32 key/value heads of 64):
  - 196,608 B in BF16 (the performance contract's cache);
  - 393,216 B in F32.
- **The pool** is a p150's 32 GB less the weights (1.81 GB BFP8), traces and activations.
  - 32 sequences of 2,048 positions are 12.9 GB in BF16.
  - 32 of 8K would be 51.5 GB, past one card. Batch 32 at 8K needs pages (sequences shorter than the cache), a GQA
    model, or a second card's GDDR.
- **The pool is sized by this formula at load** (P3), the batch buckets capped to what fits. A request that cannot get
  its pages waits for a slot; it never fails mid-generation.

### Attention: per sequence, batched over sequences and heads
- **The shape:** for sequence `b` and key/value head `h`, `q` is `[groups, d]` (GQA folded into rows per sequence,
  never across sequences).
- **P1:** one item a (sequence, head), all items sharing one `l` and one mask row (one position). The fused op writes
  each item's output to its sequence's row (`[B, heads * dv]`), not to one row.
- **P2:** a mask row an item (`[B, l]`), the step bucket the longest live sequence's.
- **P3:** a per-item `K` length (pages): the new piece, since today every item has the same `[m, d, l, dv]`.
- **Order:** splitting a long sequence's positions across units (flash-decode) changes the softmax's sum order. It is
  a decision point, not part of this design ([split-k-and-flash-decode.md](../proposals/split-k-and-flash-decode.md)).

### Positions, RoPE, the embedding and sampling
- **Positions:** one shared `[1]` in P1; a `[B]` tensor from P2, RoPE selecting `B` rows of its table, one a sequence.
- **The embedding:** `B` rows selected from the table in one op.
- **Sampling:** the greedy pick over each row of `[B, vocab]` in one op (P1); top-k / top-p per row with W4's box.
  Only `B` ids leave the card a step.

### Scheduling (the host side, P4)
- **Slots:** a `BatchedGenerator` holds `B` slots. A request is prefilled into free pages, then joins a free slot.
- **The step:** each step replays the trace for (bucket of live slots, bucket of the longest live page count). Empty
  slots carry a zero mask and write a dummy page.
- **Prefill and decode in one step** (chunked prefill rows beside decode rows in the same tile rows): later. It needs
  per-row causal masks, which the row-limited mask op already takes.

## The gates

- **`step277_batched_decode`** (model workload: silicon only, a `SMOKE` entry):
  - synthetic Llamas (`step187`'s `synthetic_configs`: MHA, GQA 4:1 untied, head_dim 128 ragged);
  - at `B` = 8 and 32, each sequence's prompt different, under each contract;
  - **each sequence's tokens and every logit's bits** equal its own batch-1 `TracedGenerator` run under the same
    contract.
  - **Negative controls:**
    - two sequences' cache slots swapped after prefill: their logits leave their own batch-1 runs and equal each
      other's;
    - a step attending one bucket too few positions diverges.
  - From P2: mixed lengths.
- **Each multi-row op** (RMSNorm, the greedy pick, the attention's output rows): on ttsim, row by row against the
  `m` = 1 op, bit for bit, with a negative control (a row written to its neighbour; the pick's ties, NaN and `-inf`
  padding).
- **Batch 1 unchanged:** `step185`, `step187`, `step269` (if fidelity changes), the MNIST golden and conformance.

## Phases

- [x] **P0: the bound** (2026-11-19, card 0, no new code; Results below). The products a step are 9.34 ms at 32 rows
  against 6.93 at one, at every fidelity, so rule 2 keeps HiFi4.
- [ ] **P1: one position, `B` rows** (B0 + B1 of the proposal):
  - the gate first (`step277`, failing until the rest lands);
  - `B` rows through today's ops first. The fused attention already takes a batch: an item a (sequence, head), its
    output a strided view over one row, copied when the context is reshaped to `[B, hidden]`. RMSNorm and the
    greedy pick fall back to correct compositions (RMSNorm one job a tile row, the pick several ops). Measured and
    profiled as they are;
  - [x] the gate `step277_batched_decode` (2026-11-19, card 0, 4 of 4): 8 and 32 sequences, both contracts, a
    swapped-slot and a too-short-step negative control;
  - [x] the model and generator: `TracedBatch` (`tt_models::batched`) over `FixedShapeDecoder::new_batched_cache`, a
    step `token [B, 1], position [1] -> [B, vocab]` and `[B]` ids, the batched cache and its write
    (`FixedCache::zeros_batched_in`), the last row a sequence in the head; prefill through the batch-1 chunks, each
    sequence's cache then written into its block (`SharedStateTraces::write_state_block`; a row scatter into a copy
    of the batch's cache and `write_state` until 2026-11-21). Models without `new_batched_cache` refuse `B` > 1 by name;
  - [x] the bench `silicon_bench_models::traced_batched_generation` (`TT_GEN_BATCH`), `B` = 1, 8, 16, 32;
  - [x] **the first measurement** and the batch-32 profile by op class (Results): 46.9 ms, 682 tokens/s;
  - the ops that fall back at `m` > 1, in the order the profile ranks them, each with its ttsim gate and negative
    control (Results, "P1: RoPE and the pick at `B` rows"):
    - [x] RoPE at `B` rows, and with it the cache write (9.3 + ~6.3 ms -> 1.7): the tables one row a sequence
      (`Rope::each`), so `burn_tt::rope` is one native op and writes the keys as rows the cache write takes in place
      (gate `step213_rope`, batched cases; 2026-11-20);
    - [x] the greedy pick over `[B, vocab]` (11.4 ms -> 0.09): `select::*_rows`, `Session::argmax_row` and burn-tt's
      `argextreme` for up to 32 rows (gate `step211_argmax_row`, batched cases; 2026-11-20);
    - [x] the products' `A` re-reads (2026-11-21, card 0; Results, "P1: the products' `A` pulled"): batch 32
      24.06 -> **22.52 ms**. At `m` > 1 a one-tile-row product shared nothing: every unit read all of `A`. Fixed
      before any measurement:
      - *the bound:* `A`'s gathers skipped (`tensor::probe_skip_a_reads`, timing only), per product
        (`decode_products`, `TT_CONTRACT_DECODE_SKIP_A=1`) and in the batch-32 step (`TT_PROBE_A=skip`);
      - *build* `A` pulled from holders (`tile_op::reuse::pull`, D5's scheme, the holders measured) only if the
        bound saves >= 3% of the batch-32 step (0.72 ms); *keep* it only if it saves >= 3% itself; if the best
        holder count captures under half of the bound, stop and weigh multicast (owner, 2026-11-21);
      - *prediction:* the products a step at `m` = 32 without `A` ~7.0 ms against 9.34; the step 2.5-4.5 ms faster;
      - *rule 1* reported after this, and judged once RMSNorm and attention's `q` repack take `B` rows too (owner,
        2026-11-21);
      - *outcome:* the bound ~2.9 ms (the step's own 4.76 overstates it: a product that reads no `A` sheds its
        barrier); the pull in its original order lost at every holder count; with `A` early, measured per product,
        **-1.54 ms (6.4%)**, kept;
    - [x] attention's two repacks (profile `1795251130`; 2026-11-21, card 0, Results): `q` into items before it (38 us a layer: a sequence's
      query row is not a tile's first, which a batched product's blocks need) and the context after it (38 us a
      layer: the stacked result is one row of every head of every sequence, and `o` reads `[B, hidden]`):
      - *the bound:* their spans, 0.92 + 0.92 = **1.84 ms (8%)**, measured directly (each is an op of its own);
      - *build:* `attention::Placement`, each head's query rows read where RoPE leaves them and its output rows
        written where its query lay, so the context is the projection's rows; bytes move only, so every row keeps
        its bits; batch 1's layout is unchanged;
      - *keep* only if the batch-32 step falls >= 3% (0.68 ms); *prediction:* 22.5 -> ~20.8 ms;
      - *outcome:* **20.88 / 20.92 ms** (two runs), -1.62 ms (7.2%), kept; 1,530 tokens/s;
    - [x] RMSNorm's statistic (1.53 ms: one job a tile row, so the 32 rows' statistic runs on one unit, 32 us a
      norm, before the division and scale on 64 units):
      - *the bound:* its span, **1.53 ms (7%)**, less what a statistic spread by row groups costs;
      - *build:* the statistic's jobs split by row groups, each reading its rows and computing them as the whole
        tile row's programs do (a reduction over columns moves nothing between rows), so each row keeps its bits;
      - *keep* only if the step falls >= 3%;
      - *outcome:* **lost before the step** (probe `1795279290`): 51.6-55.5 us at 4, 8 or 16 rows a job against
        29.0 for the one job, the reads' 128 entries a job costing more than the kernel work saved. Deleted, with a
        failed-approaches row naming the one form left (whole-tile reads, programs from a row offset; ~0.6-0.8 ms at
        most);
    - [x] the attention kernel itself (4.85 ms, 202 us a layer: 1,024 items on 120 units, each item's seven blocks
      one after the other with nothing of the next item's read ahead):
      - *the meter (A0):* `silicon_probe_attention_rows::attention_rows_batched`, 178 / 225 / 556 us at `l` = 64 /
        128 / 512, ~20 us an item past the first at 64, ~3 us a block an item; at 512, reads, `qk` and writes are 503
        of 556 us;
      - *build (A1):* a job of `G` heads (`attention::items_per_job`), each kernel over all `G` heads' tiles, each
        head in its own slots, the mask read once a job; every unit `ceil(heads / units)` heads or one fewer, in the
        same number of jobs (`attention::deal`); `G` = 1 at batch 1;
      - *keep* only if the batch-32 step falls >= 3% (0.63 ms) and batch 1 moves < 0.5%; *prediction:* 60-90 us a
        layer at `l` = 64, the step 20.9 -> ~18.2-19.5 ms;
      - *outcome:* **18.96 / 23.26 / 28.96 ms** at 32 / 128 / 256-token prompts (two runs), against 20.91 / 24.84 /
        34.02: -9.3 / -6.4 / -14.9%, kept; batch 1 unchanged; 106 us a layer at `l` = 64 (the prediction's low end
        missed). Round robin over `ceil(1,024 / G)` jobs first lost 3.8% at 128-token prompts (12 heads on 16 units),
        and equal jobs a unit then lost 6.5% at batch 8's 256-token prompts (4 heads on 8 units); the kept deal caps
        a unit's heads. Batch 8 at 256-token prompts is still +2.0% (Results);
    - [ ] **the deal measured in the capture:** which units hold the larger jobs moves the probe by ~5%, in opposite
      directions at short and long context, unexplained (Results), and batch 8's 256-token prompts lose 0.40 ms
      to A1 in the model (ABBA against `G` = 1, the same build) where the eager probe shows a 3 us gain. Measure
      candidate deals, `G` = 1 among them, in the capture, as
      `Session::measure_thin` does for products, with the capture's own `G` (the eager probe's arena holds more heads
      a job at `l` <= 256);
    - [x] **A2, the next job's keys and values read ahead: killed at its bound** (2026-11-24, Results, "P1: A2
      bounded"; not built). The reads alone are within 26 us of the whole op at batch 32's Step(512) (456 of 482
      us in a capture's arena, a step bound of 0.63 ms, 2.2%); every bound measured is 2.2-2.6% of its step. The
      reads are the op: with every unit reading at once they run at ~294 GB/s, the slowest unit's 1.44x the mean's.
      The box as it was: at `l` = 512 reads, `qk` and writes are 457 of 484 us,
      and a unit reads job `j + 1` only after job `j`'s `pv` is packed. Bound it first: a probe that skips the
      kernels and keeps the reads (the overlap's ceiling), then the design (job `j + 1`'s gather hung off an earlier
      block of job `j`, in the arena's other half) and its prediction here before code;
      - *what holds the next job back today:* a unit's jobs are one queue of depth-1 blocks
        (`Session::execution_groups`, attention's kernels `half: None`); each block's gather waits for every earlier
        batch packed (`RELEASED`, `Release::Packed`) and its capacity-1 reserve, and a job whose gather starts a new
        region (most do: up to 240 entries against a list's 512) also waits for NC to finish the previous region's
        writes (`finish_pair`). Nothing of job `j + 1` is read while job `j` computes or writes;
      - *the meter (P0, fixed 2026-11-24 before the run):* `silicon_probe_attention_rows::attention_rows_read_ahead_bound`,
        1,024 and 256 items (batch 32 and 8) at `l` = 256 and 512, in the eager arena and a capture's
        (`TT_ATTENTION_ARENA=capture`, so `G` is the model's): the whole op; the reads and writes beside one small
        kernel (`probe_stages`, the maximum alone); the kernels and writes with no reads (`probe_skip_gathers`); the
        regions and batches a unit runs; the pipeline detail with `TT_ATTENTION_PIPELINE=1` in a `--profile` build;
      - *the bound:* whole less the larger of reads and kernels, a layer, times 24 layers at Step(512) (256-token
        prompts) and Step(256) (128-token prompts);
      - *build* only if the bound at batch 32's Step(512) in the capture's arena is >= 3% of the 28.96 ms step
        (0.87 ms, ~36 us a layer); *kill* if the reads alone are within 36 us of the whole op (the reads are the
        op: what bounds them is recorded, and the lever moves to the attended length below);
      - *the design, if built:* `q`, `k` and `v` in two sets, the scores, statistics and output shared, the mask
        read once a unit; job `j + 1`'s keys and values gathered as a busy prefetch (`record::GATHER_PREFETCH`, B's
        `pump` issuing them in its waits) from job `j`'s first list, drained by a `WAIT_PREFETCH` in job `j + 1`'s.
        Its `G` is smaller (1 at `l` = 512 in a capture against 2; 3 at 256 against 4): the trade is priced from
        the one-head-a-job rows before code;
      - *outcome:* the kill fired (Results); the design was not built. The probe hooks stay
        (`probe_skip_gathers`, `probe_stages` without `qk`, `tt_tests::pipeline_meter`);
    - [x] **attention's read rate** (owner, 2026-11-24): at batch 32's Step(512) the op is its reads (A2), at a
      rate well under the products' and with the slowest unit's reads 1.44x the mean's. Fixed 2026-11-24 before
      any run:
      - *what the code says:*
        - the A2 rate understates the bytes. The keys and values are 2,112-byte BF16 slots, not 2,048 bytes of data.
          Every job also reads the mask again: `nt` FP32 tiles, 66.6 KB a job at `l` = 512, ~34 MB a layer at a
          capture's `G` = 2. So ~172 MB move a layer, at ~378 GB/s, not 134 MB at 294;
        - the keys and values are read at B's own cap of 8, one tile a request: 120 units at 8 is ~120 requests a
          channel, past the ~32 where the card reads less (operating notes). Units reading together at cap 8 are
          served by their position among the readers, which cap 2 evened for the products
          (`GATHER_STREAM`); attention's gathers are not streams;
        - each head's keys and values sit on two channels (`{2(h % 4), 2(h % 4) + 1}` for the 1.7B), every channel
          carrying 1/8 of the bytes; the deal's 9 against 8 heads is 1.055x, not 1.44x;
      - *the meter (R0):* `attention_rows_read_ahead_bound` counts the bytes it moves (slots and the mask's
        reads), and adds `attention::probe_skip_mask` (timing only). In the pipeline detail every unit's issue time
        is set against its grid position and its channels' bytes (`tt_tests::pipeline_meter`, the profile mode's
        `skew.tsv` by channel). Swept at batch 32, `l` = 512 and 256, a capture's arena, whole op and reads alone:
        `TT_IN_FLIGHT_CAP` 2 / 3 / 4 / 8, the mask skipped, and both; the cap of 3 and the mask skipped also at
        batch 8;
      - *build:* R1a, attention's key and value gathers read as streams (`GATHER_STREAM`, BF16's cap of 3), if a
        cap of 2-4 makes the whole op >= 36 us a layer faster (3% of the step, 0.87 ms). R1b, the mask read once a
        unit (its slot first in the arena, read only by a unit's first job), if skipping it does. Both, if both do.
        If the units even out but the op does not speed up, that is recorded, not built;
      - *keep* each only if the batch-32 step at 256-token prompts falls >= 3% (two runs), batches 8 and 16 move
        < 0.5% (or are reviewed with the owner) and batch 1 moves < 0.5% (ABBA);
      - *kill:* neither bound reaches 36 us a layer. What the meter found is recorded, and the lever moves to
        the attended length. A cache whose head's positions are contiguous on a channel, read as 16 KiB spans, is
        then a plan of its own (P3's pages);
      - *prediction:* the mask is ~20% of the bytes and the cap evens the units; the op 482 -> 300-330 us a layer,
        the step 28.96 -> 25-26 ms;
      - *outcome* (Results, "P1: attention's read rate"): the mask was 22% of the probe's bytes, and the cap evened
        the units without speeding the op: R1a not built (failed-approaches). R1b built: the probe 480.6 -> 437.2
        us, but the model's mask is not a GDDR read, and the batch-32 step fell 1.7% (28.96 -> 28.47 ms), under
        the 3% line; kept by the owner as an exception (2026-11-25), batches 8 and 16 -1.6 / -1.9% at 256-token
        prompts, batch 1 unchanged. The 1.44x spread is the readers' service by grid row, not the channels;
  - [x] **the kill** (rule 1), judged 2026-11-21 after the products' `A`, the repacks and RMSNorm (owner,
    2026-11-21): **the batch-32 step is 20.9 ms against 15.4, so rule 1 is met.** Reproduced (rule 4): 20.88 and
    20.92 ms. The rule's sequel: the profile by op class (Results) names what scales per sequence, attention's
    items first. At 1,530 tokens/s the batched path is 1.19x tt-metal's 1,289 at short context and 0.73x at
    256-token prompts (33.98 ms against 24.82). What P2-P5 become is the owner's call (below).
- [ ] **Prefill, end to end** (owner, 2026-11-21: "shouldn't we also bench prefill"). The bench reports end-to-end
  tokens/s now; at batch 32 it is 252 / 240 / 213 at 32 / 128 / 256-token prompts, against 1,530 / 1,288 / 942
  decoding, the prefill ~80% of it. Profile `1795290202`
  ([log](../learnings/performance-log.md#w3-batched-prefill-and-decode-at-long-prompts-end-to-end-2026-11-21-card-0)):
  a sequence's chunk replay is 18.5 ms, and its join is the rest. The join is 48 copies of the batch cache, 48 row
  scatters and their host jobs, which grow with the cache. It also holds the cache twice, so batch 8 at 4,096 positions
  runs out of GDDR. Two items, in order:
  - [x] no join: each sequence's block of the batch cache written on the card after its prefill
    (`SharedStateTraces::write_state_block`: a tile copy into a row view, or the in-place row scatter for a block under a
    tile row), BF16 copies of whole tiles as runs. Bound: the chunk replays, 0.59 s for 32 x 32 tokens. **Measured
    0.78 s against 6.82** (a sequence 24.3 ms, its batch-1 prefill 25.5), end to end 252 -> **976 tokens/s** at batch 32,
    each sequence bit for bit its batch-1 run (`1795294000`,
    [log](../learnings/performance-log.md#w3-batched-prefill-and-decode-at-long-prompts-end-to-end-2026-11-21-card-0)).
    The chunks still write the batch-1 cache first: writing the slot directly would save the copy, 96 MiB a sequence at
    512 positions;
  - [x] several prompts in one chunk, the products on their rows together and attention block-diagonal (2026-11-23,
    Results, "Prefill: several prompts in one chunk"): batch 32 0.78 -> **0.17 s** at 32-token prompts, end to end
    976 -> **1,375 tokens/s**; 256-token prompts at batch 32 still one at a time (4,096 rows the most a chunk
    captures).
  - [ ] the batched build's warm-up holds the batch's cache twice (an eager step writes it by value): batch 16 at
    4,096 positions is refused for room. Removing the warm-up slows the first capture (9.04 against 7.84 ms at batch
    1); what it settles is unknown (a short-cache warm-up and computed state tensors refuted,
    [log](../learnings/performance-log.md#w3-batched-prefill-and-decode-at-long-prompts-end-to-end-2026-11-21-card-0)).
    Meter it before the next fix: the first trace's reads by op against a warmed build's.
- [ ] **P2: per-sequence positions** (the proposal's B3, first half): `position [B]`, per-sequence RoPE rows, a mask
  row an item, mixed lengths in the gate.
- [ ] **P3: a paged pool and per-item `K`** (B2/B3): only if P2's profile shows attention over the longest's bucket at
  >= 3% of the step. The pool sized at load.
- [ ] **P4: slots** (B4): `BatchedGenerator`, join and leave by slot, empty rows masked; per-row top-k / top-p with
  W4.
- [ ] **P5: the measurement against tt-metal** (B5): tokens/s at 8, 16 and 32, each at its tokens/s a user, in the
  parity table; then the W5 8B model at batch 32.

**Reopened by batching** ([failed-approaches](../learnings/failed-approaches.md)), each against P1's profile and not
before it: H17's two readers a bank, edge credits, flash-decode at batch 32, and a packed multi-row `A` / prefetch at
`m` > 1 if P0 prices it high.

## Results

### P0: the products at batch rows (2026-11-19, card 0)

`silicon_probe_performance_contract::decode_products`, `A` BF16, `B` BFP8, run `1795119556`, tree `2d657ac`
([log](../learnings/performance-log.md#w3-p0-the-17bs-products-at-1-8-16-and-32-rows-2026-11-19-card-0)). Products a
step, 24 layers and the head:

| ms | HiFi4 | HiFi2 | LoFi |
|---|--:|--:|--:|
| `m` = 1 | 6.93 | 6.93 | 6.89 |
| `m` = 8 | 9.30 | 9.33 | 9.26 |
| `m` = 16 | 9.35 | 9.40 | 9.38 |
| `m` = 32 | 9.34 | 9.34 | 9.34 |

- **Rule 2: no fidelity change.** HiFi2 saves nothing at 32 rows (0.0%, against the 3% the rule asks). The
  contract's products stay at HiFi4, and batch 1's bits and `step269` are untouched.
- **The batch is nearly free in the products; one row is the special case.** 8 to 32 rows cost the same. The +2.4 ms
  over batch 1 is the paths that need a one-row `A` (the packed row, the weight prefetch, the streamed `K`): `down`
  doubles (71 -> 136 us a layer).
- **The prediction, revised before P1's measurement:** the batch-32 step at **~11-13 ms** (9.3 of products, ~0.7 of
  other ops, 1-3 of attention), ~2,500-2,900 tokens/s. The kill (15.4 ms) is unchanged.
- **A later lever:** a streamed `K` and prefetch for a multi-row `A`, up to ~2.4 ms of a batched step. It is not
  needed for the kill, so it is judged after P1 under the 3% rule.
  *Judged 2026-11-28 (the review's D1):* one-tile-row blocks in the measured choice, batch 32 19.01 -> 17.28 ms
  (-9.1%), batch 8 -10.5%, bit for bit ([log](../learnings/performance-log.md#d1-one-tile-row-products-in-streamed-blocks-2026-11-28-card-0)).
  Prefetch of a block's first `B` chunks is not built.

### P1: the first measurement, `B` rows through today's ops (2026-11-19, card 0)

`silicon_bench_models::traced_batched_generation`, SmolLM2-1.7B, the performance contract (BFP8 weights, BF16
activations into the products, a BF16 cache, HiFi4), 512-position cache, 64 tokens, one shared position, host-timed
medians of 567 steps, run `1795128679`, tree `2d657ac` + this change
([log](../learnings/performance-log.md#w3-p1-the-17b-at-batch-1-8-16-and-32-through-todays-ops-2026-11-19-card-0)).
Decode step in ms:

| batch | 32-token prompts | 128 | 256 | tokens/s (32) | tokens/s a user |
|--:|--:|--:|--:|--:|--:|
| 1 | 7.79 | 8.25 | 8.70 | 128 | 128 |
| 8 | 32.4 | 33.8 | 35.9 | 247 | 31 |
| 16 | 37.1 | 39.3 | 42.2 | 432 | 27 |
| 32 | **46.9** | 49.8 | 58.5 | **682** | 21 |

- **Rule 3 holds:** batch 1 through the batched path is `TracedGenerator`'s step: 7.785 / 8.251 / 8.700 against
  7.778 / 8.220 / 8.675 (+0.1-0.4%, the same process).
- **Rule 1 is not yet judged.** It applies once the ops that run one row natively take `B` rows. As they are, the
  batch-32 step is 6.0x batch 1 (46.9 against 15.4 to pass) and 0.53x tt-metal's 1,289 tokens/s.
- **The first row costs most:** 1 -> 8 rows adds 24.6 ms, 8 -> 32 only 14.5. A row more is ~0.6 ms, so what is slow
  is fixed per step at `m` > 1: the paths that fall back from the one-row fast paths.
- **Prefill** (each sequence through the batch-1 chunks, then joined): 7.0 s for 32 sequences of 32 tokens. Two BF16
  copies moved halfword by halfword before this (`Session::copy_into_bf16`, and the join's first `slice_assign`): 889
  s at batch 8. The copy now moves whole tiles (`bf16::copy_into`, gate
  `step90_matrix_eltwise::bf16_copy_into_moves_whole_tiles_and_ragged_edges`), the join is a row scatter, and the
  state is written back once a prefill.

**The batch-32 step by op class** (`--profile`, `TT_GEN_BATCH=32`, run `1795129853`; 49.2 ms a replay on the card,
48.2 in 397 of 398 ops' spans; the batch-1 step beside it, 7.58 ms):

| what | batch 32, ms | batch 1, ms | why it is slow at 32 rows |
|---|--:|--:|---|
| the cache write (`scatter_nd` of K and V, 24 layers) | **9.34** | 0.79 (fused with RoPE) | 389 us a layer at 18 GB/s. Corrected 2026-11-20: the keys' reshape to rows, a BF16 halfword repack after the composed RoPE (below), not the scatter |
| the head product with the greedy pick fused in | **8.89** | in the products | 265 MB at 36 GB/s. Corrected 2026-11-20: the composed pick's column-index table (`tensor::metadata`, 1.5 M words a word at a time) built every step, not the product (below) |
| the greedy pick's other ops | 2.48 + one op unstamped | 0.05 (`argmax/row`) | the composition, several ops over `[32, 49152]` |
| the layers' products (`q\|k\|v`, `o`, `gate\|up`, `down`) | 12.92 | 4.32 with the head | `A` read 1.86 GB a step (each unit re-reads the rows), as much as the weights |
| attention | 4.84 | 0.64 | 256 items, 88 GB/s, 19% control |
| RoPE and its element-wise composition | ~6.3 | in the cache write | `rope/native` takes one row; the rest composes rotate-half (mul, mul, add, cat) |
| RMSNorm | 2.58 | 0.82 | one job a tile row |
| SiLU-mul, residual adds, the rest | ~0.8 | ~0.9 | |

**What this changes in P1's order.** The three ops the plan named (RMSNorm, the greedy pick, the attention output) are
~5-7 ms of the 48. The profile ranks first the cache write (9.3), the head with its pick (11.4), the products' `A`
traffic (products and head 21.8 ms, against P0's probe's 9.34), RoPE (~6) and attention (4.8). With each of these at its batch-1 cost or its P0 probe
(products 9.34 with the head), attention between its batch-1 0.64 and today's 4.84, the step would be ~13-17 ms: rule 1's verdict is still open, and
close to the line.

### P1: RoPE and the pick at `B` rows (2026-11-20, card 0)

The profile above misnamed two of its causes; the per-op detail (`what`) names them:
- **The cache write's 389 us a layer was a reshape, not the scatter.** The composed RoPE (the native op took one
  row) made the keys head-major, `[B kv, d]`; `FixedWrite::write`'s reshape to `[B, kv d]` rows then moved them as a
  BF16 halfword repack (`bf16::repack_tiles`, "BF16 bit repack", one copy a halfword). The values, a view of the
  projection's row, were written in place.
- **The head's 8.9 ms was the composed pick, not the product.** The composition builds its column-index table on the
  card, `tensor::metadata` ("resident metadata": `[32, 49152]` words, one `COPY_WORDS` each), every step. The
  product reads the same 207 MB as batch 1's, which streams it at ~400 GB/s; P0's probe put the product at 585 us at
  32 rows (FP32 `A`, BF16 `B`).

The changes:
- **RoPE, one native op for `B` rows** (`Rope::each`, used by `Llama::fixed_step_within` for `B` > 1): the tables
  one row a sequence, `[B, 1, 1, d]` (each sequence's row at its position, so also P2's form), laid out as the
  keys' rows are. The native op had refused only because one row broadcast down `B` is not a tile move. The keys
  come out as rows, the cache write's reshape is a view, and RoPE with both writes is one group again, 72 us a
  layer. Batch 1 keeps `Rope::at`; its trace is unchanged. Gate `step213_rope`: `B` = 5 and 32 sequences at
  distinct positions, `head_dim` 64 and 128, native and the composition's bits (a table row applied to the wrong
  sequence changes them); one row for every sequence composes, the same bits.
- **The greedy pick over up to 32 rows, one native op** (`select::*_rows`, `tensor::argmax_partials`,
  `argmax_fold`, `argmax_choose`, `Session::argmax_row`; burn-tt's `argextreme` routes `[n <= 32, cols]`). The
  one-row programs over every group of four rows a tile holds: a load is four rows of eight columns and the fold
  rotates within a lane row, so no value crosses rows. A partial keeps each row's key and index in its even and odd
  columns; the choice writes row `r`'s I32 at `(r, 0)`. The one-row programs are unchanged. Gates: the
  interpreter (`select::tests::the_row_programs_choose_each_row_s_host_index`, 2 / 5 / 32 rows, each row a
  different case, folding levels; fails with every group's fold stored at group 0), `step211_argmax_row` (2, 5, 32
  rows against the composition and the host, argmax and argmin, 5 x 65,601 through a level; on silicon also 32 x
  49,152 and 32 x 151,936; two rows swapped give each other's index).

Run `1795215641` (same conditions as the first measurement), decode step in ms:

| batch | 32-token prompts | 128 | 256 | tokens/s (32) | tokens/s a user |
|--:|--:|--:|--:|--:|--:|
| 1 | 7.86 | 8.24 | 8.72 | 127 | 127 |
| 8 | 18.1 | 19.5 | 21.8 | 442 | 55 |
| 16 | 20.0 | 22.1 | 25.9 | 800 | 50 |
| 32 | **24.0** | 28.1 | 37.2 | **1,332** | 41.6 |

- **Batch 32 at 24.0 ms passes tt-metal's 24.82 ms (1,289 tokens/s) at short context,** each sequence bit for bit its
  batch-1 run (`step277`, both contracts, card 0). At 256-token prompts it is 37.2 ms: attention.
- **Batch 1 holds** (rule 3): `TracedGenerator` 7.805 / 8.238 / 8.722 against 7.778 / 8.220 / 8.675 in the first
  measurement (+0.2-0.5%).
- **Rule 1 is still not judged:** 24.0 against 15.4 to pass, with three fallbacks left.

**The batch-32 step now** (`--profile`, run `1795216613`; 24.38 ms a replay on the card, 24.51 in all 327 ops' spans):

| what | ms | batch 1, or the bound | note |
|---|--:|--:|---|
| the products, the head among them | 13.45 | P0's 9.34 | `A` 1.87 GB a step, the weights 2.0 GB: each unit reads all `B` rows |
| attention | 5.77 | 0.64 | 0.92 of it repacks `q` (RoPE's rows) into items; 415 MB of keys and values at 85 GB/s |
| RMSNorm | 2.56 | 0.82 | one job a tile row |
| RoPE and both cache writes | 1.73 | 0.79 | |
| SiLU-mul, the pick (0.09), the rest | ~1.0 | | |

With the products at P0's bound, attention near its stream (the keys and values a step are 415 MB, ~1-1.5 ms) and
RMSNorm at batch 1's, the step would be ~14-16 ms: the verdict is still close to the line, and the products' `A`
traffic is now the largest item.

### P1: the products' `A` pulled (2026-11-21, card 0)

([log](../learnings/performance-log.md#w3-p1-the-bound-on-the-products-a-re-reads-at-batch-32-2026-11-21-card-0))

**The bound.** Every product's `A` gathers were skipped (timing only):
- **Per product** (`1795227172`): the products a step at `m` = 32 fall 9.33 -> 6.70 ms with BF16 `A`, and 13.00 ->
  6.74 with FP32 `A`.
- **The batch-32 step:** 24.06 -> 19.30 ms (`1795227763`).
- **The step overstates it.** A product that reads no `A` no longer depends on its producer, and the barrier pruning
  merges the two (profile `1795230246`).
- **The bound that holds** is the per-op sum with the model's operands, **~2.9 ms (12%)**. That passes the 3% rule,
  so pull was built.

**What was built.** `tile_op::reuse::pull` reaches one-tile-row products of more than one row (`tensor::thin_share`):
- **Holders:** a few units read `A` from GDDR, and the rest copy it from a holder's L1. Batch 1 (a packed one-row
  `A`) never shares.
- **Bits:** the copies land the bytes a read would, so every row keeps its terms and order.
- **Gates:**
  - `step244_operand_reuse`, one-tile-row cases on ttsim and card 0: 5, 8 and 32 rows, `K` whole and blocked, BF16 x
    BFP8 and FP32 x BF16. Shared is unshared bit for bit, each row is its own one-row product bit for bit, a trace
    replays, and a misrouted copy changes the product.
  - The pass's model test, under any interleaving, with a holder that does not wait caught.

**The order matters.** In the pull's original order a reader waited for its holder's whole gather (`A` and `B`),
then copied `A`, then read its own `B`:
- 9.33 -> 12.16 ms at the best holder count (failed-approaches);
- the meter: 26 of a reader's 62 us issuing qkv's reads were the wait.

`A` early (`Share::early`) fixes the order:
- **The holder** gathers `A` alone, credits its readers, then gathers `B`.
- **The reader** gathers its `B` first, then copies `A` in the same list.

Even so, a unit takes in `A`'s bytes at about the same rate from a holder's L1 as from GDDR (qkv's issue time 36 us
against 40). So the gain depends on the product:
- with BF16 `A` x BFP8, the probe's products a step are 9.92 ms at 32 holders against 9.33 unshared;
- with FP32 `A`, 11.26 against 13.00.

**Measured per product.** Each one-tile-row product with more than one row is timed in its capture, unshared and
with 8, 16 and 32 holders (`Session::measure_thin`), and keeps the fastest. The 1.7B at batch 32:
- qkv, `o` and gate|up pull from 32 holders;
- the head from 8-16;
- `down` stays unshared (its candidates lose: 141.6 us unshared against 154.0 at 32 holders).

The step (`1795250143`, the performance contract, the first measurement's conditions, each batch checked token and
logit bit for bit against each sequence's batch-1 run), in ms:

| batch | 32-token prompts | 128 | 256 | tokens/s (32) | tokens/s a user |
|--:|--:|--:|--:|--:|--:|
| 1 | 7.84 | 8.23 | 8.72 | 128 | 128 |
| 8 | 17.0 (18.1) | 18.4 (19.5) | 20.7 (21.8) | 470 | 59 |
| 16 | 18.9 (20.0) | 21.0 (22.1) | 24.9 (25.9) | 845 | 53 |
| 32 | **22.5** (24.0) | 26.5 (28.1) | 35.6 (37.2) | **1,421** | 44.4 |

(In brackets, before.)

- **Reproducible.** Batch 32 was 22.52 / 26.53 / 35.63 ms in an earlier run (`1795248834`).
- **Rule 3 holds:** batch 1 alone (`TracedGenerator`) was 7.838 / 8.253 / 8.718 ms.
- **Kept:** -1.54 ms, 6.4% of the step, against the 3% asked. It captures 53% of the ~2.9 ms bound.
- **The profile** (`1795251130`):
  - 23.24 ms a replay on the card, against 24.38;
  - the products 12.39 ms, against 13.45;
  - `A` 1.39 GB a step, against 1.89 (mostly `down`'s, unshared).
- **Rule 1** (reported, not judged): 22.5 ms against 15.4. Still on their `m` > 1 fallbacks: attention (5.8 ms, 0.9
  of it repacking `q`) and RMSNorm (2.6, one job a tile row).

### P1: attention's repacks, RMSNorm's statistic, and the kill (2026-11-21, card 0)

([log](../learnings/performance-log.md#w3-p1-attentions-repacks-and-rmsnorms-statistic-at-batch-32-2026-11-21-card-0))

**The repacks, removed.**
- **What was repacked:** at batch 32, attention repacked `q` into items before it and the context after it, 38 us a
  layer each (1.84 ms a step).
- **The change:** `attention::Placement` reads each head's query rows where RoPE leaves them and writes its output
  rows where its query lay. The context is then the projection's `[B, hidden]` rows, and batch 1's layout is
  unchanged.
- **The result:** batch 32 is **20.88 / 20.92 ms** (two runs), against 22.52: 7.2%, kept. Batch 8 is 15.90 ms,
  batch 16 17.56.
- **Rule 3:** batch 1 through the batched path is 7.840 / 7.843 ms, its trace the same bytes as before. Its
  reference alone was 7.813 / 7.798 (+0.35% / +0.58%; that reference varies 7.798-7.852 across four runs).
- **Gates:** `step209_attention_rows`'s batch cases (3 to 34 sequences, multi-head and grouped, with a negative
  control) and `step277`, both contracts, each sequence bit for bit its batch-1 run.

**RMSNorm's statistic in groups of rows: lost** (failed-approaches). It ran 51.6-55.5 us against 29.0, because a
job's face-row reads are bound by their entries.

**Rule 1: met.** The batch-32 step is 20.9 ms against 15.4. By op class (profile `1795280011`, 21.04 ms a replay;
batch 1 in brackets):
- the products 11.03 ms (4.3);
- attention 4.80 (0.64);
- RMSNorm 2.56 (0.82);
- RoPE and the cache writes 1.85 (0.79);
- the rest ~0.8.

What scales with the sequences is attention, 7.5x for 32x the items. The products, at 2.6x, are mostly their
one-row fast paths lost at `m` > 1 (P0: 6.93 -> 9.34 ms with `A` free of re-reads); the rest is what `A` still costs.

Even at their bounds, the step would not reach the line:
- attention at its stream rate (~1 ms);
- RMSNorm at batch 1's cost;
- the products at P0's 9.34 ms.

That is ~13.8 ms, under the line only if all three bounds are reached at once. Each is far from today's figure:
attention would have to run 4.8x faster, and the products would need the rest of their `A` traffic (~1.7 ms) gone.

### Prefill: several prompts in one chunk (2026-11-23, card 0)

([log](../learnings/performance-log.md#w3-several-prompts-in-one-prefill-chunk-2026-11-23-card-0))

**The design.** A batched chunk is `tokens [B, c]` at one shared start (the prompts share a length, as P1's steps
share a position):
- **Products:** Burn's linears see `B c` rows.
- **Attention:** the chunk's composition (`Q Kᵀ`, `softmax_rows`, `P V`) makes an item a (sequence, kv head), each
  reading its sequence's own block of the batch's cache, so it is block-diagonal with no mask of its own. The causal
  `[1, 1, groups c, len]` mask is shared.
- **The cache write:** each sequence's rows go into its block in the same in-place row scatter
  (`FixedCache::chunk_write_within`, rows `b max_len + start + i`). The chunk traces live in the batch's
  `SharedStateTraces` beside its steps, so nothing is copied after the prefill.
- **Bits:** each sequence takes its batch-1 schedule (`generate::schedule`), so each row attends to the same length
  bucket with the same mask. Each sequence's logits after its prompt, and every decode token and logit after, are
  its batch-1 run's, bit for bit, under both contracts.
- **The budget** (`batched::chunk_together`): `B c <= 4,096` rows and `B c len <= 512 x 8,192` scores (`score_cap`'s,
  so a batch's chunk holds no more scores than a batch-1 chunk may). A prompt whose schedule needs a key past it is
  prefilled one at a time, as before (`TracedBatch::prefill_each`).
- **The row cap is measured.** At 32 x 256 = 8,192 rows the trace does not capture: a unit's share of its programs
  needs more than the program cache. 4,096 rows (32 x 128) capture.

**Gates:**
- `step277_batched_decode` gains prompts of 9, 5 and 3 tokens: two chunks, the second attending to the first's
  prefix; a padded chunk; and one shorter than the smallest. It asserts the batched path ran, and that prefill one at
  a time gives the same logits.
- It now runs on every tile: on one tile a chunk of 8 sequences' prompts holds more programs than the program cache.
- `step213_rope`: a `[1, 1, t, d]` table over `[n, heads, t, d]`. It is one op at `t` = 64 and composes at `t` = 4,
  with the same bits.
- `step199`: a batch's chunks written in place at three starts, against the host, with a swapped-block control.
- burn-flex `llama_batched_chunk_host`: a batched chunk is each sequence's batch-1 chunk, logits and cache blocks, in
  both layouts.
- Each was watched failing with the block offsets dropped.

**The prediction against the measurement.** Run `1795460420`, the 1.7B, the performance contract, 512 positions, 64
new tokens, host-timed medians of 9 prefills, both ways in one process:

| batch 32 | prefill, one at a time | prefill, together | predicted | end to end (976 / 793 / 563 before) | decode step |
|---|--:|--:|--:|--:|--:|
| 32-token prompts | 782.8 ms | **171.7 ms** (4.56x) | 150-250 | **1,375 tokens/s** | 20.91 ms |
| 128 | 1,016.1 | **410.5** (2.48x) | 250-350 | **1,037** | 24.84 |
| 256 | 1,488.4 | refused (8,192 rows): 1,483.5 | 450-600 | 565 | 34.02 |

- **The kill does not fire:** 171.7 ms against the 390 ms line.
- **Decode is unchanged:** 20.91 / 24.84 / 34.02 ms, against 20.94 / 24.87 / 34.02 in `1795294000`.
- **Batch 1 is untouched:** its prefill takes the batch-1 chunks (24.3 / 31.1 / 46.0 ms, `1795455843`). Its decode
  step through the batched path is 7.970 against 7.841 alone in the same process; the p10s are 7.780 and 7.766, and
  the medians at 128 and 256 tokens are equal (8.236 / 8.236, 8.729 / 8.725).
- **128-token prompts miss the prediction** (410 against 250-350 ms). 4,096 rows cost 2.4x what 2,048 do, where the
  products alone would cost 2x. Profile it before building more on it.
- **The build:** batch 32's build is 44 min (2,625 s, against ~280 s for batch 1's alone). Each batched chunk key's
  capture times its products' candidates at 2,048-4,096 rows.
- **Batches 8 and 16** (`1795463246`): the prefill together is 55 / 97 / 215 ms at batch 8 and 92 / 187 / 457 ms at
  batch 16, at 32 / 128 / 256-token prompts, against 196 / 253 / 371 and 396 / 499 / 744 one at a time. End to end at
  32-token prompts: 484 tokens/s at batch 8 (426 before) and 856 at batch 16 (683).

### P1: attention, several heads a job (2026-11-24, card 0)

([log](../learnings/performance-log.md#w3-batched-decode-attention-several-heads-a-job-2026-11-24-card-0))

**The design.** A job of `attention_rows` was one item, a (sequence, kv head), through seven blocks. It is now `G`
items (`attention::items_per_job`), and each block's kernel runs over all `G` items' tiles:
- each item has its own `q`, `k`, scores, statistics, `v` and output slots;
- the mask's run of `nt` tiles is read once a job and cycled for each item;
- the maximum's and the sum's `B` steps one slot an item (`sfpu::kernel::Layout::b_per`).

Each item's tiles go through the same programs in the same order, so the result is the same bits (ADR 0005), and each
sequence is still its batch-1 run. `G` is `ceil(items / units)`, capped by the data arena (800 KiB in a capture: 13 /
8 / 4 / 2 at `l` = 64 / 128 / 256 / 512), a list's entries and each kernel's plan. It is 1 at batch 1.

**The deal** (`attention::deal`): every unit runs `ceil(items / units)` items or one fewer, in the same number of jobs
(`rounds = ceil(ceil(items / units) / G)`); the units with the extra item are spread over the grid, and each unit's
job sizes are rotated so a round's larger jobs fall on different units.

**The prediction against the measurement** (two runs each; the performance contract, card 0):

| batch 32 | before | predicted | after (`1795502484` / `1795505252`) | change |
|---|--:|--:|--:|--:|
| attention a layer, `l` = 64 (eager probe) | 178 us | 60-90 | 106 | -41% |
| decode step, 32-token prompts | 20.91 ms | 18.2-19.5 | **18.97 / 18.96** | -9.3% |
| 128 | 24.84 | | **23.24 / 23.28** | -6.4% |
| 256 | 34.02 | | **28.96 / 28.96** | -14.9% |

Batch 16: -4.8 / -1.8 / -2.0%. Batch 8: -3.0 / -1.2% and **+2.0% at 256-token prompts** (19.63 -> 20.02 ms,
`1795498691`; confirmed ABBA on one build, 19.60 / 19.63 against 20.02 / 20.01). Batch 1 is unchanged (`G` = 1, the plain order).

- **What the builds taught:** with `ceil(1,024 / G)` jobs dealt round robin, Step(256)'s 256 jobs of 4 put 12 heads
  on 16 units, and 128-token prompts lost 3.8% (25.78 ms). Equal jobs a unit fixed that, but equal jobs are not
  equal heads: batch 8's Step(512) put 4 heads on 8 units, +6.5% at 256-token prompts. The kept deal caps a unit's
  heads. Which units hold the larger jobs still moves the probe by ~5%, in opposite directions at short and long
  context; that is unexplained, and the deal measured in the capture is the box above.
- **Against tt-metal's 24.82 ms:** 1.31x ahead at 32-token prompts, 1.07x at 128, 0.86x at 256 (0.73x before).
- **Left:** at `l` = 512 the op is its reads (A2, above). A capture refused for programs scattered between other
  traces' is now taken again in a cleared cache (log).

### P1: A2 bounded, the next job's reads ahead (2026-11-24, card 0)

([log](../learnings/performance-log.md#w3-a2-bounded-the-next-jobs-reads-ahead-killed-before-building-2026-11-24-card-0))

**The bound** (`silicon_probe_attention_rows::attention_rows_read_ahead_bound`, the performance contract's operands,
`G` as each arena gives it; runs `1795536139` eager, `1795536146` a capture's arena):

| capture arena, us a layer | whole | reads alone | kernels alone | bound | x 24 against the step |
|---|--:|--:|--:|--:|--:|
| batch 32, `l` 512 (256-token prompts) | 482.5 | 456.1 | 288.9 | 26.4 | 0.63 ms, 2.2% of 28.96 |
| batch 32, `l` 256 (128-token prompts) | 249.1 | 227.6 | 155.9 | 21.5 | 0.52 ms, 2.2% of 23.26 |
| batch 8, `l` 512 | 157.0 | 135.3 | 98.6 | 21.8 | 0.52 ms, 2.6% of 20.02 |
| batch 8, `l` 256 | 85.6 | 59.1 | 53.9 | 26.5 | 0.64 ms, 3.7% of 17.04 |

"Reads alone" keeps the reads and writes beside one small kernel (the maximum); "kernels alone" keeps the kernels
and writes and reads nothing. The eager arena gives the same picture (32.6 / 20.2 / 20.2 / 25.9 us). **The kill
fired:** at batch 32's Step(512) the reads alone are within 36 us of the whole op. Batch 8's Step(256) clears 3% of
its step alone (0.64 ms), but batch 32, the parity workload, does not, and the design would cost `G` (1 against 2 at
`l` = 512 in a capture). Not built.

**Why: the reads are the op, and the units already take turns at them.** The pipeline detail (`1795536198`, a
`--profile` build, the capture's arena, `l` = 512, 1,024 items):
- whole op: the mean unit issues reads for 173 us, waits on them (T0 starved) for 197, and runs kernels for 245. Per
  unit, reads and kernels alternate, but while one unit computes the others read;
- reads alone, every unit at once: the mean unit issues for 294 us and the slowest for **422**, so the card moves
  134 MB a layer at ~294 GB/s, and the slowest unit sets the op. *Corrected 2026-11-24 (the read-rate box below):*
  the records read 178.6 MB a layer, 138.4 of keys and values in their slots and 39.9 of the mask read again every
  job, so ~391 GB/s;
- one region a unit in every variant (`DataflowStats`): no job waits for the previous job's writes.

**What this leaves for attention at long prompts:** the read rate itself (294 GB/s here, against the ~470 GB/s the
products stream) and the 1.44x spread between units' reads (each head's keys and values lie on two of the eight
channels, tile `(i, j)` on channel `j % 8`; whether that or the NoC distance makes the slow units is not measured),
and the attended length (the box after A2).

### P1: attention's read rate (2026-11-24, card 0)

([log](../learnings/performance-log.md#w3-attentions-read-rate-metered-the-mask-read-once-a-unit-2026-11-24-card-0))

**The meter (R0)** (`attention_rows_read_ahead_bound`, extended; a capture's arena, the performance contract's
operands; `tt_tests::pipeline_meter::ranked_units` for the units). At batch 32's Step(512) a layer reads **178.6 MB**:
138.4 of keys and values in their 2,112-byte slots, 39.9 of the mask read again by every job, 0.3 of queries.

| Step(512), us a layer | cap 8 | cap 4 | cap 3 | cap 2 |
|---|--:|--:|--:|--:|
| whole op | 480.6 | 480.5 | 482.4 | 495.2 |
| reads alone | 457.0 | 434.1 | 425.8 | 415.8 |
| whole op, no mask | 431.0 | 437.9 | 443.9 | 455.8 |

- **R1a, a lower cap, not built:** the reads alone gain 41 us at cap 2, the whole op loses 15. A unit's reads
  alternate with its kernels while other units read, so a lower cap only slows each unit's own reads.
- **The 1.44x spread is by grid row, not channel:** reads alone, the mean unit's issue falls from 408 us at
  translated row y = 2 to 194 at y = 11, flat by column (286-301) and by the channel a unit reads most (284-299). In
  the whole op the spread is 1.16x and it is the deal's (9 heads against 8).
- **R1b, the mask read once a unit, built:** its bound 49.6 / 54.9 us a layer. The mask's slot first in the arena,
  read only in each unit's first job (`attention::job_units`, shared with the session's round robin); bit for bit
  (`step209`'s `a_unit_s_later_jobs_reuse_its_mask`). The probe: 480.6 -> **437.2** us at Step(512), 249.9 -> 243.8
  at Step(256).

**In the model, below the line:** batch 32 decode step 18.96 / 23.26 / 28.96 -> **18.97 / 23.15 / 28.47 ms** at 32 /
128 / 256-token prompts (two runs each), **-1.7%** at 256 against the 3% rule. Profiled, attention at Step(512) is
505.1 us a layer against 518.1 with the mask read every job: in the model's capture the mask is not a GDDR read (the
card's reads differ by 0.09 MB a layer), so the probe's 40 MB a layer were not the model's. **Kept by the owner as an
exception** (2026-11-25): bit for bit and without a knob.

**Batches 8, 16 and 1** (the old order and every job's read restored by temporary switches for the A runs,
since deleted): batch 8 at 256-token prompts 20.02 -> **19.72 / 19.70 ms** (-1.6%), batch 16 23.06 -> **22.66 /
22.61** (-1.9%); 128-token prompts within 0.5% (`1795652386` against `1795630858`, `1795656167`). The 32-token
rows are the median of two traces' steps (Step(64) and Step(128), half each), so it lands on either: the old
order gave 15.70 / 17.06 ms, R1b 15.69 / 17.36 and 15.45 / 16.64, with the same p10 and p90. Batch 1 ABBA within
0.5% at every prompt (7.85-7.96 / 8.21-8.25 / 8.70-8.74 ms; `1795634623`, `1795636339`, `1795637890`,
`1795639442`): `G` = 1, so every unit's only job reads the mask, as before.

### P1: the batch-32 step by phase (2026-11-27, card 0)

The first barrier share at batch 32, from the review plan's D3a meter ([kernel-ceiling-and-l2-graph.md](kernel-ceiling-and-l2-graph.md#d3-the-per-op-floor-roadmap-w9-f16-and-edge-credits-again-h4s-revisit)).
Performance contract, safe image, 32-token prompts, Step(64), profile `1795795856` (on the card 19.14 ms a profiled
step; 18.96 unprofiled). The products take **14.04 ms**, other ops 5.35, and barriers **1.46 ms (7.6%)** of the
step against batch 1's 1.68 of 7.86 (21%). The products' rows grow the step and the barriers do not. Other ops by
phase: writer wait 1.13 ms, kernels' wait 1.36, barrier 0.62, data 1.39. This profile predates the meter's fix for
repeated stamps, so its control phases are not quoted. Its barrier, writer and kernel phases were stamped before.
