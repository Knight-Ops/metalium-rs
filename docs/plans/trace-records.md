# Trace records: a trace whose size scales with ops, not with rows

**Status: spec, draft** (2026-12-19, branch `perrun/trace-records` from main `64b37a96`).
- Prefill root cause 2. Host-only analysis; no card time.
- The only code is one dummy-device measurement, `plan_models::inkling_eager_chunk_host_stages` (§6.1).
- The Qwen4 session ("deltanet-state-l1-ngram-hiding") builds this after its hang fix and its 8k bench.
- The firmware phases (T1, T2) come under the owner's standing firmware approval. This spec is that approval's
  "spec first".

Companion documents. This spec counts nothing that they count:
- **[row-layout.md](row-layout.md)** (Inkling session) owns:
  - the **time** of row-routed movement: face-row reads at 25-35 GB/s;
  - the removal of expands and reshape repacks (its §2.1).

  Its census and this one use the same plans and the same count (top-level plus listed entries).
- **`operand-reuse.md`** (Inkling session, PR #106) owns the **per-row** chunk cost: products and attention
  re-reading `B` or KV every 32-row block. This spec takes that cost, `P`, as an input (1.677 ms a row today, ~0.30
  after its R0-R4) and projects only the fixed part of a chunk.
- **[compute-bound-prefill.md](compute-bound-prefill.md)**: Q0 (the trace budget gate), Q11 (the program cache),
  Q12 (layout moves and read in place), and the two trace formulas under its factor table.

**Contract.** A record changes how a list is stored, not what the mover does. Every phase is held bit for bit to
today's trace under both contracts ([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md)): by
trace digest on the dummy device, and by tokens on the card.

## 1. The problem

A chunk trace stores one 32-byte mover entry for nearly every face row, row copy and tile block the chunk moves. With
the `WAIT` padding that is 32.2-32.6 B an entry. So the trace grows with **rows**, and at 8k context with **rows x
keys**.

| | Inkling 2 Mini (two cards, BFP8, cache 8,448) | Qwen4-35B-A3B (40 layers, two cards, cache 4,096) |
|---|--:|--:|
| Entries a chunk row (slope between chunk sizes) | **630 k** (20 MB of trace) | **253 k** (8 MB) |
| Entries a chunk that do not grow with rows | 11.4 M | 21 M |
| Largest chunk: the busiest unit's stream in one channel-0 hole (~62-65 MB) | **~266 rows** | **~518 rows** |
| Largest chunk: all of a card's room for a chunk trace | ~775 rows (16.2 GB) | ~1,186 rows (10.4 GB) |
| Rows M2 needs (weights read once a chunk; [factor 4](compute-bound-prefill.md#the-factor-table-owner-2026-12-18-every-result-is-reported-against-it)) | 1,024-2,048 | 1,024-2,048 |

Sources:
- **Inkling plans** `s8k-c128-l8448` and `s8k-c256-l8448` (stack-8k worktree). Their commit `97055990` holds the same
  content as main `64b37a96`.
- **Qwen4 plans** `q11-qwen4-c128` and `-c256` (`0e057299`). Checked against `ring-c512` (`9d68ed33`): 158.5 M
  entries, where the slope predicts 150.6 M.
- **The busiest unit** holds 1.1-1.3% of a chunk's entries.

The contiguity wall binds today on both models. The total-GDDR line binds next.

## 2. Census

Script: `target/session-2026-12-19-perrun/scripts/kinds.py`. It sums each op's listed and top-level entries by list
kind (the `what` of the plan's `op_rows`), splitting a joined op evenly over its parts. This is row-layout §2's count.

### 2.1 Inkling by list kind, cache 8,448

| List kind | c128 | % | c256 | Per row | B a moved entry | One entry is | Emitter |
|---|--:|--:|--:|--:|--:|---|---|
| row gather list | 31.39 M | 34.1 | 62.92 M | 246 k | 65 B | a 64 B face row; rows x keys for tensors shaped by the keys | `tensor::gather_rows` |
| native repack | 28.64 M | 31.1 | 55.78 M | 212 k | 766 B | a strided `COPY_WORDS` run, one a row after D1 level 1; rows x keys | `tensor::repack_many` |
| sfpu gather | 14.30 M | 15.5 | 20.04 M | 45 k | 2.2 KB | a block of tiles on a unit: reads, launch, wait, writes | `tile_op::sfpu` |
| block copy list | 3.50 M | 3.8 | 6.94 M | 27 k | 1.8 KB | a tile block | `tensor::copy_blocks_with` |
| matmul gather (grouped) | 3.29 M | 3.6 | 4.04 M | 6 k | 1.2 KB | a `GATHER` record per page block | `tile_op::matmul` |
| blocked matmul gather | 2.45 M | 2.7 | 7.22 M | 37 k | 3.1 KB | a `GATHER` record per output block | `tile_op::matmul` |
| resident row select | 1.78 M | 1.9 | 3.03 M | 10 k | 68 B | a `SELECT_ROWS` record per index block | `index::select_rows_jobs` |
| attention partials gather | 1.73 M | 1.9 | 3.54 M | 14 k | 2.4 KB | a query block x key block | `attention` |
| BF16 bit repack | 1.50 M | 1.6 | 2.99 M | 12 k | 986 B | a tile | `bf16::repack_tiles` |
| products gather | 1.37 M | 1.5 | 2.04 M | 5 k | 3.8 KB | a block | `row_products` |
| split row, rms, scatter, cast, others | 2.1 M | 2.3 | 4.3 M | 17 k | | | |
| **Total** | **92.05 M** | | **172.77 M** | **630 k** | | | |

What the census shows:
- **The trace stores listed entries, not the mover's moves.** A matmul gather's 3.3 M listed entries expand to 37 M
  moves on the card, and a row select's 1.8 M to 79 M. Records already keep products and selects small. The bulk is
  lists of plain entries, one a move: row gathers and repacks are 65% of the trace at c128 and 69% at c256.
- **Context multiplies the layout lists.** On one build (`88a53ca0`, c128), cache 1,024 against 8,320:
  - row gather lists x3.06, native repacks x5.66, block copies x3.55;
  - sfpu gathers x1.72;
  - products and selects x1.0-1.2.

  The 8k growth is in tensors shaped by the keys: band bias, combine, masks.
- **Rows.** On the same build, cache 1,024, c128 against c512:
  - row gathers x3.88, repacks x3.92, blocked matmul x3.84: all near x4, so per row;
  - sfpu gathers x1.88 and grouped matmul x2.45: about half per op.
- **The op count does not grow with rows.** There are 8,382 ops at c128 and 10,097 at c256. The difference is fusion
  joining ops differently (+456 `float_mul` block copies, -408 `float_add + float_mul`).
- **Op-unit pairs.** A pair is one unit's share of one op. There are 736 k at c128 and 1.0 M at c256. Today each
  pair has 3.8-4.0 top-level entries.

### 2.2 Qwen4 by list kind, cache 4,096

| List kind | c128 | % | c256 | % | Per row |
|---|--:|--:|--:|--:|--:|
| native repack | 20.04 M | 37.6 | 40.21 M | 46.9 | 158 k |
| row gather list | 7.26 M | 13.6 | 15.37 M | 17.9 | 63 k |
| sfpu gather | 13.41 M | 25.1 | 15.17 M | 17.7 | 14 k |
| matmul gather | 2.68 M | 5.0 | 3.67 M | 4.3 | 8 k |
| block copy, blocked matmul (they fall with rows, as blocks grow) | 5.74 M | 10.8 | 4.69 M | 5.5 | -8 k |
| resident row select, split row, sort, delta rule, others | 4.2 M | 7.9 | 6.7 M | 7.8 | 18 k |
| **Total** | **53.36 M** | | **85.80 M** | | **253 k** |

On Qwen4 the repacks are the trace: 47% of entries at c256, and 158 k of the 253 k a row. They come from the
hyper-connections' streams and the DeltaNet head splits (row-layout §2.2).

### 2.3 Which spec owns which entries

Agreed with row-layout.md, so no entry is counted twice. Inkling, c128 at 8,448:

| Entries | Today | Owner | After |
|---|--:|---|--:|
| Expands materialized: row gather lists feeding element-wise ops, masks, `mask_fill` and products | 27.9 M | row-layout's (R) and Phase 5; Q12's R1 | ~0 |
| Reshape and transpose repacks: band bias, head split and merge | 22.3 M | row-layout's Phase 4 (the producer writes the consumer's layout) | ~0 |
| Remaining copies: repacks, block copies, BF16 repacks, split rows, the rest of the row gathers | ~15.5 M (~120 k a row) | **this spec, T2** | a constant a pair |
| Tile-op sections: sfpu, products, attention and matmul gathers | ~23.2 M (~107 k a row) | **this spec, T3** | a constant a pair |
| Index-driven reads and writes: selects, scatters, page tables | ~3.1 M (~18 k a row) | row-layout Phases 1-3 own their time; they stay one record per index block | ~18 k a row |
| **Total** | **92.1 M** | | |

If row-layout's Phases 4-5 do not land, T2 takes their 50.2 M as well: the same copies, folded instead of removed.
Either way the entry count ends the same. Row-layout's route also removes the moves and their time.

**Not counted yet: entries by mover op word.** The plan's `op_rows` name list kinds, not record kinds. Phase T0 adds
the exact count by op word, and measures how many consecutive blocks could be looped.

## 3. Design (option B)

### 3.1 What the mover already has

| Record (`tt_isa::dm::record`) | What it describes | Entries | Loop dimensions |
|---|---|--:|---|
| `GATHER` 0x10 | a product's `A` and `B` block, with its K loop | 5 | 2 (rows x K, a ragged last row) |
| `GATHER_INDEXED` 0x1B | `B` blocks by an index in L1 (routed, grouped, attention windows) | 6 | 2 + index |
| `READ_RUN` / `WRITE_RUN` 0x15 / 0x16 | a run of a tensor's tiles: row or column broadcast, transposed, by period | 3 | 1-2 |
| `SELECT_ROWS` / `SCATTER_ROWS` 0x18 / 0x1A | face rows by an index list in L1 | 3 | index |
| `SCATTER`, `FILL_PAD`, `PAD_WRITE` | tile runs out; padding | 3 | 1 |
| `POKE_RUN` 0x19 | a run of mailbox words | 2 | 1 |
| `COPY_WORDS` / `COPY_HALFWORDS` 0x45 / 0x46 (plain entries) | one strided run of up to 1,024 datums, L1 to L1 | 1 | 1 |
| `CALL` 10 | a trace stream in GDDR, fetched 64 entries (2 KB) at a time | 1 | |
| Streamed weight entries (decode-bytes-in-flight) | up to 16 KiB contiguous in one `READ` (the 11 KB routed-expert entries) | 1 | 0 |

A record may name up to `MAX_EXTENT` (65,536) tiles along a loop. A record never spans a 64-entry chunk:
`trace::chunked` pads with `WAIT`s.

### 3.2 What is missing

1. **A face-row gather in one record.** `gather_rows` writes one `READ` per 64-byte face row. `SELECT_ROWS` already
   expands face rows from an index list. What is missing is a **stride**: rows `r0 + i*stride` of a source, tile
   row by tile row.
   - The fix is an index-free `SELECT_ROWS` mode: `rows`, `row_stride`, `tile_cols`.
   - It cuts entries, not the 64 B reads. R2's lesson (step357) holds: the read bounds a face row, at ~400 cycles.
   - It does cut B's fetch. Above ~512 k face rows on a unit, step357 measured a listed `READ` at 766 cycles and an
     expanded one at 325.
2. **A 2-D (or 3-D) copy.** D1 level 1 folds a repack's single words into one `COPY_WORDS` per strided run: one entry
   a row. The missing dimension is D1's killed level 2: `reps` copies, each a constant step from the last.
   - Rows then cost one record a (block, unit) instead of one entry a row.
   - That folds 212 k entries a row on Inkling and 158 k on Qwen4.
3. **A section loop.**
   - A tile op's share on a unit is a run of blocks with the same entry shapes: reads, `LAUNCH`, CB reserve and push,
     `KERNEL_WAIT`, writes and credits. Each block's addresses are a constant step from the last.
   - The record: one `LOOP` header naming the count `n`, the body length `k`, and a delta table holding each varying
     word's step.
   - B runs the body `n` times, adding the steps.
   - Each `KERNEL` or `LAUNCH` generation advances by the body's launches per iteration. This is the arithmetic a
     replay does with `generation_base`, done by B instead.
4. **Storage across channels** (§4). This needs no record, only several `CALL`s.

Nothing here adds a new move. Each record expands on B to exactly the entries the host emits today, and that
expansion is the oracle (§8).

### 3.3 B's cost to decode a record

| | B's cost a move | Source |
|---|--:|---|
| A listed entry, small stream | ~0.33 us (~450 cycles), at any size | scoreboard; perf-log `1796009645` |
| A listed face-row `READ`, with more than ~512 k on the unit | 766 cycles | step357, `1797679154` |
| A face row expanded by `SELECT_ROWS` | 325 cycles | step357 |
| A record's header | one decode, ~50-100 cycles (an estimate; T1 measures it) | |

The difference is the fetch:
- B fetches a listed entry's 32 B from GDDR in 2 KB chunks, then decodes it.
- An expanded entry costs an address add.

A looped move therefore costs at most what a listed one does today. For streams above ~512 k entries a unit, it
costs less; Inkling's busiest unit holds 1.07-1.85 M. T1 measures this on ttsim, then on card 0.

Firmware constraints:
- **B's image room and instruction cache.**
  - Any test added to the movers' per-tile loops slowed every model 1.5-3% (dataflow-compiler.md, "Found by the
    brackets").
  - The `GATHER` loop must stay inside one 4 KiB window, or B misses.
  - So `LOOP` runs its body through the existing list loop, by rewinding B's entry pointer within the fetched chunk.
    It adds no test to the per-tile arms. A body must fit in one 64-entry chunk.
- **Retired op words stay retired:** `0x4B` `CALL_BODY`, `0x4F` `CALL_LAYER`, `0x4A` encoded reads. New records take
  new numbers.
- **D1 level 2's encoding.** It put `reps` and two 16-bit steps in level 1's words 6 and 7. T2 adopts that encoding:
  it was built and gated (`trace/copy-record`, `428ee95b`) and killed on time alone.

### 3.4 The program cache and fused `.ttinsn` code

- **Records name no programs.** A loop body launches the same kernels each iteration, and their cache addresses are
  fixed inside the body. So the cache must hold the body's programs for the whole loop. The capture pins them from
  the loop's first launch to its last, as it pins a list's programs today (`place_segment`).
- **Mid-replay program restores** (Q2's program segments, `Session::restore_programs`) are lists of `READ`s into the
  program cache. A restore never sits inside a loop body: the capture closes the loop first.
- **Fused `.ttinsn` code on T1.** T1 calls host-written code from the program cache, validated by
  `tt_isa::ttinsn::validate`. A loop changes nothing for T1:
  - each iteration relaunches T1 with the same descriptor words;
  - the roles' per-block words arrive by `POKE` / `POKE_RUN` in the body, and a stepped `POKE` is one more word with
    a step.

  No record writes the program cache. `enqueue_program_restore` stays its one writer.
- **Q11.** List scripts name kernels by cache address, and a loop re-runs one script. So a unit's distinct scripts at
  large chunks fall. Inkling's program restores a chunk on main are 76.6 k at c128 and 722 k at c256. Q11's planned
  placement owns the rest.

## 4. Trace storage

Today `Session::store_stream` gives each unit's stream **one contiguous block on channel `u % 8`** (`alloc_on`).
Refusals:
- **Qwen4 `Chunk{1024,4096}`:** needs 73.2 MB on channel 0, which has 207.9 MB free but a largest block of 64.9 MB
  (PR #101's message).
- **Inkling `Chunk{256,8448}`** on `88a53ca0`: needs 60.2 MB on channel 0. Main captures it, with 60 MB on its
  busiest unit: at the edge.

**The program store has the same wall.** `Session::store_program_words` also takes one contiguous block on channel
`u % 8` (`alloc_on`). Qwen4 c256's unit 0 holds 26.6 MB of program store beside its 33.7 MB stream (the Qwen4
session's review of #108).

**T-S, segmented streams and program stores (host only, first).** A replay queues one `CALL` a unit today:
`[CALL, channel, offset, count, generation_base, barrier_base]`. T-S changes the storage:
- **Segment size.** A unit's stream is stored as segments of at most a fixed size: say 8 MB, a whole number of
  64-entry chunks.
- **Program store.** It is segmented the same way. A restore names its source in each entry (a plain `READ` on B,
  `enqueue_program_restore`), so the restore lists just point into the right segment. No firmware change.
- **Placement.** Segments start on channel `u % 8` and walk the channels round-robin. Largest-hole-first is only the
  fallback when the round-robin channel has no room. The capture reports each channel's segment count, beside the
  free map PR #101 prints.
- **No NoC constraint.** B reads the segments on NoC0. SYS-1419's rule (each GDDR endpoint owned by one NoC, for NC's
  writes on NoC1) does not constrain where they go.
- **One list a segment.** B runs a `CALL` only as a list of its own: `run_list_at` takes it when `count == 1`, and a
  `CALL` anywhere else is refused (`tt-firmware` `mover.rs` ~2125). So the replay queues each segment's `CALL` as its
  own list, in order. Each `CALL` takes its generation base and barrier base from its own entry (`call(..., head[4],
  head[5])`), so B needs no change.
- **Generation base.** The host carries it across segments, counting each segment's launches at capture.
- **Segment boundaries.** A segment ends between ops, so no `PAIR_CALL` section is split. Sections are encoded
  relative to their own segment (`trace::encode_region`).
- **Verify first** (step391, before anything relies on it): B runs several `CALL` lists for a unit back to back,
  each with its own generation base. That includes a 3-segment case whose segment 2 starts with a `PAIR_CALL`
  section (NC's peer `CALL` follows B's per segment).

Effects:
- **The contiguity wall goes,** for streams and program stores both. The cap becomes the card's total free GDDR
  (§1, and §9's open question for Qwen4 at 8k).
- **Cost.**
  - Each segment is one more list a unit a replay: one entry plus 3 posted writes, ~1.1 us over the BAR.
  - At 8 MB segments and 60 MB a unit that is 7 more lists, ~8 us a unit. Issued unit by unit as today, ~1 ms more
    for 120 units against today's 100.4 us replay issue (scoreboard, `replay_start`). That is ~0.1% of a 1,024-row
    chunk.
  - Lists use 8 of a unit's 16 queue slots (`QUEUE_LEN`). A replay already waits for slots as a list does.
- **Channel 0.** Segments spread over every channel. Channel 0 no longer holds 15 whole streams, so its
  fragmentation stops mattering.

## 5. Predictions

### 5.1 Entries a row, trace a chunk, and the largest chunk at 8k

Assumptions:
- A folded kind costs a constant per pair: ~16 entries (header plus body), against today's 3.8-4.0 top-level. That
  is ~12-16 M entries a chunk at 0.74-1.0 M pairs.
- Room for a chunk trace: 16.2 GB a card for Inkling at 8k and 10.4 GB for Qwen4 (compute-bound-prefill's two
  formulas), at 32.4 B an entry.
- Every row after "Today" includes T-S.

| Step | Inkling: entries a row | Inkling: largest chunk | Inkling: trace at c1k | Qwen4: entries a row | Qwen4: largest chunk | Qwen4: trace at c1k |
|---|--:|--:|--:|--:|--:|--:|
| Today (contiguity binds) | 630 k | ~266 | refused | 253 k | ~518 | refused (73 MB a unit) |
| T-S: segmented streams | 630 k | ~775 | refused (21.3 GB) | 253 k | ~1,186 | 9.1 GB |
| + row-layout Phases 4-5 and R1 (theirs) | ~238 k | ~2,050 | 8.1 GB | ~95 k (estimate: Qwen4's repacks are their (c)) | ~3,200 | 3.8 GB |
| + T2: 2-D copies, strided row gathers | ~118 k | ~4,100 | 4.3 GB | ~32 k | ~9,000 | 1.7 GB |
| + T3: section loops | **~18 k** | **> 8k (no wall)** | **1.1 GB** | **~10 k** | **> 8k** | **1.0 GB** |
| T2 + T3 without row-layout's phases | ~20 k | > 8k | 1.2 GB | ~12 k | > 8k | 1.1 GB |

The end state is **~10-20 k entries a row, and ~12-21 M a chunk whatever its rows**: the trace scales with ops.
Reading the stream then costs ~1-2 ms a chunk (0.5-1 GB at 487 GB/s). Today it costs 42 us a row on Inkling
(20.4 MB), 0.34 s for 8k tokens.

### 5.2 The weight-reread factor and the fixed part of a chunk

A chunk reads the weights once (factor 4): 27.5 GB a card for Inkling, 19.1 GB for Qwen4. So for an 8k prompt the
chunk count is the weight-reread factor.

| Chunk rows | Chunks for 8,192 tokens | Inkling weights | Qwen4 weights | Inkling fixed part | Qwen4 fixed part |
|--:|--:|--:|--:|--:|--:|
| 128 (today) | 64 | 3.61 s | 2.51 s | 7.3 s | 5.4 s |
| 256 (today on Inkling) | 32 | 1.81 s | 1.25 s | 3.65 s | 2.7 s |
| 512 | 16 | 0.90 s | 0.63 s | 1.82 s | 1.36 s |
| 1,024 | 8 | 0.45 s | 0.31 s | 0.91 s | 0.68 s |
| 2,048 | 4 | 0.23 s | 0.16 s | 0.46 s | 0.34 s |

- **The fixed part a chunk:**
  - Inkling ~114 ms, from the stack plans' estimates: c128 against c256 at 8,448 fit 114 ms + 1.68 ms a row.
  - Qwen4 ~85 ms, from the `q11-qwen4` estimates: 201.2 and 317.6 ms at c128 and c256 fit 85 ms + 0.91 ms a row.
  - The fixed part includes the once-a-chunk weight read.
- **An 8k prefill = chunks x the fixed part + 8,192 x `P`.** `P` is `operand-reuse.md`'s per-row cost (PR #106):
  on Inkling 1.677 ms a row today and ~0.30 after its R0-R4; on Qwen4 0.91 today (the `q11` estimates).
- **Inkling at 8k, option B, the fixed part here and `P` from PR #106** (the same totals as its table):

  | `P` | c256 | c1k | c2k |
  |---|--:|--:|--:|
  | 1.677 ms (today) | 17.4 s | 14.7 s | 14.2 s |
  | ~0.30 ms (after R0-R4) | 6.1 s | 3.4 s | **2.9 s** |

  M2 needs both: R0-R4 for `P`, and 1,024-2,048-row chunks for the fixed part, which only this spec's phases allow
  at 8k.
- **What M2 (3 s) leaves for `P`:**
  - at 1,024-row chunks, ~0.25 ms a row on Inkling and ~0.28 on Qwen4;
  - at 2,048-row chunks, ~0.31 and ~0.32.
- So the trace must allow **1,024-2,048-row chunks at 8k**:
  - on Qwen4, T-S plus T2;
  - on Inkling, T-S plus T2 plus T3, or row-layout's phases.

## 6. The other exits: eager prefill (A) and per-layer lists in GDDR (A.5)

The external review proposes:
- **Option A:** cache job and program templates per (op, shape), so eager submission stops re-planning and
  re-checking. Run 512-4,096-row chunks eagerly, and keep traces for decode only.
- **Option A.5:** write a layer's lists into GDDR by DMA and issue one `CALL` a layer: ~40-48 submissions a chunk
  instead of thousands.
- **Option B:** traces that scale. This spec.

All three are priced here against the same fixed part.

### 6.1 Eager's cost per op today, measured warm

**Measurement.** `plan_models::inkling_eager_chunk_host_stages` ran on dummy cards (two, tensor parallel; Inkling
BFP8; blocks pinned to the stack-8k plan's). It ran three eager 512-row chunks over a 1,024-position cache, each synced,
and took card 0's session stages over the **third pass alone**. Log: `target/session-2026-12-19-perrun/prefill/eager/c512.log`;
peak RSS 27.6 GB.

A dummy card executes nothing and its writes are memory. So this is the host's own work, with PCIe priced apart below.

| Pass | Wall |
|---|--:|
| 0 (cold) | 165.1 s |
| 1 | 172.7 s |
| 2 (measured) | **204.7 s** |

The third pass ran 18,429 ops on card 0's session (eager joins fewer ops than a capture: the trace has 8.4-10.1 k),
in 538,361 unit lists, 29.2 an op.

| Stage | Time | Count | Per op | Per list |
|---|--:|--:|--:|--:|
| `Enqueue` (all below, and the rest of the queueing) | 33.2 s | 18,429 | **1.80 ms** | |
| `Place` (programs into the cache) | 19.5 s | 538,361 | 1.06 ms | 36.2 us |
| `Segments` | 4.17 s | 18,429 | 226 us | |
| `List` | 4.00 s | 538,361 | 217 us | 7.4 us |
| `Check` | 3.79 s | 538,361 | 206 us | 7.0 us |
| `Build` (program builds) | 1.42 s | 1,117 builds | 77 us | |
| `Reserve`, `Ensure`, `IdleCheck`, `Barrier` | 0.48 s | | 26 us | |
| `Drain` (free on a dummy; on a card each waits for the unit) | 0.16 s | 42,304 | 2.3 drains | |
| **Outside the session's stages**: burn-tt routing, `tile_op` lowering and job building, fusion | **~171 s** | | **~9.3 ms** | |
| **Wall, per op** | 204.7 s | 18,429 | **11.1 ms** | |

What this says:
- **The session's queueing is the smaller part: 1.8 ms an op.** `Place` dominates it: placing programs costs 36 us
  a unit list.
- **Building the op above the session is 9.3 ms an op.** That is the review's "re-planning", and it is 5x the
  session's queueing.
- **Per-op cost on the card side** (profile `1797668322`, all ops, warm-ups and captures included): 2.1 ms an op in
  `Enqueue`. This matches the dummy's 1.8 ms.
- **42 k drains a chunk, 2.3 an op** (`enqueue_segment`'s `drain_unit` on `needs_idle` or `PlaceError::Full`). On a
  dummy they are free. On a card each one stops the host until the unit drains, so the host cannot run ahead.

**PCIe, priced apart.** On a card, eager lists reach each unit's L1 ring by uncached BAR writes
(`DataMover::enqueue_form`, `l1_write`):
- a queued list costs 3 posted writes, ~0.28 us each (`replay_start`: 360 writes in 100.4 us);
- list bytes cost ~0.21 us an entry, at 152 MB/s for 32-byte stores under this host's passthrough
  (ttsim-divergence row M);
- an eager program-cache miss uploads over the BAR at ~0.6 ms (120 units x 4 KiB). The warm pass made 1,117 builds
  and placed programs 538 k times.

| PCIe floor, Inkling | Per op | A chunk (18.4 k ops) |
|---|--:|--:|
| Queue writes: 29.2 lists x 3 writes x 0.28 us | ~25 us | 0.45 s |
| Today's list bytes (c512: ~200 M entries) | | ~42 s |
| The list bytes once records are in (c2k: ~53 M entries) | | ~11 s |

### 6.2 What option A needs from the host

- **The host stays ahead only if** ops x (host cost an op) + PCIe stays under the card's chunk time,
  114 ms + rows x `P`.
  - At `P` = 0.30 ms a row (PR #106 after R0-R4), that is 421 ms a chunk at 1,024 rows and 728 ms at 2,048.
  - Over 18.4 k ops, that is **<= 23 us an op at c1k and <= 40 us at c2k, all included**.
- **Today:** 11.1 ms an op, 280-480x over. The review's 0.5-1 ms with templates is still 12-40x over.
- **Lists cannot cross the BAR.** Even with records, the list bytes are ~11 s a chunk at c2k. So option A has to
  fetch its lists from memory the card reads at speed: pinned host memory (`HOST_READ`, ~20 GB/s) or GDDR (DMA,
  ~11 GB/s). That is option A.5.
- **Programs need a GDDR backing copy,** so that a miss is one B-mover `READ` (the `restore_programs` mechanism),
  not a 0.6 ms BAR upload.
- **Drains must go.** Eager would have to plan the arena and the program cache ahead, as a capture does.

### 6.3 The MoE bonus: dynamic page counts

- A fixed trace sizes the grouped experts for the worst case, `ceil(tk/32) + E` pages a visit. Every unused page
  multiplies the zero block.
  - Inkling (k = 8, E = 64) at c128: 96 pages for 1,024 picks, ~1/3 padding.
  - At c1k: 320 pages for 8,192 picks.
  - Per row, PR #106 counts ~54 MB of the experts' 119.8 MB a row as unused pages.
- **A trace can take the same bonus.** A record can read its page count from L1 at run time (`GATHER_INDEXED` with a
  count taken from the page table). PR #106 already has this as one of its phases (-54 MB a row, -7.2% of `P`). So
  the bonus does not decide between the options.
- **Padding buckets** cost at most one partial chunk a prompt.
- **Per-layer exchange lists:** the E1 ring (PR #75) already streams the sender list. That is no longer a cap.

### 6.4 Prefill at 8k, Inkling

Each total is `chunks x max(card, host)`. The card's time a chunk is 114 ms + rows x `P`, with `P` = 0.30 ms a row (PR
#106 after R0-R4): 0.19 s at c256, 0.42 s at c1k and 0.73 s at c2k. The host's time a chunk is ops x its cost an op
(18.4 k ops), plus the lists' bytes.

| Chunk rows | B: a compact trace, replayed (T-S, T2, T3) | A.5 at today's 11.1 ms an op | A.5 at 0.5 ms an op (the review's) | A.5 at 25 us an op (templates for every op) | A: eager over the BAR, records in, 25 us an op |
|--:|--:|--:|--:|--:|--:|
| 256 | 6.1 s | ~6,500 s | ~300 s | 32 x max(0.19, 0.46 + 0.05 DMA) = **16.3 s** | ~166 s |
| 1,024 | 3.4 s | ~1,630 s | ~74 s | 8 x max(0.42, 0.46 + 0.10 DMA) = **4.5 s** | ~65 s |
| 2,048 | **2.9 s** | ~820 s | ~37 s | 4 x max(0.73, 0.46 + 0.13 DMA) = **2.9 s** | ~48 s (list bytes) |
| Host a chunk | ~0.1-1 ms (one replay, a list a segment) | 204 s | 9.2 s | 0.46 s + DMA | 0.46 s + 0.45 s + list bytes |
| Needs the records? | yes | yes | yes | **yes**: without them c1k is 21 GB of lists a chunk (~2 s of DMA) | yes |

What the table says:
- **A.5 matches B only at 2,048-row chunks,** where the card's per-row work hides a host that builds every op in 25 us.
  That is 440x faster than today.
- **At 256 or 1,024 rows, A.5 is host-bound** even at 25 us an op.
- **Option A over the BAR loses at any chunk size.**

Qwen4 has the same shape: an 85 ms fixed part, and ~7.4 k traced ops (eager not measured).

### 6.5 What each option removes

| Wall | A: eager | A.5: per-layer lists in GDDR | B: records and T-S |
|---|---|---|---|
| Whole-model program-cache wall | removed, if programs are GDDR-backed (§6.2) | removed: programs placed a layer at a time | on main already: mid-replay restores (Q2); loops cut scripts; Q11 owns the rest |
| Trace GDDR, channel contiguity | removed | a layer's lists only (~1/48) | T-S removes contiguity; T2 and T3 cut the size to ~1 GB a chunk |
| Host RAM at capture | removed | removed | falls with entries (today 5.5 GB a card at c256) |
| E1 exchange descriptor cap (`tt_isa::eth::mover::queue::fits`, 49,152 B) | removed | removed | on main already: the E1 ring (PR #75) |
| 10-90 min trace builds | removed | removed | shrink with entries; build time is not a target (owner) |
| Dynamic MoE pages | yes | yes | with a count read at run time (PR #106) |
| **Entries a row** | **kept**: eager sends the same lists every chunk | **kept** | removed |
| Host time a chunk | 204 s today; >= 0.9 s at 25 us an op | 204 s today; 0.46 s at 25 us an op | ~0.1-1 ms |
| Drains and program misses | in the loop (42 k drains a chunk today) | in the loop unless planned | planned away at capture |

### 6.6 Recommendation: option B

1. **Records come first under every option.** Eager and A.5 send the same lists the trace stores. Without records,
   a 1,024-row chunk is 21 GB of lists a chunk.
2. **B's fixed part is the card's alone.** With PR #106's `P` it gives 3.4 s at c1k and **2.9 s at c2k for 8k tokens
   on Inkling**. The host's cost is ~0.1-1 ms a chunk.
3. **A.5 reaches the same 2.9 s only at c2k, and only if every op builds in ~25 us.**
   - That is 440x under today's measured 11.1 ms. It means a template cache for every op kind, `Place` planned ahead,
     and no drains.
   - It also needs GDDR-backed programs and B's records.
   - At c1k it is still 1.3x slower than B (4.5 s against 3.4 s), and at c256 2.7x.
4. **Option A over the BAR is out:** the list bytes alone cost ~11 s a chunk.
5. **The hybrid the review allows is B after T3.** "Templates replayed from a compact trace" is what a `LOOP` record
   is: a unit's block template, replayed by B.
6. **What A.5 still offers B: faster builds.** Templates per (op, shape) would cut capture and plan time (today
   ~10-90 min), but build time is not a target. Worth taking later, off the critical path.

**Kill line for this recommendation.** If T0 finds under 60% of the sfpu, products and attention sections loopable,
T3 is replanned. Inkling would then stay at ~118 k entries a row: ~4,100 rows at the GDDR line, still enough for
2,048-row chunks. A.5 is then re-priced with a measured template cost.

## 7. Earlier attempts, and why they stopped

| Attempt | Result | Why it stopped | Now |
|---|---|---|---|
| Layer sub-traces (`TT_SUB_TRACES`, retired 2026-11-06) | streams 5.6x smaller; decode +0.15 ms | each body fetched as often as its layer; B's room | Its retry condition ("only if trace size blocks a model") is met, but loops cut the size without a call a layer |
| Prefill chunk traces folded by layer (`CALL_LAYER` 0x4F, killed 2026-12-18) | chunk traces 825 -> 404 MB a card; prefill +1.6%, decode +3.1% | bodies fetched as before, plus a patch block a chunk; nothing was bound by size at 32-row chunks | Size binds now. Folding cuts the layers factor; records cut rows, the factor that grows. Folding returns only if ops x layers binds after T3. It does not: ~12-21 M entries, ~0.5 GB |
| D1 level 1: single-word copies folded into strided copies (kept, 2026-12-18) | entries -18.6%; prefill -7.1% | kept | T2 builds on it |
| D1 level 2: a repeated copy record (`reps`, killed 2026-12-18) | prefill -0.46%; decode -0.08% | under the 1% line on time; B's room | Its retry condition ("GDDR trace size becomes binding") is met. T2 is the retry, judged on chunk size |
| R2: a tile from 32 rows by stride or index (not built) | step357: the 64 B face-row read binds, ~400 cycles | a record cannot beat `SELECT_ROWS` on time | T2's strided gather is for entries and stream fetch, not time; row-layout owns the time |
| H4 / X6 edge credits (deleted 2026-11-28) | lost on batched decode | the barrier share | Unrelated to size; no retry |
| Megakernels (dataflow-compiler.md, external research) | traces already have no launch gaps | | per-run-overhead.md §12's persistent chain covers decode; this spec covers prefill |

ADRs:
- [ADR 0003](../adr/0003-a-tile-level-dataflow-compiler-below-burn.md): mover records are L3, the machine form the
  compiler emits. New records extend L3 and change no transform.
- [ADR 0004](../adr/0004-formats-are-edge-data-converted-only-at-unpack-and-pack.md): records carry no format
  conversion.
- [ADR 0005](../adr/0005-every-op-has-a-numeric-contract-schedules-choose-only-among-bit-equivalent-options.md) and
  [ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md): a record expands to the same moves, so
  every phase is bit-equivalent under both contracts.

None needs a change.

## 8. Phases

Each phase names an oracle, a ttsim gate with a negative control, a predicted gain and a kill line. Gates take
numbers from step390-step399 (the Inkling session has step380-389): T0 `step390_trace_census`, T-S
`step391_segmented_streams`, T1 `step392_loop_record`, T2 `step393_copy_and_gather_records`, T3
`step394_section_loops`.

### T0. The exact census, and what can be looped (host only, no firmware)

Run before T2 as well as before T3, on current main. #99 and R1 change the mix of list kinds, so T2's targets are
taken from T0's numbers, not from §2's.

- **Build.**
  - `OpBytes::count` gains a histogram by entry op word: plain entries and record headers.
  - A loopability pass over each unit's stream, like `space_report_layers`. It finds the longest runs of
    consecutive blocks with equal op words whose differing words change by a constant step.
  - Per op, the plan JSON reports entries by op word, and the share in loopable runs with their lengths.
- **Oracle.** The census's totals equal the plan's `listed` and `entries` exactly.
- **Gate.** A host test over a synthetic stream with known loops. Negative control: one block with a non-constant
  step must break its run.
- **Predicted.** It confirms §2's split, and finds >= 60% of the sfpu, products and attention sections' entries
  loopable.
- **Kill line.** Under 60%: T3 is replanned or dropped (§6.6).

### T-S. Segmented streams (host only)

- **Build.**
  - `store_stream` and `store_program_words` place a unit's stream and its program store as segments of <= 8 MB,
    starting on `u % 8` and walking the channels round-robin. Largest hole first is only the fallback.
  - Per-channel segment counts are reported.
  - The replay queues one `CALL` list a segment, in order, and the generation base carries across segments.
- **Oracle.** The trace digest, and every word the movers run, equal the unsegmented trace's. Tokens are identical.
- **ttsim gate (step391).** A trace forced into 3 segments on 3 channels replays bit for bit against one segment,
  with segment 2 starting with a `PAIR_CALL` section and the program store split too. Negative control: a wrong
  generation base on segment 2 must fail its kernel generation check.
- **Predicted.**
  - Qwen4 `Chunk{1024,4096}` and Inkling `Chunk{512,8448}` capture on the dummy device.
  - Replay time is unchanged within 0.5%.
- **Kill line.** A replay > 1% slower at the same chunk: measure the per-`CALL` cost before T2.

### T1. `LOOP` on B (firmware, after T0)

- **Build.**
  - A `[LOOP, n, k, steps_at, ...]` header, with a body of `k` entries in the same chunk.
  - A delta table, in the body's chunk.
  - Generations advanced by the body's launches.
  - The host expands every loop for its checks (`record::expand`), as it does every record.
- **Oracle.** The host's expansion, entry for entry, against the unfolded list, as the list builders' tests do for
  `GATHER`.
- **ttsim gate.**
  - A looped sfpu op and a looped copy against their unfolded forms, bit for bit.
  - Negative controls, each refused by the host and by B:
    - a body spanning a chunk;
    - `n` above `MAX_EXTENT`;
    - a step that leaves the arena.
  - step172 and step173 (the mover changed); the firmware lint with and without `--features profile`.
- **Card (card 0).**
  1. The refusals, on ttsim first (AGENTS.md).
  2. B's cycles a looped move against a listed one, at 64 k and at 1 M entries a unit.
- **Predicted.** A looped move costs no more than a listed one, in under 512 bytes of B code.
- **Kill line.** Either is a kill:
  - a looped move costs more than 1.1x a listed one;
  - decode regresses more than 0.3%. Decode traces are unchanged, so a regression means B's per-tile arms slowed.

### T2. 2-D copies and strided row gathers (firmware: D1 level 2's encoding, a `SELECT_ROWS` stride mode)

- **Oracle.** The host's expansion against today's lists, entry for entry. Tokens identical.
- **ttsim gate.** Folded against unfolded:
  - a head split's repacks;
  - a band-bias transpose;
  - a strided face-row gather.

  Negative controls: a wrong step; a stride crossing the source's end.
- **Predicted.**
  - Inkling at 8,448: 630 k entries a row become ~118 k after row-layout's phases, or ~150 k without them.
  - Qwen4: 253 k become ~32 k (its repacks are 62% of its slope).
  - Qwen4 `Chunk{2048,4096}` fits, at 1.7 GB a card.
- **Kill line.** It is judged at the largest chunk each side fits, not at a fixed chunk: D1 level 2 was killed on
  time at a fixed chunk. Any one of these is a kill:
  - under 50% of the predicted entries removed on the dummy plan;
  - prefill at T2's largest chunk no faster than today's best chunk;
  - more than 1% slower than today at the same chunk.

### T3. Section loops in tile ops (the host emits `LOOP`)

- **Build.** `tile_op`'s lowering emits a unit's blocks as one `LOOP` where T0 found constant steps.
- **Oracle and gates.**
  1. T1's, at the op level.
  2. The dummy plans' digests.
  3. Two cards, tokens identical, prefill and decode in the same runs.
- **Predicted.**
  - Inkling: ~18-20 k entries a row.
  - A 2,048-row chunk at 8k: ~1.1-1.3 GB.
  - ~12-21 M entries a chunk at any rows.
- **Kill line.** Under 50% of T0's loopable entries folded.

### After each phase

Report beside the factor table and M2:
- entries a row;
- trace GB a chunk;
- the largest chunk at 8k.

Q0's budget gate takes the new numbers as its budget.

## 9. Open questions

- **Qwen4's free GDDR at 8,192 context.** With T-S the cap is the card's total free GDDR, not channel 0's largest
  hole. Not yet measured: what is free for a chunk trace after the weights, the KV and QSA caches and both cards'
  `Step` traces. The 10.4 GB in §1 is at cache 4,096. A dummy plan at 8,192 with the free map printed answers it
  (T-S's report).

- **Qwen4 at 8,192 context.** The plans are at 4,096. QSA's entries a key at 8k are not measured.
- **Inkling's room at 8k.** The 16.2 GB is an upper bound that leaves other buffers out (row-layout §2.3).
- **The body's chunk limit.** A loop body holds at most 64 entries. T0 reports how many sections exceed it.
- **Host RAM at capture.** It should fall with entries. The plan's peak RSS is not recorded yet; Q0 could add it.
