# Compute-bound prefill: thousands of tokens a second

Status (2026-12-18): **active, the performance priority** (owner, 2026-12-18: "token prefill should be THOUSANDS of
tokens a second; prefill should be compute bound, not memory bound"). This plan is the queue across both models. The
Qwen4 items' specs stay in [qwen4-loop.md](qwen4-loop.md) §6.13; Inkling's slices are in
[inkling-codesign-loop.md](inkling-codesign-loop.md). Prior art is in
[prefill-prior-art.md](../learnings/prefill-prior-art.md).

## Where we are

### The factor table (owner, 2026-12-18): every result is reported against it

Every card result in this plan, the performance log or a message names the factor it moved and by how much, beside its
ms and its 8,192-token projection. A covering profile updates factors 1 and 2; the whole-model run (`bench40`) replaces
the "four layers x10" estimates. Factors multiply: today's time is the floor x factor 3 x factor 1 x factor 2, roughly.

| Factor | Qwen4-35B-A3B | Inkling 2 Mini | How it is measured |
|---|---|---|---|
| 1. Excess bytes: card GB moved a chunk / GB needed (weights once, input once, output once) | ~10x: 40.6 / ~4 GB, four layers, 512 rows (`1797605275`) | 5.3x: 146.1 GB moved (131.45 read, 14.66 written, each card) / 27.6 needed (48 visits x 541.6 MB of experts, ~30 MB a visit of the rest, ~0.2 GB KV; the embedding and head left out), two cards BFP8, 128 rows (`1797609245`, main `e566690e`). Read a card a chunk, by class (need): grouped experts 89.4 (26.0), its `A` ~56 (Q6) and `B` ~33.3 (96 pages over 64 experts; pages aligned to experts, later); router 13.0 (gone with #72); dense products 11.6 (~1.4), `B` 5.05 (one read a 32-row tile) and `A` 4.80 (a read a column block), Q6's dense side; glue 14.3 read and 8.8 written (Q7); attention 3.2 (KV ~0.2) | a covering profile's card reads and writes over the needed bytes |
| 2. Moving them slowly: chunk card ms / (GB moved at ~450 GB/s) | ~3x: 258 / 90 ms | 2.4x: 852.4 / 354 ms (159.2 GB, 143.8 read and 15.4 written, at 450 GB/s), main `88a53ca0` (`1797651069`, card 0; was 3.9x, 1,253.6 ms, in `1797609245`). Ops that only move data are 28.7% of the chunk at 43 GB/s, against 245 GB/s for the rest | the same profile |
| 3. Chunk size: the floor a token at today's chunk / at the target chunk | ~2-4x: 512 -> 2,048 rows | ~4x: 128 -> 512 rows | factor 4's table |
| 4. The floor: weights once a visit a chunk at 487 GB/s, or FLOPs at 332 TFLOPS (HiFi2), whichever is larger | two cards, BFP8: 19.1 GB a card, 39.2 ms a chunk; 8,192 tokens 0.63 s at 512 rows, 0.16 s at 2,048 (13,000-52,000 tokens/s) | two cards, BFP8 (the profile's): 27.5 GB a card, 56.4 ms a chunk; 8,192 tokens 3.61 s at 128 rows, 0.90 s at 512 (2,300-9,100 tokens/s). One card, BFP4: 29.0 GB, 3.81 / 0.95 s | `roofline.py`'s `prefill_floors` (derived, not measured) |
| 5. L1-resident intermediates: a fused op's intermediate kept in L1, not written to GDDR and read back | <= ~15% of a chunk (6.15 GB written, ~27 ms at 128 rows) | <= ~8% (15.4 GB written a card, ~68 ms) | sized by probe 1, the host edge census of the dummy plan; ranked by its result. Dependency-only sync was measured and killed: 1.3-1.6% (Qwen4) and 1.5-1.6% (Inkling), runs `1797650470` and `1797651069` ([streaming-prefill.md](../completed-plans/streaming-prefill.md), closed) |

**The bar (owner, 2026-12-19): M2, an 8,192-token prefill in <= 3 s, is "the bare minimum"** for Qwen4 and Inkling;
decode is held to 90-95% of GDDR bandwidth at batch 1. New models wait until both models meet both. Every result is
reported against M2 as well as the factors; the real 8k run is the first honest M2 reading.

**Decode, Qwen4-35B-A3B (two cards, BFP8 experts dealt by id, performance contract):** the floor is the bytes a card
reads a token at 487 GB/s, `roofline.py`'s `moe_decode`. That is 3.17 GB needed (0.54 GB of routed experts, the card's
share, and 2.64 GB of the rest), **6.51 ms**, plus 0.11 ms of Ethernet exchange, **6.61 ms** at a 64-token context
(6.65 at 1,024). As read today every card reads all 8 blocks a visit (an expert it does not hold reads its zero
block), 3.70 GB, 7.71 ms. Measured: **57.5-58.7 ms** a step (the table below, 2026-12-18), so **~8.8x the floor**,
~55 GB/s or ~11% of 487. The target, 90-95%, is a step of ~7.0-7.3 ms. Derived, not a new run.

**Inkling's decode line (two cards, BFP8 experts dealt by id, performance contract; `roofline.py`'s `moe_decode` at
487 GB/s, ~1k context):** a step must read 1.62 GB of experts (a card's mean share of 48 visits x 8 blocks; 2.06 GB on
the busiest card, 5.06 of a visit's 8) plus 2.62 GB of the rest (projections and controllers BFP8, the router F32, the
head BF16, KV 0.20 GB), and 48 Ethernet rounds (0.13 ms): **floor 8.84 ms a step (busiest card 9.72 ms)**, so 90-95%
of bandwidth is a step of ~9.3-9.8 ms (10.2-10.8 on the busiest card). At 8k context the floor is 9.32 ms (KV 0.44 GB).
Today every card reads all 8 blocks a visit (an id it does not hold reads its zero block): 3.25 GB, 12.17 ms as read.
**Measured: 56.7 ms a step** (D1's B arm, host-timed on `Tt`, runs 1797643352-1797646457; Step(64) 62.5 ms on the card
in profile `1797651069`): **6.4x the floor** (5.8x the busiest card's).
**Decode's factor split (profile `1797655780`'s Step(64), card 0, 2,450 runs a step; times from the 795 covered runs,
the embedding and the first ~15 visits; bytes and entries from every run):** floor 8.84 ms x **1.95 excess bytes**
(8.27 GB read a step against 4.24 needed: the experts' routed products 3.16 GB against 1.62, the head's product 1.88
GB against 0.93 of BF16, the rest ~3.2 against 1.7) = 17.0 ms at 487 GB/s; x **2.2 slow movement** (the covered runs'
data phases move 2.43 GB in 10.8 ms, 225 GB/s) = 36.7 ms; **+ 26 ms of run-count fixed cost** (10.7 us a run outside
its data phase: barrier 2.6, control 2.1, kernels 1.9, writer 1.7 of 8.5 ms over 795 runs) = ~63 ms, against 62.5 ms
on the card. By run size: 512 of the 795 runs take under 20 us (6.5 ms, 32%, at 68 GB/s), 283 take 20-500 us (13.5
ms, 68%, at 151 GB/s), none 500 us or more. The levers: fewer runs a step (fusion, Q7's decode side) for the fixed
cost, the reads for the bytes and the rate. **Reading only a card's routed blocks** (today an id it does not hold reads
its zero block from GDDR): the busiest card's 5.06 of 8 blocks saves ~1.16 GB a step, ~5.2 ms at today's data rate
(~8%), 2.4 ms at 487 GB/s; B's indexed read would test the id and supply a local zero tile instead (sized, not built).
The head's 1.88 GB for a 0.93 GB BF16 table: Inkling's loader made both tables with `Tensor::from_data(data, &device)`, which converts to the default F32, so both tables have been F32 on every card (1.85 GB of GDDR each, not 0.93). A BF16 `B` reads 2 B an element, on one card and on the two-card engine (ttsim probes 2026-12-19), so the products were never the cause and this is not a general BF16 lever. Fix: `fix/inkling-bf16-tables` (the dtype named; loading refuses a widened table by name), ~0.95 GB a step and 1.85 GB of GDDR a card; silicon gates queued.

**Decode's byte list, a card a step at 1k context (2026-12-19; 8.27 GB read today, ~3.8 GB after all six):**

| Lever | GB saved a card | Floor effect at 487 GB/s | State |
|---|--:|--:|---|
| Read only a card's routed blocks (local zero tile for an id it does not hold) | 1.62 | (read side) | sized, not built |
| The BF16 tables kept BF16 | 0.95 | (read side) | built, gates queued |
| Attention by head over the cards ([inkling-attention-tp.md](inkling-attention-tp.md)) | 0.69 (+0.22 KV at 8k) | 8.71 -> 7.30 ms | spec |
| Bigger entries in the routed gather (1.23 KB today a 1,088 B BFP8 tile; streamed 11 KB entries reach 430 GB/s) | ~0.5 | (read side) | with routed-only reads |
| The head split by vocabulary | 0.46 | -0.95 ms | after attention |
| The head BFP8 (ADR 0008, held to the agreement thresholds) | ~0.2 after the split | small | last |

Results against the table:
- **Qwen4 40 layers, two cards, 256-row chunks, prefill-q6 against main (dummy plans, 2026-12-18; no card; `plan40q6`
  ae5639c1 + prefill-q6 against `plan40` 422cf512):** the chunk trace's program restores 1.57 M (1.60 GB) -> 37,490
  (22.5 MB), programs max a unit 25,005 -> 5,889, entries 112.3 M -> 84.9 M, trace GDDR 3.64 -> 2.76 GB, ops 8,125 ->
  7,399, `est_us` 405.8 -> 317.6 ms a chunk (-22%, restores unpriced, so the card should gain more). Factor 3's wall
  at 256 rows is mostly gone on paper; the whole-model card run (`bench40`) is its measure. Decode traces unchanged in
  kind (Step(64) and Step(4096): no restores).
  **The next wall is the trace's GDDR, and it is entries, not placement.** The channels are even: after load the fullest
  channel's free bytes x 8 equal the total exactly (1.653 x 8 = 13.223 GB a card), after the traces to within 15 MB
  (0.948 x 8 vs 7.597 GB); the allocator interleaves every tensor over all eight, so balancing at load buys nothing. A
  chunk trace's GDDR is its mover entries at ~32.5 B each (2.758 GB / 84.9 M entries; main 3.641 GB / 112.3 M), so
  7.6 GB free a card holds roughly 230 M more entries: 512 rows fits, 1,024 likely not (the 512 and 1,024 plans in
  `q11b-plans.sh` give the slope). The lever is entries a row: larger transfers an entry (D1's copy records),
  multicast instead of per-unit reads, fewer ops a row (Q7).
  **Factor-3 budget line: entries a row.** prefill-q6 at 256 rows: 85.8 M entries a card (listed + top level),
  ~335 k a row, ~10.7 MB a row. A card has ~10.4 GB for a chunk trace (7.6 free + 2.76 in use), so ~950 rows if entries
  stay linear; **2,048-row chunks need <= ~150 k entries a row (2.2x denser)**, reported beside every chunk plan with
  the scale rule. By op kind (`entries-by-op-c256.txt`, the plan's `op_rows`): layout moves are two thirds of them,
  and they move little an entry:
  - native repacks 44.0% (`float_reshape` 11.4% at 389 B an entry, `rms_norm`'s repack 6.9%, `float_cat` 5.6%,
    `bool_expand` and `bool_reshape` 7.4% at 95-131 B, `float_topk`'s 2.4% at 46 B);
  - row gather lists 22.3% (`broadcast/expand` 9.9% at 173 B, growing 5.6x from 128 to 256 rows on main;
    `float_repeat_dim` 3.6% at 120 B);
  - against them the products: grouped `matmul gather` 2.3% at 10.9 KB an entry, dense 1-2% at 1.4-3 KB.
  So the next structural item is the layout moves (my "layout copies"): views instead of copies where the consumer can
  read the producer's layout, and D1's copy records (one entry a strided block, not one a row) where it cannot.
  Removing the repacks and row gathers alone leaves ~114 k a row, under the 2,048-row budget. D1's tree is planned at
  the same shape (`q11c-plans.sh`) for how much of the two thirds it already removes.
- **The trace stream is a term of its own: two formulas (2026-12-19, with the roofline session).** A chunk trace's
  stream is read by the movers every chunk, and its size goes with rows, not with the model's weights. Bytes an entry,
  measured: 32 B (`dm::ENTRY_BYTES`) plus the WAIT padding at `TRACE_CHUNK_ENTRIES` boundaries, **32.2-32.6 B**
  (Qwen4 prefill-q6 256 rows 2.758 GB / 84.9 M = 32.5; Inkling one card BFP4 on main `0e057299`, 512 rows, 8,247.6
  MB / 255.8 M = 32.2; 128 rows on 5858a801 32.6). Let `e` be entries a row a card and `b` ~32.4 B.
  1. **Read floor:** `t_trace = e x b / 487 GB/s` a row, whatever the chunk. Bigger chunks shrink the weight floor
     (factor 4); only fewer entries a row (Q12) shrink this one.
     - Qwen4 (prefill-q6, `e` ~335 k): 10.9 MB a row, **22 us a row, 0.18 s for 8,192 tokens a card**, above the
       2,048-row weight floor (0.16 s) and 29% of the 512-row one (0.63 s).
     - Inkling, one card BFP4 (main `0e057299`, 512 rows: 255.8 M / 512 = `e` ~500 k): 16.1 MB a row, **33 us a row,
       0.27 s for 8,192 tokens**, against a weight floor of 0.95 s at 512 rows. Two cards BFP8 after D1: 61.24 M entries a
       card at 128 rows (~478 k a row; the Inkling session's D1 runs), 15.4 MB a row, 0.26 s.
  2. **Capacity:** `largest chunk ~ (card GDDR - weights - decode traces - other buffers) / (e x b)`. A card's GDDR
     is 8 x 4.28 GB (`dram::CHANNEL_BYTES`) = 34.2 GB.
     - Qwen4: ~10.4 GB for a chunk trace (measured above) / 10.9 MB = **~955 rows**. That is where the "~950 rows" of
       factor 3's budget line comes from (Qwen4's, not Inkling's). 2,048 rows needs `e` <= ~156 k: the Q12 target of
       <= 150 k.
     - Inkling one card BFP4: 34.2 - 18.25 (uploaded) - 0.27 (`Step` traces) = <= 15.7 GB / 16.1 MB = **<= ~975 rows**
       (an upper bound: other buffers left out). 1,024 rows did not capture (Q11, "a second chunk-size wall"), as this
       predicts. 2,048 rows needs `e` <= ~237 k.
     - Inkling two cards BFP8: 35.368 GB uploaded across both cards (burn-tt tt:0's `Upload`, the same in D1's B A A
       B runs 1797643352-1797646457 on 221d8d72), so <= ~17.7 GB a card (an upper bound: `Upload` counts non-weight
       uploads too). At D1's ~478 k entries a row (15.44 MB): (34.2 - 17.7 - 0.3) / 15.44 MB = **~1,050 rows**; 2,048
       rows needs `e` <= ~245 k a card.
      - **`e` depends on the context length: quote it at the target context (8k), not at 1,024 (2026-12-19).** Inkling
        two cards BFP8, 128 rows, main `88a53ca0` (dummy plan `p8k-c128`): at cache 8,320 the chunk trace is 172.2 M
        entries (4.35 M top level + 169.5 M listed), **`e` ~1.36 M a row** (44 MB), against ~488 k at cache 1,024 (the
        profile's 62.5 M, `1797655780`): 2.78x for 8.1x the length. Trace GDDR 5.60 GB (32.5 B an entry), 12,923 ops,
        est 509.5 ms against 249 ms at 1,024. The growth is layout moves of tensors shaped by the keys: by label,
        `broadcast/expand` 37.9% (66.0 M) and `tt_chain + broadcast/expand` 5.9%, `float_reshape` runs 24.0% (41.8 M).
        So at 8k: (34.2 - 17.7 - 0.3) / 44 MB = **~370 rows**; 512-row chunks need `e` <= ~980 k (-28%), 2,048 rows
        `e` <= ~245 k (-82%). A plan's chunk-size verdict names its cache length.
        Inkling's prefill attends the whole cache (no prefixes): every chunk of an 8k prompt replays the one
        `Chunk { c, len: 8,320 }` trace, early chunks paying the full context. Sized by the Inkling session's ladder of
        sectioned plans (len 1,024 / 2,048 / 4,096 / 8,320) against length buckets and a runtime attended length.
      - **Replicated weights are not worth splitting (Inkling, two cards, 2026-12-19).** Each card holds ~2.4 GB of
        replicated weights (embedding and unembedding BF16 0.93 GB each, ~0.5 GB of per-layer BFP8 weights) beside ~13 GB
        of experts. Splitting them frees <= ~60-80 rows at cache 1,024 (fewer at 8k), not worth it beside Q12.
- **Inkling's chunk at 128 and 512 rows, one card, BFP4 (dummy plans on 5858a801, 2026-12-18; no card):** the 512-row
  chunk's first capture is scattered and retaken from the cache's base (`clear_unprotected_programs`; the row's
  numbers are the retaken capture's). Ops 21,984 -> 60,301, but 12,288 -> 49,152 of them are the old router's per-row
  ops (`tt_sum_products`, gone with #72): the rest stay 9,696 -> 11,149 runs. Those per-row ops also hold nearly all
  the full barriers and their GDDR write-after-read growth; without them, full barriers are 743 -> 582 and GDDR
  write-after-read 1,090 -> 1,329 (`TT_PROBE_BARRIERS`'s `why`). Programs max a unit 432 -> 8,344: Q11.
- **Inkling's router as one op (PR #72):** -22.5% at 1,016 tokens. Moved factor 2 mostly (ops a chunk 22,035 -> 9,839)
  and factor 1 by -13 GB a card (13.0 GB of `tt_sum_products` reads gone; the plan said -13.3).

Factor 4 by chunk (`python3 -I -c "import sys; sys.path.insert(0, 'crates/tt-models/reference'); import roofline;
roofline.prefill_floors()"`): weight-bound through 2,048 rows on both models on two cards (a chunk reads every expert
once a visit); Inkling on one card turns FLOP-bound near 2,048. Bytes and FLOPs count visits alike: Inkling's layers
6-17 three times (a chunk runs the passes in turn, and a layer's experts do not stay in L1 between them), so its
weights a chunk are about twice its weights a card, and its 8.84 GFLOP a token are 48 visits' products (4.42 B
parameters: 48 x 8 experts of 7.96 M, 1.29 B of projections, router and controllers). Qwen4: 5.69 GFLOP a token. The
floor counts every expert (a chunk of hundreds of rows routes to nearly all), the products' and attention's FLOPs and
the DeltaNet state products; it leaves out the head (one row's logits a prompt) and element-wise work (the SFPU's, not
the matrix unit's).

Measured with the performance contract (ADR 0008), on two cards:

| | Qwen4-35B-A3B | Inkling 2 Mini |
|---|--:|--:|
| Prefill, 56 tokens | 1.14-1.16 s (~49 tokens/s; `1797566700`, `1797567178`) | |
| Prefill, 1,016 tokens | | 9.38 s (~108 tokens/s; 128-row chunks, `1797561436`) |
| Prefill, 8,000 tokens | ~260 s (~31 tokens/s; 8-row chunks, profiled card time, `1797559702`) | |
| Prefill chunk today | 8 rows (two cards), 16 (one card) | 128 rows |
| Decode step | 57.5-58.7 ms | 60.6 ms |

**The floor is compute, and it is far away.** Qwen4 activates about 3B parameters a token, so about 6 GFLOP. Two cards
give 664 TFLOPS at HiFi2 (`roofline.py`), which bounds prefill near 100,000 tokens/s. At the 25-70 TFLOPS a card our
prefill products have measured (tt-metal-parity W1), the bound is 8,000-23,000 tokens/s. SmolLM2-1.7B already
prefills ~2,100 tokens/s on one card with 512-row chunks ([prefill-operand-reuse.md](prefill-operand-reuse.md)).

**Where an 8-row Qwen4 chunk's 260 ms goes** (whole model, two cards, profile `1797559702`, card 0's ops grouped by
family):

| Family | Share | Why it is slow at 8 rows |
|---|--:|---|
| Glue (element-wise, copies, masks) | 26% | many small ops, each a fixed cost |
| Delta rule (30 layers) | 21% | the one-op rule runs the chunk's tokens in turn on a few units, the rest wait |
| Routed experts | 15% | 8 rows can't amortize an expert's weights |
| Dense products | 13% | the weights are read again for every 8 rows |
| Norms | 11% | small ops |
| Attention (QSA) | 7.5% | each row's scores and top-k over the whole cache |
| Router top-k and sort | 6% | |

By phase, 57% of the chunk is barrier wait (units idle while a few finish serial or tiny work), 31% data and about 8%
the trace's control (fetch, read-ahead, credits, launch). *(Footnote, 2026-12-19: this 57% is the profile's `barrier` column of op spans for an **8-row** chunk of the old structure (`1797559702`, the delta rule run token by token on a few units), not a property of today's chunks. At 512 rows with the delta rule in blocks the same column is 6.5% (`1797628779`), and per-unit time splits into 19.1% waiting at a run's slowest unit and 12.8% on units the op does not use ([streaming-prefill.md](../completed-plans/streaming-prefill.md) §1.2). Do not quote 57% for current chunks.)* A chunk costs ~250 ms fixed plus ~10.75 ms a row at 8,192
positions (qwen4-loop §6.13), so neither more rows alone nor fewer ops alone gets there. Both are needed:

1. **Chunks of 512-4,096 rows**, so a prompt is a few passes and each pass's weights are read once for hundreds of
   rows.
2. **Every per-row cost below ~0.1 ms**: no op that runs a chunk's rows in turn, no op whose traffic grows with rows
   as fast as its work.

### Card results, 2026-12-18 (Qwen4, four layers, card 0, performance contract)

**Note:** every Qwen4 "prefill" bench number before this date is the bench's fixed 56-token prompt. Its
`TT_GEN_PREFILL_LEN` was read only by the Inkling bench; the Qwen4 bench reads it from now on. A 56-token prompt in a
64-, 128- or 512-row chunk pays for the whole chunk, so these numbers are per chunk, not per token.

| Change | Chunk | Before (A) | After (B) | Runs |
|---|--:|--:|--:|---|
| Hyper-connection column slices (Q2), main against main + hyper | 64 rows | 126.3 ms | 109.5 ms (−13.3%), decode 8.47 → 8.42 ms | B A A B 1797584899-1797585769 |
| Blocked delta rule (Q3, fast products, `T` leaf 4), main + hyper against + Q3 | 64 rows | 109.8 ms | 76.1 ms (−30.7%), decode flat (8.49 → 8.50) | B A A B 1797587448-1797588137 |
| Replay start: every unit's `CALL` queued before the segmented copies' bookkeeping (run-j against run-h, Q3 fast) | 512 rows | 2,040 tokens 1,186.2 ms; 1,016 tokens 614.0 ms | 1,098.6 ms (−7.4%); 556.4 ms (−9.4%); decode 8.289 → 8.292 ms; tokens identical | B A 1797608132, 1797608705 (`sc-ab.sh`) |

So the card disagrees with the dummy's estimate for Q3 (+3.4%): the token op costs far more on the card than the cost
model charges it.

**Q3's agreement gate at 32-row chunks missed by one position.** Top-1 was 93.75% (120 of 128) against a floor of
94.09% (the emulated model's 96.09% less 2 points). Top-5 was 100%, PCC mean 0.9926 (run 1797586141). Main at 8/16-row
chunks scores 94.53% (121 of 128), PCC 0.9931 (1797543458), so main's own margin is 0.44 points. Q3's run changed three
things at once (32-row chunks, hyper, Q3); the next card block runs main + hyper at 32 rows to separate them.

**A 512-row chunk on the card** (run-f: segments + hyper + item 4, no Q3; four layers, cache 2,048):
- 542.5 ms on the card a replay (profile 1797589102), 581 ms host-timed unprofiled (1797588510), against the dummy's
  86 ms estimate. A 128-row chunk is 183 ms (1797589814) against 40 ms.
- The profile covered only 101 of 610 ops (19 replays). The delta rule's token op overflows its stamp window (an
  estimated 25,741 stamps), and the uncovered time is 482 ms. A `float_select` waits 37.5 ms at barriers (99%).
- The card's block questions at 512 rows mostly went unanswered: for the large products every candidate refused to
  capture, because one list's programs don't fit a unit's program cache. Segments split a capture between lists, not
  inside one. So 512-row products ran on default blocks.

**Q3 at large chunks, real prompts** (`q3-big.sh`; four layers, card 0, cache 2,048; run-h = run-f + Q3; one run
each, prefill medians of three):

| Chunk | Prompt | Without Q3 (run-f) | With Q3 (run-h) | Change | Tokens/s with Q3 |
|--:|--:|--:|--:|--:|--:|
| 512 | 1,016 | 1,169 ms | 597 ms | −48.9% | 1,702 |
| 512 | 2,040 | 2,328 ms | 1,170 ms | −49.7% | 1,743 |
| 128 | 1,016 | 1,454 ms | 911 ms | −37.4% | 1,116 |
| 128 | 2,040 | 2,885 ms | 1,779 ms | −38.3% | 1,147 |

Runs 1797596056 (H 512), 1797596631 (F 512), 1797597193 (H 128), 1797597532 (F 128). Decode is flat (8.25-8.32 ms).
These are four of Qwen4's forty layers on one card.

**With Q3, a 512-row chunk takes ~262 ms on the card** (profile 1797597913, three chunk traces). The profile covered
only the first 289 of ~838 ops: each profiled replay's window starts from the chunk's first op, so prompts of several
chunks overlap their coverage. In that first third:
- Before the chunk, 35-40 ms of lists are queued (catch-up, and programs put back for segments). Op 0 (a resident row
  select) then waits 33 ms at a barrier.
- Host input time is 15.5-24 ms a chunk (the n-gram rows for 512 positions).
- Glue is 62% of the covered time (56% of it barrier), dense products 24%, routed experts 12%. The Q3 op is 0.7 ms.

A covering profile needs one trace: 150 prefills of a 504-token prompt (one chunk each), queued in `q3-acc.sh`.

**The gate split** (`q3-big.sh`): main + hyper at 32-row chunks passes (1797594765): top-1 95.31% (122/128), PCC mean
0.991420 (least 0.929117), one parting from the emulated model's top-1. With Q3 (1797586141), top-1 is 93.75%, with
five partings (case 1 position 27; case 4 positions 2, 7, 14, 26), while its PCC is better (mean 0.992586, least
0.949861). On ttsim, fast products at leaf 4 are within 1.1-1.3x of Accurate products' error for alike keys
(`probe_the_wide_part_s_products`). `q3-acc.sh` runs the gate with each parting's logit gaps printed, with fast and
with Accurate products, and Accurate's speed at 512 rows. If Accurate parts the same way, the partings are near ties
of a different (and on PCC better) arithmetic, and the owner decides (ADR 0008); if it doesn't, Accurate's speed
decides.

**`q3-acc.sh` results.** Each parting is printed as (the emulated model's lead, the card's lead) in logits.

| Products | Top-1 | PCC mean (least) | Partings | 2,040 tokens at 512 rows | Runs |
|---|--:|--:|---|--:|---|
| Fast, leaf 4 | 93.75% | 0.992586 (0.9499) | case 1 pos 27 (0.41, 0.31); case 4 pos 2 (0.33, 0.07), 7 (0.08, 0.04), 14 (0.05, 0.17), **26 (3.08, 1.67)** | 1,170 ms | 1797601192 |
| Accurate, leaf 4 | 93.75% | 0.992971 (0.9290) | case 3 pos 0 (0.30, 0.22); case 4 pos 7 (0.08, 0.31), 14 (0.67, 0.61) | 4,510 ms | 1797602479, 1797604098 |

- **Accurate is killed** (failed-approaches.md). It misses the floor too, and it is slower than no Q3 at all (2,328 ms).
- **Fast's case 4 position 26 is not a near tie.** The card's PCC there is 0.962, against 0.998 for Accurate. So one
  of the wide part's fast products loses that block. All of the card's activation products are already HiFi4: the
  loss is the Matrix Unit's group quantum (about 2⁻⁸ of a group's term sum), not fidelity.
- **Host probe** (`crates/tt-tests/tests/probe_delta_blocks_products.rs`, one head, 128 rows, the card's products
  modelled by `tt_tests::matrix_unit`, reference the token rule in f64). Hardest keys (alike 0.95, β ≥ 0.9): the token
  op's output error is 1.23e-3 (worst row 1.59e-3). Q3 fast at leaf 4 is 2.93e-3 (7.74e-3). With every wide-part
  product exact (the Accurate arm) it is 2.29e-3 (5.08e-3). `T` is the largest single part. **Leaf 1** (merges only, no
  power product) gives 2.62e-3 (6.04e-3), about exact `T` at fast cost. Refining `T` once makes it worse, block 16
  doesn't help, and leaf 8 blows up. The rest of the gap to the token op is `P` and the recurrence's products (an
  exact recurrence: 2.11e-3). Leaf 1 is queued on the card (`leaf1.sh`: gate, then 512-row speed).

**The covering 512-row profile** (run-h, Q3 fast; 1797605275; 830 of 832 ops covered, 151 replays). The card takes
257.7 ms a chunk, after 19.9 ms of lists queued before it (3.68 MB of programs put back by the B movers). The host's
inputs take 17.1 ms a chunk, and the input write 2.3 ms.

| Where | ms a chunk | Share | What it is |
|---|--:|--:|---|
| Op 0's barrier | 31.9 | 12% | **A staircase, not a wait for data.** Unit 0 waits 31.9 ms, unit 1 29.4, … unit 15 4.0, every other unit ~0.1. The host queued each unit's `CALL` only after the previous unit's segmented-copy bookkeeping (`ProgramCache::restore_queued` for each copy, ~2 ms a segmented unit). **Fixed on the trace branch** (all `CALL`s queued first, the same lists); A/B `sc-ab.sh` queued. |
| `row_products` (the router's exact F32 logits) | 40.0 | 16% | `sum_products_columns` reads all of the router weight's column, and the whole `x` tile it broadcasts one lane of, **once per token**: 2.18 GB an op at 512 rows (data 76%). It also builds a program per (token, column, chunk), which crowds the program cache. Reading each chunk once per 32 tokens (the tokens of an `x` tile column, kernel and order unchanged, so bit for bit) cuts the reads ~30x. New queue item Q9. |
| Routed experts (`matmul_grouped`, ± select) | 32.6 | 13% | Q4. |
| Dense products (`float_matmul` pairs) | 34.7 | 13% | Q6. |
| `route_pages` (the route table's counting sort, row scatter + row write lists) | 13.4 | 5% | **On one unit**: 258 reads and writes, 2.7 ms of its 2.9 ms waiting in control, per layer. A per-unit count and a prefix over units would spread it (Q8). |
| Selects, repacks, cats, reshapes | ~35 | 14% | Q7 glue. |
| The delta rule's blocks op | 2.1 | 1% | Q3 done. |

### Card results, 2026-12-19 (Inkling 2 Mini at 8k, two cards, performance contract)

**Timing** (run `1797665929`, main `88a53ca0`, `TT_TOPOLOGY=tp:0,1`, BFP8 experts, 128-row chunks over an 8,320-position
cache, card 0's host timing, median of 3): prefill of 1,016 / 4,088 / 8,192 tokens 10.15 / 40.57 / **81.12 s**, decode
57.7 ms a step. That is 27x over M2. Every chunk replays the one `Chunk { c: 128, len: 8320 }` trace, so a chunk costs
~1.27 s early or late in the prompt.

**Sectioned profile** (run `1797668322`, the same shapes, `TT_SECTIONS=1`). One chunk replay is 1,332 ms on the card,
1,078 ms of it in stamped ops (the rest is mostly ops whose stamps overflowed: reported, not attributed). It reads
~180 GB of GDDR.

| Section | ms a chunk | GDDR read | What it is |
|---|--:|--:|---|
| `attn.scores` | 248 | 44.2 GB | flash's combine as composed Burn ops (976 `w` expands, 872 exp + expand, 872 multiply-adds; the partials op itself 19 ms); 122.8M entries, 70% of the chunk's |
| `experts.gate_up` | 218 | 82.7 GB | grouped products reading each page's F32 `A` once a column block (18x), plus 32 unused pages a card reading the zero block |
| `attn.bias` | 113 | 7.3 GB | the band's transposing reshapes (their stamps overflowed) and its row select |
| `attn.in`, `experts.dispatch`, `experts.down`, `mlp.in`, `attn.qkv` | 78, 76, 69, 58, 54 | | |

**Fixes built** (ttsim and host gated, card A/Bs queued):
- The grouped product's page on one unit with its `A` held (`perf/grouped-resident-a`): one card's `gate` op reads
  322.6 MB instead of 811.4.
- Inkling's traced lengths rounded to whole 256-position flash blocks (`perf/flash-length-block`): 8,320 positions cut
  into 65 blocks of 128, 920 blocks a chunk; at 8,448 they cut into 504.
- In progress: the combine inside the partials op, online over blocks.

**M2 at 128-row chunks is out of reach for Inkling.** The expert weights alone are 26 GB a card a chunk (64 experts x
gate/up/down BFP8 x 48 visits). At 488 GB/s that is 54 ms, more than M2's 47 ms a chunk (3 s / 64 chunks). M2 needs
512+ row chunks. Attention's entries cap the chunk size: today ~1.03M of the 1.36M a row, against ~0.65M for 512 rows
and ~0.16M for 1,024. Only the online combine together with the bias in the kernel gets there.

## Milestones

| | 8,000 tokens | Rate | What it takes |
|---|--:|--:|---|
| M1 | <= 20 s | >= 400/s | 128-row chunks on Qwen4; the delta rule chunkwise |
| M2 | <= 3 s | >= 3,000/s | 512-1,024-row chunks; grouped experts and products near their bound; flash-style QSA |
| M3 | ~1 s | ~8,000/s | 2,048+ rows; 2-D multicast products; glue fused |

Each milestone is held to the model's agreement thresholds against the base model (ADR 0008: teacher-forced top-1 and
top-5, logit PCC), deterministic run to run, and measured on two cards with prefill and decode in the same runs.

## The queue

Owners: **T** is this session (trace and Qwen4 lane), **I** the Inkling session. Firmware or `tt-isa` changes need the
owner's sign-off on a contract spec first (codesign skill); `tt-kernels` doesn't (owner, 2026-12-11).

- [ ] **Q0. Trace size held in check (T).** A budget gate on the dummy device, no cards: per model at its standard
  shapes, entries a step and a chunk row, GDDR MB, program-cache bytes on the fullest unit, and refusals. It fails if a
  change exceeds a budget or grows them past a margin against main (`cargo xtask plan-diff`). It runs daily and before
  merges. The rule it enforces: a trace's size does not grow with layer count. The scoreboard reports entries beside
  milliseconds.
- [ ] **Q1. Folded layers and D1 (I, in progress).** Per-layer bodies called from the chunk trace (item 2,
  `trace/chunk-layers`: -69.6% entries on Inkling's 24-layer 32-row chunk on the dummy) and the looped copy record
  (D1, `trace/copy-record`: -27%). Qwen4 adopts both.
  - **D1 level 1 on main (factor 2, moving slowly; 2026-12-19):** two cards, BFP8, 128-row chunks, blocks pinned, B A A
    B against main `0e057299`: prefill of 1,016 tokens 7,092 -> **6,587 ms (-7.1%)**, 504 tokens -7.6%, decode -3.3%,
    tokens identical; the chunk trace's entries 75.27M -> 61.24M (-18.6%), 597k -> ~488k a row on Q12's count
    ([log](../learnings/performance-log.md#inkling-2-mini-d1-a-repacks-single-word-copies-folded-into-strided-copies-kept-repeated-copies-killed-2026-12-18-cards-0-and-1)).
    Layout-move entries cost ~0.38 of their share of time at 128 rows: the rest of Q12 is worth about a quarter of
    prefill time by entries alone; its larger payoff is the chunk-size ceiling.
- [ ] **Q2. What stops a large Qwen4 chunk (T).** Plan Qwen4's four layers at 32-512 rows on the dummy and name each
  refusal: program-cache room, the Ethernet sender list, L1, entries. Then fix them in order. Programs restored
  mid-replay from GDDR (qwen4-loop 6.13c) is the known candidate for program room.
  - **Measured (dummy, four layers, MAX_LEN 2,048, 2026-12-18; plans `qwen4-chunks-l4*` in the trace worktree):**
    Chunk(32) 6.93M entries, Chunk(64) 12.6M, Chunk(128) 23.2M and refused. Entries grow ~180k a chunk row.
  - **The only refusal is program room.** At 128 rows `argmax/row` needs 10,864 B, and the capture holds 236,640 of
    the unit's 245,760. Inkling's 24-layer Chunk(128) is refused the same way (its capture's own programs on the unit
    total 260,416 B). More rows mean more program variants (Inkling's `float_matmul` programs go 1.18 → 2.77 MB), and
    ops join differently. Folding layers doesn't help, because programs are already deduplicated by hash. Fix:
    **program segments**. When a capture's programs fill a unit, the trace puts the next programs back from its GDDR
    store with in-stream B-mover copies between launches. T1 invalidates its instruction cache once per launch
    (`corpus::run_stream`), so no firmware change is needed. An agent is building it in tt-kernels.
  - **Entries:** 59% of Chunk(128)'s were `float_mean_dim` repacks in the hyper-connections. The streams' reshape to
    `[n, t, 4, 2048]`, and a mean over the 4-axis, transposed that axis into the columns, padded to 32 (8x, 33.5 MB a
    read). Column slices from 32 rows (`hyper.rs`, `SLICED_ROWS`) cut Chunk(128) to 8.03M entries (−65%) and
    Chunk(32) to 3.16M (−54%), with no growth in decode below 32 rows. Flex shows the sliced read and write equal to
    each row's own, value for value. D1 (Inkling's repeated copies, d39c94cf) alone takes Chunk(128) to 7.95M by
    folding the same repacks; the two overlap.
  - **Time, not entries (the plan's cost model, Chunk(128), four layers, 40.1 ms):**
    | Family | Time | Share |
    |---|--:|--:|
    | Routed experts | 21.1 ms | 53% |
    | Dense products | 9.2 ms | 23% (52 GFLOP at 5.7 TFLOPS) |
    | Glue | 8.1 ms | 20% |
    | Norms, attention, delta rule | 1.7 ms | 4% |

    The grouped products read each touched expert's block once a 32-row page. At 128 rows that is 288 pages a
    layer, about every expert, ~963 MB an op, at ~480 GB/s: the weight-read floor for this chunk size. Only more rows
    a chunk pay it back: at 512 rows the pages go 288 → 384 for 4x the tokens. The dense products also gain from rows
    (prior art: 53 TFLOPS at 640 rows, ~300 from 2,560). So **chunk size is the lever, and program segments the
    gate to it**. Q4 then makes the grouped products efficient at 512+ rows, not cheaper at 128.
  - **What segments cost the host (2026-12-20, card 0):** walking a chunk's program records before its `CALL`, 15.2 ms at a cache of 8,448 and 22.5 at 8,704, the card idle. Gone from a
    prompt's third chunk on: four layers' 8k prefill -10.3% and -14.3%
    ([log](../learnings/performance-log.md#a-segmented-trace-replayed-in-a-row-keeps-its-program-records-2026-12-20-card-0)).
  - **First replay read an unwritten store (fixed 2026-12-22):** a segmented trace's first replay queued each unit's
    B-mover program copies before its barrier catch-up, while the "store trace" op that writes the program store ran on
    a few other units. A unit could copy before the store landed, and its roles ran stale words. ttsim stops on
    `opcode=0x0`. On card 0, Qwen4's 4-layer 1,024-row chunk gave different tokens from process to process. The fix:
    until a trace's first replay is queued, each unit that runs it catches up before copying (`Trace::store_landed`).
    Later replays still overlap the ops before them. Gate: `step354_program_segments`, which is 120 units with the store
    held back behind a one-unit chain; the negative control is `probe_unfenced_store`.
  - **With program segments (2026-12-18, dummy, four layers, trace worktree, plan `qwen4-big-l4`):** 128, 256 and 512
    rows all capture (one scattered retake each; 6,595 stream restores at 512 rows).
    | Chunk | Entries | Estimate | Tokens/s, 4 layers |
    |---|--:|--:|--:|
    | 128 rows | 6.9M | 40.0 ms | ~3,200 |
    | 256 rows | 11.3M | 56.8 ms | ~4,500 |
    | 512 rows | 21.7M | 86.4 ms | ~5,900 |

    At 512 rows:
    | Family | Time | Share | Note |
    |---|--:|--:|---|
    | Routed experts | 29.3 ms | 34% | 13.1 GB read |
    | Dense products | 27.9 ms | 32% | 12.7 GB read, 7.4 TFLOPS |
    | Glue | 23.7 ms | 27% | 11.5M entries; 85 unfused `float_mul` alone write 609 MB |
    | Attention, norms, delta rule | 5.4 ms | 6% | |

    Inkling (Inkling session, dummy, cache 2,048, plan `seg-2048-128`): Chunk(128) now captures unspread and
    segmented: 73.8M entries, busiest unit 453 programs / 250,876 B of programs over a 245,760 B cache. Estimate
    3.56 ms a row against 8.46 at 32-row chunks (−58% a row). Decode digests are unchanged.
    So the next levers, in order:
    1. **Operand reuse in the products (Q6).** The dense weights are re-read per row-tile group.
    2. **Glue fusion (Q7).** The F32 streams are `[512, 8192]`, 16.7 MB a tensor.
    3. **Grouped experts at 512 rows (Q4).**
  - **Next, by entries at 40 layers:** the delta rule (437k a DeltaNet layer at 128 rows, x30; Q3), then the grouped
    experts (Q4). The PLE's dilated convolution (1.42M at 128 rows: four unaligned row slices) is on layer 1 only,
    ~2% at 40 layers.
- [ ] **Q3. The delta rule chunkwise (T; approved 2026-12-16).** qwen4-loop 6.13a's retry, in the shape every other
  stack uses (prior art, lessons 6-8):
  - **Split at the recurrence.** Everything that doesn't read the state runs wide, batched over heads and over every
    32-row block of the chunk at once: the cumulative log decay, `A = strictly_lower(beta K K^T * exp(G_i - G_j))`,
    `T = (I + A)^-1`, `W = T (beta K exp(G))`, `U = T (beta V)`, and `lower_incl(Q K^T * exp(G_i - G_j))`. A 512-row
    chunk is 32 heads x 16 blocks, 512 independent problems, enough for every unit.
  - **Only the recurrence runs in order:** for each 32-row block, `V' = U - W S`, `O = (Q exp(G)) S + P V'`,
    `S = exp(G_last) S + (K exp(G_last - G))^T V'`. This is today's one-op rule (state in L1, one head on a unit) with
    its token loop replaced by a block loop: 32x fewer steps, each a whole-tile product instead of a row by a matrix.
  - **Precision:** blocks of 32 (tt-metal's choice; 64 loses the F32 inverse, as our composed form did); `T` by
    forward substitution on the SFPU in F32; the products of the inverse chain without the Matrix Unit's group-adder
    rounding (HiFi4 with F32 accumulation, or `MatmulMode::Accurate`). The probe
    `step341::probe_accurate_products_at_large_blocks` measures the composed form with Accurate products at blocks of
    16-64 first.
  - **Probe result (ttsim, 2026-12-18, Qwen4's head shape, 61 tokens, error against the f64 rule):** the token op
    is 1.5-2.8e-3. WY 16 with fast products is 0.7-1.1 for keys alike (the group-of-8 rounding); with Accurate
    products it is 1.0-2.5e-3 for outputs and up to 1.2e-2 for the state, so the products were the whole cause at 16.
    At 32 and 64 the error explodes to 1e5-1e10 for keys alike 0.5+, Accurate or not, while random keys stay at
    1e-6. The cause is the inverse's form, not the products: `(I+N)(I+N^2)(I+N^4)...` sums powers of N that grow like
    |N|^k and cancel. So `T` comes from forward substitution on 16- or 32-row diagonal blocks, merged (FLA's
    `solve_tril`) as `[[T11, 0], [-T22 A21 T11, T22]]`, never from powers.
  - **The merged inverse holds (ttsim, 2026-12-18).** `qwen35::unit_lower_inverse` takes the power product only up
    to 16 rows, then merges. With Accurate products, blocks of 16, 32 and 64 measure alike: outputs 1.0-2.6e-3, state
    3.8e-3-1.2e-2.
  - **Composed is dead.** Wired into the model at blocks of 64 with Accurate products, a four-layer Chunk(32) went from
    500 to 4,796 ops and 2.9M to 29M entries (estimate +77%). Two reasons: the composed form loops per block in Burn
    ops, and each Accurate product is several. The wiring was deleted the same day (failed-approaches row). The card's
    agreement gate at 32-row chunks still runs on run-e for the numerics alone.
  - **The build (next):**
    1. **The wide part as batched Burn ops,** with the blocks as a tensor axis `[n, vh, blocks, 32, ...]`, so its op
       count doesn't grow with rows: `G`, `A`, `T` (merged inverse, Accurate products), `W`, `U`,
       `attn = lower_incl(Q K^T * D)`, `Q exp(G)`, `K exp(G_last - G)`, `exp(G_last)`.
    2. **One op for the recurrence:** `tt_kernels::delta_rule`'s kernel with its token loop replaced by a block loop,
       state in L1, per block:
       - `V' = U - W S`;
       - `O = Qg S + attn V'`;
       - `S = gamma S + Kd^T V'`.

       Six kernel steps on whole tiles, the same shapes as today's seven per token. The reads are whole tiles, not
       per-row gathers.
    3. Expect about 30-50x fewer entries than the token op at 64+ rows.
  - **Built (agent, 2026-12-18; `q3-blocks.patch` in target/session-2026-12-18):**
    - The recurrence op `tt_kernels::delta_blocks` and its hook `burn_tt::delta_blocks`.
    - The batched wide part `qwen35::delta_blocks_wide_with`.
    - The ttsim gate `step355_delta_blocks`: an f64 oracle with `T` by forward substitution; bound 0.15-0.17 used;
      negative controls (swapped blocks, gamma 1) fail by 27-7.6e6x.
    - On ttsim against the f64 rule, every form here is at the token op's error class except fast products at leaf 16,
      which fails for alike keys. The forms: Accurate products (leaf 16), fast products with `T`'s power products
      on blocks of 4 (1.1-1.8x the token op's error for alike keys), and a hi/lo split.

    Dummy, four layers, Chunk(32), estimate:
    | Form | Ops | Entries | Estimate |
    |---|--:|--:|--:|
    | Main (token op) | 428 | 6.93M | 29.1 ms |
    | Accurate products | 2,713 | 19.7M | 41.1 ms (+41%) |
    | Fast, leaf 4 | 650 | 7.77M | 30.1 ms (+3.4%) |

    The op itself costs about what the token op does in the estimate (16.7 against 17.6 µs a layer at 32 rows) with
    1.7k listed entries against 110k. The estimate charges listed entries little, while the card profile at 8-row
    chunks put the delta rule at 21%. So the card decides. Fast leaf 4 is the candidate on run-g: step355 on card 0,
    the agreement gate at 32-row chunks, and an l4 prefill ABBA against main+hyper (chain block 3).
  - **Fused: `W` and `U` solved in F32 in the recurrence's op (built 2026-12-19; -12.8% on four layers on card 0;
    whole-model agreement passed 2026-12-20).**
    Before it, a Qwen4 chunk of 32 rows or more under the performance contract ran the form above (the wide
    part's fast products, `T` merged from leaves of 4, then `burn_tt::delta_blocks`, since deleted); the token op runs only for
    decode, shorter chunks and the reference contract. `burn_tt::delta_wy` takes `A` and the right-hand sides instead
    of `W` and `U` and solves `(I + A) [W | U] = [beta K exp(G) | beta V]` by forward substitution on the SFPU
    (`tt_kernels::sfpu::solve`, one `SFPMAD` a term, 3,690 instructions a tile): no `T`, no merge products, no row
    gathers for them. A head's value columns split over 2 or 4 jobs where there are units, bit for bit the whole.
    - **Error, host probe** (`probe_delta_blocks_products`, 128 rows, 4 heads, median output error / worst row / state,
      relative to the f64 token rule):

      | Keys | Token op | Main (products, leaf 4) | Fused | Fused, exact `A` | Fused, exact `P` | Fused, exact recurrence |
      |---|--:|--:|--:|--:|--:|--:|
      | unrelated | 1.14e-3 / 2.30e-3 / 1.12e-4 | 2.66e-3 / 4.41e-3 / 1.94e-3 | 2.04e-3 / 3.69e-3 / 1.18e-3 | 2.04e-3 | 1.23e-3 | 1.04e-3 |
      | alike 0.95, `beta` >= 0.9 | 1.23e-3 / 1.59e-3 / 7.28e-4 | 2.93e-3 / 7.74e-3 / 5.49e-3 | 2.27e-3 / 5.10e-3 / 3.06e-3 | 2.29e-3 | 1.87e-3 | 1.23e-3 |

      The solve alone is 1.5e-7. What is left is the recurrence's products and `P = Q K^T` on the Matrix Unit. `A`'s
      error doesn't show: it acts on `V'`, a residual.
    - **Derived bound** (`tt_models::delta_bound::{unit_lower_solve, WyState, wy_head}`; every product's worst case, growth
      through the true `(I + A)^-1` and across blocks by the rule's own linear map). The largest part is `P` for
      unrelated keys' outputs and **`A` for alike keys** (32 rows: 17 times the outputs' RMS, against 2.7 for `P`,
      0.3 for the recurrence and 0.003 for the solve). With alike keys the whole bound exceeds the values from one block
      on and compounds over a chunk, so it proves no gross error there and no more; the modelled card stays under 5%
      of it. With `A` and `P` in F32 it would be 0.1-0.4 of the RMS at 32 rows.
    - **Size of an F32 `A` and `P`** (not built): `K K^T` and `Q K^T` per key head and block are 4 tile products each on
      the SFPU, about 24,000 instructions a block (4,096 `SFPMAD`s and their lane broadcasts; an estimate from the
      solve's own ratio, not measured), ~18 us of a unit; 16 key heads x 8 blocks of a 256-row chunk are 128 such jobs.
      `P` first: it is the one the measured error shows.
    - **Plan** (dummy, four layers, three of them DeltaNet, one card, 256-row chunk, cache 2,048, block choices unpinned,
      runs `wy0` and `wy1`; the prior cost model):

      | `deltanet.rule` a chunk | Ops | Listed entries | GDDR moved | Estimate |
      |---|--:|--:|--:|--:|
      | Main (products) | 225 | 4.30M | 1.50 GB | 3.97 ms |
      | Fused | 97 | 1.45M | 0.73 GB | 1.86 ms |

      The whole chunk: 822 to 691 ops, 41.9 to 39.8 ms (-5%). The estimate does not price the solve's instructions: a
      unit's 8 blocks of 6 tiles (64 jobs, each half a head's columns) are 177,000 words, at least 0.13 ms a layer at
      one a cycle, so about 2.3 ms against 3.97 is the fairer reading. The estimate has been wrong about this op
      before (above), so the card decides.
    - **Card 0 (2026-12-19):** four layers, 2,040 tokens in 256-row chunks, cache 2,048, Auto blocks, B A A B, two runs an
      arm: products 1,030.8 / 1,027.8 ms, fused 890.4 / 905.3 ms, **-12.8%**, decode flat, the same tokens
      (`1797717957`, `1797718049`, `1797718153`, `1797718256`). All 14 gates pass (`1797717933`). That is 16.4 ms a chunk
      against the 2.1 planned. The planner had the entries right (10.80M to 7.92M, planned and stored) and their time
      wrong. A fixed cost an entry and an op explains about 40% of it; the rest is open, with no profile of these runs
      ([log](../learnings/performance-log.md#qwen4-35b-a3b-the-chunkwise-delta-rule-as-one-fused-op-its-solve-on-the-sfpu-four-layers-2026-12-19-card-0)).
    - **The whole model, two cards (2026-12-20, `ab9ebef3`):** agreement in 32-row chunks passes
      (`silicon_tp_qwen4::the_whole_model_in_chunks_of_32_rows_agrees_with_transformers`, `1797734515`): top-1 95.31% (floor
      94.09%), top-5 100%, PCC 0.992758 (floor 0.98734); the token rule had 95.31% / 0.991420, the products 93.75% / 0.992586.
      An 8,192-token prefill in 128-row chunks takes 41.88 s against 47.76, decode 84.09 ms against 85.49 (`1797736069`
      against `1797715424`). That difference includes main's other changes, of which #107's zero-stride expand can matter; the rule's
      own share is the A/B above ([log](../learnings/performance-log.md#the-whole-model-on-two-cards-2026-12-20)).
    - **Not covered by the agreement:** each of its prompts is one 32-row block, so state carried between a chunk's blocks rests
      on `step401` and the bounds. `step401` over four blocks on ttsim, alike keys (outputs / state error over the largest
      value): fused 2.29e-3 / 6.18e-3, products 3.09e-3 / 6.77e-3, token op 1.81e-3 / 4.26e-3.
    - Gates: `step400_unit_lower_solve`, `step401_delta_wy`. The products' route on the card (`burn_tt::delta_blocks`, its gate
      `step355`) and the A/B's knob `TT_DELTA_WY` are deleted (failed-approaches). `T`'s products stay only in the rule
      composed of Burn ops, which Flex runs, and a state shape the op refuses.
  - The composed form failed PCC at blocks of 16 and gained nothing at 4 (failed-approaches, "Prefill"). The oracle is
    `qwen35::delta_rule_chunkwise` with `delta_bound`; `step341` is the start of its gate. tt-metal's op takes 1.28 ms
    for 2,048 tokens and 32 heads on one device, so ~38 ms for Qwen4's 30 layers a 2,048-token chunk.
- [ ] **Q4. Grouped experts at large chunks (T, on I's slice 9).** Qwen4's `routed_experts` already groups at 32+ rows;
  measure it at 128-512 and fix what doesn't scale (page count, the two-card deal, the route-pages sort).
- [ ] **Q5. Flash-style QSA (T, on I's flash attention).** Qwen4's attention with QSA's arbitrary mask on the flash
  kernel: no `[rows, cache]` score matrix (~1 GB a layer at 2,048 rows against 8,192 positions).
- [ ] **Q6. Products at prefill shapes near their compute bound (T).** prefill-operand-reuse P5: each operand out of
  GDDR about once (2-D multicast, or strips held), the gathers ahead of consumption.
  **Measured (profile 1797605275, 512 rows, four layers; with the roofline session, 2026-12-18):** both product families
  re-read an operand, and Q4's lever is this item.
  - **Grouped:** each `matmul_grouped` runs a static 384 pages (t·k/32 + one partial page an expert; ~270 used) and reads 3.34 MB a page
    (gate/up) and 1.60 MB (down) against a 1.11 MB BFP8 expert block. Its `A` is F32 and is re-read by each output-column
    chunk (`per_page` 1, `resident_a: false`, `share: None`), ~8×. That makes 3.18 GB a layer against ~0.86 GB of weights.
  - **Dense:** 3.84 GB read, 14.1 ms of span. Op 50 (DeltaNet input projection) reads 131 MB for ~27 MB of weights, 4.2 MB
    of `A` and 25 MB out, mostly `B` re-read per row block.
  - **Lever:** `tensor::Reuse` (`Pull`, W2 `Multicast`) exists, but the default `Auto` shares nothing at these shapes.
    Grouped: `A` once a page (resident or BF16) and skip unused pages. Dense: `B` shared down a column.
  - **Metric (the ledger's):** bytes read ÷ (weights + `A` once + output once), per family, before and after. Check
    failed-approaches' W2 rows' retry conditions first.
  - **Inkling too (roofline, 2026-12-18; `1797609245`, two cards, BFP8, 128 rows):** of the chunk's 146.1 GB against
    27.6 needed (5.3x), grouped `A` is ~55 GB and grouped `B` pages ~7 GB. Another ~26 GB is "other products and
    attention", unclaimed until the Inkling session splits it. Whatever of it is dense products re-reading `B` per row
    block is Q6's dense side, so Q6's dense lever is measured on Inkling's dense shapes as well as Qwen4's (the
    attention projections `wq_du`/`wk_dv`/`wv_dv`/`wo_ud` at 128 and 512 rows, the loop's controllers), and its gate set
    includes both models.
  - **Grouped, built (2026-12-18, card A/B pending):** `matmul_grouped` deals each page's blocks over `per_page` units with
    `resident_a`, and every page's job starts a run on its unit. ttsim: step350's `grouped_wide_pages_hold_their_a` (12 and
    5 pages on 8 units, 2-3 blocks a page), bit for bit the per-page products; step352 passes. Inkling's case at 128 rows
    (profile 1797609245): 89.4 GB a chunk, ~56 GB of it `A` (~19× a page), 218 ms of 1,254.
- **The 512-row chunk by bucket** (profile 1797605275, run-h before the staircase fix, four layers, ops deduplicated; with the
  roofline session, 2026-12-18): glue 653 ops 112.6 ms, router logits 40.0, grouped products 32.6, op 0's staircase wait 32.1
  (fixed), route_pages 14.7, dense products 14.1, delta rule 2.1, attention 0.5; 248.7 ms. **Glue is mostly data movement:**
  - Q3's merge products as row gather lists: 24.7 ms, 24 ops, 64-byte reads (ops 91-119; the span halves a merge level).
    Q3's fix, not a fuser's: tile-shaped blocks instead of row gathers.
  - Layout copies, ~30 ms: select + repack (MoE scatter) 10.5, cat 8.9, reshape 6.3, row selects 4.2, rms_norm repack 3.0,
    repeat_dim 2.5. Fix: views and producers writing in place, not fusers.
  - Element-wise and norm chains, ~15-20 ms: what Q7's fusers reach.
  - Order: Q3's gathers, Q9 measured, layout copies, Q4/Q6 operand reuse, then element-wise fusion.
  - Glue by kind (the same 653 ops): movement only 258 ops 51.6 ms, element-wise only 249 ops 21.2 ms, Q3's merge
    products 36 ops 26.3 ms, mixed movement and element-wise 90 ops 12.8 ms, other 20 ops 0.6 ms. Movement is ~52 ms
    (the named layout copies above are its largest ~35).
  - **Projection if every item meets its estimate** (four layers, one card, 512 rows): Q3's gathers 26 → ~2 (whole
    tiles, bit for bit: `step355::the_whole_tile_inverse_is_the_split_one_bit_for_bit`, a gate since deleted), router 40 → ~5, staircase
    32 → 0 (landed), products 47 → ~20, movement 52 → ~25 (D1's strided copies plus tile-granular cat/reshape/select),
    element-wise and mixed 34 → ~15, route_pages 15 → ~3, the rest ~3: **~73 ms**, about 3.4× today. ×10 for 40 layers
    gives ~0.73 s a 512-token chunk, ~12 s for 8k tokens. That meets M1 but not M2 (≤3 s for 8k needs ~19 ms here).
    After this queue the lever is per-op fixed cost × op count, and chunk size against trace GDDR, not another op.
- **The E1 list wall (2026-12-18).** Qwen4's 40-layer two-card plan at 512 rows (dummy, main 422cf512) refuses: "card 0's
  sender would hold 957 entries and 1160 pieces at the capture's exchange 29, past ... 49152 bytes"
  (`tt_isa::eth::mover::queue::fits`). That's ~33 entries and ~40 pieces an exchange at 512 rows, 40 exchanges a trace, ~68 KB
  needed: one list holds ~370 rows. Inkling refuses at 512 too. Fix: the Inkling session's host-refilled E1 ring (tt-kernels
  mesh.rs/link.rs; gate in step290_eth_queue). This session verifies it on Qwen4. Until it lands, two-card chunks stay ≤ ~256 rows.
- [ ] **Q9b. The router's programs (T, built 2026-12-18, card pending).** Q9's lanes kernel made a kernel a column,
  its lane, prior slot and pack slot baked into its role programs: on the dummy (four layers, router-l4) the busiest
  unit ran 158 distinct programs a router op at 512 rows, 42 MB of them a trace; the chunk's stream restores went
  from 6,595 (4.1 MB, before Q9) to 213,690 (270 MB), and the 128-row capture was refused once for program room.
  Now one kernel a job's chunk takes all its columns: each role's column work stored once and repeated, slots stepped
  from GPRs, the lane from a counter in `Dst`'s SPILL_ROW (`sfpu::reduce::roles_products_lanes`). step324 passes on
  ttsim, bit for bit, its lost-lane control catching 4 of 6 columns. `plan-budget` gained `scale` rules (a metric's
  growth over the work's, 128 to 512 rows) so a resource that grows with rows fails before a card.
  - **Silicon (2026-12-18, card 1):** step324's products tests 5 of 5, run `1797623716`: Dst's SPILL_ROW survives the
    unpacker and packer across a kernel's columns (silicon-operating-notes).
  - **Inkling, one card BFP4, dummy (Inkling session; router 49f4865f + the lanes kernel against router alone and base
    5858a801):** at 512 rows restores a chunk 2,130,038 (2,414 MB, 120 units restoring) -> 91,435 (57.9 MB, 16 units;
    base 30,507, 19.7 MB, the same 16), programs max 27,812 -> 12,947, `est_us` 965.7 -> 938.2 ms; at 128 rows 70,044
    (56.3 MB) -> 11,204 (6.9 MB). Qwen4 40 layers two cards at 256 rows on prefill-q6: 1.57 M (1.60 GB) -> 37,490
    (22.5 MB), above. What is left, ~3x base's bytes on the same units, is Q11's. Card time: the Inkling session's
    base / router / router+lanes arms at 512 rows on card 1.
- [ ] **Q10. Per-op balance and placement (T).** Every op deals from unit 0, so each op's remainder (`jobs % units`) and
  every narrow op lands on the low units. Per-unit totals in the 512-row chunk (profile 1797605275, skew.tsv): units 0-3
  work ~196 ms, unit 100 114 ms, max/mean **1.40**. With a barrier after each op, though, the ceiling is per op: the sum
  over ops of (busiest unit − mean over the op's units) is **48.2 ms** (69.7 if every op spread over all 120 units).
  Of that, row_products 14.3, float_matmul 9.6 (mostly Q3's merge pairs) and matmul_grouped 9.3 are in ops Q9, Q3 and Q6
  already replace; ~11 ms of element-wise and movement ops and the narrow ops' widening (up to ~21) are left. So:
  per-op balance (job counts that divide the units, or finer jobs), narrow ops over more units, and program placement:
  Inkling's units 0-3 hold 242 of 245.8 KB of program cache, and its router's programs there cost ~12,570 restores a
  chunk (Inkling session, dummy). A start unit chosen by program bytes (`Session::deal_start`, today a hashed ProgramsCrowded
  fallback, off: decode +0.58%, 1797380944-1797382409) fixes that. A decode loss need not hold prefill back: chunk and step
  traces may take different policies. Report max/mean per-unit work and the per-op ceiling for every covering profile.
- [ ] **Q11. Address-stable traces: the program cache stops moving kernels (T; measured 2026-12-18, dummy plans).**
  Factor 3's wall (programs a unit, restores) is the program cache, not addresses of operands.
  - **Measured** (Inkling one card BFP4 on 5858a801, `TT_PROBE_OP_PROGRAMS`, the busiest unit (1,2), router rows left
    out): at 128 -> 512 rows the unit's distinct kernels go 247 -> 276 (216 -> 265 KiB) and its streamed list scripts
    182 -> 3,310 (23 -> 471 KiB), against a 240 KiB program cache (`tt_isa::l1::PROGRAM_CACHE`). A script is
    `[VERSION, entries, capacity, role]` then `[program address, length, 0, 0]` an entry (`Session` segment placing):
    it names its kernels by cache address. Ignoring those addresses, the unit's 3,223 scripts are 150 (role and kernel
    lengths alike; 149 without role); 103 of its 137 kernel lengths sit at more than one address, one at 336. So at 512
    rows the kernels alone overflow the cache, each eviction re-places a kernel elsewhere, and every script naming it
    is new, which crowds the cache further. At 128 rows the kernels fit (216 KiB) and scripts barely churn.
  - **Not operand addresses, and not scratch.** The varying words are program addresses, so address-stable scratch
    (rotating slots) changes no script, and the barrier side it would fix is the old router's (above). Drop it.
  - **Levers, all in `tt-kernels`** (`program_cache.rs`, `session.rs`'s segment placing):
    1. Planned placement: a trace is known whole before it runs, so place a segment's kernels by its use order
       (furthest-next-use eviction, addresses kept while a kernel is live), not as they are met; repeated passes and
       row blocks then reuse scripts. Bound: 3,223 -> ~150 scripts a unit, 471 -> ~25 KiB.
    2. Fewer kernel bytes a unit: 265 KiB over 276 kernels is every op kind on one unit. Dealing op kinds so a unit
       needs a subset (Q10's start unit by program bytes) fits the kernels outright. Today `Session::deal_start` does
       not look at bytes: spreading is off unless a capture is retaken after `ProgramsCrowded`, and then the start
       is a hash of the last fixed op; products, attention, mesh, gather and linked ops start at unit 0, and so does
       every narrow op (Qwen4 at 512 rows: `int_div_scalar`'s 20 KB sits on (1, 2), the fullest unit). The lever
       chooses a narrow op's start from the units' resident program bytes, work breaking ties.
    3. Scripts naming kernels by slot, not address: the role firmware would resolve a slot, a firmware/record change
       needing the owner's spec. Only if 1 and 2 fall short.
  - **Per unit** (`q11-units.py`): at 512 rows exactly four units hold more than 240 KiB of kernels, (1-4, 2), the
    first four a deal starts from (265, 262, 262, 259 KiB); the median unit holds 159, the least 104. At 128 rows the
    most is 216. So it is Q10's remainder-from-unit-0 skew: lever 2 (a deal start chosen by program bytes, Q10's
    `deal_start`) may close it alone, and lever 1 covers whatever still overflows. One placement change serves Q10 and
    Q11.
  - **Whole models** (dummy plans 2026-12-18, `q11-plans.sh`, prefill-q6's code, `--blocks none`): the four-unit
    picture holds only for short chunks. Qwen4, 40 layers on two cards: at 128 rows 4 units over 240 KiB ((1-4, 2):
    292, 276, 273, 273), median 150; at 256 rows **42** units over (top (1, 2) 338, then 322, 322, 321, 315, 315),
    median 165. Inkling, one card BFP4, at 512 rows: 16 units over (282, 279, 279, 276, 275, ...), median 185. The
    excess is no longer the deal start alone. A unit's kernel bytes grow with chunk rows at every unit, and the first
    row of units, y = 2, leads throughout. So lever 2 can level the 128-row case, but at 256 rows and beyond the
    median approaches the cache: lever 1 (planned placement by use order), not a better start, is what makes long
    chunks fit. List scripts on the busiest unit: 312 KiB (Qwen4 128), 466 (Qwen4 256), 652 (Inkling 512).
  - **The 512-row card "hangs" were not this** (2026-12-19). They were the host reading through a TLB window that
    `tt-smi -r` on the other card had retargeted (silicon-operating-notes, "Another process's window"; fix: windows
    claimed from the driver, gate `step356_window_claims`). Every unit had finished its list. The (1, 2) cache pressure
    above is real (scattered and crowded refusals, restores), but it did not stop a card. The hold on 512-row card runs
    lifts once the fix is on main and the m-b / prof-m-a configs pass with it.
  - **What grows with rows** (128 -> 256, Qwen4 40 layers, unit (1, 2)): kernels +46 KiB, all blocked matmul (59 kernels /
    48 KiB -> 80 / 95; eleven of 2-5.5 KiB appear, several one body repeated 2-6x: loops lowered as code); scripts
    +154 KiB, float_matmul +108 of it. Order agreed with the roofline: a blocked product's kernel count flat in rows
    first (loop counts and parity as runner arguments, not new kernels), checked for step cost at 128 rows and decode;
    then lever 2; scripts again; lever 1 only if still needed. Probe: `[DEBUG-blk]` on branch `looped-blocks`.
    **Probe result (2026-12-19, `blk-c128` / `blk-c256` dummy plans, Qwen4 4 layers two cards, main `41179187`):**
    every blocked-product kernel built is the subblocked form (172 at 128 rows, 231 at 256; none looped, none
    unrolled), 702 KB -> 1,050 KB of kernels. They are keyed by the chunk's tile counts per unit: 42 -> 59 distinct
    `tiles`, 92 -> 129 distinct (tiles, block, K parity, continuation), and the same key still builds kernels a few
    words apart (326 / 330 words for `[4, 4, 5]`), so something beyond the key is compiled in. Words grow with the
    tiles (`[4, 8, 9]`: 886 / 826 / 615 words a role), so the subblocked form unrolls over its tile counts. The fix is
    the agreed one: the tile counts (and parity) as runner arguments of one looped kernel a (block, role), not new
    kernels a shape.
    **Extension (roofline review, 2026-12-19): an op's scalars as runner arguments too.** The element-wise programs
    take their scalars as code (`code_for_rows_as(kind, [scalar, scalar2], ..)`), so each divisor or factor is a
    program of its own times its row-count variants: on Qwen4's busiest unit at 1,024 rows `int_div_scalar` holds
    19.9 KB and `route_pages` 14.6 KB (`plan40ring-c1024`, 2026-12-19). The runner's arguments carry the scalars as well
    as the tile counts and parity, so `x / 4` and `x / 16` (and every `mul_scalar`, `add_scalar`) share one program.
    Those build counts are process-wide. The cache shares identical words on a tile, so the number to set against
    240 KiB is distinct bytes a unit (`q11-units.py`). Busiest unit: Qwen4 two cards 292 / 338 / 320 KiB at 128 /
    256 / 512 rows (4 / 42 / 41 units over); Inkling one card 282 / 310 KiB at 512 / 1,024 (16 / 40 over). On (1, 2)
    Qwen4 from 128 to 256 rows, blocked matmul is all the growth (72 -> 93 programs, 69 -> 113 KiB); the rest is flat.
    The runner's loop header (`mailbox::loops`: at most four loops, two deep, counts compiled in) and the `set_gpr`
    immediates are why counts and slot bases cannot become arguments without a role firmware change.
  - **List scripts are churn, not growth (2026-12-19, same plans, busiest unit).** A script is 16 B plus 16 B a batch,
    and each batch names its kernel by cache address. Masking those addresses out:

    | Plan | Scripts | KiB | Without addresses: scripts | Without addresses: KiB |
    |---|--:|--:|--:|--:|
    | Qwen4 128 | 3,474 | 312 | 186 | 26.3 |
    | Qwen4 256 | 4,492 | 466 | 202 | 26.8 |
    | Qwen4 512 | 6,744 | 804 | 205 | 31.4 |
    | Inkling 512 | 5,125 | 652 | 147 | 21.2 |
    | Inkling 1,024 | 5,827 | 700 | 139 | 19.3 |

    90-97% of script bytes are copies that differ only in where a kernel sat. The intrinsic part is about 20-30 KiB
    and almost flat in rows (Qwen4 +5 KiB from 128 to 512). Scripts multiply the kernels' overflow; they are not a
    wall of their own. Once a unit's kernels fit, they stop churning. Streaming scripts from GDDR would be firmware in
    two images (role and B mover; the role reads its script twice, a validation pass then a sequential run) and
    would save about 30 KiB. It is a fallback only if the masked total grows past ~60 KiB a unit.
  - **Runtime shape arguments (owner approved the design 2026-12-19, via the roofline session; firmware commit
    still needs the owner's word).** The role runner reads tile counts, parity and L1 slot bases from the run, not
    compiled immediates, with the matching `mailbox::loops` change. Block shapes then stay free for product
    efficiency; no block menu. Host-only estimate: blocked matmul goes from 114 / 75 KiB (Qwen4 / Inkling, busiest
    unit, 512 rows) to ~15-25 KiB, flat in rows (the class count is an estimate until the probe records route,
    fidelity and out). The busiest unit still holds ~230 KiB of kernels, because every op kind sits on it, so
    lever 2 (deal op kinds) is needed as well.
    **Gate:** kernels + scripts <= ~200 KiB on the busiest unit at 512 rows for both models, zero program restores in
    the chunk trace, decode unchanged; step218, step274, step172/173 if `mover.rs` changes, step12 single-card, the
    firmware lint with and without `profile`, and a Qwen4 128-row prefill pass.
  - **Inkling, one card BFP4, 1,024 rows: the program cache** (dummy plan 2026-12-19, `q11-inkling-c1024/plan.log`,
    main `0e057299` in worktree q11; one card BFP4 is the Inkling loop's screening configuration, chosen to reach the
    walls quickly, **not a two-card ceiling**: Inkling ships on two cards, each running every layer with half the experts). The
    scattered capture is refused at unit (5, 2): 206,992 of 245,760 bytes held, an 18,240-byte largest run against a
    27,008-byte list; the capture's own programs there 228,800 bytes (`float_matmul` 99,120, `rms_norm` 28,576,
    `row_products` 21,856, attention partials 16,464). The same blocked-matmul growth as above.
  - **A second chunk-size wall, separate from the cache: one unit's trace stream on one channel** (same run). The
    planned retake and the final capture beside `Step(64)`, `Step(2048)` and `Fresh` fail with "no 153,112,960 /
    153,699,520 contiguous bytes left on channel 0". The request is `DramAlloc::alloc_on(u % channels, ..)`: a unit's
    whole trace stream (or its contiguous gather region), one contiguous block on the unit's channel. ~153 MB for one
    unit, against at most 5.6 MB a unit for the stored `Step(2048)` trace (2.9 MB for `Step(64)`). **Fragmentation or
    capacity is not known:** the run logged neither channel 0's free total nor its largest free block, and the error
    names neither. Either way a 153 MB stream for one unit is the trace's size per unit (entries; Q12's lever), and a
    stream that must sit contiguous on one channel is a placement limit (split a unit's stream across channels or
    slots). **Capacity is the likely trigger** (the run's startup table, not a free-space count): it uploaded 18.25 GB
    (2.28 GB a channel over 8) and wrote 13.28 GB of trace streams (`StreamWrite`; the stored `Step` traces are 0.28
    GB of it, the rest the 1,024-row attempts, whether the refused ones' were freed not logged), 31.5 GB against 8 x
    4.28 GB (`dram::CHANNEL_BYTES`). 13 GB over 120 units is ~110 MB a unit, so ~153 MB on the largest fits. The
    allocator's refusal is to name the channel's free total and largest block (in the next Q11 branch, no separate
    run); the next 1,024-row capture after Q11's changes then says which.
  - **Both walls on the card, whole model at 256 rows (2026-12-19, `1797659433`, main `88a53ca0` + the router lanes
    kernel, Qwen4 40 layers, `tp:0,1`, `TT_GEN_MAX_LEN=2048`, 256-row chunks, blocks measured fresh).** The program
    cache first: 118 block candidates "did not capture" on NoC0(1, 2), the busiest unit the plans name (a capture
    holding 212-243 KiB of 240 there). Then three captures "lie scattered where other traces' were" and cleared the
    caches, and the residency-planned capture was refused. The plain capture of `Chunk { c: 256, len: 1024 }`, beside
    `Step(64..2048)` (six) and `Chunk` 256 and 512, then failed: "no 24,385,920 contiguous bytes left on channel 0",
    after 79 min. So at 256 rows the whole model fails where the plans said; with several traces resident the channel
    wall bites at 24 MB, not only at 153 MB at 1,024 rows. Fragmentation or capacity is again not known: `88a53ca0`'s
    refusal still names neither (the message naming the channel's free total and largest block is in `looped-blocks`,
    uncommitted, and should land first, on its own).
  - **Candidate, not started: a unit's trace stream in pieces across blocks or channels**, if the stream wall stays
    after Q12. Checked (main `d0f7a265`, `trace::encode_region`): each call into a section already carries its own
    channel and address words (1-2 and 4-5 of the call entry), filled from one `(channel, base)` today. So sections
    could sit in separate blocks, even on other channels, with no firmware change; only the top-level stream, read in
    `TRACE_CHUNK_ENTRIES` chunks from its base, needs one contiguous run. A unit's need would fall to its top level
    plus its largest section. The trace's existing "segments" are program segments (cache refills mid-stream,
    `UnitCapture::program_segments`), not stream pieces.
  - **Ranking needs restores priced.** The dummy's `est_us` leaves stream restores out (it called a 2.41 GB-restore
    router plan -24%). Until a measured restore rate exists (the Inkling session's base / router / router+lanes A/B at
    512 rows on card 1), levers are ranked on restore bytes and programs a unit, not on `est_us`.
  - **Decode guard:** decode's traces fit today; a placement change leaves decode's scripts and restores unchanged,
    checked by a plan diff of `Step(64)` and `Step(1024)`.
  - **Pending:** with both probes, in worktree q11 (`q11-plans.sh`, `q11b-plans.sh`): Qwen4 40 layers two cards at 128,
    256 and 512 rows, Inkling one card at 512 (main, #72's router) and 1,024, for whether Qwen4's 516 -> 7,117 is the
    same churn and on which units; then a card A/B of the placement change on Qwen4 at 256 rows and Inkling at 512.
  - **Qwen4 40 layers, two cards, prefill-q6, 512 and 1,024 rows do not capture (dummy plans, 2026-12-18,
    `plan40q6-c512.log`, `-c1024.log`):** two walls, neither a speed question.
    - The program cache on unit (1, 2), the deal's busiest: the chunk's own programs there are 261,712 bytes at 512
      rows and 264,112 at 1,024, against 245,760 (`float_matmul` 61-70 KB, list scripts 44-50 KB, `row_products` 35
      KB, `int_div_scalar` 20 KB). The capture is retaken scattered and refused again. This is Q11's cause, on the unit
      every 512-row card hang named (not shown to be the hangs' cause).
    - The mesh exchange list: "a mesh trace's exchanges outgrow one loaded list", card 0's Ethernet sender at 957
      entries and 1,160 pieces (512 rows) and 990 and 1,095 (1,024), past the 49,152 bytes of its descriptors
      (`tt_isa::eth::mover::queue::fits`). **Resolved by the E1 ring** (PR #75, main `41179187`, 2026-12-18: the
      sender list streamed through the region; it captured Inkling's two-card 512-row chunk at 1.84x the region); a re-plan of Qwen4 on prefill-q6 with the ring isolates the cache as the one wall.
- [ ] **Q12. Layout moves as views or strided records (T; measured 2026-12-18, dummy plans; top of the queue after
  the card work in flight).** Target: **<= 150 k entries a row** (factor 3's budget line; 335 k today), with the glue
  bytes and ops below gone. Why entries a row: the trace stream's read floor and the chunk capacity both go as `e`
  (the two formulas under "The factor table").
  - **R1-general (2026-12-22): R1 extended to the norms.** The grouped RMSNorm reads heads where they lie (stage 1a):
    Qwen4 4L chunk replay -2.25% on card 1 ([log](../learnings/performance-log.md#qwen4-35b-a3b-rmsnorms-reading-their-heads-where-they-lie-r1-general-stage-1a-four-layers-kept-2026-12-22-card-1)).
    Stage 1b (the WY op reading `Kd` transposed) and stage 2 (grouped heads read in place) were killed; stage 3
    (two-sided and mask broadcasts) was not built; stage 4 had nothing left. The lesson for every remaining Q12 item:
    a view read in place can break its consumer's fusion or move a repack, and a transposed read serializes; size both
    on a plan, and check a plan's win on the card early.
  - **Measured** (Qwen4 40 layers, card 0 of 2, 256-row chunk, prefill-q6, `plan40q6` `q6-c256` op_rows): ops made
    only of layout moves (native repacks, row gather lists, block copies, split rows, resident row selects) are 52.9 M
    of 85.8 M entries (62%), 23.2 GB of 135.7 GB GDDR moved a chunk (17%), 2,352 of 7,399 ops and barriers (32%), and
    57.6 of 317.6 ms `est_us` (18%); joined ops with a layout part add 16.2 M entries, 21.0 GB, 1,105 ops and 49.1 ms.
    Their entries move 46-670 B each (a tile is 2-4 KiB): one entry a row, or less. One item, all three factors.
  - **Split** (the roofline session, 2026-12-18): mine, repacks and row gathers become views (the consumer reads the
    producer's layout) or strided records (one entry a strided block): `float_reshape`, `float_cat`, `rms_norm`'s
    repack, `float_repeat_dim`, `float_topk`'s repack, `bool_reshape`/`bool_expand`. The Inkling session's element-wise
    fusion: `broadcast/expand` feeding element-wise ops becomes an operand mode of the fused op (row or column broadcast
    read in place, stride 0); the Inkling session designs it against both models' shapes and circulates it first.
    `expand` feeding a product (its `A` or `B`) is a stride-0 dimension of Q6's operand reads: mine, in Q6.
  - **Inkling** (two cards BFP8, the Inkling session's plans; `entries-by-kind.py`, listed + top-level entries, a
    joined op's split evenly over its parts): router as one op (49f4865f) at 128 rows, 66.5 M entries a card, **519 k
    a row**, layout only 43% and mixed 30%; `broadcast/expand`'s row gather lists alone are **33% (22.1 M) at 93 B an
    entry**, then `float_reshape` 4.5%, `float_cat` 4.5%, `tt_l2_clip`'s repack 3.1%. At 512 rows (05d523ae, old
    router) 226.7 M, 443 k a row, expand 38% (86.2 M, 3.9x for 4x rows). So on Inkling the single largest kind is
    expand feeding element-wise ops: the Inkling session's operand mode is most of Inkling's budget, my views most of
    Qwen4's. By class (the Inkling session's count, the same): with the router as one op, expand 36.2% of entries and
    2.0% of bytes, other layout 23.2% and 13.7%, compute 40.7% and 84.3% (163.5 GB a chunk). Layout is ~59% of the
    entries at ~16% of the bytes: on both models the cost is entries, not bytes. (Counting top-level entries alone, as a first table did, shows expand at 5 KB an entry and barely growing:
    the streamed lists are the bulk.)
  - **Measured as time (probe 2, 2026-12-19; profiles `1797649586` Qwen4 4 layers one card 512 rows, `1797651069` Inkling two cards 128 rows).** Movement is the largest lever left on both models, and time joins entries as its metric:
    - Qwen4 at 512 rows: ops that do no arithmetic are ~72 ms of 177.5 (41%): `float_select` 15.9, `route_pages` 13.9 (6.8 GB/s), row gathers in `float_matmul` 13+, cat 11.7, expand 7.7, reshape 7.7. Inkling at 128 rows: movement-only ops 244.6 ms of 852.4 (28.7%) at 43 GB/s.
    - **Row gathers are entry-bound.** `tensor::gather_rows` moves one 64-byte face-row per mover read entry (~316 cycles), ~30-35 GB/s across 120 units. Ops with a row gather list: Qwen4 512 rows 38.5 ms (22%, 1.14 GB; 27 ms of it `float_matmul` operand relayouts), Inkling 128 rows 106 ms (12.4%, 3.76 GB; 71.8 ms of it `broadcast/expand` over 1,549 ops).
    - **Levers, sized by the `[DEBUG-rg]` counts** (looped-blocks, riding on the lever-2 plans: each tile row of a gather as whole aligned tile row, fixed stride, or irregular, with its dtype and source count): (a) whole tile rows move as tiles, ~32x fewer entries; (b) fixed strides as D1's strided copy records; (c) the rest as views the product reads (materialize nothing). Gathers that stack per-batch products (many sources) route to `Session::matmul_dram_batched` or `_into` at an offset instead, no gather. Inkling's expands: its S1 (broadcast as an operand mode) is the direct lever. Relayouts carrying F32 into a BF16 product round at the producer's pack first (half the bytes), unless they are the delta rule's F32 state path.
  - **Inkling by section (2026-12-19, profile `1797655780`, prof/sections on main `88a53ca0`, `TT_SECTIONS=1`; two
    cards BFP8, 128-row chunks, cache 1,024, blocks pinned, card 0).** The chunk is 848.1 ms on the card (sections off:
    847.6 ms, `1797651069`); flushing fusion at the sections costs 50 ops (9,796 -> 9,846) and no measurable time. 426
    merged runs cross a section, charged to the first. Share of the chunk's covered span (850.1 ms), then of its entries (62.5 M):
    | section | ms | % time | % entries | GDDR read GB |
    |---|--:|--:|--:|--:|
    | experts.gate_up | 219.0 | 25.8 | 5.4 | 82.7 |
    | attn.bias (the position bias) | 78.8 | 9.3 | 13.7 | 5.8 |
    | experts.dispatch (`route_pages`, the rows' gather) | 76.1 | 9.0 | 1.9 | 1.5 |
    | attn.in (block residual mix, message gates, norms) | 70.4 | 8.3 | 11.8 | 3.1 |
    | experts.down | 69.3 | 8.2 | 2.3 | 26.5 |
    | attn.scores | 65.4 | 7.7 | 20.0 | 5.6 |
    | mlp.in | 55.7 | 6.6 | 8.4 | 1.6 |
    | attn.qkv | 54.6 | 6.4 | 12.7 | 3.9 |
    | messages | 35.6 | 4.2 | 7.5 | 0.6 |
    | router | 28.1 | 3.3 | 2.4 | 3.8 |
    | experts.combine, attn.kv_write, mlp.out, attn.conv, attn.out, norm, head, the rest | 97.0 | 11.4 | 14.1 | |

    The experts are 46.1% of the time (gate_up and down read 109 GB at ~380 GB/s); attention and its inputs
    36.5%. `broadcast/expand` is spread over five sections: attn.scores 24.1 ms (6.9 M entries), attn.in 23.2 (4.3 M),
    messages 21.3 (3.9 M), mlp.in 17.7 (3.3 M), attn.qkv 8.5 (0.9 M), plus 14.7 ms in attn.bias's fused
    `reshape + expand + matmul` (5.2 M): S1's targets, by call site. `experts.dispatch`'s `float_select + float_reshape`
    (39.4 ms, the pages' row gather of `x`) is the largest single movement site after the products.
  - **Firmware boundary:** views need none. Strided copies use the copy record already on main
    (`[COPY_WORDS 0x45 | COPY_HALFWORDS 0x46, src, dst, count, src_stride, dst_stride, 0, 0]`, `tt_isa::dm`; D1 adds
    the host's folding, `tensor::fold_copies`): one dimension, `count` <= 1,024 datums of 4 or 2 B at constant strides
    (stride 0 allowed, so a broadcast datum is one record), L1 to L1 inside `l1::LISTED` after the reads, copied by B
    datum by datum. A rows x cols block is one record a row, and a tilized row of 32 is two (face runs 512 B apart).
    So views cover what they can; where a block must be copied, records cut entries a row but not B's cycles a datum.
    Beyond that the firmware options, each needing the owner's spec, are a second dimension (D1's level 2 loop, killed
    at -0.46% on decode and deleted; failed-approaches' retry condition is a layout item, which this is; ~1.4 KB of B
    room) and a NoC-local DMA copy for long runs (B's cycles off the copy).
  - **Before building:** D1's tree planned at the same shape (`q11c-plans.sh`, against main's plan40-c256) for what D1
    already removes; the same entries-by-kind table for Inkling two cards BFP8 at 128 and 512 rows (Inkling session),
    so one design serves both.
  - **Factor 2 on Qwen4 (2026-12-19, probe 2, [streaming-prefill.md](../completed-plans/streaming-prefill.md) §1.8).** The dense weight products run at ~400 GB/s and 25-32 TFLOPS at 128 rows: read-bound near peak. The "dense `float_matmul + float_matmul` pair at 31 GB/s" of `1797628779` was not a product. Its `what` is `row gather list + row gather list`, with 0 FLOPs: the matmul re-laying out its operands before the product (2.2 ms and 52 MB each at 512 rows). So Q6's dense side has no compute-bound question left. The loss is movement, under Q12.
  - **Design: general read-in-place (owner, 2026-12-19, "make read-in-place general"; replaces "movement ops largest
    first"; after Q11's lever 2, before runtime arguments; design first, no code until reviewed).** A view stops being a
    copy: its consumer reads it where it lies. Generic over models; the arithmetic is unchanged, because a consumer
    reading a view gets the bytes the copy would have held, so every step is held bit for bit to today's (both
    contracts).
    1. **View kinds by measured cost** (Inkling: sections `1797655780`, 128 rows, 850 ms chunk; Qwen4: `1797605275`,
       512 rows, 177 ms chunk, ops by label; entries: Qwen4's 256-row plan. Qwen4's section table comes with `prof40`,
       and the `[DEBUG-rg]` classes with the lever-2 plans, both pending):
       | kind | Inkling | Qwen4 | today's path |
       |---|--:|--:|---|
       | broadcast / expand | 71.8 ms (8.4%) + 14.7 in attn.bias's fused expand | 7.7 ms; `bool_expand` and `broadcast/expand` 17% of entries | always copied: `gather_rows`, a trailing 1 by gather-transpose-gather-transpose (`ops.rs` `expanded`) |
       | 2-D relayouts for a product's operand (head-major <-> 2-D, reshape not tile-aligned) | in the 106 ms of row gathers | 27 ms (15%) of `float_matmul`'s row gather lists | 2-D `float_matmul` takes only `transposed` (`to_dram`) |
       | select by a routing index (a permutation) | 39.4 ms (4.6%), experts.dispatch | `float_select` 15.9 ms | never a view: `select_rows` (`SELECT_ROWS`, face rows) |
       | reshape, other | in attn.* | 7.7 ms; `float_reshape` 11.4% of entries | view when `Strided::reshaped` holds, else `copy_blocks` / `split_row` / `repack` |
       | cat | | 11.7 ms | `copy_blocks` into one buffer, else `gather_rows`, else `repack_many` |
       | transpose / permute | | | already a view (stride swap); copied only by a consumer that needs a plain matrix |
    2. **Consumers and what their readers express today** (`tt_isa::dm::record`, `tt-kernels` `tensor.rs`):
       - *Products* read through `GATHER` (a `TensorRef`: a tile-aligned block with its parent's row stride, A or B
         transposed, a ragged last row). The batched product already takes any tile-aligned `Strided` view as
         `Block`s, and a batch of 1 re-reads its block (a broadcast for free). B reads by an index in L1
         (`GATHER_INDEXED`, whole-tile blocks; routed, grouped, attention windows); A has no indexed mode. 2-D
         `float_matmul` copies every view but a transpose.
       - *Element-wise and SFPU chains* read through `READ_RUN`: row or column broadcast, column-major order,
         transposed tiles, period-based block reads. `view_op` takes a view that fills a tile-aligned block one to
         one. The fused chains (`fusion/mod.rs`) and rms_norm copy (`plain_dram`).
       - *Reductions*: a whole reduction reads its source as it lies; a middle-dim one repacks first.
       - *Missing*: (a) a zero-stride view (`Strided` cannot hold a broadcast; `expanded` copies at once); (b) A by
         index; (c) a tile assembled from 32 rows at a row stride or by an index, one entry (today 64 face-row
         entries, ~316 cycles each, `gather_rows`); (d) a view of several sources (`cat`).
    3. **The descriptor and what still copies.** The descriptor exists: `views::Strided { src, base, strides }`
       (`burn-tt/src/views.rs`). The work is to keep it alive to the consumer, in three steps by what each needs:
       - **R1, no firmware: zero strides and tile-aligned views at every consumer.** `Strided` takes stride 0 on a
         broadcast axis, and `expanded` returns a view. Element-wise reads it through `READ_RUN`'s broadcasts and
         products through the batched path's block re-read. Inkling's S1 (broadcast as an operand) is this step, not
         a separate mechanism. **Landed for element-wise consumers (2026-12-19):** Inkling's 8k prefill 81.34 -> 71.02 s
         (-12.7%), `Chunk{128,8320}` entries -18.6%, tokens identical ([performance-log](../learnings/performance-log.md#read-in-place-r1-an-f32-expand-is-a-zero-stride-view-read-as-the-ops-broadcast-kept-2026-12-19-cards-0-and-1)).
         S1's model edits overlap it at the same sites (S1 and S1 + R1 plan identically). Products and norms reading
         tile-aligned views as `Block`s are not done yet. 2-D `float_matmul`, rms_norm and the fused chains take tile-aligned views as
         `Block`s, the batched path's reader.
       - **R2, one mover record, under the standing firmware approval: a tile assembled from rows.** One entry names
         a source base, a row stride or an index list in L1, and the destination slot. B expands it into the face-row
         reads itself, so entries drop ~64x (trace GDDR, Q11's channel wall) and B stops decoding an entry a face
         row. It serves products' A and B, `READ_RUN` operands and `gather_rows` itself (its fallback becomes
         this record). The face-row reads stay 64 B (32 B in BF16): whether B's issue rate or the NoC then bounds
         them is the step's first measurement, on ttsim then one card, before any consumer uses it. Head-major
         relayouts that are not tile-aligned, and selects by a routing index (experts.dispatch: A read by the pages'
         token rows), are its first users.
       - **R3: several sources.** `cat` as a list of views, each consumer reading its pieces in turn (the products'
         `K` already runs over blocks). Only if R1-R2 leave it on the list.
       - **Still copied:** reshapes with element-level moves (rows not whole, columns not in 16s), negative steps,
         views whose consumer reads them many times (more reads than one copy and one read cost, decided by the
         consumer's read count, not a size), and anything smaller than one tile. The copy paths stay as fallbacks,
         and the tile-row gather becomes R2's record.
    4. **Order and gates.** Ranked by ms saved from the section tables. Provisionally: R1 (Inkling ~86 ms, 10%;
       Qwen4's share and the 2-D product's tile-aligned share wait on `prof40` and `[DEBUG-rg]`), then R2 (Inkling
       39.4 ms dispatch + the non-aligned relayouts; Qwen4 15.9 + the rest of the 27), then R3. Each step:
       - bit for bit against today's copies on the dummy device (digests), and on one card;
       - a negative control per view kind (a wrong stride or index must fail);
       - conformance (`burn-tt` routing changes), step12 on card 0, and step172 / step173 plus a new ttsim gate for
         R2's record;
       - entries a row and chunk ms beside the factor table and M2;
       - decode unchanged or better, by digest and step time on two cards.
    5. **Not in this item:** in-tile transposes beyond the existing paths (`READ_TRANSPOSED` per datum; B's unpacker
       transpose, unverified on silicon), and producers writing their consumer's layout (a later, separate lever).
- [ ] **Q13. Constant folding at capture (T; roofline review 2026-12-19, design).** Ops whose result is the same at every
  replay run at every replay: Qwen4's DeltaNet block masks (`row.div_scalar(s).equal(col.div_scalar(s))` on an arange,
  qwen35.rs:1019), a few ops a layer a chunk across 30 layers, and their programs (part of `int_div_scalar`'s 19.9 KB on
  the busiest unit). Capture evaluates such an op once and the trace holds its result as a constant: fewer runs and
  fewer programs. Guards:
  1. Fold only an op whose whole input cone is shape-only (arange, constants, and ops of those), decided from the
     graph, never by op name. Position-dependent ops stay live (QSA's `visible.div_scalar(c)`, the sparse groups'
     `start.div_scalar(c)`). The gate's negative control feeds a position-dependent input and checks it is not folded.
  2. The folded op runs on the device once, at capture, and its result is held in GDDR as a trace constant: no host
     evaluation (model gates reject staged host compute; this must not look like one). The constants' bytes count in
     the trace's GDDR budget (Q0), which matters at 1,024 rows.
  Generic: any model's constant masks and index tables. The model-side alternative (hoisting the masks per chunk
  size at prepare) is cheaper but Qwen-specific.
- [ ] **Q14. Trace records: a trace whose size scales with ops, not rows (T; spec 2026-12-19,
  [trace-records.md](trace-records.md)).** Today 630 k entries a chunk row on Inkling at 8k (253 k on Qwen4), so the
  busiest unit's stream outgrows a channel-0 hole at ~266 rows (Qwen4 ~518). Phases:
  - T-S: segmented streams, host only;
  - T2: 2-D copies and strided gathers;
  - T3: section loops, taking entries to ~10-20 k a row.

  It compares eager prefill (A, A.5) against this, measured warm on the dummy: 11.1 ms an op today; A.5 matches only
  at 2,048-row chunks and 25 us an op. Recommends B. Gates step390-399.
- [ ] **Q7. Glue fused (T and I).** The element-wise and norm chains of a chunk as fused ops (`burn-tt/src/fusion/`),
  26% + 11% of an 8-row chunk today. The same fusion is decode's main lever.
- [ ] **Q8. The router's top-k and sort at large chunks (T).** At 512 rows `route_pages` (slice 9's counting sort) runs on
  one unit, 2.9 ms a layer (profile 1797605275): count per unit, prefix over units, then scatter in parallel.
  - **The scatter is dealt over the units (2026-12-20, measured on the card).** `Repeats::Unordered`: each slot is one
    pick's except the spare row, which is restored after every unit is done, so the order does not show. `SCATTER_ROWS`
    kept more than 32 picks on one unit to let the last of a repeated index win. One call in `route_pages` uses the new
    form; gate `step387`.
  - Measured alone, with its restore (`1797728071`): 426 -> 19 us at 128 tokens, 1,697 -> 34 us at 512
    ([log](../learnings/performance-log.md#the-routers-row-scatter-dealt-over-the-units-kept-2026-12-20-cards-0-and-1)). By arithmetic ~1.3 s of Inkling's 8k prefill at 512 rows and ~1.0 s
    of Qwen4's; the next whole-model run includes it.
- [ ] **Q9. The router's exact logits at prefill (T).** `tensor::sum_products_columns` reads each chunk of the router
  weight's column and of `x`'s tile column once per token: 2.18 GB and 10 ms a layer at 512 rows (16% of the chunk,
  profile 1797605275). Order the work as (output column, `x` tile column, chunk, token), with the 32 tokens' running sums
  in their own L1 slots. Each chunk is then read once per 32 tokens, and each token's kernel and chunk order stay as
  they are, so the result is bit for bit today's (the same gate, `step` of `sum_products_columns`). Make the kernel's
  program independent of where the reads land, so one op stops building a program per (token, column, chunk).
- [x] **Q9a. Inkling's router logits as one op (I, 2026-12-18).** `moe::sigmoid_routing` took one product and sum a
  row a layer visit (~55% of a 128-row chunk's ops); it now calls `burn_tt::row_products` (Q9's kernel,
  `sum_products_lanes`), bit for bit the same. Two cards, BFP8, performance contract, 128-row chunks: prefill of 1,016
  tokens 8,449 -> **6,552 ms (-22.5%)**, 504 tokens -21.8%, decode +0.07%, the generated tokens identical in all four
  runs (B A A B, `1797618499` / `1797619613` / `1797621041` / `1797622503`, measured on D1's tree `5858a801`, which is
  main `422cf512` with D1). **Chunks above 128 rows wait for Q9's kernel:** today's `sum_products_lanes` builds programs
  per lane, and at 512 rows one card (BFP4, dummy) restores 2,130,038 programs (2.41 GB) a chunk on all 120 units,
  against 30,507 (20 MB) without the change; the dummy's estimate (-24%) leaves restores out. Their gate is restores a
  chunk at or under the budget line, not a time.

Decode work continues beside it: trace item 4 (read-ahead cursor, no patch pass: kept, two-card decode −2.8%), 6b (step
n+1 queued behind step n), and Q7's fusion. Item 6a (one upload a replay) was a wash on the card (−0.1% to +0.2%,
runs 1797580740-1797582053) and is deleted (failed-approaches).

## What the other stacks show

From [prefill-prior-art.md](../learnings/prefill-prior-art.md) (pinned sources):
- **Rows per op are the lever.** Every stack sends 512-16,384 rows to an op. tt-metal prefills up to 128K tokens a
  call, and on one P150 a product gets ~53 TFLOPS at 640 rows and ~300 at 2,560+.
- **MoE:** the (token, expert) pairs are sorted by expert, each expert is padded to 32 rows from counts kept on the
  device, then one grouped product does gate and up and one does down. Rows are read by index, and the weighted sum is
  fused into down. Reading the experts once a chunk costs ~18 ms a card, which caps prefill at ~7k tokens/s for
  128-row chunks and ~28k for 512 (computed).
- **Tenstorrent's own Qwen3.6-35B-A3B** reaches ~414 tokens/s on four P150s, with its down projection over every local
  expert. gpt-oss moved to routed pairs only, and a 1K-token time to first token went from 1,198 to 137 ms.
- **Tracing:** tt-metal's Qwen3.6 traces one all-layer 2,048-token chunk and replays it with the chunk's start as an
  input.

## Order and why

Q0 and Q2 first: they are cheap, need no cards, and tell us what blocks Q3-Q6 from paying. Q3 next, because at
128+ rows the token-serial delta rule would be most of the chunk. Q1 lands from the Inkling session meanwhile. Q4 and
Q5 make 512+ rows worth running, and Q6 and Q7 take it toward compute.
