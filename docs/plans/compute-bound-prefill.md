# Compute-bound prefill: thousands of tokens a second

Status (2026-12-18): **active, the performance priority** (owner, 2026-12-18: "token prefill should be THOUSANDS of
tokens a second; prefill should be compute bound, not memory bound"). This plan is the queue across both models. The
Qwen4 items' specs stay in [qwen4-loop.md](qwen4-loop.md) §6.13; Inkling's slices are in
[inkling-codesign-loop.md](inkling-codesign-loop.md). Prior art is in
[prefill-prior-art.md](../learnings/prefill-prior-art.md).

## Where we are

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
the trace's control (fetch, read-ahead, credits, launch). A chunk costs ~250 ms fixed plus ~10.75 ms a row at 8,192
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
  - The composed form failed PCC at blocks of 16 and gained nothing at 4 (failed-approaches, "Prefill"). The oracle is
    `qwen35::delta_rule_chunkwise` with `delta_bound`; `step341` is the start of its gate. tt-metal's op takes 1.28 ms
    for 2,048 tokens and 32 heads on one device, so ~38 ms for Qwen4's 30 layers a 2,048-token chunk.
- [ ] **Q4. Grouped experts at large chunks (T, on I's slice 9).** Qwen4's `routed_experts` already groups at 32+ rows;
  measure it at 128-512 and fix what doesn't scale (page count, the two-card deal, the route-pages sort).
- [ ] **Q5. Flash-style QSA (T, on I's flash attention).** Qwen4's attention with QSA's arbitrary mask on the flash
  kernel: no `[rows, cache]` score matrix (~1 GB a layer at 2,048 rows against 8,192 positions).
- [ ] **Q6. Products at prefill shapes near their compute bound (T).** prefill-operand-reuse P5: each operand out of
  GDDR about once (2-D multicast, or strips held), the gathers ahead of consumption.
- [ ] **Q7. Glue fused (T and I).** The element-wise and norm chains of a chunk as fused ops (`burn-tt/src/fusion/`),
  26% + 11% of an 8-row chunk today. The same fusion is decode's main lever.
- [ ] **Q8. The router's top-k and sort at large chunks (T).** At 512 rows `route_pages` (slice 9's counting sort) runs on
  one unit, 2.9 ms a layer (profile 1797605275): count per unit, prefix over units, then scatter in parallel.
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
