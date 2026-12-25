# Roadmap: open work

**Start here.** This file lists open work and nothing else. Reset on 2026-11-09 after the review against tt-metal.
- **Why and in what order:** [tt-metal-parity.md](tt-metal-parity.md).
- **What has been achieved:** [achievements.md](../completed-plans/achievements.md).
- **What was tried and dropped:** [failed-approaches.md](../learnings/failed-approaches.md).
- **Current numbers:** [performance-scoreboard.md](../learnings/performance-scoreboard.md).
- **The roadmap before the reset:** `git show 3e4cefd:docs/plans/roadmap.md`.

**Rules for this file:**
- An item is a box with a link to its plan or evidence.
- When it closes, it moves to achievements.md, or to failed-approaches.md if it was killed. It never grows into a log here.

## Where the project stands (2026-11-09)

- **Foundations are done:**
  - host driver, ttsim, firmware;
  - a native Burn backend with no unsupported float, int or bool trait method;
  - Burn's own suites on silicon: F32/F16 3,001 of 3,025, BF16 1,098 of 1,187, none listed for a missing op.
- **Models run on the card,** traced:
  - ResNet-18 in 12.7 ms and ViT-Tiny in 7.7 ms;
  - SmolLM2-1.7B decodes at ~130 tokens/s (7.68 ms a step) under the performance contract, the inference default since 2026-11-10 (BFP8 weights, the tied table stored once, BF16, since 2026-11-12; top-1 98.28% against HuggingFace, `step269`; 7.52 with a BFP8 head beside the table, the option); 9.81 ms under the reference contract (BF16-stored weights, bit for bit the F32 model; not re-measured with the one table);
  - Qwen3.5-4B decodes in 34.1 ms a step under the performance contract (BFP8 weights, the tied head the BF16 table, the greedy pick one op on the grid since 2026-11-12; no quality gate yet), 62.5 under the reference (measured with the old ~21 ms pick);
  - a 7,992-token prompt prefills in 5.98 s.

  All of this is single card and batch 1. The 1.7B's 7.68 ms and Qwen3.5's 34.1 are under the performance contract; everything else is under the bit-exact reference contract.
- **Against tt-metal, same card and model (2026-11-09):**
  - Our batch-1 decode leads: 7.68 (performance) / 9.81 (reference) against 10.55-12.24 ms.
  - tt-metal batches 32 users at 1,289 tokens/s, prefills 2.2-3.1x faster, and runs prefill-shape products 2.4-22x faster (BF16/BFP8, HiFi2/LoFi, 2-D operand multicast).
  - Qwen3.5-4B: tt-metal 38.0 ms on the card and 44-46 host-timed, with BFP4/BFP8 weights at LoFi and the argmax on the host; ours 34.1 host-timed with BFP8 weights and the pick on the card (W4, 2026-11-12).
  - Training, since 2026-11-09 traced on every tile by default (`tt-mnist`), beats burn-flex on the CPU: MNIST 1.31 against 2.3-2.6 ms a step, the small transformer 3.75 against 3.9-4.3.
  - [tt-metal-parity.md](tt-metal-parity.md) §1-§3.
- **Multi-chip** is a proof of concept: matmul, conv and attention split across two cards; no all-reduce.

## Goals, in order

1. **Parity with tt-metal on one p150:**
   - an 8B-class model at batch 1 (tt-metal ~38.5 t/s) and batch 32 (42 t/s/user);
   - prefill products at tt-metal's TFLOPS on the same card.
2. **Usable by default:** a Burn user gets the grid, the right contract and traced speed without setting knobs.
3. **LLM fine-tuning on one card:** LoRA/SFT of a 0.5-2B model.
4. **Multi-chip:** tensor parallelism for models past one card; data-parallel training.

A publishable crate is long-term (last section).

## Standing constraints

- **Two numeric contracts** ([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md)).
  - *Reference* (bit-exact: HiFi4, FP32 `Dst`, F32 activations) is the default for conformance and training gates.
  - *Performance* (deterministic: BF16 activations, BFP8 weights, derived fidelity up to HiFi2, packer L1 accumulation) is the inference default (`burn_tt::Numerics`; tt-models' `for_inference`). So far it is BFP8 weights only; each W1 box below adds a part.
  - Inside each contract a schedule chooses only among bit-equivalent options (ADR 0005).
  - Every performance number states its contract.
- **Every default must scale** (owner, 2026-11-03):
  - **A default holds a weight's bytes once:** no second copy, relaid twin or per-consumer layout beside the stored one.
  - **Extra GDDR a default takes is bounded,** by a constant or by what already scales with the workload (activations, KV cache, traces).
  - **A decode optimization is judged against the largest model in scope** (Qwen3.5-4B in F32, a model that fills one card, a model split across both). The parity 8B model joins this list with W5.
  - **A gain that needs spare GDDR stays opt-in,** documented with its GDDR cost.
- **The big-bet rule** ([tt-metal-parity.md](tt-metal-parity.md) §7):
  - A performance item states its contract and its predicted end-to-end gain on the parity workload before it is built.
  - Under 3% of the step goes to the backlog unless it unblocks a W item.
  - A change that slows a default by more than 0.5% does not land as the default.
- **Validate on card 0** (both cards only for multi-card work). Model workloads never run on ttsim (AGENTS.md).

## Track W: parity with tt-metal

In order; W1-W4 can overlap. Each item's prediction, kill criterion and gate are in
[tt-metal-parity.md](tt-metal-parity.md) §5.

### W0. Same-card parity scoreboard
- [x] Record tt-metal's numbers on card 1 beside ours: microbenches, decode-shape and prefill-shape products, SmolLM2-1.7B through `tt_transformers` at batch 1 and 32 (2026-11-09; [parity table](../learnings/performance-scoreboard.md#parity-with-tt-metal-same-card), [tt-metal-parity.md](tt-metal-parity.md) §2.3). Re-run when a W item lands.
- [ ] `cargo xtask parity` (dev-only): runs both sides on one fenced card (`TT_VISIBLE_DEVICES`), emits the table. Folds in F11's standing check (tt-metal's own DRAM-read binary on the card).
- [ ] F12: does a reader of ours leak NoC VC state? tt-metal saw ~20% DRAM read loss after a DRAM-sharded reader.

### W1. The performance contract
**Bounded 2026-11-09** ([log](../learnings/performance-log.md#w1-bounded-the-performance-contract-on-this-stack-before-any-plumbing-2026-11-09-cards-0-and-1); achievements):
- BFP8 weights alone take the 1.7B's step 9.83 -> 7.51 ms, so the 8.0 ms kill (on the predicted step) does not fire.
- Fidelity moves nothing at `m` = 1.
- A BF16 `A` was slower until a packed tile ran whole in `SrcB` (prefill) and a BF16 row was packed (decode), both 2026-11-10.

BFP8 weights are the inference default since 2026-11-10, behind the contract switch and the model gate `step269` (achievements). The same day (achievements):
- a packed tile whole in `SrcB`: a BF16 `A`'s prefill products 1.13-1.32x the FP32 `A`'s;
- the one-row path for a BF16 `A`: its decode products at the FP32 `A`'s step (BFP8 `B`, HiFi2: 10.74 -> 6.99 ms of products, FP32 `A` 7.00).

A BF16 `A` is now no slower than an FP32 one at any `m`, so native BF16 arithmetic (below) is what turns it into a gain on a model. Packer L1 accumulation first needs the owner's decision.
- [ ] **Packer L1 accumulation: below the 3% rule now; kept open (owner, 2026-11-12): judge it again at `m` = 32 (W3) or on the W5 model.** Bounded again 2026-11-26 at the kernel's own ceiling (review K1): at a deep `kq` the reload it removes is ~7%, under its read-modify-write cost unless that is within ~1.35x a plain pack; the owner's call stands.
  - Ceiling with a packed `A` whole in `SrcB` (2026-11-10): at most 2.5% of a product, none on the 1.7B's 512-row chunk (`matmul::probe_skip_reload`; [log](../learnings/performance-log.md#w1-a-packed-tile-whole-in-srcb-a-bf16-a-past-the-fp32-as-rate-2026-11-10-card-0)). It was up to 24% only while a packed `A` took faces.
  - Needs a ttsim check of `Pack_L1_Acc` (else an isolated silicon gate and a divergence entry), the partial format stated, and a spec model.
  - Delete `probe_skip_reload` when it lands or is killed.
- [x] **Native BF16 arithmetic,** through the 1.7B (done 2026-11-11). Bounded 2026-11-11 ([log](../learnings/performance-log.md#w1-native-bf16-arithmetic-bounded-before-building-2026-11-11-card-0)): bit for bit today's widen-compute-narrow composition, so no op branches on the contract. Predicted a 256-token prefill ~1.08x (chunk products 1.19-1.24x), decode ~0 at short context and at most ~5% at 2K. Phases: BF16 slots in GDDR (done 2026-11-11, `TensorRef::slot`); SFPU ops with BF16 operands and results (done 2026-11-11, `sfpu::kernel::Formats`: unary, scalar, binary, column and block broadcasts, ternary and comparisons; a row broadcast and kinds taking `Bool`/`I32` still widen); products with a BF16 result (done 2026-11-11, `Session::matmul_dram_as`: quantize on the last K chunk, every schedule but K blocks; its cost 6-9% of a short-K chunk product, not killed) and a BF16 packed twin (done); burn-tt routing without `cast_native` (done 2026-11-11: 21 element-wise ops native, a BF16 product's result BF16, a logical BF16 weight stored BFP; tt-mnist BF16 5.32 -> 5.04 ms a step); the 1.7B on a BF16 residual stream (tried 2026-11-11 and deleted: slower, [failed-approaches](../learnings/failed-approaches.md)), then **BF16 activations into the products, the performance default** (2026-11-11: a norm's output and `silu(gate) * up` rounded once where made, `burn_tt::rms_norm_as`/`silu_mul_as`/`matmul_as`, the residual and the arithmetic F32; decode unchanged, prefill 1.06-1.09x, `step269` the same 228 of 232: [log](../learnings/performance-log.md#w1-bf16-activations-into-the-products-the-performance-default-2026-11-11-cards-0-and-1)). A BF16 KV cache (half the cache's bytes at long context) was a separate lever, bounded and built 2026-11-12 (below).
  - BF16 edges unpacked to `Src`, packed to BF16 slots (2 KiB);
  - a one-row BF16 result writes its packed twin in BF16 (`Session::set_packed_twins` writes F32 twins only, so a BF16 `A` is packed again at every product today);
  - `float_matmul` and the element-wise wrappers accept BF16 without `cast_native`;
  - BF16 tensors in BF16 GDDR slots.
- [x] **A BF16 KV cache, and attention reading it without widening** (done 2026-11-12, the performance contract's cache; [log](../learnings/performance-log.md#w1-a-bf16-kv-cache-the-performance-contracts-default-2026-11-12-cards-0-and-1)). The 1.7B at 2K 19.44 -> 18.89 ms (-2.8%), at 8K 43.44 -> 38.67 (-11.0%); short context 7.70 -> 7.84 (+1.9%); half the cache's GDDR; `attention_rows` 960 -> 1,344 positions at head_dim 64; `step269` 228 of 232. `TT_KV_CACHE=f32` / `WeightOptions::f32_kv_cache` keeps the F32 cache. The approved plan's kill (2K not improving *and* short context over +0.5%) did not fire.
  - Backlog (below the 3% rule): the short-context +1.9% is the values' cast, one op a layer. A fused `qkv` whose value columns come out BF16 would remove it; so would RoPE for a partial rotary (Qwen3.5's keys still cast).
- [ ] **A BFP8 KV cache as a named option** (F8).
- [ ] **The contract switch's reach.** `burn_tt::Numerics` landed (2026-11-10): attachment, thread scope, frozen into traces. Still open:
  - ops that branch on it, as BF16 activations, fidelity and packer L1 accumulation land;
  - `with_numerics` cannot reach `Fusion<TtBackend>`'s ops (another thread), as `with_matmul_mode` cannot. Traces record it, and no op branches yet; fix before the first op does.
- [ ] **Per-op specification models** at the stated fidelity (step158's group adder per phase).
- [ ] **The model gate for Qwen3.5-4B** (the 1.7B's is `step269_performance_contract`): a prompt set from `qwen35_reference.py`, the same metrics and margin.
- [ ] **The model gate's thresholds as each W1 box lands:** BFP8's top-1 clears its floor by one position (228 of 232). A box that trips it is reviewed with the owner, never loosened silently.
- [ ] **The BFP4 `gate|up` option** misses tt-metal's floors on the 1.7B (top-1 86.6%, PCC 0.93); it is recorded only. Judge it again on the W5 model.

### W2. Prefill: sharded activations and 2-D operand multicast
- [ ] **Operand reuse: a prefill chunk's per-row traffic** ([operand-reuse.md](operand-reuse.md), spec 2026-12-19, host
  only until approved). A chunk costs ~114 ms + 1.68 ms a prompt row (Inkling, estimate): 750 MB of traffic a row,
  4.6x M2's budget at any chunk size. R0 first: Inkling's full-attention layers are composed above 32 key blocks
  (0.52 ms a row, ~4.2 s at 8k, estimate). R0 is merged and measured: 8k in 42.34 s against 50.06 (-15.4%, 2026-12-19).
  The card runs 2.4x over the estimate, so R1-R4 leave 12-15 s at 2,048 rows unless that gap closes (§4.4). The gap is explained (§4.5):
  ~23.5 us an op and 0.19 us for every read inside an entry, so about a quarter of a row's time is units reading face rows
  one by one. R6 (BF16 `A`, HiFi2) is parked: three quarters of a page is its reads, not its arithmetic (`step382`).
- [x] **What one read costs the mover** (2026-12-20): killed for face rows. 120 units reading 64 bytes at a time get ~45 GB/s with a bare loop
  as with `SELECT_ROWS`, so a cheaper read in the mover saves nothing ([log](../learnings/performance-log.md#what-one-read-costs-the-mover-and-what-120-units-can-read-a-cheaper-face-row-read-killed-2026-12-20-card-0)). Reading
  rows whole is what is left (row layout, next item).
- [ ] **Row layout for row-routed activations** ([row-layout.md](row-layout.md), spec 2026-12-19, awaiting the
  owner's approval; no card time until approved). Movement-only ops are 37% of Inkling's 128-row chunk and 49% of
  Qwen4's, read as 64 B face rows at ~30 GB/s. Row-indexed steps (MoE dispatch and combine, band bias) cost 0.73-0.91 ms
  a token, more than M2's whole budget. Phase 0 (tiles from rows on the core) goes first.
  - [x] Phase 1's dense copy built on the core (2026-12-22, `step368_dense_select` on card 0): each source tile read
    once and untilized on the unit, rows written in pieces of up to 2 KB; Qwen4 4L chunk replay -1.66% on the card
    clock, the dispatch's copy 0.548 -> 0.081 ms a layer-chunk, the same table.
  - [x] Phase 2 stages 1-2, the MoE combine from a `down` written as dense rows (2026-12-22, `step361_rows_combine`
    on card 0; Qwen4 4L chunk replay -1.99% on the card clock, the combine 2.51 -> 1.47 ms a layer-chunk, `down` +0.33 ms).
  - [x] Stage 3: the combine as one op (tileize into `Dst`, SFPU sum in pick order, face-order pack; 2026-12-22,
    `Session::combine_dense`, `step413_combine_dense` on card 0; Qwen4 4L chunk replay -2.60% on the card clock, the
    combine 1.47 -> 0.48 ms a layer-chunk, bit for bit).
  - [-] `down`'s rows written as whole 4 KB slot rows: killed 2026-12-22 (-0.50% of the chunk, under the 1% line;
    failed-approaches).
  - [ ] The MoE dispatch without its `x` select (Phase 1's full form): the grouped product reads each page's `A` rows
    by index and tileizes them on the core (Qwen4 4L: the select is 3.81 ms of a 144.6 ms chunk).
- [x] **Expand once** (2026-12-22): a row gather (every materialized `expand`) read 64 face rows an output tile whatever
  its rows. Now a tile whose rows are one aligned source tile is one read, and a tile its batch already staged is not
  read (`tensor::gather_rows`; gate `step416_expand_once`). Card 0, Qwen4 four layers, 1,024-row chunks: 8k prefill
  -4.69%, tokens identical, decode flat ([log](../learnings/performance-log.md#qwen4-35b-a3b-a-row-gather-reads-a-whole-source-tile-at-once-and-a-staged-tile-not-again-expand-once-four-layers-kept-2026-12-22-card-0)).
  - [ ] Tiles built from a few repeated rows (a row repeated down a tile): the mover's pattern records.
- [x] **R1-general: consumers read views where they lie** (2026-12-22). Stage 1a: the grouped RMSNorm reads heads as
  blocks of their parent (q / k norms, the DeltaNet gated norm; `burn_tt::rms_norm_heads`, gate `step422`). Card 1, Qwen4
  four layers, 1,024-row chunks: chunk replay -2.25% (-3.24 ms), ~-32 ms at 40 layers ([log](../learnings/performance-log.md#qwen4-35b-a3b-rmsnorms-reading-their-heads-where-they-lie-r1-general-stage-1a-four-layers-kept-2026-12-22-card-1)).
  Killed: the WY op reading `Kd` transposed (step 1b, a mover transpose serializes its chain) and grouped heads read in
  place (stage 2, a lost fusion and moved repacks); stage 3 (two-sided broadcasts) not built, stage 4 nothing left.
  On `Tt` since 2026-12-23 (it had taken `TtBackend` only): chunk replay -2.5% there ([log](../learnings/performance-log.md#qwen4-35b-a3b-on-tt-heads-normed-where-they-lie-there-too-four-layers-kept-2026-12-23-card-1)).
  - [ ] Per-layer constants (masks, position grids) computed once a chunk: reuse at capture, sized first.
- [ ] **More of a chunk's tensors in L1** ([planned-l1-residency.md](../completed-plans/planned-l1-residency.md), "The put-back").
  - [x] The put-back: tensors left out for room go back where they fit (2026-12-20, card 0: Qwen4's four-layer 8k prefill -1.17%, decode -0.28%).
  - [ ] Inkling's six-layer chunk at 512 rows timed with it (Inkling's card work is on hold).
  - [ ] A limit an op instead of one for the trace, for tensors written and read on the same unit only. Estimated 7.8 GB of
    29.6 kept on that chunk, against 5.7. Needs a gate that a peer's write after a pruned barrier cannot land on one.
- [ ] **A probe.** `[2048,2048]@[2048,16384]` and `[2048,8192]@[8192,2048]` on a grid rectangle (8x8, 8x12, 10x12), BF16-HiFi2 and BF16 x BFP8 LoFi:
  - `A` multicast along rows and `B` down columns from one sender per strip (`WRITE_L1_MCAST`, credit-gated);
  - uniform blocks, a unit running one job fewer where they do not divide the grid;
  - compare against the reads-free ceiling, re-measured 2026-11-13: 118-186 TFLOPS on 104-120 units, against 41-77 today (`1794535991`; [log](../learnings/performance-log.md#w2-bounded-the-kernels-ceiling-at-the-performance-contract-before-multicast-2026-11-13-card-0)).

  Predicted >= 85% of the ceiling (the headline shape 70.5 -> >= 112). Kill below 60 TFLOPS with operands delivered (does not fire on the ceiling), or if reads drop and the product does not beat today's 120-unit rate.

  **Built and measured 2026-11-13** (opt-in `TT_OPERAND_REUSE=mcast`, `TileChoice::Rect`, `step274`; [log](../learnings/performance-log.md#w2-the-2-d-operand-multicast-probe-2026-11-13-card-0)): bit for bit, reads ~10x fewer, but 61.8-67.5 TFLOPS on 10x12 against today's 70.5-76.9 (54% of the ceiling); with `A`'s traffic removed, 90-96. Splitting `A`'s reads over two senders (by chunk parity, by row halves) lost and was deleted; neither `A`'s channels nor the mover's entry cost is the bound.

  **Metered from the senders' side 2026-11-13** (the pipeline detail tells senders, NC's entry log `dm::nc_log`, `step275`; [log](../learnings/performance-log.md#w2-a-sender-side-meter-and-what-holds-the-multicast-product-back-2026-11-13-card-0)): the `A` senders' reads are **not** the bound (skipped with the multicasts still sent: 62.7 / 68.8). A sender's NC sends strip `c + 1` only after its own T2 pushed chunk `c` (output wait 688 of 1,271 us on the slowest sender), and a strip's sending (~11 us) costs about a kernel batch, so the two add and the grid moves at their sum.
  - [x] **Send-ahead tried and reverted 2026-11-13** ([log](../learnings/performance-log.md#w2-sending-ahead-moves-the-wait-to-the-senders-b-2026-11-13-card-0)): NC sending strip `c + 1` before chunk `c`'s output wait lost (60.6 / 63.9 against 61.9 / 67.7); the meter shows NC's output wait was a symptom: it became a wait for its own B (transfer wait 699 us), whose timeline was unchanged (gather 487, wait for the other operand's strips 569). B gathering chunk `c + 1` before waiting for chunk `c`'s strips lost more (53.1 / 56.2): the slot-reuse guard (chunk `c - 1` packed) then holds chunk `c`'s push.
  - The sender's B list is the critical path: per chunk it reads its own strip (~10 us for 59 KB) and then waits ~12 us for the other operand's strip, in series.
  - [x] **(1) Why a sender's strip read is slow** (2026-11-13, [log](../learnings/performance-log.md#w2-what-a-senders-read-costs-and-what-it-is-worth-2026-11-13-card-0)): B's cost an entry. A `GATHER`'s 2,112-byte tile reads are each decoded and checked (~330 ns). It is not GDDR, the in-flight cap or `fast-reads`, which does not reach a `GATHER`. It is worth little alone (every sender's reads skipped: 64.1 / 71.1) and much with NC sending ahead (81.2 against 59.3 at `[2048,8192]`).
  - [x] **A cheaper gather, then the send-ahead again** (2026-11-14, [log](../learnings/performance-log.md#w2-a-cheaper-gather-the-send-ahead-kept-and-bs-code-placement-2026-11-14-card-0)): a gather's tile read 386 -> 260 cycles (`dm::ReadPlan`, `record::Sink`; 374 -> 241 `fast-reads`); the send-ahead kept: **65.2 / 70.1 TFLOPS** (from 61.9 / 67.7; `B` alone 90.4 -> 85.0). Found: B's code placement moves products by up to 20% (the plain product's no-gathers HiFi2 132.4 vs 113.1, LoFi 76.5 vs 92.6, with nothing it runs changed).
  - [x] **B's per-chunk code placed on purpose: tried and reverted** (2026-11-14, [log](../learnings/performance-log.md#the-movers-per-chunk-code-placement-tried-and-reverted-what-moved-the-plain-product-2026-11-14-card-0)): its premise, "placement moves a product 20%", was the measured block choice differing between processes; the placement gave the 1.7B decode step 1.5-2.1% for ~3.1 KiB of B's image and ~2 KiB of NC's, not worth the room. Kept: the cache's geometry (2-way, 16-byte lines, 128 sets) and its probe, and `TT_FIRMWARE_OVERRIDE` for A/B of firmware images.
  - [x] **The measured block choice made stable** (2026-11-14, [log](../learnings/performance-log.md#w2-a-stable-measured-block-choice-2026-11-14-card-0)): the noise was path dependence. The climb from the fastest listed candidate missed H1's `[8,4,9]` basin, which only the second-fastest reaches. Now three climbs run, one from each of the three fastest, and candidates within 3% are timed twice more, with the median deciding. H1 LoFi chooses `[8,4,9]` in 5 of 5 processes (92.0-92.6 TFLOPS); HiFi2 is a 1% tie (68.8-69.5). The 1.7B's decode and prefill are unchanged (ABBA). The first capture costs ~65 s more on the 1.7B (W8's box).
  - [x] **Block gathers read a weight a column a request** (2026-11-14, [log](../learnings/performance-log.md#w2-block-gathers-read-a-weight-a-column-a-request-2026-11-14-card-0)): `B` needed no new layout. Weights are already stored by column, and block products now take them into L1 by column (`REF_L1_BY_COLUMN`, `BSpan`), with the block kernels stepping `B` so. A by-column `B` costs ~86 cycles a tile against ~248 a tile at a time. H1 default 69.3 / 92.0 -> **70.7 / 98.7** TFLOPS, multicast 74.2 / 89.1 -> **79.3 / 95.3** (HiFi2 multicast now above the default). The 1.7B's prefill +7-13%, decode unchanged.
  - [x] **`A`'s reads inline beside a `B` read by column** (2026-11-15, chosen over (2) below; [log](../learnings/performance-log.md#w2-as-reads-inline-beside-a-weight-read-by-column-2026-11-15-card-0)): a gather with a `B` span keeps `A`'s tiles in the inline loop, the span checked first and read after them. Strip 197.7 -> 191.3 cycles a tile; H1 default 70.4 / 98.5 -> 70.2 / 99.2, multicast 78.9 / 94.8 -> 79.7 / 96.2 TFLOPS; the 1.7B unchanged. Predicted ~2% of a product, measured 0-1.5%: kept as a default with no regression.
  - [x] **`A` laid by row, read a row a request** ([a-by-row.md](../completed-plans/a-by-row.md); 2026-11-19, [log](../learnings/performance-log.md#w2-a-laid-by-row-killed-the-cards-products-no-faster-its-elementwise-ops-slower-2026-11-19-card-0)): **killed at P4.** The 1.7B's prefill +4.8% at 256 tokens and +3.4-6.4% at 512-2,000, ViT-Tiny +62%, ResNet-18 +43% (ABBA). On the card the products' requests fell 2.6x and they ran +2%: `A`'s requests did not bind them in the model, and elementwise ops on tensors laid by row lost 25-27% (a row's tiles on one channel). Deleted ([failed-approaches](../learnings/failed-approaches.md)).
  - [ ] **(2): B gathers chunk `c + 1` before waiting for chunk `c`'s strips**, guarded by chunk `c - 1` *consumed* (T0) rather than packed (T2): needs the batch's output footprint proved disjoint from the next gather's (the slot-reuse `RELEASED` in `streaming_segments` waits for packing because a half also holds its batch's outputs), the frees kept after the wait, and a reserve that counts the reserved batch (the interleaving model caught both; [failed-approaches](../learnings/failed-approaches.md)). **Bounded 2026-11-14** ([log](../learnings/performance-log.md#w2-block-gathers-read-a-weight-a-column-a-request-2026-11-14-card-0)): at most +7.9% / +6.2% (the "every sender's reads skipped" row against 79.3 / 95.3). The consumed-to-packed tail is unmeasured: the meter's `kernel` spans T0's pop and T2's push, and the reorder makes T0 wait for `gather(c + 1)` after consuming `c - 1`. Before building it, stamp T0's pop in the pipeline detail; and weigh it against cheaper sender reads (the box above), which approach the same ceiling without the hazard.

    **Deferred 2026-11-15 (owner): the cheaper sender reads go first** (the box above). What building it takes, in order, when it is taken up again:
    1. **Measure the tail first:** stamp T0's input pop beside T2's push in the pipeline detail (`TT_PROFILE_DETAIL=pipeline`), so the consumed-to-packed tail a batch is a number. Predict the gain as that tail times the batches on the slowest sender, against the "every sender's reads skipped" ceiling (+7.9% / +6.2% on 2026-11-14). Build only if the prediction clears 3%.
    2. **The interleaving model before any code** (`multicast.rs` tests): `RELEASED { Written, Packed, Consumed }` and `KERNEL_WAIT`, the kernel actor split into consume (T0's pop) and pack (T2's push), output slots in the half. It must catch the order that lost on 2026-11-13 (53.1 / 56.2) and the two hazards in failed-approaches before it passes the new order (48+ seeds a case).
    3. **`Release::Consumed`** (word 3; firmware `released()` reads `dataflow::INPUT + 4`, which T0 already advances), with a ttsim gate and a negative control that waits on the wrong counter.
    4. **`streaming_segments` emits it only where `l1_footprint` / `footprints_meet` prove the next gather disjoint from the half's output slots**, else `Packed`; the multicast `B` list gathers `c + 1` before `WAIT_CREDIT ready(c)`, the reader's frees still after that wait, the input reserve counting the reserved batch.
    5. **Kill:** under 3% over the then-current multicast product, or any default slower by more than 0.5%.
- [ ] **Short-chunk products** (found 2026-11-16, [log](../learnings/performance-log.md#the-17bs-prefill-by-op-class-at-todays-contract-2026-11-16-card-0)): at 128-256 tokens a layer's products run on 32-74 of 120 units and re-read `A` 23-59x (2.9 GB of `A` a 128-token chunk for 87 MB of activations), 607 us a layer against the weights' 139 at 512 GB/s. `A` held once (row multicast or L1-resident) and the blocks spread over the grid (split `K`, narrower column blocks). Bound: up to -11 ms of a 128-token chunk (25.9 ms on the card since the KV cache's chunk write went as whole tiles, 2026-11-17, [log](../learnings/performance-log.md#w2-the-kv-caches-chunk-write-as-whole-tiles-2026-11-17-card-0)). Planned measurement-first (a probe bounds occupancy against `A`'s reads against the candidate set before any build): earlier attempts to spread the work lost.
  **P0 done 2026-11-17** ([log](../learnings/performance-log.md#w2-short-chunk-products-mapped-before-building-spreading-refuted-as-cost-the-lever-2026-11-17-card-0), probe `prefill_map`): spreading over the grid loses with and without `A` (not built); `A`'s reads on today's blocks bound -5.8 / -6.0 ms a 128 / 256-token chunk; the slope that chooses blocks is 12-26% under a product's span in a chunk. Next, both probes before code:
  - [x] **Why the model's capture runs `gate|up` on a slower block** (2026-11-17, [log](../learnings/performance-log.md#w2-short-chunk-follow-ups-gateups-choice-as-request-bound-and-512--1024-token-chunks-2026-11-17-card-0)): at 256 rows the candidate list missed `[4,8,9]` pulled (added to `SHORT_MEASURED_BLOCKS`: the 256-token prefill 1.036x, ViT-Tiny within 0.25%, ResNet-18 untouched); at 128 rows the program cache's fragmentation refuses `[4,8,12]` (next box).
  - [x] **A capture's programs packed, not first fit, in the program cache** (2026-11-19, [log](../learnings/performance-log.md#w2-a-captures-programs-in-the-program-cache-the-capture-clear-kept-packing-killed-2026-11-19-card-0)): killed. `Packed` lost live (+11.9% at 128 tokens), BestFit and TopDown trade one prompt for another; deleted with the offline replay, which was faithful only under the recording's own policy ([failed-approaches](../learnings/failed-approaches.md)). Found and kept on the way: **a capture begins in a cache cleared of what no trace holds** (`Session::begin_capture`): the bench's second build no longer inherits the first's scattered addresses (an intermittent refusal, `1795037344`), and the 128-token prefill 27.71 -> **26.49 ms** (ABBA; 1.85 -> 0.99 MB of programs restored a generation).
  - [ ] **The programs a generation restores** (found 2026-11-19, same log): a replay pays ~1.25 ms a MB of programs put back (~0.8 GB/s), and a 1.7B generation restores 0.8-2.4 MB depending on which traces' programs overlap: 1-3 ms of a 26-44 ms prefill. Meter first: split host writes from B-mover copies (`probe_restored_bytes` gives both), and the rate of each; then bound keeping every trace a generation replays resident (or restoring ahead of the replay that needs it).
  - [x] **`A`'s per-request cost bounded with `mover_gather_rate`** (2026-11-17, [log](../learnings/performance-log.md#w2-short-chunk-follow-ups-gateups-choice-as-request-bound-and-512--1024-token-chunks-2026-11-17-card-0)): 304 cycles a tile interleaved against ~92 read a row a request: ~100-150 us a layer, 2.5-3.6 ms of a 128-token chunk (10-14%). The build is the backlog box "`A` laid by row" (every activation writer): the owner's call.
  - [x] **An intermittent wedge during a build's measurement** (`1794944223`; again `1795027078` at 256 rows; named `1795029493`, 2026-11-18): not a block that hangs. A linked candidate (`A` pulled: `down` at 1,024 rows, `[5, 8, 9]`) was refused by one unit's program cache after its partners' lists were queued; they waited for it until the run timed out, a tile was found wedged in `Src`, and the recovery's reset made every trace stale. Unnamed twice because `measure_product`'s sizing run dropped every error. Fixed: a linked op's programs are placed on every unit before any list is queued (`Session::place_linked`), and a candidate that fails on the card is named and ends the measurement. ttsim gate `step244::a_shared_product_refused_on_one_unit_queues_nothing` (watched failing without the fix: 4 recoveries, a tile wedged).
  - [x] **The same wedge at 256-row Qwen4, by eviction** (2026-12-19): `place_linked` only pinned a linked op's programs, which later placements and drains evicted; reserved now until the op is queued ([operating notes](../learnings/silicon-operating-notes.md#a-linked-ops-programs-stay-reserved-until-every-units-lists-are-queued-2026-12-19-cards-0-and-1), `step353_linked_reservation`).
  - [x] **Prefill buckets of 512 and 1,024** (2026-11-19, [log](../learnings/performance-log.md#w2-default-prefill-chunks-for-a-caches-length-2026-11-19-card-0)): `Shapes::for_cache(max_len)`, the benches' default: `64,128,256` under 2,048 positions, then powers of two to 1,024 under the scores' cap (`score_cap`, step224's) and half the cache. At 2,048 positions 512 / 1,024 / 2,000-token prompts -9.0 / -11.5 / -14.1% (ABBA), short ones within noise. Under 2,048 a chunk past 256 costs a 256-token prompt ~1% (more programs restored): over the kill line, so those caches keep 256 and give up 11-13% at 496-1,000 tokens until the restores' box above lets them have both. The 1,024-row wedge did not recur (9 builds).
  - [ ] **Choose blocks by their span behind a barrier, not the slope?** The slope never pays a barrier, because pruning merges the timed copies. Bound it before changing the measurement (the ViT-Tiny lesson, F4b.2: the slope replaced single-product timing for a reason).
- [ ] **Multicast products as an L2 channel transform** in the dataflow compiler (the old prefill P5 / G7, "each operand out of GDDR about once"; [prefill-operand-reuse.md](prefill-operand-reuse.md)).
- [ ] **Activations L1-sharded between consecutive ops** where a capture proves the layout: an L2 pass over the op graph.
- [ ] **A GEMM TFLOPS gate** at BF16-HiFi2 and BFP8-LoFi beside tt-metal's on the same card (F9: fidelity against structure).
- [ ] **Known gaps to fold in:**
  - `[2048,8192]@[8192,2048]` is 1.7x slower through Burn than through the session (14.0-14.2 against 18.5 TFLOPS; never closed);
  - Qwen3.5's grouped attention re-reads `A` 2-32 times (`batched_attention_questions`, unmeasured on the card);
  - F5's partials reload stops the math role on a continuing chunk (`UnpackToDst` beside `MVMUL` is wrong on silicon);
  - the long prompt's passes: the mask read once a head; 64 jobs at chunks of 64.

### W3. Batched decode
The plan is [batched-decode.md](batched-decode.md) (promoted 2026-11-19): its decision rules, prediction and phases. P0 done 2026-11-19 (achievements): the products are 9.34 ms a step at 32 rows against 6.93 at one, at any fidelity, so the contract keeps HiFi4; the batch-32 step is predicted at ~11-13 ms against the 15.4 ms kill.
- [x] **P1, the kill:** the batch-32 step against 2x batch 1 (15.4 ms) once the ops that fall back at `m` > 1 take `B` rows. First measurement 46.9 ms (2026-11-19); with RoPE and the greedy pick taking `B` rows, **24.0 ms, 1,332 tokens/s, ahead of tt-metal's 1,289** at short context (2026-11-20, achievements). What is left, by the profile:
  - ~~the products re-reading `A`~~: pulled from holders where measured to gain, **22.5 ms, 1,421 tokens/s**
    (2026-11-21, achievements; `down` stays unshared, and the products are 12.4 ms against ~10.5 with `A` free);
  - ~~attention's repacks of `q` and of the context~~ (1.84 ms): each head's rows read and written where they lie
    (`attention::Placement`), **20.9 ms, 1,530 tokens/s** (2026-11-21, achievements);
  - ~~RMSNorm's statistic in groups of rows~~: lost, 52 us against 29 (failed-approaches);
  - **verdict (2026-11-21): rule 1 met**, 20.9 ms against 15.4 (reproduced). What scales per sequence is attention (4.8 ms against
    0.64 at batch 1); the products are 11.0 against P0's 9.34. Next is the owner's call: attention's per-sequence
    items (the rule's sequel), or P2-P5 as a throughput path that already beats tt-metal at short context.
  - ~~attention's items one a job~~: a job of `G` heads, each kernel over all their tiles, every unit
    `ceil(heads / units)` heads or one fewer; **18.96 / 23.26 / 28.96 ms** at 32 / 128 / 256-token prompts (20.91 /
    24.84 / 34.02 before), 1,687 tokens/s, 0.86x tt-metal at 256; batch 8 +2.0% at 256-token prompts (2026-11-24,
    achievements);
  - [ ] **the deal measured in the capture:** which units hold the larger jobs moves attention ~5%, unexplained
    ([batched-decode.md](batched-decode.md), P1);
  - ~~A2, the next job's keys and values read ahead~~: killed at its bound, not built (2026-11-24,
    failed-approaches): the reads alone are within 26 us of the whole op at Step(512) (456 of 482 us, 0.63 ms a
    step, 2.2%). With every unit reading at once they run at ~294 GB/s, the slowest unit's 1.44x the mean's;
  - ~~attention's read rate~~ (2026-11-25): metered, the spread is the readers' service by grid row, not the
    channels; a lower cap evens the units but not the op (not built, failed-approaches); the mask read once a unit
    kept as the owner's exception, batch 32 at 256-token prompts 28.96 -> 28.47 ms (-1.7%)
    ([batched-decode.md](batched-decode.md), "P1: attention's read rate"). What is left of the spread is the deal's
    (the box above);
  - [ ] **the attended length:** a 256-token prompt replays Step(512), so at batch 32 attention reads ~1.8x the keys
    and values its sequences hold (3.2 GB a step against ~1.8 GB). Finer buckets, or a kernel that streams keys and
    values and stops at each sequence's length (Long context, below: the cap lifted, flash-decode). Its ceiling with
    A2: attention ~11.6 -> ~4-5 ms of the 29 ms step (estimated, not measured).
- [ ] **Prefill, end to end** (owner, 2026-11-21: bench prefill with decode). The bench reports end-to-end tokens/s.
  - [x] ~~the join~~ (48 copies of the batch cache and row scatters a sequence, ~80% of the time): each sequence's
    block written on the card (`SharedStateTraces::write_state_block`), BF16 copies as runs. The batch-32 prefill
    6.82 -> **0.78 s**, end to end 252 -> **976 tokens/s** at 32-token prompts (achievements).
  - [x] ~~several prompts in one chunk~~ (2026-11-23, achievements): a chunk of every prompt a replay (`[B, c]`,
    each prompt its batch-1 schedule), writing each sequence's block of the batch cache directly; attention is per
    (sequence, head), so block-diagonal with no mask of its own. Batch 32: prefill 0.78 -> **0.17 s** at 32-token
    prompts, 1.02 -> 0.41 s at 128; end to end 976 -> **1,375** and 793 -> 1,037 tokens/s (`1795460420`).
  - [ ] **256-token prompts at batch 32 still prefill one at a time:** a chunk of 32 x 256 rows does not capture (a
    unit's share of its programs past the program cache), so `BATCHED_CHUNK_ROWS` is 4,096. Next: groups of
    sequences a chunk (16 x 256), or programs that do not grow with rows (W7). Predicted from the 128-token row:
    ~1.5 -> ~0.85 s, end to end 563 -> ~680 tokens/s.
  - [ ] **The batched build takes 44 min at batch 32** (512 positions): each batched chunk key's capture times its
    products' candidates. The choices are now kept across processes ([startup-cache.md](startup-cache.md) Phase 1):
    measure the warm build.
  - [ ] then attention, measured at 4K too.
- [ ] **Gate, mixed lengths** (`step277_batched_decode`, from P2). The shared-position gate passes (2026-11-19, card 0).
- [ ] **P2-P5 after P1's verdict:** per-sequence positions, a paged pool (if measured worth it), slots, the parity table.
- [ ] **Later:** bit-exact speculative decode (H12). A draft proposes `k`, the target verifies in one `m = k` step, and greedy acceptance gives plain decode's tokens. Ceiling 2-3x tokens/s.
  - [x] **Inkling 2 Mini's DSpark draft on the host** ([inkling-dspark.md](inkling-dspark.md), 2026-12-14): `mtp.safetensors`
        pinned, `tt_models::inkling_dspark` (three dense layers over the target's visit-5/23/41/final features, a
        recurrent walk), the generic loop `tt_models::speculative`, eager rollback. Speculative greedy reproduces the
        reference's tokens; acceptance measured on burn-flex (no cards).
  - [ ] **Qwen4's multi-token prediction** ([qwen4-mtp.md](qwen4-mtp.md)): two guesses a round over the two cards, the
        model's own choices. Built and on by default: 38.1 ms a greedy token against 53.0, 48.6 against 55.1 at 128k.
  - [ ] **Inkling on the card** (Phase B of [inkling-dspark.md](inkling-dspark.md)): an 8-row verify trace that keeps every
        row's argmax and features, a convolution-state rollback, the draft traced, and an 8-row pass near a step's cost.
  - [x] **Muse Glimmer 1.5's DFlash-2 draft on the host** ([muse-glimmer-dflash2.md](muse-glimmer-dflash2.md), 2026-12-23):
        pinned, `tt_models::glimmer::dflash`, equal to the authors' code on real features, and `glimmer-acceptance`, which
        replays a transcript's rounds from one target pass. 4.5 tokens a pass at block 16 over 112 tokens: too few to
        decide on.
  - [ ] **Glimmer's acceptance over long transcripts from the cards, and the cost of a 16-row step.** The two decide
        whether its card side is built.
- [x] **Muse Glimmer 1.5 (30B dense, text)** ([muse-glimmer.md](muse-glimmer.md)): on two cards, tensor parallel, BFP8,
  served by `tt-serve` to four users of 262,144 positions each (2026-12-23). GQA attends without copying K/V, sliding
  layers keep a ring. Conversations taking turns go on from their slots. A prompt of 261,603 tokens is read in 181.5 s and
  asked about (2026-12-24); a chunk's dense products stream their weights. Open: its speed against the floors (the plan's "Next: speed"), accuracy at long context, drafting.

### W4. Sampling on the grid
The greedy pick is one op for any vocabulary since 2026-11-12: Qwen3.5-4B 54.7 -> 34.1 ms a step (achievements).
- [ ] **Native top-k / top-p over the grid,** trace-compatible (F7). The current on-card sampler is eager and ~112 ms a token.
  Top-k ids are built ([sparse-moe.md](../completed-plans/sparse-moe.md), 2026-11-26): `Session::top_k_ids`, any width (partials over
  units, levels, a choice), `k` to 16, the argmax order, trace-compatible; sampling's top-p and the draw are open.

### W5. An 8B-class model
- [ ] **Choose the model.** Llama-3.1-8B-Instruct (tt-metal publishes it; our token gets a 403) or Qwen3.5-9B, which tt-metal runs on one P150 (`models/demos/blackhole/qwen36`), is ungated, and is the family of our Qwen3.5-4B, which tt-metal's path ran unchanged on card 1. Add it to `fetch-weights` as `on_request`; load it through the generic Llama loader (ADR 0001).
- [ ] **Model coverage it needs** (F15): QKV bias, RoPE scaling, sliding window as required.
- [ ] **On the ladder** (silicon only) at batch 1 and 32, with W1's model gate; a smoke entry.

### W6. Defaults and usability
- [x] **The grid by default** (2026-11-09): `Topology::single` and burn-tt's auto-attach open every tile; an eager op runs at `work:64:4` and a captured one on every unit (`Session::set_capture_spread`); `TT_SPREAD` sets both. On card 0, MNIST eager 2.17 -> 1.55-1.81 ms a step and traced 1.31; the transformer eager 8.5 -> 9.4 (its ops are tiny), traced 3.75 ([performance-log](../learnings/performance-log.md#training-on-every-tile-traced-by-default-2026-11-09-card-0)).
- [ ] **The grid's leftovers:**
  - the tiny transformer's eager step is still 10% slower on every tile than on one (~5 us of host a unit an op): a per-op spread with a cheaper catch-up, or auto-capture;
  - per card for a mesh;
  - an autotune cache keyed by `(op, shape, dtype)`;
  - B16 placement.
- [ ] **One typed configuration** (`TtConfig`, `SessionConfig`):
  - every `TT_*` knob validated the same way (bad values are named errors: `TT_OPERAND_REUSE` panics, `units_from_env` silently defaults);
  - the 56 process-wide atomics moved into the session.
- [ ] **Delete the knobs that lost** ([failed-approaches.md](../learnings/failed-approaches.md), "Knobs to delete").
- [ ] **A model's startup for serving** ([startup-cache.md](startup-cache.md)): Qwen4-35B-A3B on two cards loads in
  ~400 s and built its traces in ~460 s, every process. Metered by stage (`burn_tt::startup`); measured choices kept
  across processes (a four-layer build 120 -> 56 s); weights packed and experts dealt on the host, the decode parallel:
  the whole model loads in **108.7 s** and builds in **214.7 s** (385.5 s before 2026-12-08; Inkling on one card loads in
  62.8 s, from 251). The build was measured by sub-stage in [trace-build.md](trace-build.md), and four items landed
  with every trace word unchanged: both cards end a capture at once, streams are stored by the card's DMA, a plan
  pass's trace is no longer analysed or stored, and barrier analysis is linear and parallel (Qwen4's four layers 56.5
  -> 36.3 s). Fewer warm-ups was measured and killed (they change trace words). Residency plans are kept
  across processes (2026-12-24, Phase 1b): a warm start captures each trace once, not twice (Qwen4's four layers on a
  dummy card 43.9 -> 27.3 s; not yet timed on cards). Next: trace snapshots (Phase 4 (e)),
  for the warm-ups and the captures' own run that remain.
- [ ] **Auto-capture of a repeated graph** under `Fusion<TtBackend>`.
- [ ] **The eager host-build cost.** An eager product's host build is 10.8 of its 19.7 ms; eager slows after a pulled capture (+85 MB live).
- [ ] **ResNet-18's untraced forward is ~11% slower than recorded** (2026-10-27); bisect.

### W7. Code consolidation (done inside the changes that touch the code)
- [ ] Split `Session` (11.8k lines, 108 fields) into its program-cache, residency, product-planning, trace and transfer parts.
- [ ] **One matmul entry through TileOp.** Retire `matmul_on`'s host-staged path. Make `float_matmul`'s host-download fallback (`burn-tt/src/ops.rs`, the last branch) refuse by name once shown unreachable.
- [ ] **Port** rms_norm, rope, argmax and gather_rows to TileOp as W1-W4 touch them, word for word.
- [ ] **Program and trace size** (F3/F4):
  - programs that do not grow with length (unrolled per-tile programs remain);
  - a trace of 1.5 GB for the 1.7B against tt-metal's 56-70 MB for 8B;
  - sharing identical entries across units.

### W8. Training: LLM fine-tuning
- [x] **Traced training by default in `tt-mnist`** (2026-11-09; `--eager` opts out): on every tile the step fits the program cache. Traced is faster in every mode measured: MNIST 1.31 ms a step (eager 1.55-1.81), BF16 5.3 (75.6), the CNN 31 (71), the transformer 3.75 (9.4).
- [ ] **`TracedTrainingStep` for any Burn training loop** (auto-capture, W6) and trace segmentation for steps that overflow the 240 KiB program cache ([traced-execution.md](traced-execution.md) §8.1; one tile overflowed it on 2026-10-21).
- [ ] **The first traced step costs 0.5-23 s** (MNIST 3.4 s, BF16 23 s): the measured block choice (`9977ad8`) times each product's candidates at capture. Since 2026-11-14 it times more candidates: three climbs, and near ties three times, which adds ~65 s to the 1.7B bench's captures. Build time is not a target, but a fine-tuning run's first step should not dominate a short run.
  - [x] The choices kept across processes (2026-12-07, [startup-cache.md](startup-cache.md) Phase 1): block and one-row-tile choices in `blocks/<fingerprint>.tsv` under the cache root, read back at `Session::enable_dram`. Qwen4's first four layers: build 120.3 -> 55.7 s warm, the same logits' distance.
  - [x] And a product's fastest candidates across builds of the kernels (2026-12-24, [startup-cache.md](startup-cache.md) Phase 1a): another build times those alone while each takes the time it took, and searches in full otherwise. The whole Qwen4 server's trace build 449.6 -> 331.7 s, and 204.4 s with everything kept ([log](../learnings/performance-log.md#qwen4-35b-a3b-a-servers-start-cold-after-a-kernel-change-and-warm-2026-12-25-cards-0-and-1)).
  - [ ] Measure the first traced step cold and warm (MNIST, BF16, the 1.7B bench).
  - [ ] The choice is timed by the host's clock, so a loaded host can change it: take it from the card's stamps, or repeat it when the host is loaded.
- [ ] **`tt-mnist --fusion` panics** in burn-fusion (`Should have handle for tensor`, `ordering.rs:65` index out of bounds), on one tile and eager too, at `3e4cefd`; no gate runs it. Bisect, fix, and add a smoke entry.
- [ ] **A fused AdamW** with FP32 master weights and moments.
- [ ] **Fused forward and backward kernels:** RMSNorm and LayerNorm, softmax/attention, cross-entropy, SwiGLU. This covers B13b (the general SFPU chain fuser) and the reduce/norm fuser ([kernel-fusion.md](kernel-fusion.md) Phases 2 and 4). Bound B13c epilogues per model family (H10's kill was the 1.7B's only).
- [ ] **The chunked paths left in training:**
  - conv backward (weight gradient `patches^T @ G`, x gradient as a gather over taps);
  - `max_pool2d_with_indices`;
  - average pooling;
  - grouped and 3-D convolutions;
  - pooling with `C % 32 != 0`.
- [ ] **A BF16 training contract** (BF16 compute, FP32 master) with a loss-curve bound against F32 (ADR 0006).
- [ ] **LoRA adapters** on the generic Llama loader. A gate fine-tunes SmolLM2-1.7B or Qwen3-0.6B, timed beside tt-train on the same card. Data-parallel fine-tuning over two cards builds on it ([data-parallel-training.md](data-parallel-training.md) Phase 5: the adapters' 18-25 MB a step host-staged).
- [ ] **B15 leftovers:** a real `Learner` run (stateful optimizer record); one `burn-onnx` model (deferred).
- [ ] **Mixed-precision leftovers:** BFP under autodiff; half formats against a per-matmul reference.

### W9. Firmware and dispatch
- [x] **Decide the shipped read mode:** safe, or `fast-reads` + `encoded-guard`, measured on the parity workload. **Safe stays** (2026-11-27, D2 ABBA on the 1.7B at batch 1 and 32 and Qwen3.5-4B: `fast-reads` at most -1.4%, the 1.7B's batch-1 step +0.3%; [log](../learnings/performance-log.md#d2-the-shipped-read-mode-safe-against-fast-reads-against-the-guard-2026-11-27-card-0)). **`fast-reads` deleted 2026-11-28** (owner), with `encoded-guard`, `dm::encoded` and the fast-mode P4 (sealed static read records) and P5 (`fast-writes`); the safe image byte-identical before and after ([failed-approaches](../learnings/failed-approaches.md)).
- [ ] **Reclaim B's mailbox bytes the encoded reads left** (`dm::RESERVED_ENDPOINTS`, 512 bytes, and the word at `MAILBOX_BASE + 0xF0`): kept as holes on deletion so no fixed region moved.
- [ ] **Watch the `profile` B image before a large change to B** (`cargo xtask fw-size`; 1,496 bytes left on
  2026-12-19 after D1 and the bounded acknowledgement waits; a Q12 mover record may not fit, and profiling is how
  every change is measured). The largest candidate is the `profile` stamps inlined into `run_record`, behind one
  `#[inline(never)]` helper ([silicon operating notes](../learnings/silicon-operating-notes.md#riscv-bs-image-budget-2026-10-13-ttsim-and-card-0)).
- [ ] **When W2/W3 need B code past its room:** load cold op families as validated L1 code through T1's `.ttinsn` path, not another diet.
- [x] **The replay's start** (2026-11-29, [replay-start.md](replay-start.md)): metered (card 0, `1795976190`): 0.89 us a unit-start, 107 us at 120 units, 97% `CALL` stores; the sync after it 2.8 us a unit, five uncached reads a drained queue. **The sync's read landed** (one read a drained queue): MNIST training 1.31-1.34 -> 1.14-1.15 ms (-13%), DP MNIST 2.26 -> 1.74-1.80 ms, the 1.7B batch-1 decode 7.81-7.82 -> 7.54-7.58 ms (-3.2%). **The card's go killed** (issue 100 -> 10 us, but flat on one card and +15% / +26% on the DP pair; failed-approaches). Left: catch-ups in the start (Phase 1), no consumer while burn-tt syncs before every replay.
- [ ] **Host restore residue:** 2.2 / 5.5 ms a generation (~55 us a unit restore).
- [ ] **F16, the per-op control cost:** ~4.1 against tt-metal's 1.29 us traced.
- [ ] **F6:** `SFPLOADMACRO` replay for exp/recip.
- [ ] **A smaller program cache, its L1 given to buffers,** once a consumer is shown L1-bound (with on-card restores only the largest trace's programs must fit: 108 KB a unit for the 1.7B's 256-row chunk).
- [ ] **The `ttinsn_t1` experiment image** overflows T1's slot by 216 bytes: slim or retire it.
- [ ] **F10,** a DRISC prefetcher: in reserve (DRISC has no loader here).

### W10. Multi-chip (after W1-W3)

Design decisions of 2026-10-14 stand:
- a Burn device is one card;
- data-parallel training goes through a native `DistributedBackend` (B14) with a fixed-order all-reduce, bounded against one card;
- a tensor placement that can say one card, replicated or split stays in the design;
- `burn-collective` is a fallback only.

The full text is in `git show 3e4cefd:docs/plans/roadmap.md`, "Track 3".

- **Tensor parallelism lane** (branch `tp-mesh`): [tensor-parallelism.md](tensor-parallelism.md) has the contract, the prediction (the 1.7B 7.66 -> ~6.3 ms a step, bit for bit) and the kill criteria; the boxes below marked T1-T4 are its phases. T1-T3 built 2026-11-29 (E1 queue mode, vectored transfers, `tt_kernels::mesh`) and measured on silicon (an exchange 2.5-3.0 us on the E1s; 38.7 us as the mesh pays it today, being taken apart). TP is a fundamental feature (owner, 2026-11-29), Inkling first; E1 hangs found and fixed 2026-11-29 (E1 shared base firmware's NoC #0; every E1 on NoC #1 since, 40 of 40 clean); Z0 measured (the exchange 3.1 / 7.7 us at 4 / 64 KiB in queue mode). **T4 started 2026-11-29:** steps 1-2 built and ttsim-gated (column views of one-tile-row tensors, products into them, `Mesh::exchange_into` on views: a split product gathered with no join op; `step299`, `step291`), silicon twins pending; next, placement in `burn-tt` (step 3). **v2 part 2 (attention by head) built
  2026-11-29**, ttsim-gated (`step292`): `q|k|v` dealt by heads, the KV cache placed by heads (half a card),
  RoPE, `v`'s cast, the cache's writes, decode attention and a prompt chunk's composed attention on each card's
  heads, a decode layer gathering only the context; silicon (`silicon_tp_decode`) and its ABBA bench pending. **The ABBA at
  `4a316d0` (part 1): two cards ~31% slower than one** (one card ~7.63 ms, v1 ~11.32, part 1 ~10.00; kill criterion 2
  fails as they stand); **the step's meter built 2026-11-30** (T4 item 12: the compute alone, `TT_TP_EXCHANGES=none`;
  every exchange of one replay on the E1 rings, by what made it; each card's per-op profile), ttsim-gated; **its
  silicon reading (`ff4af98`): the compute did not halve** (split 9.21-9.46 ms, its compute alone 7.95-8.02, one card
  7.55): a card's half-width products ran as one product a segment on fewer units. **Item 13a built 2026-11-30**
  (one product per projection a card, ttsim-gated, silicon staged); 13b (narrow `o`/`down` on all units) and 13c
  (the Megatron layout) written up for the owner. **Item 14 (2026-11-30): the Megatron layout, the base of
  tensor parallelism (owner's decision):** row-parallel `o`/`down`, 2 cross-card sums a layer (49 exchanges a step
  against 97), bit for bit a one-card oracle (`TT_ROW_PARALLEL=halves`: two `K` halves added in F32, rounded once;
  one card's default unchanged). **Silicon at `598b418`: kept and the only layout** (8.14 ms against the columns
  layout's 8.49, -4.1%, bit for bit its oracle; one card 7.57; the halves as one card's default +13%, not
  adopted); v1 and the columns layout deleted. **Item 15 (dense partial rows) kept at `9197ea5`: 7.55 ms, two
  cards equal one card (7.56)**; 13e closed (a streamed chunk already reads 16 KiB pieces). Item 16 (a) (the
  pack dealt as its product, no barrier in a trace) and (b) (the sum fused into the residual add) kept on silicon:
  **two cards ~7.19 ms against one card's 7.55 (-4.8%)**, bit for bit the one-card halves oracle; the direct dense
  read killed. Remaining: the replicated small ops and per-op costs (shared with one card), Inkling 2 Mini (T5).
  **Merged with main 2026-11-30** (`0356146`): G2.1/G2.2's chains routed on split tensors (alike splits stay split),
  conformance 0 unexpected, the silicon gates and `step12_mnist` pass; two cards 7.27-7.33 ms against one card's
  7.61-7.63 in that window (-4.2%), bit for bit the halves oracle.
  **T5, Inkling 2 Mini on two cards, first form (2026-12-01, `tp-inkling`):** experts dealt by id, each card's routed
  `down` a `K` half, the rest replicated. BFP8 experts (which do not fit one card with traces) traced on cards 0 and 1:
  top-1 99.22% against HuggingFace (one card's BFP4: 92.19%), 90.75 ms a step against one card's BFP4 79.70 (+13.9%,
  predicted 80-95, kill 110); BFP4 on two cards bit for bit its one-card oracle on `TtBackend`. Profiled (2026-12-01): the step is
  bound by op count (~3,700 ops a card at ~21 us), not bytes; the mover's index window was built and lost its kill check
  (+1.8 ms, deleted: failed-approaches). Open: op count and per-op cost (G2, shared with one card); `Tt`'s sigmoid fusing
  by context (below).
- [ ] **F2: one Ethernet hop** with the E1 movers, 4-16 KiB, no host (T1). The go/no-go for tensor parallelism (kill: a device-driven exchange above 15 us; tt-metal's all-gather ~5 us). F13: the QSFP topology.
- [ ] **Per-card sessions on every tile, with a spread** (a `Fabric` opens one tile per chip today; T2).
- [ ] **Fast card-to-card `to_device` over Ethernet** (a host round trip today; T1's queue mode, T3).
- [ ] **Tensor placement:** one card, replicated, split (T4).
- [ ] **Per-card submission;** cross-card send/wait entries in trace streams.
- [ ] **Tensor parallelism** for models past one card (`N`-split products and all-gather; [tensor-parallelism.md](tensor-parallelism.md) T4-T5): the 1.7B's decode first, then Inkling 2 Mini by experts. Qwen3.8-27B is local, out of scope for now. The 1.7B's batch-1 decode is built (Megatron, 7.19 ms against one card's 7.55, -4.2 to -4.8% across windows, bit for bit its one-card oracle); what a model past one card still needs is listed in the plan's status ("What a model past one card still needs").
  - [ ] **Inkling 2 Mini's attention by head over the two cards** ([inkling-attention-tp.md](inkling-attention-tp.md), spec 2026-12-19): `q`/`gate_attn`/`k`/`v` dealt by head, `wo` row-parallel, the KV cache and conv states placed by heads; −0.69 GB a card a decode step (floor 8.71 -> 7.30 ms), the KV cache halved, per-head prefill work halved. After routed-only reads; closes the >32-row row-parallel item for every model.
- [ ] **Data-parallel training,** B14 `DistributedBackend`: a host all-reduce (the oracle), then the Ethernet ring. Plan, contract, predictions and gates: [data-parallel-training.md](data-parallel-training.md).
  - [x] The fixed-order all-reduce (`burn_tt::distributed`, host-staged behind a `Transport` seam; the fold on the cards) and `DistributedBackend for TtBackend` (feature `distributed`, composing with `Fusion<TtBackend>`), 2026-11-29: `burn-tt/tests/distributed.rs`, `step293_dp_all_reduce` (ttsim `bh_x2`/`bh_x4`) pass.
  - [x] `tt-mnist --data-parallel 0,1` (MLP and transformer; traced by default as two traces a card, `--eager`), `tt_mnist::dp` with the burn-flex DP oracle; `step295_dp_traced` (ttsim: traced equals eager bit for bit) passes.
  - [x] On cards 0 and 1 (owner, 2026-11-29): `step293_dp_all_reduce` 3/3 (`1795961031`) and `step295_dp_traced` 1/1 (`1795961046`) pass. `step294_dp_mnist`'s first test failed (`1795961060`) on the gate's report check, the all-reduce's uploads charged "(outside an op)"; fixed (`dp_all_reduce` is a hand-written op) with an off-card check.
  - [x] `step294_dp_mnist` 3/3 on cards 0 and 1 (`1795962490`); `tt-mnist`: MNIST 3.97 ms per 128 images (0.68x one card's throughput, predicted 1.1x: K3, metering next), the transformer 4.77 per 8 sequences (1.58x).
  - [x] **MNIST's 2.6 ms over one card's step metered** (K3 fired): the gradients move at ~2.8 GB/s down and ~4.3 up a card with both cards at once, against 5.5-8 alone (the host is contended).
  - [x] The Ethernet transport on the TP lane's `tt_kernels::mesh` (`burn_tt::mesh_pair`: gradients exchanged as their tiles, the fold on each card; `PairTrace`, one trace a card; `tt-mnist --data-parallel 0,1 --ethernet`), 2026-11-29: `step296_dp_ethernet` passes on ttsim `bh_x2` (bit for bit the host fold and the host-staged run). Predicted MNIST ~1.35-1.5x one card, the transformer ~1.7x (~1.95x with one exchange a step: bucketed over `Mesh::exchange_many` since 2026-11-29, E1 on NoC #1). Silicon after the TP lane moves E1 to NoC #1 (E1 on NoC #0 beside E0's base firmware: the leading hypothesis for the E1 hangs and lost credits).
  - [x] On cards 0 and 1 (owner, 2026-11-29, E1 on NoC #1): `step296` 4/4 (`1795967663`), `step294`'s Ethernet test passes (`1795967676`). MNIST 2.92 ms per 128 images over Ethernet (0.93x one card; host-staged 0.80x), the transformer 4.45 per 8 (1.70x).
  - [x] **The Ethernet step's miss metered** (owner, `c60e0eb`): MNIST 2.83 ms a step = a replay's issue 0.76 ms (both senders' lists reloaded over the BAR every replay, traces started card after card) + wait 1.60 (work, exchange, card 1's later start; the TP lane's ~0.5 us a KiB on the Tensix side of a traced exchange). Next, the TP lane's: lists resident in E1 (predicted MNIST ~2.1 ms, ~1.3x one card) and the Tensix-side cost. Z-#5 (parameters in place) killed: 1.7% of MNIST's step.
  - [x] After the TP list fix (owner, `f4aa420`): MNIST 2.58 ms per 128 images (**1.00x** one card), the transformer 4.20 per 8 (**1.79x**, its prediction). MNIST's remaining host share is its traces' unit starts (2 x 120 `CALL`s a step at ~1.8 us, W9's "replay's start") and the cards issued in turn; levers: one write to start a trace's units (W9; MNIST ~1.2x), both cards issued concurrently (TP; with it ~1.5x).
  - [x] Both cards issued at once (`2fa2a06`, `c5ba8ec`): MNIST 2.44 ms (~1.06x one card), the transformer 4.41 (worse than 4.20: a thread spawned per `Mesh::each_card` call). Next: a persistent card-1 thread in `Mesh` (TP), the replay-start fan-out (W9 lane).
  - [x] Card 1 on a kept worker (`98f9547`, `3215cf9`): `step296` 5/5 on silicon; MNIST 2.26 ms per 128 images (~1.14x one card), the transformer 4.25 per 8 (~1.78x). Next: W9's card-side replay start (in progress; MNIST ~2.0 ms, ~1.3x predicted).
  - [x] **W9's sync fix** merged (`26b7ee3`); at `05835e6`: `step296` 7/7 and `step294`'s Ethernet test on silicon; MNIST 1.82 ms per 128 images (**~1.23x** one card's 1.12), the transformer 4.25 per 8 (**~1.76x** one card's 3.73). Status and next steps: the plan's "Status for the owner".
  - [x] **The batch from a resident dataset** (`burn_tt::resident`, general; `tt-mnist --resident-data`, opt-in), 2026-11-29: `step300` 3/3, `step294`'s resident test on silicon; one card 1.10 -> 1.05 ms, data-parallel over Ethernet 1.77-1.82 -> 1.62 ms (~1.29x one card).
- [ ] **Pipelining** over card-to-card `to_device`; micro-batching later.
- [ ] **9.11:** a device-resident mesh with chips concurrent, and `copy_into` on the mesh.
- [ ] **Mesh training traces** (mesh inference traces work, step147).
- [ ] **Ethernet pipelining:** both 800G links reach 27 GB/s (27% of the ceiling).
- [ ] **The two-card accuracy gap** (0.9195 against 0.9196 after step 32).
- [ ] **Packed BF16 over the mesh** (widened to F32 today; T4).
- [ ] **Validate on a physical p300.**

## The external review of 2026-11-26 (owner: now, ahead of the order above)

Plan, verdicts and gates: [kernel-ceiling-and-l2-graph.md](kernel-ceiling-and-l2-graph.md). The repo's rules hold
(prediction and kill first, the 3% and 0.5% rules). Boxes marked **off-roadmap** were not open work before the review.
- [x] ~~**K0, the kernel's per-role meter**~~ (2026-11-26): at the no-gathers ceiling the kernel is bound by T0's and
  T2's instruction feed (~15 / ~11 words a K-tile pair at 5.5 / 7.7 cycles a word, unchanged by fidelity); retiring 2-4%,
  the reload 0-2%; LoFi multicast loses because the kernel outruns its senders
  ([log](../learnings/performance-log.md#review-k0-the-gemm-kernels-roles-metered-its-feed-binds-2026-11-26-card-0)).
  K2 goes first.
- [x] ~~**K1, packer L1 accumulation**~~ (H19): bounded below its line 2026-11-26, not built. A deeper `kq` with today's
  reload lifts the kernel's ceiling 111 -> 184 / 210 TFLOPS (`[4,16,4]`, bit for bit), where the reload is ~7% and an
  accumulating pack over 1.35x a plain one loses
  ([log](../learnings/performance-log.md#review-k1-bounded-a-deeper-kq-lifts-the-kernels-ceiling-the-accumulation-does-not-2026-11-26-card-0)).
  The W1 box "Packer L1 accumulation" carries this bound to the owner.
- [ ] **H23, T0's per-`B`-tile base rewrite** (off-roadmap): bounded +20-24% at the deep-`kq` ceiling; **parked
  2026-11-26 (owner)** before its bring-up: the context route can only cut the waits to one a `K` step (four contexts),
  in a spec region marked low-confidence; the `A` senders' gather first.
- [x] ~~**K2, the MOP and fused `.ttinsn` for T0 and T2**~~ (H20): killed 2026-11-26. The words were the reload's and
  the packs'; the reload skipped lifts the kernel's ceiling 1.28-1.53x, the pack under the `MOP` nothing
  ([log](../learnings/performance-log.md#review-k2-the-instruction-census-the-reload-and-the-packs-bind-not-the-feed-2026-11-26-card-0)).
- [ ] **H22, the reload's switch by configuration bank** (off-roadmap): one `SETC16` for ~7 words a pair, bit for
  bit; Blackhole's `UNPACR` bank use unsourced: ttsim and an isolated gate first.
- [ ] **K3, `retire_batch` a job, not a batch** (H21; off-roadmap): under its line at K0 (2-4%); priced again after K2.
- [x] ~~**D0, batch-1 decode re-metered at BFP8**~~ (2026-11-26): the products read 402 GB/s in their spans, read-bound
  and at their ideal deal; the step's gap is 2.7 ms of small ops and 1.67 ms of barriers, D3's and G2's
  ([log](../learnings/performance-log.md#review-d0-batch-1-decode-at-bfp8-what-binds-now-2026-11-26-card-0)).
- [x] **D1, streamed `K` and prefetch for a multi-row `A`** (W3's deferred lever, up to ~2.4 ms of the batch-32 step).
  2026-11-28: one-tile-row blocks in the measured choice, batch 32 19.01 -> 17.28 ms (-9.1%), batch 8 -10.5%, bit for
  bit ([log](../learnings/performance-log.md#d1-one-tile-row-products-in-streamed-blocks-2026-11-28-card-0)); batch 1
  +0.4% (inside 0.5%). Landed. Prefetch of a block's first `B` chunks moved to the backlog (below).
- [x] **D2, the shipped read mode** (W9), judged on the 1.7B and on Qwen3.5-4B: safe stays (2026-11-27); `fast-reads` deleted 2026-11-28 (owner), and with it the encoded-gather-records bound.
- [x] **D3, the per-op floor's control split, and edge credits at batch 32 and on Qwen3.5-4B** (W9 F16; H4's revisit).
  2026-11-27: split. The mover's control is 5% of a step over five phases, none a 3% lever (F1, F2 backlog; F3, the
  writer's drain, needs a bound); barriers are 17-21% at batch 1 and on Qwen, 7.6% at batch 32. 2026-11-28: edge
  credits at fan 8 lost (batch 32 +10%, Qwen decode +0.5%; Qwen prefill -3.3%), deleted. 2026-11-28: F3 bounded
  under 3% of every decode step (0.8-2.2% upper bound; Qwen's 16-token prefill chunk 4.7-5.3%), killed for decode
  ([log](../learnings/performance-log.md#f3-the-writers-drain-bounded-2026-11-28-card-0)). **Phase D is closed.**
- [ ] *Backlog:* prefetch of a streamed block's first `B` chunks (D1's second step). Its ceiling is what D1's bound
  left: 2.28 - 1.72 = ~0.56 ms, ~3.3% of the 17.2 ms batch-32 step, of which prefetch hides only the first chunks'
  latency. Retry when a batch-32 profile shows block-start waits over 3% of the step.
- [x] **G0, the L2 graph from the plan capture** (off-roadmap scaffolding for W2's L2 boxes; performance-neutral).
  2026-11-28: `tt_kernels::graph`, every captured op's description mandatory, checked op by op against the residency
  graph (`step283_l2_graph`, ttsim and card 0 `1795889299`: the 1.7B's 226 captures and Qwen3.5-4B's 481; all 86 capturing ttsim test files under `TT_PROBE_L2_GRAPH=1`);
  decisions keyed by op and tile op, held to the plan pass's layout hash. G1 and G2 decide over it.
- [ ] **G0b, barrier pruning checked against the declarations** (correctness;
  [plan](kernel-ceiling-and-l2-graph.md#g0b-barrier-pruning-checked-against-the-declarations-off-roadmap-correctness-performance-neutral-by-design)).
  2026-12-01, branch `barrier-declared-effects`: every fixed credit word owned (`Session` or `Agent`, unclassed does
  not compile), and each declared tensor's GDDR extents checked against its op's moves (one no move reaches keeps the
  barriers on both sides; the mesh exchange declares its tensors, `moved_by("E1")`). `step283` passes under
  `TT_PROBE_L2_GRAPH=1` on silicon, and the 1.7B decode is flat against `main` (ABBA, 7.51 against 7.53 ms). Open:
  **the L1 half** (planned captures' resident
  tensors are not checked yet; agent-moved tensors now stay in GDDR and a plan that drops one is refused,
  `residency::Reason::Agent`, 2026-12-08, [inkling-loop.md](inkling-loop.md) C1); ordering inside a joined op (Inkling).
- [ ] **G1, multicast channels and L1-sharded activations between products** (W2's L2 boxes). 2026-11-26: a strip
  in one NC entry built (the multicast +50%, products +0-1%); rows off the gap and W2's (2) bounded out; the `A`
  senders' gathers bind (+9% / +17% without them). `[7,8,7]` multicast 80.7 / 86.1 TFLOPS, the best HiFi2 H1.
- [ ] **G2, epilogues bounded a model family, a shared body and an epilogue tail** (H10's revisit; W8).
  - [x] G2.0 so far (2026-11-29, card 0, performance contract; [log](../learnings/performance-log.md#g20-small-op-families-bounded-by-the-free-op-probe-2026-11-29-card-0)):
    the generic free-op probe (`TT_PROBE_FREE_OPS`) bounds `tt_silu_mul` over 3% at batch 32 (0.71 ms) and Qwen3.5-4B's
    element-wise families at 5.07 ms (-14.5%, residency off). `float_add` alone stays under 3% at batch 32;
    `TT_ADD_RMS_NORM` deleted.
  - [x] Qwen's split: adds −3.2%, subs −2.6%, `silu_mul` −2.9% (each at the line; 3.01 of the 3.24 ms together).
  - [x] Prefill `norm_tail` (the norm's `DIV` + gamma `MUL` freed): −2.02 ms (−7.8%) at 128 tokens, −2.31 (−5.3%)
    at 256; a two-op build keeps ~half.
  - [x] Inkling 2 Mini: its element-wise labels together −18.84 ms (−22.1%), `float_tanh` alone −2.3%.
  - [ ] The planned-residency
    zero-length entry with freed ops (G1.2).
  - [x] G2.1: element-wise chains as single ops (`tt_kernels::sfpu::chain`) found by a burn-fusion graph fuser
    (`burn_tt::fusion::dag`), Inkling's chains first (predicted −2.5 to −4.5 ms), then Qwen's; `silu_mul` is already one
    op and goes with Pass A's epilogues. Built and gated on ttsim (`step285`, the unit gate `sfpu::chain`) and
    silicon; Inkling 85.10 -> 80.78 ms (−5.1%), Qwen −0.3%, the 1.7B unchanged. `step278`'s toy gate found a
    scattered capture's retry panicking at an in-place cache write; fixed (`1795997340`).
  - [x] G2.2: chains past one shape: a convolution's row sum as a link (`chain::SUM_ROWS`), a column broadcast, the
    graph outscoring a fixed pattern where it removes more. Inkling 80.79 -> 78.92 ms (−2.3%, under the 3% line,
    landed by the owner), Qwen −0.7%, the 1.7B unchanged. Killed: the fuser's lead (+9%: it changed burn-fusion's
    search); so the message gates' second halves stay unfused, and the router's division (staged) is not a link.
  - [ ] `Tt`'s bits depend on the ops around a sigmoid (found by T5, `docs/plans/tensor-parallelism.md`,
    probes `1796081890` / `1796082099`): burn-fusion hands `Tt` Burn's composed `sigmoid`, run as the native one only
    where the chain fuser sees the whole composition in one block, and the two differ in bits (`step194`). The same model
    on `Tt` then differs with what runs around it (Inkling's halves oracle: 6 of 19 rows, up to 8.7e-4). Fix: the
    composition always replaced (or the native sigmoid reached without it), gated by a stream where it straddles blocks.
    **Found 2026-12-22** (Qwen4's hyper injection weights, `BURN_FUSION_LOG=full`): an op no fuser takes (a product, a
    slice) opens a block that closes every fuser, and while another block of the stream is still open that block goes
    on taking the ops reading its result, so a composition after it runs as its eight ops. `burn_tt::sigmoid` reaches
    the native sigmoid without the composition (one custom op on `Tt`), gated by `step425_tt_native_sigmoid` in such a
    stream; Qwen4's one stranded site uses it. Left: a general fix in the stream (any model's sigmoid after such a block).

## Models: what is left beyond W5

- [ ] **Qwen3.5-4B** ([new-architectures.md](new-architectures.md)):
  - ~~The delta-rule step in fewer ops~~: one op a layer, the state in L1 across a step's or a chunk's tokens (qwen4-loop slice A, 2026-12-15: decode 29.18 -> 26.61 ms, prefill -22%, 851 -> 491 ops a step; Qwen4 two cards -13.57%). Before: ~25 non-product ops a DeltaNet layer, 776 at 16.8 ms a step; tt-metal ~10. Re-measured 2026-11-16 ([log](../learnings/performance-log.md#qwen35-4bs-prefill-and-decode-by-op-class-2026-11-16-card-0)): a step is 35.5 ms on the card, the weight products 13.2 of it at 404 GB/s and the 945 other ops 22.3.
  - Deal evenly only where the uneven deal is not already at the card's read rate: ≤ 0.2 ms; bracket under the 0.5% rule.
  - ~~The trace build: 644-1,487 s, host-bound, cause not found~~: the residency planner (767 s of a 905 s build on
    card 1); 140 s with it scaled ([residency-scaling.md](residency-scaling.md), 2026-11-26).
  - Chunked (WY) prefill: 2.24 s for 256 tokens since slice A's one op (2.87 composed); 3.7 s on 2026-11-16. Profiled 2026-11-16 (same log): a 16-token chunk is 216 ms, 58% of it the token-at-a-time recurrence's 3,457 small products and 43 ms barriers; the weight products are 24.5 ms. Bound: 2.4x at chunks of 16 with the recurrence gone, more once chunks can grow past 16.
- [ ] **Prefill attention, flash-style over several query rows** (the 2026-11-26 review's #7, deferred by the owner):
  prefill runs attention as a composition (`qk`, the fused softmax, `pv`). First a 2K / 8K prefill profile under the
  performance contract: the one that put attention at half a long chunk is from 2026-10-26. An online softmax is the
  performance contract's.
- [ ] **Gemma 4 E4B (Nemotron-3.5-Bolt) and MOSS-Image traced.**
- [ ] **Inkling 2 Mini** ([inkling-2-mini.md](inkling-2-mini.md)): a looped mixture-of-experts decoder (24 layers,
  the middle 12 three times; 128 experts, top 8). Correct on burn-flex and on the card, traced, performance contract:
  **79.7 ms a step** on one card with BFP4 experts and **85.4 ms** on two cards with BFP8 experts (T5; top-1 99.22%
  against HuggingFace), 2026-12-08 (`1796699037`; `1796742967`/`1796743800`, planned residency on the mesh, C1, from 90.6); served over two cards (`tt-serve`), 113.9 ms after
  1,024 tokens and ~16 tokens/s of prefill. History: 312 ms with every expert computed (2026-11-26), then routing,
  residency, attention as one op and the G2 fusers ([inkling-speed.md](inkling-speed.md)).
  **Next: [the improvement loop](inkling-loop.md)**: floors 8.8 / 9.7 ms (11% of each step), a coupled valley
  with greedy sub-spans; ranked cards. ~~C1, planned residency on mesh traces~~: kept, -5.65% on two cards. C2, the
  attention residual mix: to the backlog (`P S` already split; the padding refill's bound -3.34%). ~~C6, the KV write as
  one op~~: kept under the 1% line (2026-12-09): two cards **83.4 ms** (-2.31%), one card -2.47%, Qwen3.5-4B -0.43%. The vertical slice's first proof (a visit's routed gate and up as one joined op): kept, -1.67% one card, -1.79% two. ~~C4, the MoE glue as one element-wise op over column blocks~~: kept, -3.18% one card, -3.46% two. ~~E2', a small multi-row norm and its apply as one op~~: kept, -1.22% one card, -1.17% two, Qwen3.5-4B -1.77%. E3a (head splits as a spread row move): killed, -0.88%. ~~E1, every one-row result writes its packed twin~~: kept, -1.77% one card and two (73.96 / 79.06 ms with C6, the slice and C4). ~~P0, split-phase barriers (the next entry's control under the barrier's release)~~: kept, -2.73% one card, -2.64% two: **71.19 / 76.32 ms** (from 79.69 / 90.58 at the loop's start). ~~C8, the short convolution's state shifted in place (Inkling, Gated DeltaNet, Qwen4's PLE)~~: kept, -1.88% one card, -1.73% two (about 69.8 / 75.0 ms expected together). ~~C2', a ragged row gather zeroes its padding (no refill before `P S`; every gather, Qwen4's hyper-connections)~~: kept, -2.55% one card, -2.53% two Measured together **67.97 / 73.09 ms** (`1796855561` / `1796855732`; -14.7% / -19.3% from the loop's start); the full gate set passed on them (step318, step278_inkling 12/12, silicon_tp_inkling, silicon_serve, step12_mnist 8/8, Qwen4's four layers, conformance 0 unexpected). ~~C2r, the residual mixes' softmax as one op (Burn's plain short-row softmax; a router's softmax the second workload)~~: kept, -3.19% one card, -2.75% two: **65.84 / 71.01 ms**. ~~C2s, the mixes' scores reading `S` a channel's run a request (16 KiB pieces as a weight laid by column, no mover change; any `A X^T` over a one-tile-row activation)~~: bound -0.8 to -1.4 ms, kept, -1.19% one card, -1.03% two: **65.07 / 70.14 ms**. The full gate set with C2r and C2s passed (2026-12-10); together **65.11 / 70.04 ms** (`1796875628`, `1796875798`). C2t, attention's scale folded into the short softmax: stopped, bound 0.62 ms (under 1%). ~~C2u, a router's picks and their normalisation as one op (Qwen3/Qwen4's softmax routers the second workload)~~: bound -0.7 to -1.0 ms, kept, -1.54% one card, -1.14% two: **64.11 / 69.29 ms**. **The greedy loop's stop rule fired after C2u** (barrier+control 29.7% / 28.0%, no card at 1%): the vertical slice (inkling-loop.md section 4) is next, with the owner. The stall dossier (inkling-loop.md 1.7, 2026-12-10): weights free -16.2% / -19.6%, so 53.7 / 55.7 ms of the step is not the stream; host, exchanges and unit balance under 2 ms; the rest is ~3,100 ops a step at ~18 us: dispatch density (`OpDesc::join`) is the first contract. Loop 2 (co-design slices with spec sign-off, then greedy sweeps) is tracked in [inkling-codesign-loop.md](inkling-codesign-loop.md). ~~C3, a chunk's rows through the MoE together~~: kept, a 56-token prefill -12.3% on two
  cards (2,338.0 ms) and -12.0% on one, decode unchanged. **Loop 2** ([inkling-codesign-loop.md](inkling-codesign-loop.md), co-design slices): ~~slice 1, the router joined~~ (scores as one chunked op in channel spans, top-k with the pick as one, `INDEX_PICK` over many tiles): kept 2026-12-11, one card **62.5 ms** (-1.56%), two **67.9** (-1.16%), the 56-token prefill -1.77%. Phase B: card B1 (the
  pick's normalisation as one kernel) killed, -0.28%; ~~card B2, E3a retried after C4 and E2' (head splits as a row move)~~:
  kept 2026-12-11, one card **59.8 ms** (-4.28%), two **65.2** (-4.16%), the prefill -0.66%. Card B3 (a pass's message
  inputs made once) killed, -0.39%; ~~card B4, a one-query step's position bias from gathered profile rows~~: kept
  2026-12-11, one card **58.6 ms** (-2.09%), two **64.1** (-1.73%), the prefill +0.06%. ~~Slice 2, norm rows moved, not repacked (with their packed twins)~~: kept 2026-12-11, one card **58.1 ms**
  (-0.98%), two **63.5** (-1.06%), the prefill -0.77%; the moves still wait on full barriers for reused slots (row N3). Card B6 (a gate's gain half first) killed, +1.15%. Top three now: the MoE glue folded into one chain op (C4,
  ~-2.7 ms), zero blocks skipped on two cards (C7, -3 to -5 ms), long-context attention as one op (-10 to -18 ms at
  1,024). Found: the prompt chunk's planned capture refused (a plain trace, 2.8x the entries).
- [ ] **Sparse attention at long context** ([ADR 0009](../adr/0009-sparse-attention-gathers-its-chosen-keys.md),
  [how](../learnings/sparse-attention.md)):
  - [x] A decode step gathers its chosen keys (`tt_models::chosen_keys`), its cost all but level from 9,216 to 131,072
    positions.
  - [x] A prompt chunk reads its rows' chosen blocks (`burn_tt::attention_chosen` over `CacheLayout::Blocks`, 2026-12-23): four
    layers' chunk of 1,024 rows at 131,072 positions replays in 118 ms (`1798056400`), 374 before. Caches under 16,384
    positions keep the mask, which is faster there.
  - [ ] **The chunk still grows a little with the context**, 100 ms at 32,768 positions to 118 at 131,072: every row scores every
    group and chooses among them.
  - [ ] **Short traces stall at random.** Replays of traces of 1.5 to 3.5 ms take 2 to 3 ms more, often every other one, plain
    sums' as well as these ops' (card 1, `1798042740`, `step434_wide_top_k`'s probe); not seen under 1.5 ms. The cause
    is not known. A median can land on it: time short traces by their fastest replay.
- [ ] **Qwen4-35B-A3B** ([qwen4-35b-a3b.md](qwen4-35b-a3b.md), 2026-12-04): Gated DeltaNet + QSA attention,
  256-expert MoE with a shared expert, 4-stream hyper-connections and an n-gram table kept on the host SSD
  ([ADR 0007](../adr/0007-ngram-embedding-tables-stay-host-resident.md)); the FP8 checkpoint, BFP8 experts dealt by
  id over two cards. Phases 0-5 done (2026-12-05): the host model holds to `transformers` (40 layers, logits within
  1.5e-5); on card 0 the first four layers run eagerly and traced (`step305_qwen4`); all 40 layers decode on two cards
  traced at **82 ms a step**, top-1 94.5% / top-5 100% against HuggingFace (`silicon_tp_qwen4`). Open: QSA past 2,051
  tokens (phase 6: built and gated on card 0's first four layers, 2026-12-16; a capture that crowds unit 0's
  program cache is taken again spread, [qwen4-loop.md](qwen4-loop.md) 6.10; long-context baseline in 6.11: decode 60.7 / 119.4 / 194.4 ms at 1,024 / 3,968 / 8,000 tokens, prefill ~21 ms a token; the QSA pooled-key cache kept in 6.12 (decode 94.8 / 159.6 ms at 3,968 / 8,000, -16% / -15%; 16-row chunks fit the 8,192 cache, prefill -31%); the chunkwise (WY) delta rule composed of Burn ops killed in 6.13a (2026-12-17: blocks of 16 -10.8% at 8,000 tokens but under the PCC floor, blocks of 4 +17%; retry as one op with `T` in F32); next 16-row chunks by default there, a ~6 ms step level seen only with the cache, the chunkwise delta rule pending the owner, larger chunks once programs shrink), speed (phase 7: op count, ~2 ms a layer), attention split by heads on two cards.
  **Loop 2 ([qwen4-loop.md](qwen4-loop.md) section 6, 2026-12-15):** **62.7 ms a step** on two cards (the delta rule
  as one op, -13.57%; prefill -8.9%); the n-gram lookup's cold rows 4.5 -> 0.18 ms a step; the prompt's rows
  prefetched when a prefill starts (cold 56-token prefill -1.52%, 1,304 -> 1,284 ms); ~59.2 ms a step since the
  inkling-loop merge. **Next: [the improvement loop](qwen4-loop.md)** (2026-12-09): **75.9 ms a step** on two cards then (`2c1d744`:
  residency planned on mesh traces, Inkling's C6 and joined `gate` / `up`), floor 8.0 ms (10%), a coupled valley (all
  four triggers). A step is 6,336 ops in ~3,120 entries; the four-stream hyper-connection reads and writes are 37% of
  it, small and repeated 81 times, so they are the greedy loop's ground. Top cards by return: Q2 the read's `down` and
  `inject` as one product (the read's tail is `inject` on one unit; -5 to -7.5 ms), Q1 a read's `GroupedNorm` as one
  op with `1 + w` made once (-240 to -330 entries, -5.5 to -7.5 ms), Q5 the DeltaNet's q / k norms and widening (the
  widening's entries also cost `Tt` 6.2 ms, Q8: `Tt` -4 to -6 ms once gone); Q7 the delta rule as one joined op is
  the largest and riskiest (-6 to -9 ms, prefill -25 to -40%). Four layers on card 0 (10.7 ms, ~50 s a run) are the
  loop's fast proxy. Found: the free-op probe frees load-time ops and breaks Qwen4's load.
  **The key selection is one op (2026-12-20):** four layers at an 8,704 cache, decode 10.76 -> 8.92 ms a step, 8k
  prefill -4.2% ([log](../learnings/performance-log.md#qwen4-35b-a3b-the-key-groups-a-query-leaves-out-chosen-by-one-op-four-layers-kept-2026-12-20-card-0)). Open: the whole
  model's time and its agreement with transformers.
  **A step's delta rule and router go the way a chunk's do (2026-12-24):** 56.67 -> **53.08 ms** a step over two cards
  ([log](../learnings/performance-log.md#qwen4-35b-a3b-a-decode-steps-delta-rule-by-the-block-op-and-its-router-by-one-matmul-kept-2026-12-24-cards-0-and-1)). Open: the padding's fill beside the rule, 72-76 us a layer.
  **A short causal convolution is one op (2026-12-22):** the DeltaNet's and the PLE layer's convolutions
  (`tt_kernels::causal_conv`, taps shifted by unpacker 0's input counters, the window never built), bit for bit the
  composition; four layers' 8k prefill -9.9% at 1,024-row chunks ([log](../learnings/performance-log.md#qwen4-35b-a3b-a-short-causal-convolution-as-one-op-four-layers-kept-2026-12-22-card-0)).
  Open: n > 1, BF16 inputs. **Its slice read where it lies and a padded chunk's carry as one op (2026-12-22)**
  (`causal_conv::Cols`, `Session::conv_carry`, `burn_tt::window_rows`): 8k prefill -0.79% at 4L, the DeltaNet part 1.02
  ms a chunk against the 1.0 ms line (~1.04% at 40 layers), kept at the line on one run an arm ([log](../learnings/performance-log.md#qwen4-35b-a3b-the-convs-slice-read-where-it-lies-and-a-padded-chunks-carry-as-one-op-four-layers-kept-at-the-line-2026-12-22-card-0)).
  Still a copy: the unpadded chunk's state shift (`conv_state_shift`) materialises the slice when no carry is given. Inkling's convolutions without an extra term (`short_conv::residual`) and
  Qwen3.5's (`short_conv::silu`) take it too, bit for bit and not timed.
  **The online attention's SFPU steps trimmed (2026-12-22):** the scale folded into the queries (a power of two),
  the combine's column steps in column 0 alone, exp over non-positive arguments with its lower check alone, `a` and `c`
  whole once a head: a block job executes 34% fewer SFPU instructions, bit for bit; op 514 -1.675 ms, the four-layer
  chunk -1.71 ms (-1.2%) on the card ([log](../learnings/performance-log.md#qwen4-35b-a3b-the-online-attentions-sfpu-steps-trimmed-bit-for-bit-four-layers-kept-2026-12-22-card-1)).
  Killed beside it: the gather pipelined under the kernels (G3, failed-approaches). Next for the op: skipping dead
  blocks' work (`SKIP_IF`), and the score steps' SFPU work.
  **A hyper-connection boundary as one launch a unit (L1 dataflow Phase 4.0), probed (2026-12-22):** peer L1 reads
  hold at 16 KiB in a column of four (34 us for 768 KiB a unit), a hand-off ~1.5 us; concurrent multicasts serialise,
  so each unit reads its own weights ([log](../learnings/performance-log.md#units-sharing-a-hyper-connection-boundary-through-l1-peer-reads-big-multicasts-and-a-rows-hand-offs-probed-2026-12-22-card-0)).
  Open: the op (`burn_tt::hyper_boundary`), filed at 0.8-1.2 ms a boundary against 2.92, kill above 1.46.
- [ ] **Mixture of experts, generic** (Inkling 2 Mini first; Qwen3.6/3.8 and Qwen4-35B-A3B need it too).
  [sparse-moe.md](../completed-plans/sparse-moe.md) (2026-11-26, card 1): built and measured --
  - ~~one top-k op on the grid~~: `Session::top_k_ids` / `burn_tt::top_k_ids`, ids ascending, any width
    (partials, levels, a choice), `k` to 16 (`step279`);
  - ~~device-selected expert reads~~: `record::GATHER_INDEXED` (B +808 bytes; `step280`), and
    `Session::matmul_routed` / `burn_tt::matmul_routed`, bit for bit the dense product;
  - ~~the routed form of `moe_experts`~~: bit for bit the dense form, eager and traced; Inkling 2 Mini
    312 -> 146.3 ms a step;
  - ~~one module for every model~~: `tt_models::moe` (2026-12-05): the dense and routed forms, the halves layout
    over two cards and Qwen4's softmax router; Inkling and Qwen4-35B-A3B use it, Inkling bit for bit as before
    (`step278_inkling`, [qwen4-35b-a3b.md](qwen4-35b-a3b.md) phase 2).
  Open: Burn's `float_argtopk` (indices in descending value order) routed through the key rounds
  (needs `cargo xtask conformance`, card 0); a token's three routed products as one op; the ids
  carried from the router to the products; expert parallelism over two cards (W10), after F2's hop
  latency.
- [ ] **Long context** ([long-context.md](long-context.md)):
  - past 32K;
  - [ ] **the fused decode attention's length cap, lifted bit for bit** (2026-11-24, [long-context.md](long-context.md)
    Part 3). `attention_rows` holds a head's whole working set in L1, so it stops at **1,344 positions** (head_dim 64,
    BF16 keys and values; ~1,184 by the same sum in a capture's 800 KiB). Past it attention runs as the composition,
    scores through GDDR: the 1.7B at batch 1 is 18.89 ms at 2K and 38.67 at 8K against 7.84 at 32 tokens. Of the
    904 KB at the cap, **58% is the two score buffers and the mask**, FP32 tiles of which a decode head uses one row
    of 32; keys and values (39%) are all gathered by the first block. A compact score row and streamed keys and
    values leave the exact softmax ~4 bytes a position (32 KB a head at 8K). No contract change. GQA groups x dv/32 >
    32 never fit (the row writes);
  - [ ] **flash-decode, revisited under the performance contract** ([long-context.md](long-context.md) Part 2,
    [split-k-and-flash-decode.md](../proposals/split-k-and-flash-decode.md)): a head's positions split over units,
    each run an online softmax, then a combine. It is what uses idle units when items are fewer than units (batch 1:
    32 heads on 120) and what takes programs that do not grow with length. Since its 2026-10-23 probe (19.7 us a
    layer at 512 positions, below its stop rule): at batch 32, Step(512)'s attention is 484 us a layer at 277 GB/s,
    11.6 ms of a 29 ms step (2026-11-24); tt-metal's decode SDPA splits by default. A bit-for-bit split, each run
    continuing the last's unfolded sum and `pv` chain (`sfpu::reduce::continuation_roles`,
    `matmul::matmul_items_reloading`), needs an in-op peer wait; the online-softmax split is the performance
    contract's. Either way batch 1 and batched decode take the same split, so each sequence stays its batch-1 run.
    The owner's decision; P0 (the composition's time at 2K and 8K, profiled) comes first and serves both items;
  - Qwen3.6/3.8 need DeltaNet with gated output, partial M-RoPE, MoE and 52/89 GB of weights.

## Burn backend and conformance

- [x] ~~**Planned residency's planner on large captures**~~ ([residency-scaling.md](residency-scaling.md), 2026-11-26):
  the same plans, from minutes to under a second a capture; Qwen3.5-4B's trace build 905 -> 140 s (767 s of it was
  the planner).
- [x] ~~**Inkling 2 Mini's residency region is 0 bytes**~~ ([residency-region.md](residency-region.md), 2026-11-27):
  its `K` = 2304 products leave 10,624 bytes of `DATA` and the arena-sized choices less; where `DATA`'s top has too
  little room the region now goes above `DATA` (the trace arena, P3's, its rings kept in `DATA`): 96 KiB, nothing
  narrowed, 143.1 -> **139.0 ms** a step; the 1.7B and Qwen3.5-4B, with room, unchanged.
- [x] **Inkling 2 Mini's decode step, its four measured gaps** ([inkling-speed.md](inkling-speed.md), 2026-11-27 to
  2026-11-28): **139.0 -> 85.2 ms** on `Tt` (91.6 on `TtBackend`), the same tokens.
  the router (done: 139.0 -> **122.5 ms**, the ids found once, a gather of `k` indices a row one op), the routed
  products (dropped: bound by their units' BFP4 compute; `gate`+`up` as one op, -1.0 ms, waits on planned residency
  handling two products' jobs in one op), attention (done: 122.5 -> **108.5 ms**, its bias, mask and sink softmax one
  op a key/value head, generic), fusers (done: the step on `Fusion<TtBackend>`, the QK L2 clips one fused op,
  101.6 -> 94.6 ms on `Tt`; `TtBackend` 101.0 with its BF16 embedding no longer widened; long lanewise SFPU
  programs built for a decode row's rows, -3.1 ms on each; the model's broadcasts left to the kernels, -6.3 ms on
  each: **85.2** on `Tt`, 91.6 on `TtBackend`; 108.5 -> 85.2 against an estimate of 30-45 ms, one entry's ~10 us
  floor the reason). Needs `cargo xtask conformance` for the burn-tt changes listed in the plan (1c, 4a', 4c).
- [ ] **`step278_inkling::the_toy_model_runs_eagerly_on_the_card_as_on_flex` fails in about one process in seven**
  (found 2026-11-27, card 1, [inkling-speed.md](inkling-speed.md) "A flaky gate"): a teacher-forced top-1 off
  burn-flex's at a margin under 0.01. Present before this lane's speed work (3 of 10 at `02e6db1`, 1 of 12 at
  `24d5461`; 12 of 12 passed at `1e327cb`, not conclusive at this rate); with the dense experts (2 of 14) and with the
  router's top-k by a sort (1 of 14). Within one process the result is bit for bit the same over 12 repeats and
  after ~1 GB of GDDR filled with NaN, zeros or `1e30` and freed: what varies is a process's, not an op's input in
  GDDR. Next: what a process brings (L1 left by the last, host hash seeds), an op at a time.
- [ ] **Choices sized from the arena by their probe, not their layout** (found 2026-11-27,
  [residency-region.md](residency-region.md) 1a): a `K`-whole product's block is the widest whose probe (`A` unpacked)
  fits, where the kernel runs `A` packed (`K` = 2304: 1,037,952 against ~751 KB), and `pipelining_pays` notes both
  stagings' floors. With the region above `DATA` this binds nothing for residency; it still sizes blocks by greed
  (2h-i: Qwen2.5-1.5B's `gate|up` faster narrowed). Measure a width chosen by time.
- [ ] **Burn's `scatter` of a few indices composes one op an index on the card** (an Inkling router's 8 weights
  into `[1, 128]`: ~8 ops and ~1 ms a call, ~45 ms of a 212 ms step; found 2026-11-26): a native
  `float_scatter_add` for a row of indices.

- [ ] **Fused slicing for `MatmulMode::Accurate`** (19-64x the fast matmul; 127 jobs a `[64,96]@[96,48]`, 64-86% element-wise):
  - a slice SFPU kind;
  - a cheap NaN/infinity classification kind;
  - one Lo matmul over `k`-concatenated slices.

  Then decide whether Accurate becomes the reference contract's matmul default (the 21 F32 and 3 F16 `precision` entries hinge on it). [log](../learnings/performance-log.md#accurate-matmul-cost-2026-10-12-card-0)
- [ ] **A faster exact matmul** (low priority): profile, then a `k`-loop of broadcast multiply-adds (also lifts the chunk limit).
- [ ] **Re-derive the `step68` and `step85` matmul bounds** with step158's group-alignment term.
- [ ] **Conformance follow-ups** ([conformance-to-feature.md](conformance-to-feature.md)):
  - silicon lists for `--fusion`, `--exact`, `--accurate`;
  - the BF16 CTC gradient (-0.4609375 against Flex's -0.45898; trace the chain's dtypes);
  - CI `--strict`;
  - `check-no-flex-in-backend` over ndarray/cpu/candle/nalgebra;
  - refuse the host `StdRng` fallback in `float_random`/`int_random`;
  - the passing F16 modules into `--smoke`;
  - the exact profile's timeouts on silicon.
- [ ] **Bool scalars under `Fusion<TtBackend>`** (burn-fusion 0.21.0 `ScalarIr::to_relative` `todo!()`): refuse by name until upstream fixes it.
- [ ] **Gather without staging:**
  - BFP and F16 tables (BF16 since 2026-11-12, `SELECT_ROWS_BF16`);
  - rank 3+;
  - `select` on other dimensions;
  - per-element `gather`;
  - `deform_conv2d`'s corner gathers (2^24 refusal).
- [ ] **BF16 `slice_assign` of whole tile rows moves halfword by halfword** (`repack_many`, a source a datum): 26.6 s a sequence's cache on the 1.7B, where `scatter_nd(Assign)` of the same rows is one `SCATTER_ROWS_BF16` (W3 P1, 2026-11-19). Route whole-tile-row assigns through the row scatter or a tile copy. `Session::copy_into_bf16` had the same cost and copies whole tiles since W3 P1 (`bf16::copy_into`, gate `step90_matrix_eltwise::bf16_copy_into_moves_whole_tiles_and_ragged_edges`).
- [ ] **Separable `interpolate`** (measure on a real model first); F16 `interpolate` is refused.
- [x] ~~**A BF16 embedding table's lookup widens the whole table**~~ (2026-11-28, [inkling-speed.md](inkling-speed.md)
  4a'): the generated `embedding` dispatch widened half-precision tables a call; `embedding` is now a `storage` op
  (Burn's `float_select` on the stored table): Inkling 108.5 -> 101.0 ms a step on `TtBackend`. Needs `cargo xtask
  conformance` (`module_embedding`).
- [x] **`SILU` alone on a decode row runs all four row groups** (found 2026-11-28, [inkling-speed.md](inkling-speed.md)
  4c; done 2026-11-28, 4f): `SILU` is `sfpu::ops::row_limited` like `SILU_MUL`, the golden's 2 `SILU` `[1, 2048]`
  cases re-blessed with the owner's approval (the same bits, gated against the whole-tile program). Qwen3.5-4B's
  convolution `silu`: -0.14 / -0.16 ms a decode step (-0.4%, ABBA, card 1). Needs `cargo xtask conformance`
  (`activation::silu`).
- [ ] **Inkling 2 Mini's residency-planned capture is refused** (found 2026-11-28, card 1, [inkling-speed.md](inkling-speed.md)
  4b): each run logs one capture refused and captured plainly, "op N's transfer side grows past a batch's room"
  (`Session`'s transfer-side check), on `Tt` and `TtBackend`. Find the op and why its transfer side outgrows the
  planned batch; then measure the step with that capture planned.
- [ ] **`cargo xtask silicon --device N` runs mesh gates on cards `0..chips`**
  (`with_mesh_device`): `--filter step12_mnist` under `--device 1` opened card 0 for
  `the_mlp_trains_sharded_over_two_chips_matching_the_golden`. Skip (or refuse) a mesh gate whose
  cards the selection does not name, as conformance's card-0 binaries are skipped.
- [ ] **Elementwise ops between a head-split view and a plain tensor of the same shape but another
  stored layout are refused** (found by Inkling 2 Mini, 2026-11-25): `q.reshape([1, t, heads, hd]) *
  scale.reshape([1, 1, heads, hd])` fails inside `float_mul`'s `view_op` as an unsupported reshape
  (`[1, 1, 4, 16] -> [1, 64]`); worked around in `tt_models::inkling` by scaling before the split.
  Teach `view_op` to read the plain operand at the view's strides, or to materialise one.
- [ ] **B7 batched readback** (`download_many`, batched `tr_execute`).
- [ ] **The profile mode:**
  - prefill chunks replay too few times to be covered whole (32-46%);
  - mesh engines refuse the mode;
  - a profile does not say what it was run on: write the commit, uncommitted changes, card, filter and `TT_*` settings
    beside it (`run.tsv`), for `cargo xtask profile ls` to show;
  - the tables of `summary.md` have no headings: name them, then `cargo xtask profile section <run> <name>`.
- [ ] **To verify, then close or carry:**
  - prefill chunks no longer run `mask_where` past the cache (likely fixed by D1).

## Device-side backlog

- [ ] **The fixed cost of a decode run** ([per-run-overhead.md](per-run-overhead.md), draft 2026-12-19): ~10.7 us a
  run outside data, 2,450 runs a step on Inkling 2 Mini. Levers: NC arriving at the barrier itself (A, 0.5-0.9 ms),
  pair overlap inside a run (H, 0.5-1.3 ms, after the role runner's runtime arguments), the precomputed release
  (P0b again, 0.46-0.58 ms). Meter A and H on card 0 first (the plan's §6).
- [ ] **I-cache:**
  - hot reload of running cores;
  - `load_and_start_staged` (`SuppressZeroing`/`WaitOutZeroing`, the silicon pair);
  - multi-core loader exclusion;
  - a measured I-cache capacity a core;
  - cross-core invalidation;
  - what occupies the upper 4 KiB of a T-core's local-RAM window.

  T1's own invalidation is shipped. Evidence: [checklist](../completed-plans/phases-0-10-checklist.md) Phase 2.
- [ ] **Ask whether ttsim models the documented RISC-V hardware bugs** (open question 7).
- [ ] **Baby-RISC-V hazards #1, #4, #5, #6, #8 and #10,** neither encoded nor probed.
- [ ] **`Dst` exclusivity** across the three Tensix threads as a type-level guard.
- [ ] **Silicon verification of Blackhole behaviour with only Wormhole pages** (check step93-108's coverage first).
- [ ] **Negative controls** for the step79 scan, step80 integer reduction and step81 rounding gates.
- [ ] **step143 FP16 `measured::SILICON` constants** ("PENDING MEASUREMENT"; step140/141 cite a pending lane constant too).
- [ ] **Re-sync the pinned ISA spec** (`PINS.toml`, still `f848eb66`).
- [ ] **BFP `a` variants, INT8/UINT8, portable `QTensorOps`** ([burn-native-cutover.md](burn-native-cutover.md)).
- [ ] **F18:** an ARC firmware version gate (tt-metal gates on 18.10.0, 19.8.1, 19.12.0). **F19:** reconcile upstream errata (tt-metal#16439, SYS-1419, the VC leak).
- [ ] **Blackhole di/dt run-to-run non-determinism** (tt-metal `tests/didt/`): if a bit-exact gate fails once and passes on rerun, check it against this before the code. Record any occurrence in the [operating notes](../learnings/silicon-operating-notes.md).
- [ ] **`.ttinsn` open questions** (low):
  - T0/T2 spans beside T1's;
  - translating on one core and invalidating another's cache;
  - the L1 data cache on the push loop;
  - kinds other than `gelu`.

## Developer loop and repository hygiene

- [ ] **One target directory a feature set** (`CARGO_TARGET_DIR` per `--profile` / `--feature` in `xtask/src/silicon.rs`): ~2 min rebuilds today.
- [ ] **Weights loaded once a session** (a 1.7B reload costs 60-90 s a run).
- [ ] **One command a change:** pick and run the affected gates on card 0, ttsim spikes first.
- [x] **Decide the fused delta rule on the card** ([compute-bound-prefill.md](compute-bound-prefill.md) Q3): kept. Four layers
  prefill 12.8% faster on card 0 (2026-12-19); on two cards the whole model's agreement in 32-row chunks passes and an 8k
  prefill takes 41.88 s against 47.76, main's other changes included (2026-12-20). The knob `TT_DELTA_WY` and the
  products' route are deleted.
- [x] **The raw delta rule on every unit, the norms' uneven jobs dealt evenly** (M2 levers 3A and 3C, 2026-12-23): Qwen4 4L
  chunk replay -8.2% on the card clock, decode flat, bit for bit
  ([log](../learnings/performance-log.md#qwen4-35b-a3b-the-raw-delta-rule-in-two-stages-and-the-norms-uneven-ends-over-all-units-four-layers-kept-2026-12-23-card-0)).
- [ ] **Plans on dummy cards** (`crates/tt-dummy`, `cargo xtask plan`, [README](../../crates/tt-dummy/README.md)): a model's traces built without a card in under a minute, op by op; matches card 0's step305 trace table on every structural column (2026-12-16). Open: dump the real fixture (`silicon_dump_dummy_fixture`, read-only) and compare digests with a card run that prints them; fit `est_us` (`cargo xtask plan-fit`) to a profile of the same build; FLOPs for the product paths beyond `matmul_dram_inner`. **Make it predict time** (owner, 2026-12-17; after Qwen4's 6.13a runs at blocks of 64 and of 4 are in; on 6.13a the
  dummy counted +17% entries for WY where the card ran 11% faster, because the token-at-a-time op's cost is its in-L1
  loop, which entries do not price):
  - [x] one profiled card run of Qwen4's prefill (`1797485680`) and `cargo xtask plan-fit` to it, ops joined by
    sequence; digests equal on all four traces against card run `1797486194` (2026-12-17);
  - [x] per-class costs on eight features (entries, GDDR and L1 bytes, FLOPs, mover entries, entry slots, in-L1
    copies on the busiest unit): R^2 0.995; ops no replay measured costed from the replays' walls
    (`cargo xtask plan-estimate` costs plans side by side);
  - [x] held out: 6.13a's blocks of 64 / of 4 ranked as on the card, each ratio within 3.5%. It found the QSA top-k's
    unmeasured ~2.15 ms sorts; staged across units, decode after 8,000 tokens -35.6% (qwen4-loop 6.13). Limits: a
    class costed from walls (an intercept) does not extrapolate across a structural change; refit after one.
- [ ] **A single-card silicon filter must not open the other card:** two-chip tests (`with_mesh_device`) open cards `0..chips` whatever `--device` says ([tt-metal-parity.md](tt-metal-parity.md) §6, issue 12).
- [ ] **F20-F26:**
  - the simulator suite on branch pushes;
  - LICENSE and the CC BY-ND question;
  - a pinned toolchain;
  - typed errors for `session.rs` unwraps;
  - tighter ship checks.

## Long-term (not scheduled)

- [ ] **B0** `tracing` targets and per-reason attribution.
- [ ] **B4** honest `dtype_usage`, dtype fallback warnings.
- [ ] **B9** `name`, `memory_cleanup`, persistent allocations, OOM retry.
- [ ] **Silicon gates on a self-hosted nightly runner** (CI runs the simulator only).
- [ ] **Public API and docs review;** firmware embedding for a crates.io build.
- [ ] **Upstream PR to `burn-dispatch`;** a `burn-router`/`burn-remote` gate for `BackendIr` (B12 is implemented, its gate never run).
- [ ] **Serving** ([serving.md](serving.md)): an OpenAI-compatible server, `crates/tt-serve`. Tier 1 (one user; tokenizer, chat template, API; SmolLM2-1.7B and Qwen3.5-4B on a card, the 1.7B and Inkling 2 Mini on two) built 2026-12-04, its silicon gates passing (`silicon_serve`, one card in `SMOKE`); Qwen4-35B-A3B as a two-card layer pipeline 2026-12-23; Muse Glimmer 1.5 to four users at once 2026-12-23 (`slots.rs`); Qwen4 to two at once, one a card, 2026-12-25 (`--slots 2`, one by default; two of 131,072 positions fit since traces share their scratch, [long-context.md](long-context.md) G4); a sampled token ~1-5 ms above a greedy one; Tier 2 for the other models waits on batched-decode P2/P4; Codex's and Claude Code's protocols 2026-12-25, tried with the clients themselves and written replies (`tests/clients.rs`, no card).
  - [x] **Sampling on Inkling 2 Mini took 66.5 s a token on two cards**: profiled (host-staged gathers), `gather`
    made linear and the sampler rebuilt without sorts: 336.7 ms (2026-12-04, [serving.md](serving.md)).
  - [x] **Sampling's `[1, vocab]` row:** folded into dense rows by a native op (`burn_tt::fold_row`, gate
    `step304`); a sampled choice 7.5-20.5 ms at 200k on one card (was ~100), Inkling's sampled step 136 ms on two
    cards (2026-12-04, [serving.md](serving.md)).
  - [x] **The sampled choice as a trace** (2026-12-04, [serving.md](serving.md)): captured after each step trace at
    its first sampled pick, replayed after; Inkling's sampled step 95.7 ms on two cards against 91.1 greedy.
  - [x] **A capture that reads another trace's split output replayed stale columns on two cards** (tensor
    parallelism, found 2026-12-04, fixed 2026-12-05): a capture's start joined every split result eagerly
    (`TpEngine::begin_trace`), so a sampler captured after a decode step held no join of the step's logits, and its
    replays read the other card's columns of an earlier step (`silicon_serve` `1796420270`, `1796421571`). Another
    trace's split results now stay split into a capture, which joins them itself where an op reads them, each
    replay again (gate `step292::a_capture_reading_another_traces_split_result_joins_it_at_each_replay`, failing
    before the fix); the eager-join workaround (`burn_tt::gather_whole`) is deleted.
  - [ ] **Inkling's prefill on two cards (~16 tokens/s):** the chunk's experts routed as decode's; larger chunks
    ([serving.md](serving.md) next steps 1). 2026-12-17: loop 2's slice 9 landed (experts grouped by expert,
    32-row chunks: 1,016 tokens in 28.56 s, -7.1%); slice 10 landed (the bias as a band, the flash combine and
    the block residual: 1,016 tokens in 19.03 s, -33.4%);
    the 8K-token target (2-3 s) needs chunks of hundreds of rows, so a trace that does not grow with rows
    ([inkling-codesign-loop.md](inkling-codesign-loop.md)).
  - [ ] **Grouped experts' unused pages skipped: the prefill gain** ([operand-reuse.md](operand-reuse.md) R1; built, its
    gates passed on card 0, `1797717840`): time both models' prefill before and after.
  - [x] **Grouped products read a by-column weight by column** ([operand-reuse.md](operand-reuse.md) §4.3, `step383`): kept
    2026-12-20. Qwen4's first four layers on card 0: prefill -3.9% (the size uncertain), decode +0.33%. The whole model is not timed.
  - [ ] **Inkling's decode on two cards (90.9 ms, ~6 ms floor):** op count and fixed costs; a full profile first
    ([serving.md](serving.md) next steps 2, [inkling-speed.md](inkling-speed.md)).
  - [ ] **A mesh trace whose exchanges outgrow one loaded list is refused by a panic cascade** (2026-12-04,
    [serving.md](serving.md) results): Inkling 2 Mini traced over 2,048 positions on two cards (`card 0's sender would hold 615
    entries and 1845 pieces`, 49,200 of 49,152 bytes) reached burn-fusion's thread as 421 panics, not as an error
    `TracedGenerator::new` returns. Return it by name; then split such a trace's exchanges over several lists, which
    lifts Inkling's two-card context.
    **2026-12-18, done on cards 0 and 1 (branch `inkling/e1-ring-main`):** a trace's sender list the region does
    not hold is no longer refused but **streamed** through it as a ring (`link::QueueStream`, `Mesh::replay`; the
    hazard rule in `link/stream.rs`): 512-row two-card Inkling (~90 KB against 48 KB, refused at exchange 27 on
    5858a801). Gates `step290::a_list_several_times_the_region_streams_through_its_ring` (3,000 entries, 3.1x the
    region), `step290::each_mutation_of_the_streams_hazard_rule_is_caught`,
    `step291::a_streamed_trace_replays_and_a_stalled_stream_fails_by_name`. **On silicon** (`silicon_mesh_stream`,
    `--device all`, runs `1797634396`, `1797634447`): bit for bit on both cards through a 4-slot ring (E1 dry at
    most 18.3 us a list) and a 2,000-exchange list's 307-slot ring (50 entries ahead, no stall); a stalled stream
    fails by name after 10 s ([silicon-operating-notes.md](../learnings/silicon-operating-notes.md), "E1's sender
    list streamed through its region as a ring"). Still to measure: the ring's host cost against a 512-row two-card
    replay (held until the 512-row card hang is understood). LIMIT is never written 0 (the
    firmware's "no bound"): a stream whose last transfer would be count 0 is refused before anything is written
    (`step290::a_stream_ending_at_count_zero_is_refused`; `BASE` cannot move instead, it is E1's sent count, which
    the doorbells count against). After a failed stream the mesh refuses every exchange and replay by name
    (`MeshError::Stopped`: open a new mesh), not by a deadline. **The ring's cost:** a streamed replay returns only
    once its whole list is written, the host polling both senders meanwhile instead of overlapping other work, and
    each sender's refills cost ~1 ms of host writes a replay (estimate, ttsim). Prefill chunks replay often, so the
    first silicon run measures both against the replay's time.
  - [ ] **The first mesh exchange hung after a card-by-card reset** (2026-12-20, run `1797738405`): one card reset
    apart from the other leaves a link's TT-link sequence numbers out of step, and the receiver drops what the other
    sends as duplicates ([silicon-operating-notes.md](../learnings/silicon-operating-notes.md), "Reset both cards in
    one call"). Built (branch `fix/link-bringup`): `cargo xtask card-reset` resets both cards in one call (a retry: card 0, then card 1) and checks
    the four ends' sequence numbers; `Mesh::new` proves both directions of both links before the first exchange and
    refuses by name (`MeshError::LinkProof`); ttsim gate `step396_link_bringup` passes. Still to run:
    `silicon_link_bringup` in its three modes (`fresh`, `stale`, `single`) on cards 0 and 1.

## Parked or decided against

Not open work. Each has its record and retry condition in [failed-approaches.md](../learnings/failed-approaches.md):
- split-K and flash-decode under the reference contract;
- X9's two-copy weight layout;
- layer sub-traces;
- the balanced and rate-sized deals;
- bank-affine placement;
- edge credits (deleted 2026-11-28: batched decode +10%, Qwen decode +0.5%) and spatial pipelining at batch 1;
- register epilogues on the 1.7B;
- `opt-level = 2`;
- weights resident in L1.

## Doc map

| Need | File |
|---|---|
| Strategy, the W program | [tt-metal-parity.md](tt-metal-parity.md) |
| Numeric contracts | [ADR 0005](../adr/0005-every-op-has-a-numeric-contract-schedules-choose-only-among-bit-equivalent-options.md), [ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md) |
| Design below Burn | [dataflow-compiler.md](../learnings/dataflow-compiler.md) |
| Batch-1 decode, what bounds a product | [decode-bytes-in-flight.md](decode-bytes-in-flight.md) |
| Prefill operand reuse | [prefill-operand-reuse.md](prefill-operand-reuse.md) |
| A layer pipeline over the two cards (built for Qwen4, off by default; whole model: 8k prefill 27.56 -> 16.21 s, decode +0.2%, agreement within its floors; overlapped chunks bit for bit on all forty layers, quality level over 2,048 positions) | [layer-pipeline.md](layer-pipeline.md) |
| Long context | [long-context.md](long-context.md) |
| Inkling 2 Mini's measurements and ranked cards | [inkling-loop.md](inkling-loop.md) |
| Qwen4-35B-A3B's measurements and ranked cards | [qwen4-loop.md](qwen4-loop.md) |
| New architectures | [new-architectures.md](new-architectures.md) |
| Traces | [traced-execution.md](traced-execution.md) |
| Fusion | [kernel-fusion.md](kernel-fusion.md) |
| Burn parity and coverage | [burn-backend-parity.md](burn-backend-parity.md), [burn-op-coverage.md](burn-op-coverage.md), [burn-op-notes.md](burn-op-notes.md) |
| A new op | [new-op-definition-of-done.md](new-op-definition-of-done.md) |
| A failing conformance test | [conformance-to-feature.md](conformance-to-feature.md) |
| Current numbers, history | [performance-scoreboard.md](../learnings/performance-scoreboard.md), [performance-log.md](../learnings/performance-log.md) |
| Achieved, and tried and dropped | [achievements.md](../completed-plans/achievements.md), [failed-approaches.md](../learnings/failed-approaches.md) |
| Hardware and simulator facts | [silicon-operating-notes.md](../learnings/silicon-operating-notes.md), [ttsim-divergence.md](../learnings/ttsim-divergence.md) |
| The earlier tt-metal comparisons | [tt-metal-comparison.md](../learnings/tt-metal-comparison.md), [tt-metal-concepts-review.md](../learnings/tt-metal-concepts-review.md) |
