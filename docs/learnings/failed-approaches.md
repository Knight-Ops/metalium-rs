# Failed, killed and retired approaches

This is the register of approaches that were tried and dropped. It exists so they are not tried again by accident.
Each row says:
- what was tried and the measured result;
- why it was dropped;
- **retry only if**: the condition that would change the verdict;
- where the evidence is.

Most rows were measured under the bit-exact *reference* numeric contract (ADR 0005), on SmolLM2-1.7B batch-1 decode,
on one card. The 2026-11-09 review ([tt-metal-parity.md](../plans/tt-metal-parity.md)) changes several of those
conditions:
- a *performance* contract for inference (BF16 activations, BFP8 weights, HiFi2/LoFi; [ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md));
- batched decode;
- an 8B-class parity model.

Rows whose verdict may flip under those conditions are marked **(revisit)**. A revisit is a new hypothesis with its
own prediction and kill criterion in [dataflow-compiler.md](dataflow-compiler.md) §13, not a reopening of the old one.

Abbreviations:
- **PL**: [performance-log.md](performance-log.md)
- **DC**: [dataflow-compiler.md](dataflow-compiler.md)
- **R@2026-11-08**: the roadmap as it stood before the 2026-11-09 reset (`git show 3e4cefd:docs/plans/roadmap.md`)

How to add a row:
- When a hypothesis is killed or a knob retired, add the row here in the same commit.
- Delete the opt-in code unless the row says why it stays.
- An opt-in knob that lost is not kept alive "in case": the row here, plus the commit that removed it, is the record.

## Pattern: what the failures have in common

- **Schedule changes on a batch-1, bandwidth-bound step under a fixed numeric contract ran out.**
  - From 2026-10-28 to 11-08 about 100 commits moved the 1.7B decode step 11.18 -> 9.90 ms. About 1.55 ms of that came from three changes: weights laid by column, the next weights read before a unit's barrier arrival, and the even deal.
  - In the same window H4, H5, H10, H16, H17, H18 and both X9 forms were killed.
  - With the weights made free the step is 5.33 ms, and the BF16 weight floor is ~7.2 ms. The remaining headroom is under 1.4x and is spread across many small terms.
- **The work was not wasted.** On the same card and model, our bit-exact 9.90 ms step beats tt-metal at batch 1 (10.55 ms in its BFP4/BFP8 performance mode, 11.3 all-BF16; [performance-log.md](performance-log.md#tt-metal-on-the-same-card-smollm2-17b-and-its-products-2026-11-09-card-1)). It ran out of headroom, not of value. The gaps that remain are batching, prefill and the numeric contract.
- **The large wins changed what was moved, not how it was scheduled.**
  - BF16 weight storage: 16.80 -> 12.95 ms.
  - The position-major cache, packed `A` and prefetch: -20%.
  - The row-scatter cache write: -22%.
  - Weights laid by column: -8.5%.
- **"More units" stopped helping once reads were at the card's rate.** Balanced and even deals, more readers, and bank-affine placement all hit the same wall: GDDR's ~470-505 GB/s plus channels' unfair service.
- **Fusing a small op saves only its ~2.5-10 us of fixed cost.** On a 10 ms step a fusion pays only when it removes bytes, not just an op (H10, `TT_ADD_RMS_NORM`).

## Decode: weight layout, deal and placement

| Approach | Result | Why dropped | Retry only if | Evidence |
|---|---|---|---|---|
| X9 two-copy weight layout (`TT_WEIGHT_LAYOUT`, a relaid twin beside the stored weights) | 1.7B step 11.08 -> 9.90 ms, bit for bit, but +3.4 GB of GDDR on the 1.7B, growing with the model | Breaks "a default holds a weight's bytes once". Default for part of 2026-11-03, opt-in after, retired 2026-11-06 (`61a71b2`, B -1,140 bytes) | Never as a default. As a disaggregated-serving option (prefill and decode on different cards), rebuild from `61604b9` | PL [X9 bit for bit](performance-log.md#x9s-weight-layout-bit-for-bit-a-17b-decode-step-1108---990-ms-2026-11-03-cards-0-and-1), [back to opt-in](performance-log.md#x9s-weight-layout-back-to-opt-in-a-default-must-hold-the-weights-once-2026-11-03-cards-0-and-1) |
| X9 in one copy (C0: products of more rows read the relaid weight) | Eager products 1.34-3.38x slower, prefill 4-13% slower | Kill fired. C1 (stored weights laid by column) kept the decode gain in one copy | Not needed: C1 is the default | PL [one copy bounded](performance-log.md#one-copy-of-a-relaid-weight-bounded-the-kill-fires-2026-11-03-cards-0-and-1) |
| Weights stored transposed `[n, k]` | Every product slower (qkv 147.9 -> 157.0 us, head 993 -> 1,022 us) | Slower everywhere | No | PL [weights stored transposed](performance-log.md#packed-twins-a-released-barrier-and-weights-stored-transposed-2026-10-19-cards-0-and-1) |
| Deal rotated over channels | 27.90 -> 27.84 ms | The barrier skew was not channel locality | No | [decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) |
| Balanced deal (`TT_BALANCED_DEAL`) | 16.81 -> 16.86 ms; the head 830 -> 925 us | A unit's rate falls as readers on its channels grow. Retired in F4a.3 | No | PL [a balanced deal](performance-log.md#a-products-units-metered-and-a-balanced-deal-2026-10-23-card-0) |
| H18 / X10, a deal sized to each unit's measured rate; position weights | Slowest unit 1.094x against a 1.10x bar; position weights 1.02x, step slower | Killed: a unit's rate follows its load. (The plain even deal was then made the default by the owner: 10.14 -> 9.90 ms) | No | PL [X10 killed](performance-log.md#x10-a-deal-sized-to-each-units-rate-bounded-killed-h18-2026-11-07-cards-0-and-1) |
| H17, bank-affine placement at 16 KiB (2-3 readers a channel) | `down` 485 -> 504 GB/s (1.04x), `o` 1.06x; < 0.1 ms a step | Below the 1.15x / 0.2 ms kill | **(revisit)** for a batched step whose products are compute-heavier. tt-metal's DRAM-sharded matmul gains 1.6x from 2 readers a bank at M=32, but its compute sits on the reader cores (8-24 of them), which ours does not | PL [firmware diet, H17](performance-log.md#the-firmware-diet-bs-room-180---10356-bytes-at-the-same-speed-h16-and-h17-killed-2026-11-06-cards-0-and-1) |
| F27, bank-local reads | Even with reads 5x cheaper, step 10.82 -> 10.60 ms | A unit's read rate does not bind a decode product | As H17 | PL [F27 probed](performance-log.md#f27-probed-bank-local-reads-and-what-does-not-bind-a-decode-product-2026-10-27-card-0) |
| More requests at tile-sized entries (BF16 stream cap 3-8) | 120-unit products lose up to 23% | No gain | No | R@2026-11-08 2b |
| BFP4 weights for batch-1 decode, predicted >= 1.5x (F1) | 1.09x (11.25 -> 10.31 ms) | The bound was bytes in flight, not unpack/math (fidelity moves no `m` = 1 product, 2026-11-09) | **Revisited 2026-11-09:** on today's schedule BFP8 / BFP4 weights take the step 9.83 -> 7.51 / 6.34 ms (1.31x / 1.55x), W1's decode lever | PL [one matmul for every format pair](performance-log.md#one-matmul-for-every-format-pair-and-bfp-weights-through-the-model-2026-10-28-cards-0-and-1) |
| More BF16 columns a job (`TT_BF16_PLANS=ring/wide`) | No shorter product | Opt-in, no gain | Delete the knob | R@2026-11-08 |

## Decode: prefetch, streams and overlap

| Approach | Result | Why dropped | Retry only if | Evidence |
|---|---|---|---|---|
| K-chain handoff between two units (`TT_STREAM_HANDOFF`) | 16.88 -> 17.07 ms | GDDR aggregate-bound. Retired in F4a.3 | No | PL [K chain handed](performance-log.md#a-columns-k-chain-handed-between-two-units-2026-10-22-card-0) |
| A second job's `B` in a second ring (`TT_PREFETCH_SECOND`, R2) and the trace arena (P1-P3) | 17.18 against 16.77 ms; arena unchanged at 16.78 | Room for `B` does not bind. Retired | No | PL [room for a second job's B](performance-log.md#room-for-a-second-jobs-b-the-trace-arena-and-second-jobs-2026-10-23-card-0) |
| Idle units' lists moved early (F4a.2 first form) and pumped early (`TT_IDLE_AHEAD_EARLY`) | 0.6 ms, then 0.24 / 0.17 ms slower | Reverted, then opt-in. Delete the knob | No | PL [F4a.1-F4a.3](performance-log.md#f4a1-f4a3-the-idle-lists-pumped-edge-credits-and-the-three-schedules-2026-10-30-card-1) |
| H4 / X6, edge credits replacing barriers (`TT_EDGE_CREDITS`) | +0.03 / +0.06 ms on the 1.7B; Qwen3.5 prefill 1.4% faster | H4's kill fired (< 0.3 ms) | **(revisit)** for batched decode and prefill, where barrier skew across 110+ units grows with work per op | PL [F4a.1-F4a.3](performance-log.md#f4a1-f4a3-the-idle-lists-pumped-edge-credits-and-the-three-schedules-2026-10-30-card-1), [edge credits on Qwen3.5](performance-log.md#the-merged-tree-and-edge-credits-on-qwen35-2026-10-31-card-1) |
| H5, spatial pipelining (F6.4) | Step 0.17-0.23 ms slower | Reads beside the slowest units slow them | No, at batch 1 | DC §13 H5; PL [F6.0](performance-log.md#f60-register-fusion-and-spatial-pipelining-bounded-on-the-card-2026-10-31-card-1) |
| Layer sub-traces (`TT_SUB_TRACES`) | Streams 5.6x smaller, step +0.15 ms | The body is fetched as often as the layer. Retired 2026-11-06 (`61604b9`, B -1,624, NC -704 bytes) | Only if trace size (not speed) blocks a model. Long-context 1.A is the better route | PL [layer sub-traces](performance-log.md#layer-sub-traces-stored-bodies-and-calls-2026-10-23-card-0); [layer-sub-traces.md](../completed-plans/layer-sub-traces.md) |
| Busy-unit prefetch, first form | Products 15.2 -> 11.6 ms, but the step only 0.2-0.4 ms | Small ops queued behind it. **Fixed and adopted** once NC stopped draining B's prefetch ID | — (kept: a failure that became a win) | PL [busy prefetch fixed](performance-log.md#busy-prefetch-held-back-by-a-shared-transaction-count-and-fixed-2026-10-21-card-0) |
| A2 sparse waits / A3 one launch | Bounded at 0.03-0.07 / ~0.12 ms | Not built | No | R@2026-11-08 |
| Splitting overflowed profile windows | No change | Reverted | No | R@2026-11-08 |

## Decode: small ops and fusion

| Approach | Result | Why dropped | Retry only if | Evidence |
|---|---|---|---|---|
| H10, register epilogues (a residual add into `Dst`, B13c) | Bound 0.10-0.18 ms against a 0.3 ms kill | Killed on the 1.7B | Under ADR 0001 the kill does not carry to other architectures: re-bound per model family, and in training, where the epilogue also removes a backward pass's bytes | PL [F6.0](performance-log.md#f60-register-fusion-and-spatial-pipelining-bounded-on-the-card-2026-10-31-card-1); DC §13 H10 |
| Residual add + RMSNorm as one op (`TT_ADD_RMS_NORM`) | 11.18 -> 11.26 ms | Slower: every unit needs the whole sum; a removed small op is worth ~2.5 us | Delete the knob | PL [RMSNorm's scale in its op](performance-log.md#the-tt-mnist-regression-found-and-rmsnorms-scale-in-its-op-2026-10-27-cards-0-and-1) |
| Following an operand's runs (`TT_FOLLOW_RUNS`) | 11.63 ms | The scale on half the units cost what the barriers saved | Delete the knob | R@2026-11-08 |
| RMS statistic reading rows thin | Read 19.15 -> 21.01 us; step unchanged | A row costs per read, not per byte | No | R@2026-11-08 |
| RMSNorm that also divided (first form) | 640 us a norm | Too slow. Replaced by the one-op RMSNorm | No | R@2026-11-08 |
| Residency rows multicast to every reader | 43.9 ms a step | Contended multicast serializes. Rows held by 2 readers instead | **(revisit)** as operand multicast for products, which is a different pattern (one sender, a rectangle of receivers, credit-gated, tt-metal's in0/in1 mcast). This row killed *every producer multicasting to all readers*, not that | PL [planned residency applied](performance-log.md#planned-residency-applied-replicated-rows-by-multicast-then-sharded-only-2026-10-20-card-0) |
| Softmax as one op a tile row (`TT_SOFTMAX_ROWS=1`) | Long prefill 15.24 -> 19.82 s | Slower | Delete the knob | R@2026-11-08 |
| A BF16 residual stream on the 1.7B (`WeightOptions::bf16_stream`, 2026-11-11: activations BF16 between every op, weights logical BF16 stored BFP8, each op bit for bit Burn's BF16 composition) | Decode 9.20 / 9.73 / 10.36 ms against the FP32 stream's 7.52 / 8.03 / 8.64; prefill 2,936 against 4,019 tokens/s at 256; `step269` top-1 227 of 232, one under its threshold | Slower and less accurate. Matching Burn's BF16 compositions made the norm 5 jobs and `silu * up` 3 where the FP32 stream runs one each, every BF16 element-wise op pays a chunked widen, and the attention block was cast in and out. A batch-1 step gains nothing from halving activation bytes. Replaced by BF16 activations into the products alone (`WeightOptions::bf16_activations`), the residual and every op's arithmetic F32 | Deleted with `Format::Bf16Bfp8` and the model's stream code. Retry only with a fused BF16 kernel for every op the stream meets, and a workload where activation bytes matter (batched decode, L1-resident activations) | PL [BF16 stream](performance-log.md#w1-burn-tt-on-bf16-and-the-17b-on-a-bf16-stream-an-option-2026-11-11-cards-0-and-1) |

## Attention: order-changing levers (parked, not failed)

| Approach | Result | Why parked | Retry only if | Evidence |
|---|---|---|---|---|
| Flash-decode probe (a head's positions in two halves) | 19.7 us a layer at 512 positions; +0.27 ms at short steps | Below the stop rule, and it changes the sum's order | **(revisit)** under the performance contract and at 8K+ contexts and batch 32, where tt-metal's SDPA decode uses it by default | PL [flash-decode's probe](performance-log.md#flash-decodes-probe-a-heads-positions-in-two-halves-2026-10-23-card-0); [split-k-and-flash-decode.md](../proposals/split-k-and-flash-decode.md) |
| Split-K | ~0.2 ms estimated | Changes order; parked | **(revisit)** under the performance contract, for products with K >> N (8B `down`, K = 14,336) | [split-k-and-flash-decode.md](../proposals/split-k-and-flash-decode.md) |

## Prefill: operand reuse, blocks and fidelity

| Approach | Result | Why dropped | Retry only if | Evidence |
|---|---|---|---|---|
| D5: `B` pulled too (both operands from holders) | Reads 205-273 MB, but 15.18 TFLOPS against `A`-only pull's 25.98 | The holder's L1 fan-out binds | **(revisit)** as true 2-D multicast (one sender writes a rectangle; no fan-out of pulls) | PL [B pulled too](performance-log.md#f4b1-b-pulled-too-the-reads-clause-met-and-the-rate-lost-2026-10-29-cards-0-and-1) |
| W2 multicast: one ready credit a reader (`op::CREDIT`, 11 a row's strip) | 61.1 TFLOPS on 8x12; a multicast ready word a rectangle 59.9 | Credits never bound the product; replaced by the ready word (fewer entries), no knob kept | No | PL [W2 probe](performance-log.md#w2-the-2-d-operand-multicast-probe-2026-11-13-card-0) |
| W2 multicast: the `A` senders' GDDR reads as the bound | 10x12 H1 61.9 / 67.7 -> 62.7 / 68.8 TFLOPS with the senders' reads skipped and the multicasts still sent (`1794581327`) | Hypothesis refuted by the sender-side meter: the earlier "reads skipped" 90-96 removed `A`'s multicasts too; a sender's NC waits for its own kernel between strips | Only with the sends off the output wait: with NC sending ahead, skipping the senders' reads gained 60.6 -> 66.1 (`1794603914`) | PL [W2 sender meter](performance-log.md#w2-a-sender-side-meter-and-what-holds-the-multicast-product-back-2026-11-13-card-0) |
| W2 multicast: NC sends strip `c + 1` before chunk `c`'s output wait, alone (`streaming_segments`' writer list a chunk ahead) | 10x12 H1 61.9 / 67.7 -> 60.6 / 63.9 TFLOPS; `B` alone (no `A` traffic) 90.4 / 97.8 -> 75.8 / 80.2 (`1794603914`) | NC's output wait was a symptom: it became a wait for its own B (transfer wait 89 -> 699 us), whose gather (487 us) and wait for the other operand's strips (569) did not move. **Kept 2026-11-14 with the cheaper gather** (65.2 / 70.1, `1794614637`); `B` alone still loses (85.0 / 90.9): the sender's scatter of `c` waits for its readers' frees of `c + 1` | (kept) | PL [W2 cheaper gather](performance-log.md#w2-a-cheaper-gather-the-send-ahead-kept-and-bs-code-placement-2026-11-14-card-0) |
| W2 multicast: B gathers chunk `c + 1` before waiting for chunk `c`'s strips (with the send-ahead) | 53.1 / 56.2 TFLOPS (`1794604602`) | Chunk `c + 1` lands on chunk `c - 1`'s half, whose slot-reuse guard waits for it packed (`RELEASED`, T2), so chunk `c`'s push waits for the batch before to pack: the kernel loses its overlap (mean starve 554 -> 649 us). Also needs the frees kept after the wait (a reader freeing early stands in for a slower one on the summed word) and a reserve that counts the reserved batch; the interleaving model caught both | A guard on chunk `c - 1` consumed, with the batch's output footprint proved disjoint from the next gather | PL [W2 send-ahead](performance-log.md#w2-sending-ahead-moves-the-wait-to-the-senders-b-2026-11-13-card-0) |
| W2 multicast: a sender's read cap raised (`TT_IN_FLIGHT_CAP` 16, 32) | 61.9 / 68.0 and 62.0 / 67.8 TFLOPS against 61.9 / 67.7 (`1794608262`, `1794608282`); the slowest sender's gather 480 us against 488 | A sender's read is bound by B's cost an entry (each of a `GATHER`'s tile reads decoded and checked), not by requests in flight | No: the entry's cost, not the cap | PL [W2 a sender's read](performance-log.md#w2-what-a-senders-read-costs-and-what-it-is-worth-2026-11-13-card-0) |
| A gather's reads as one tight loop a tensor row (`record::Sink::row`, B's `planned_row`) | 253-264 cycles a 2,112-byte tile against 260 per tile (`1794610582`, `1794610619`); its code overflowed the `profile` + `fast-reads` B image by 408 bytes | An `A` row is four tiles: the loop's call, prologue and cursor cost back what keeping the state in registers saved | Strips whose tiles are contiguous on a channel (fewer, larger reads), where a row is one request | PL [W2 cheaper gather](performance-log.md#w2-a-cheaper-gather-the-send-ahead-kept-and-bs-code-placement-2026-11-14-card-0) |
| W2 multicast: two `A` senders a row, by chunk parity | 10x12 H1 61.9 -> 57.3 TFLOPS; with `A`'s reads skipped 90.2 -> 68.5 | Each parity's sender waits for the other's strips: more units in lockstep, no shorter strip | No | PL [W2 probe](performance-log.md#w2-the-2-d-operand-multicast-probe-2026-11-13-card-0) |
| W2 multicast: two `A` senders a row, each half of every strip's rows | 10x12 H1 61.9 -> 57.4 TFLOPS (reads skipped: 90.1, unchanged) | Half the reads a sender, no faster: one unit's read rate is not the bound | Code deleted | PL [W2 probe](performance-log.md#w2-the-2-d-operand-multicast-probe-2026-11-13-card-0) |
| A capture's programs packed in the program cache (`program_cache::Policy::Packed`: below the region's end or a protected program, evicting the fewest held bytes), so a block's largest program finds a run (`[4,8,12]` at 128 rows, ~0.8 ms a chunk) | Placed the candidates first fit refused; the 1.7B's prefill 27.86 -> 31.17 ms at 128 tokens (+11.9%), +3.9% / +3.2% at 256 / 1,000, -1.7% at 512; 153.6 against 147.6 MB of programs restored (`1795038151`, `1795039043`) | Other traces' held programs evicted under the packed window come back at every replay (~1.25 ms a MB) | A placement that keeps every trace a generation replays resident (restores, not room, are what a layout costs) | PL [a capture's programs](performance-log.md#w2-a-captures-programs-in-the-program-cache-the-capture-clear-kept-packing-killed-2026-11-19-card-0) |
| BestFit and TopDown placement in the program cache | On the capture clear, one run each: BestFit 26.96 / 43.11 ms at 128 / 256 tokens against 26.49 / 44.03; TopDown 18.67 / 26.48 / 44.25 against 18.50 / 26.49 / 44.03 at 32 / 128 / 256 (`1795047111`, `1795047509`) | Each trades one prompt for another as its restored bytes move (1.44 / 1.39 and 0.79 / 2.37 MB against 0.99 / 2.13): no rule wins every prompt | As above | PL [a capture's programs](performance-log.md#w2-a-captures-programs-in-the-program-cache-the-capture-clear-kept-packing-killed-2026-11-19-card-0) |
| `A` laid by row, read a row a request (`TT_ACT_ROWS`, `REF_BY_ROW`, `BSpan::of_rows`; [plan](../completed-plans/a-by-row.md)) | The 1.7B's prefill **+4.8% at 256 tokens, +3.4-6.4% at 512-2,000**, decode +0.4-1.0%, ViT-Tiny +62%, ResNet-18 +43% (ABBA, card 0, performance contract); the strip probe had read `A` 4.1x faster | On the card a 256-token chunk 40.36 -> 42.11 ms: the products' requests fell 2.6x (192,000 -> 75,072) and their `A` bytes 298 -> 168 MB, yet they ran **+2%**: `A`'s request cost was not what bound them in the model. Elementwise ops on a tensor laid by row ran 25-27% slower (`tt_silu_mul`, rope + cast: a unit's tiles of a row on one channel, not eight). The vision models lost on the host: a by-row tensor skips the DMA transfer path, tile by tile | A product shown bound by `A`'s requests *in a model* (its span with them skipped, not a strip probe), and a layout that keeps a unit's elementwise tiles on several channels (e.g. a row over a few channels, without a per-tile test in the cursor) | PL [`A` laid by row killed](performance-log.md#w2-a-laid-by-row-killed-the-cards-products-no-faster-its-elementwise-ops-slower-2026-11-19-card-0) |
| An offline replay of a program-cache log to bound placement policies (`program_cache::replay`) | Faithful under the recording's own policy; predicted `Packed` 133.3 MB restored where it restored 153.6 live | A refusal makes the session clear and retry or take another candidate, which the log does not hold: across policies the replay diverges | A replay that models the session's reaction to a refusal, checked against a live run of a second policy | PL [a capture's programs](performance-log.md#w2-a-captures-programs-in-the-program-cache-the-capture-clear-kept-packing-killed-2026-11-19-card-0) |
| Short-chunk products spread over the grid (blocks on 88-120 units at 128-256 rows; never built, mapped by `prefill_map`) | 1.7B at 128 rows: 668 against today's 576 us a layer with every gather, 498 against 336 with `A`'s gathers skipped (`1794928260`-`1794938195`) | A narrower row block re-reads the weight; pulled blocks pay `A`'s handoff even with 6x fewer `A` bytes. Only the gather-free kernel gains from the grid | Only once `A` and `B` reach the units without per-unit reads (the gather-free 172 against 274 us) | PL [short-chunk products mapped](performance-log.md#w2-short-chunk-products-mapped-before-building-spreading-refuted-as-cost-the-lever-2026-11-17-card-0) |
| A holder's credits as one run (`CREDIT_RUN`) | Within noise | Retired from firmware | No | PL [credits as one run](performance-log.md#f4b1-a-holders-credits-as-one-run-no-gain-2026-10-29-cards-0-and-1) |
| Pull in batched attention products | 0.4-2.0% (kill < 3%) | Kill fired | No | PL [F4b's leftovers](performance-log.md#f4bs-leftovers-the-batched-pull-bounded-the-eager-slowdown-located-2026-10-31-card-0) |
| Measured blocks for eager products | Eager training 1.5-2.9x slower | Eager runs `Auto`'s block | No | DC §13 |
| Static FP32 pull | ResNet-18 9.7% slower | Never pull unmeasured | No | DC §13 |
| Re-weighed planner model | Lost 14-22% on some shapes | Reverted; replaced by measured blocks | No | PL [larger GDDR blocks](performance-log.md#f4b1-larger-gddr-blocks-the-planners-block-not-reads-binds-a-packed-b-2026-10-29-card-1) |
| Direct `UnpackToDst` reload beside running `MVMUL`s (F5.B1) | Wrong results on silicon | Hardware hazard | Never | PL [F5](performance-log.md#f5-dst-subblocks-and-half-sync-2026-10-30-card-0); `c52094e` |
| P7, opt-in LoFi / HiFi2 for prefill | With an F32 `B`, LoFi no faster (14.57 against 14.95 TFLOPS); with a BF16 `B`, 1.18-1.35x. Re-measured 2026-11-09 (F32 `A`, BF16 `B`, slope-timed): LoFi within 2% of HiFi4 at 35-56 TFLOPS; with a BF16 `A` and BFP8 `B`, LoFi 1.04-1.53x the reference | Not built: unpack of F32 `B` bound it, and it gave up bits | **(revisit, first)** under the performance contract: BF16/BFP operands remove the F32 unpack bound. tt-metal reaches 240 TFLOPS BF16-HiFi2 and 470 BFP8-LoFi on p150 | [prefill-operand-reuse.md](../plans/prefill-operand-reuse.md) P7 |
| Derived fidelity (fewest phases keeping every edge bit) | HiFi4's bits until a product overflows FP32 | Opt-in contract | Fold into the performance contract's fidelity rule | DC §4; `TT_DERIVED_FIDELITY` |
| Packer L1 accumulation as a default | Ceiling (reload skipped, 2026-11-09): 0-1.5% of a product under an FP32 `A`; up to 24% under a BF16 `A` at HiFi2/LoFi, while a packed `A` took faces. Re-read with a packed `A` whole in `SrcB` (2026-11-10, card 0 `1794330574`): at most 2.5% of a product (one row 4.5%, noise about that size), none on the 1.7B's 512-row chunk | Reorders the sum (G3); below the big-bet rule's 3% once packed tiles run whole | **(owner's call)** the roadmap's W1 box stands until the owner moves it here; retry when a product is shown bound by its `Dst` reloads (deeper `K` chunks, a faster kernel) | DC §11; PL [W1 bounded](performance-log.md#w1-bounded-the-performance-contract-on-this-stack-before-any-plumbing-2026-11-09-cards-0-and-1), [W1 `SrcB` whole](performance-log.md#w1-a-packed-tile-whole-in-srcb-a-bf16-a-past-the-fp32-as-rate-2026-11-10-card-0) |
| H13, the fast-prefill contract (BF16 activations, HiFi2, packer L1 accumulation), predicted >= 1.3x | 1.7B 512-row chunk 1,862 -> 1,984 us (0.94x); with the reload skipped 1,822 (1.02x). Re-measured 2026-11-10 with a packed `A` whole in `SrcB` (card 0, `1794330574`): 1,844 -> **1,448 us (1.27x)** at BF16 x BF16 HiFi2; 1,373 (1.34x) with BFP8 weights; the reload's part ~0 | Killed (< 1.15x) on 2026-11-09: a packed `A` took the faces pair order. **The kill no longer fires;** the gain is the BF16 activations' (W1), not the accumulation's | **(retried)** its products now clear the kill; it lands as W1's BF16-activation boxes, measured end to end then | PL [W1 bounded](performance-log.md#w1-bounded-the-performance-contract-on-this-stack-before-any-plumbing-2026-11-09-cards-0-and-1), [W1 `SrcB` whole](performance-log.md#w1-a-packed-tile-whole-in-srcb-a-bf16-a-past-the-fp32-as-rate-2026-11-10-card-0) |

## Batched decode (W3)

| Approach | Result | Why dropped | Retry only if | Evidence |
|---|---|---|---|---|
| One-tile-row products at 32 rows: `A` pulled from holders in the pull's original order (the holder credits after its whole `GATHER`, the reader copies `A` before it gathers `B`) | The 1.7B's products a step at `m` = 32, BF16 x BFP8: 9.33 ms unshared, 17.96 / 14.43 / 13.09 / 12.16 / 12.77 at 4 / 8 / 16 / 32 / 48 holders (`1795230106`-`1795230203`) | The meter: a reader waits for its holder's `A` **and `B`** (26 of its 62 us issuing qkv's reads), then copies, then reads its own `B`. Replaced, not kept as an option: one-tile-row products pull with `A` early (`Share::early`: the holder gathers `A` alone and credits first; the reader gathers `B` first), measured per product, batch 32 24.06 -> 22.52 ms | No: `A` early is the form kept | PL [W3 `A` re-reads](performance-log.md#w3-p1-the-bound-on-the-products-a-re-reads-at-batch-32-2026-11-21-card-0) |
| RMSNorm's statistic over a batch's tile row dealt in groups of 4, 8 or 16 rows a job (`Session::set_rms_rows`), each job reading only its rows (two face-row runs a tile) into rows `0..n` of its slots and running the `n`-row programs | Bit for bit (ttsim gate over primed L1, a misrouted group caught), but slower on card 0, `[32, 2048]`: the statistic 51.6-55.5 us against 29.0 for the tile row's one job (the norm 60-64 against 36.2); `[8, 2048]` 51.7-53.1 against 21.6 | A job reads 128 entries of 256-1024 bytes, ~0.33 us each (the entry-bound rate `Session::rms` already names): the reads alone outweigh all the kernel work saved. Knob, probe and gate deleted | A job of rows reads whole tiles (one `READ_RUN`) and its programs start at its first row group (a row offset in `reduce::row_offsets`'s programs): bounded at ~0.6-0.8 ms of the batch-32 step (each job still reads the whole 256 KB tile row), so only after attention's kernel | PL [W3 repacks and RMSNorm](performance-log.md#w3-p1-attentions-repacks-and-rmsnorms-statistic-at-batch-32-2026-11-21-card-0) |
| Attention's jobs of `G` heads dealt by job count, not head count (2026-11-24): `ceil(items / G)` jobs round robin; then every unit the same number of jobs with the first runs larger; then the fewest jobs a unit with the extra heads on the first units, or spread | Round robin: Step(256) put 12 heads on 16 units against 9, 128-token prompts at batch 32 24.84 -> 25.78 ms. Equal jobs: batch 8's Step(512) put 4 heads on 8 units against 3, 256-token prompts 19.63 -> 20.91 ms, the probe 196 against 160 us. Fewest jobs: the probe at 1,024 items and `l` = 512 505-513 against 470-480 us | A unit's time is its heads, so a deal must cap them at `ceil(heads / units)`; past that, which units hold the larger jobs moved the probe ~5% in opposite directions at short and long context, unexplained. Kept: equal jobs, the extra heads spread, sizes rotated (`attention::deal`) | Measured in the capture (the plan's box "the deal measured in the capture"), not in the eager probe, whose `G` differs at `l` <= 256 | PL [W3 attention several heads a job](performance-log.md#w3-batched-decode-attention-several-heads-a-job-2026-11-24-card-0) |

## Firmware

| Approach | Result | Why dropped | Retry only if | Evidence |
|---|---|---|---|---|
| `opt-level = 2` for the movers (V-series 2026-10-13 said "free") | 2026-11-06 (H16b): ResNet-18 1.9% and prefill 1.2% slower | October's equal speed no longer holds | No | PL [firmware diet](performance-log.md#the-firmware-diet-bs-room-180---10356-bytes-at-the-same-speed-h16-and-h17-killed-2026-11-06-cards-0-and-1) |
| `opt-level = s / z` | Mover 1.5-1.7x slower per entry, roles' push ~7x | Too slow | No | [firmware-architecture-review.md](../proposals/firmware-architecture-review.md) |
| H16a, a hot window in B (`SELECT_ROWS` and padding fill out of `run_record`) | Within noise, 632 bytes larger | Reverted | No | PL firmware diet |
| V1a, refusing the other direction's ops before decode | -4 bytes on B, +96 on NC | LLVM already shared the arms | No | [firmware-architecture-review.md](../proposals/firmware-architecture-review.md) |
| Writing only the NIU registers that change | +21 cycles an entry | The comparison costs more than the writes | No | [performance-scoreboard.md](performance-scoreboard.md) "Per-request cost" |
| X6, the mover's NIU fast path | 3-4% an entry | Entry cost is software, not MMIO. Opt-in | Delete if unused | PL X6 |
| `.ttinsn` fused push, parked 2026-10-10 to 10-25 | 2.77x on push-bound kernels | Parked until its trigger fired, then **shipped** | — (kept: a deferral, not a failure) | [ttinsn-push.md](../completed-plans/ttinsn-push.md) |
| B's and NC's per-chunk code placed on purpose (2026-11-14): `exec` split hot / cold behind per-op decoders, the rare record arms out of line, `.text.chunk` first in every image, the roles' batch code too | 1.7B decode step -1.5 to -2.1% (ABBA, `1794620981`-`1794622987`); the plain product unchanged at its chosen block; `dm_b` +3.1 KiB (tightest build room 4,424 -> 1,244), `dm_nc` `profile` room 3,708 -> 764 | Not worth the image room. Its premise, "B's placement moves a product 20%", was the measured block choice differing between processes | B's image has room to spare (W9's loadable cold families), or the decode step is bound by B's per-entry cost | PL [placement tried and reverted](performance-log.md#the-movers-per-chunk-code-placement-tried-and-reverted-what-moved-the-plain-product-2026-11-14-card-0) |

## Model-scale ideas rejected on arithmetic

| Approach | Result | Why dropped | Retry only if | Evidence |
|---|---|---|---|---|
| Weights resident in L1 (Cerebras-style) | ~63 cards in F32 for the 1.7B | Rejected on arithmetic | Only for models under ~150 MB across a mesh | [sram-residency-and-multi-card-decode.md](../proposals/sram-residency-and-multi-card-decode.md) |
| Prefill and decode on different cards using X9 | — | Parked use withdrawn with X9 | With disaggregated serving (after batched decode) | R@2026-11-08 2b |

## Knobs to delete

These opt-in switches belong to rows above and are still read by the code as of 2026-11-09. Each should be removed
with its code path ([tt-metal-parity.md](../plans/tt-metal-parity.md) W6, the sunset rule):
- `TT_ADD_RMS_NORM`
- `TT_FOLLOW_RUNS`
- `TT_SOFTMAX_ROWS`
- `TT_BF16_PLANS`
- `TT_IDLE_AHEAD_EARLY`
- `TT_STREAM_HANDOFF` and `TT_PREFETCH_SECOND`, if any reader of them remains
- `TT_TRACE_ARENA`
- any `TT_PROBE_*` hook whose gate is gone

Check each with `grep -rn` before deleting. `TT_EDGE_CREDITS` and `TT_OPERAND_REUSE=pull` stay until their revisits
are decided.
