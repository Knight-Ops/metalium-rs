# Performance log

History and evidence, not current status. Current numbers, the measurement method
and the stated bottlenecks are in [performance-scoreboard.md](performance-scoreboard.md).
Sections here were appended as they were measured; each section keeps its own date
and run IDs. Newest dated sections come first, then the undated baseline sections
(streaming rollout, GDDR6, core path, Ethernet) and the 2026-10-03 reader/writer split.
The chronology is the [Change log](#change-log).

## Index of sections

| Section | Date | Note |
|---|---|---|
| [Change log](#change-log) | 2026-10-02 to 2026-10-10 | table newest first, then dated `###` subsections (2026-10-04, 2026-10-06) |
| [Inkling 2 Mini: the loop's baseline profile](#inkling-2-mini-the-loops-baseline-profile-2026-12-08-cards-0-and-1) | 2026-12-08 | 79.7 / 90.6 ms profiled and ablated: floors 11%, a coupled valley, the ranked cards in inkling-loop.md |
| [A trace build cut](#a-trace-build-cut-2026-12-08-cards-0-and-1) | 2026-12-08 | Qwen4's two-card build 388.8 -> 214.7 s and four layers 56.5 -> 36.3 s, every digest unchanged: both cards end captures at once, streams stored by DMA, plan passes not stored, analysis linear and parallel. Fewer warm-ups killed: they change trace words ([trace-build.md](../plans/trace-build.md)) |
| [A trace build by sub-stage](#a-trace-build-by-sub-stage-2026-12-07-cards-0-and-1) | 2026-12-07 | Qwen4 warm builds taken apart. Store is the BAR at 0.14 GB/s plus host encoding. Analysis is `Dependencies`, roughly linear in entries. Two cards end captures one after the other. Plan passes are stored and dropped. Warm-ups keep nothing. Per-replay host streaming bounded at 8.6-11.6% of a step ([trace-build.md](../plans/trace-build.md)) |
| [Startup: a load and a build by stage, choices kept, weights packed on the host](#startup-a-load-and-a-build-by-stage-choices-kept-weights-packed-on-the-host-2026-12-07-card-0) | 2026-12-07 | `burn_tt::startup`: Qwen4's first four layers' build 121.7 s was 64.6 s one-row-tile measurement; kept across processes 120.3 -> 55.7 s; BFP packed on the host and the decode parallel, load 46.0 -> 15.6 s; Inkling one card 251 -> 62.8 s; the same logits' distance |
| [Serving: `tt-serve` end to end, and Inkling's served context](#serving-tt-serve-end-to-end-and-inklings-served-context-2026-12-04-cards-0-and-1) | 2026-12-04 | OpenAI's chat API over the traced generator: the 1.7B 32 tokens in 0.25-0.26 s a request (one card and two); Inkling 2 Mini on two cards at 2,048 positions, 8-token chunks: decode 90.9 ms, prefill ~16 tokens/s, a sampled step 66.5 s |
| [G2.2: a convolution's row sum and a column in a chain](#g22-a-convolutions-row-sum-and-a-column-in-a-chain-2026-11-30-card-0) | 2026-11-30 | `tt_kernels::sfpu::chain::SUM_ROWS` and column broadcasts: Inkling 2 Mini decode 80.79 -> 78.92 ms (−2.3%, under the 3% line, landed by the owner), Qwen3.5-4B −0.7%, the 1.7B unchanged; the fuser's lead killed (+9%) |
| [G2.1: element-wise chains as single ops](#g21-element-wise-chains-as-single-ops-2026-11-29-card-0) | 2026-11-29 | `burn_tt::fusion::dag` + `tt_kernels::sfpu::chain`: Inkling 2 Mini decode 85.10 -> 80.78 ms (-5.1%), Qwen3.5-4B -0.3%, the 1.7B unchanged |
| [G2.0: small-op families bounded by the free-op probe](#g20-small-op-families-bounded-by-the-free-op-probe-2026-11-29-card-0) | 2026-11-29 | `TT_PROBE_FREE_OPS` (generic free-op bound): 1.7B batch 1 adds -3.5 to -4.2%, +`silu_mul` -4.6%; batch 32 adds -2.2%, +`silu_mul` -6.4%; Qwen3.5-4B (residency off) element-wise -14.5%, `float_mul` -5.2%, adds / subs / `silu_mul` alone -3.2 / -2.6 / -2.9%; prefill `norm_tail` -7.8% (128 tokens), -5.3% (256); Inkling 2 Mini element-wise -22.1%, `float_tanh` -2.3%; the built add+norm +0.6% on reference (deleted); card 0 |
| [W9: the card's go and the sync's read on silicon](#w9-the-cards-go-and-the-syncs-read-on-silicon-2026-11-29-card-0) | 2026-11-29 | the go: issue 100 -> 10 us at 120 units, but flat on one card's training step and +15% / +26% on the DP pair: killed. The sync's read: MNIST training 1.31-1.34 -> 1.14-1.15 ms (-13%), 784-128-10 -16%, DP MNIST 2.26 -> 1.74-1.80, the 1.7B batch-1 decode -3.2% |
| [W9: a replay's start and its sync, metered](#w9-a-replays-start-and-its-sync-metered-2026-11-29-card-0) | 2026-11-29 | the issue ~0.85 us a unit (107 us at 120 units, 97% the `CALL` stores) and the card's start skew the same; the sync 2.8 us a unit (341 us at 120), five uncached reads a drained queue. Start by the card's go and a read a unit built; silicon pending |
| [A sync, a read a unit](#a-sync-a-read-a-unit-2026-11-29-card-0) | 2026-11-29 | a drained queue's poll one uncached read, not five: MNIST training 1.31-1.34 -> 1.14-1.15 ms a step (-13%), 784-128-10 1.11-1.12 -> 0.91-0.96 (-16%), the transformer flat, the 1.7B batch-1 decode 7.81-7.82 -> 7.54-7.58 ms (-3.2%) |
| [F3: the writer's drain bounded](#f3-the-writers-drain-bounded-2026-11-28-card-0) | 2026-11-28 | which writes the next op leaves alone, per op and unit (the profile mode's new F3 ceiling): decode 0.8-2.2% of a step as an upper bound, 0.6-1.1% pro rata, on the 1.7B at batch 1 and 32 and Qwen3.5-4B; Qwen's 16-token prefill chunk 4.7-5.3% / 2.9-3.5%. Killed for decode, not built |
| [Data-parallel training over the cards' Ethernet](#data-parallel-training-over-the-cards-ethernet-2026-11-29-cards-0-and-1) | 2026-11-29 | MNIST 2.92 ms per 128 images over Ethernet (0.93x one card; host-staged 0.80x; predicted ~1.5x), the transformer 4.45 per 8 (1.70x); bit for bit the host-staged runs |
| [Data-parallel training on two cards, host-staged](#data-parallel-training-on-two-cards-host-staged-2026-11-29-cards-0-and-1) | 2026-11-29 | W10 B14: `tt-mnist --data-parallel 0,1`; MNIST 3.97 ms per 128 images (0.68x one card's throughput, predicted 1.1x: K3 fires), the transformer 4.77 per 8 sequences (1.58x); gates bit for bit |
| [F2: an Ethernet hop and a two-card exchange, device-driven](#f2-an-ethernet-hop-and-a-two-card-exchange-device-driven-2026-11-29-cards-0-and-1) | 2026-11-29 | E1 queue mode, no host a transfer: a hop 1.41 / 1.58 / 1.96 / 4.16 us at 4 / 8 / 16 / 64 KiB, an exchange round through Tensix credit words **2.46 / 2.63 / 3.00 / 5.20 us**: kill criterion 1 passed at the E1 level (15 us); 22 GB/s a byte (store and forward); the bench's start fixed (`1795962449`); lost additions and a hung E1 were E1 on base firmware's NoC #0 (H1, confirmed; on NoC #1 40 of 40 clean, exchange 2.66 / 5.41 us); the mesh's traced exchange 38.72 us at 64 KiB (`1795962825`) |
| [B's read table read in place: the merge's 0.4 ms back](#bs-read-table-read-in-place-the-merges-04-ms-back-2026-11-28-card-1) | 2026-11-28 | the merged tree's +0.40 / +0.41 ms on Inkling 2 Mini bisected to main's `c8ec5e5` (a per-record copy of B's read table out of L1); the table kept in B's local data RAM and read in place: **85.2 / 91.6 ms** again, the gather's tile read 216.6 -> 213.6 cycles; card 1 |
| [`SILU` on a decode row's rows](#silu-on-a-decode-rows-rows-2026-11-28-card-1) | 2026-11-28 | Qwen3.5-4B's lone `silu` row-limited after the golden's re-bless: -0.14 / -0.16 ms a decode step (-0.4%) |
| [Inkling 2 Mini: broadcasts left to the kernels](#inkling-2-mini-broadcasts-left-to-the-kernels-2026-11-28-card-1) | 2026-11-28 | the model's `expand` copies (convolution lags, expert and router weights) left to the kernels' column broadcast: **85.2 ms** on `Tt` (from 91.5), 91.6 on `TtBackend` (from 97.9), the same tokens; phase 4 done at 108.5 -> 85.2; card 1 |
| [Inkling 2 Mini: long lanewise programs built for a decode row](#inkling-2-mini-long-lanewise-programs-built-for-a-decode-row-2026-11-28-card-1) | 2026-11-28 | `tanh`, `exp`, the scalar division and 13 other long SFPU programs built for a tile's rows up to 8: **91.5 ms** on `Tt` (from 94.6), 97.9 on `TtBackend` (from 101.0), the same tokens; the 1.7B and Qwen3.5-4B unchanged; card 1 |
| [Inkling 2 Mini: on fusion, its embedding, and an L2 clip one op](#inkling-2-mini-on-fusion-its-embedding-and-an-l2-clip-one-op-2026-11-28-card-1) | 2026-11-28 | the step on `Fusion<TtBackend>`; `TtBackend`'s BF16 embedding no longer widened (108.5 -> **101.0 ms**); the QK L2 clips one fused op on `Tt` (101.6 -> **94.6 ms**); the same tokens; the 1.7B and Qwen3.5-4B unchanged; card 1 |
| [D3b: edge credits at batch 32 and on Qwen3.5-4B, deleted](#d3b-edge-credits-at-batch-32-and-on-qwen35-4b-deleted-2026-11-28-card-0) | 2026-11-28 | fan 8 against off: the 1.7B batch-32 step +1.72 ms (+10%), Qwen3.5-4B decode +0.5%, its prefill -3.3%. Killed on its targets; the knob and `barriers::credit` deleted |
| [D1: one-tile-row products in streamed blocks](#d1-one-tile-row-products-in-streamed-blocks-2026-11-28-card-0) | 2026-11-28 | one-tile-row products (batched decode) measure blocks `[1, kq, nb]` beside unshared and the pull: the 1.7B batch-32 step 19.01 -> **17.28 ms (-9.1%)**, batch 8 15.67 -> 14.02 (-10.5%), every sequence bit for bit its batch-1 run; batch 1 unchanged by construction. Kept |
| [Inkling 2 Mini: attention with a bias and sinks, one op](#inkling-2-mini-attention-with-a-bias-and-sinks-one-op-2026-11-27-card-1) | 2026-11-27 | a key/value head's scores, bias, mask, sink softmax and `P V` on one unit: **108.5 ms** a step against 122.5 (-14.0 ms, the same tokens); the 1.7B and Qwen3.5-4B unchanged; card 1 |
| [Inkling 2 Mini: the routed products measured](#inkling-2-mini-the-routed-products-measured-2026-11-27-card-1) | 2026-11-27 | the routed products bound by their units' BFP4 compute and their ops' fixed costs; `gate`+`up` as one op -1.0 ms but blocked by planned residency; 120 units slower; phase dropped at 122.5 ms; card 1 |
| [Inkling 2 Mini: the router found once](#inkling-2-mini-the-router-found-once-2026-11-27-card-1) | 2026-11-27 | the ids found once a visit, handed to the routed experts, no `k`-th threshold; a gather of 8 indices a row one op: **122.5 ms** a step against 139.0 (-16.5 ms, the same tokens); the router 25.9 -> ~8.7 ms; card 1 |
| [Inkling 2 Mini: a residency region above `DATA`](#inkling-2-mini-a-residency-region-above-data-2026-11-27-card-1) | 2026-11-27 | `DATA`'s top has no room at `K` = 2304, so the region goes above it (the trace arena): **139.0 ms** a step against 143.1; the 1.7B and Qwen3.5-4B unchanged |
| [D2: the shipped read mode, safe against `fast-reads` against the guard](#d2-the-shipped-read-mode-safe-against-fast-reads-against-the-guard-2026-11-27-card-0) | 2026-11-27 | ABBA (safe, fast, guard, guard, fast, safe) on the 1.7B at batch 1 and 32 and Qwen3.5-4B: `fast-reads` -1.4% on a 32-token 1.7B prefill, -1.3% on the batch-32 step, -0.8% on Qwen's prefill, +0.3% on the 1.7B's batch-1 step; the guard costs nothing measurable. No workload clears 3%: the default stays safe |
| [Residency's planner scaled; Inkling with residency](#residencys-planner-scaled-and-inkling-2-mini-with-residency-2026-11-26-card-1) | 2026-11-26 | the planner's plans unchanged, from minutes to under a second a capture; Qwen3.5-4B's trace build 905 -> 140 s; Inkling 2 Mini with residency **143.2 ms a step** (146.2 off, ABBA); card 1, `1795717959`, `1795719064`-`1795720545`, `1795720978` |
| [Inkling 2 Mini routed](#inkling-2-mini-routed-the-experts-chosen-on-the-card-read-alone-2026-11-26-card-1) | 2026-11-26 | traced, routed MoE (top-k on the card, `GATHER_INDEXED`), BFP4 experts: **146.3 ms a step** at batch 1, from 312.1 dense (-53%); the MoE 44 ms of a 158.6 ms step, the router 25.9 of it; fusers worth up to ~45 ms, fused attention ~12-20; card 1, `1795710240`, `1795711095` |
| [A gather row in one small loop](#a-gather-row-in-one-small-loop-2026-11-26-card-0) | 2026-11-26 | B reads a gather row's whole tiles in one out-of-line loop with its endpoints looked up once (`record::Sink::row`, `dm::ReadTable`): a `GATHER` tile read 265.9 -> 214.8 cycles (safe), 246.1 -> 181.6 (`fast-reads`). H1 LoFi 98.0 -> 100.0 TFLOPS, the 512-row gate\|up 83.3 -> 88.7, `[7,8,7]` multicast 80.7 / 86.1 -> 82.7 / 89.4; the 1.7B prefill -1.4% / +0.3% / -1.1% at 32 / 256 / 1,000 tokens, decode flat. Landed |
| [A gather's tile read taken apart: the expansion, not the checks](#a-gathers-tile-read-taken-apart-the-expansion-not-the-checks-2026-11-26-card-0) | 2026-11-26 | a `GATHER` tile read 246 cycles (`fast-reads`; safe 266): its checks ~17, its NIU issue ~76, the record's expansion ~149; a host-encoded per-tile `READ` 99. Sealing records (W9 P4) would remove only the checks (<1% of a product): bounded out; the expansion is the cost |
| [G1 levers 1-3: one entry a strip; rows and the gather-ahead bounded out](#g1-levers-1-3-one-entry-a-strip-rows-and-the-gather-ahead-bounded-out-2026-11-26-card-0) | 2026-11-26 | a strip a rectangle in one NC entry: a column's multicast 24.9 -> 38.4 GB/s a receiver, a row's 12.8 -> 19.1, products +0-1% (`[7,8,7]` 80.7 / 86.1): the sender's NC was off the critical path. Rows that do not straddle the gap and W2's (2) bounded under 1% (the packing tail ~4 us of a 530 us pipe). The `A` senders' gathers bind (~12 us a strip; without them +9% / +17%) |
| [G1: the multicast's own rate, and deep-`kq` blocks at large sides](#g1-the-multicasts-own-rate-and-deep-kq-blocks-at-large-sides-2026-11-26-card-0) | 2026-11-26 | NC pays ~0.47 us a request (16 KiB at most): one stream ~34 GB/s; a column's multicast 25 GB/s a receiver, a row's 13.7 (two rectangles around the non-Tensix columns). Multicast at `[7,8,7]` **80.5 / 85.1 TFLOPS** (H1, 10x12), the best HiFi2 product yet (unicast 71.1, `[7,4,9]` multicast 76.0); LoFi still loses (98.0 unicast) |
| [G1 step 0: single-sender multicast at deep-`kq` blocks](#g1-step-0-single-sender-multicast-at-deep-kq-blocks-2026-11-26-card-0) | 2026-11-26 | H1 on 10x12 `[4,16,4]` **48.6 / 52.6 TFLOPS**, `[2,16,8]` 43.9 / 57.1, against `[7,4,9]`'s 76.0 / 91.6: a deep `kq` does not rescue the senders. The kernel runs 26% of a unit's pipe; a strip (64 tiles) takes its sender ~8 us to gather and ~6.6 us to multicast, in series, against ~9 us of its row's kernel; without any sender's reads 62 |
| [Deep-`kq` blocks in the measured choice; an unresolved time no longer wins](#deep-kq-blocks-in-the-measured-choice-an-unresolved-time-no-longer-wins-2026-11-26-card-0) | 2026-11-26 | `[8,8,6]`, `[6,8,8]`, `[7,8,7]`, `[8,8,5]` (A pulled) added: `[2048,8192]@[8192,2048]` LoFi 804-822 -> 735 us (-9-11%); the 1.7B's prefill at a 2,048-position cache 43.95 -> 43.45 ms at 256 tokens, 196.43 -> 193.96 at 1,000 (-1.2%, -1.3%; ~0.6-0.8% net of restored programs), decode unchanged. A candidate timed "0.0 us" had won `qkv` at 256 rows (+2.3%): fixed |
| [H23 bounded: the per-`B`-tile base rewrite](#h23-bounded-the-per-b-tile-base-rewrite-2026-11-26-card-0) | 2026-11-26 | with no base rewrite between a subblock's `B` tiles (wrong by design), gathers skipped: H1 `[4,16,4]` 183.9 / 209.7 -> **219.9 / 256.4 TFLOPS** (+20% / +22%), `[2,16,8]` +21-24%, `[8,4,9]` +11%; T0's words 183k -> 40k, then T1 and T2 set the pace. An address counter stepping `B` is H23's build |
| [Review K1 bounded: a deeper `kq` lifts the kernel's ceiling, the accumulation does not](#review-k1-bounded-a-deeper-kq-lifts-the-kernels-ceiling-the-accumulation-does-not-2026-11-26-card-0) | 2026-11-26 | with the gathers skipped, today's reload and two FP32 sets: H1 `[4,16,4]` / `[2,16,8]` **183.9 / 209.7 TFLOPS** against `[8,3,9]`'s 111.1 / 121.7, bit for bit; the reload costs ~7% there, so packer L1 accumulation is bounded at +7-8% before its read-modify-write (2-5x a plain pack): below its line. Small blocks re-read their operands: with gathers 21-61 |
| [Review K2: the instruction census; the reload and the packs bind, not the feed](#review-k2-the-instruction-census-the-reload-and-the-packs-bind-not-the-feed-2026-11-26-card-0) | 2026-11-26 | T0's ~15 words a pair are two thirds the reload's configuration switches; skipped with the gathers, the reload's removal lifts the kernel's ceiling **1.28-1.53x** (H1 111.0 / 138.2 -> 170.3 / 177.5 TFLOPS), the default 0-2%. T2's pack loops under the `MOP` cut its words 38% for no time (killed): the packer's FP32 packs a chunk bind next |
| [Review K0: the GEMM kernel's roles metered; its feed binds](#review-k0-the-gemm-kernels-roles-metered-its-feed-binds-2026-11-26-card-0) | 2026-11-26 | with the gathers skipped (H1 111.0 / 138.2 TFLOPS) T0 pushes ~15 words a K-tile pair (HiFi2; ~11 LoFi) at 5.5-5.9 cycles a word, unchanged by fidelity, and T2 ~11 at 7.7-8.3: each pushes ~90% of the pipe; retiring batches 2-3%, drains ~1%, the reload 0-2%. LoFi multicast (91.6 against 98.0) loses because the kernel outruns its senders' strips (readers wait 987 of 1,546 us on credits) |
| [Review D0: batch-1 decode at BFP8, what binds now](#review-d0-batch-1-decode-at-bfp8-what-binds-now-2026-11-26-card-0) | 2026-11-26 | the 1.7B's Step(64) 7.66 ms on the card: the products read 2,044 MB at **402 GB/s in their spans** (79% of 512; T0 starved 63-75%, no role's feed binds), within 0.044 ms of their ideal deal; the 152 other ops 2.73 ms for 26 MB, barriers 1.67 ms. The review's "products request-starved at ~50%" is the whole step's average |
| [Inkling 2 Mini on card 1](#inkling-2-mini-on-card-1-traced-a-dense-moe-and-where-its-step-goes-2026-11-25-card-1) | 2026-11-25 | traced, dense MoE, BFP4 experts: **312 ms a step** at batch 1; the experts' products 25%, their activation chains 23%; the sparse MoE worth ~156 ms, the fused attention ~20-35 ms; card 1, `1795647097`, `1795650717` |
| [W3: attention's read rate metered; the mask read once a unit](#w3-attentions-read-rate-metered-the-mask-read-once-a-unit-2026-11-24-card-0) | 2026-11-24 | at batch 32's Step(512) the op reads 178.6 MB a layer, not 134: 39.9 MB is the mask, read again by every job. The 1.47x spread of reads alone is by grid row (408 -> 194 us down the rows), not by channel; a lower cap evens the units but not the op (R1a not built). The mask read once a unit: the probe 480.6 -> 437.2 us, but in the model the mask is no GDDR read, so the batch-32 step 28.96 -> **28.47 ms** (-1.7%, under the 3% line, kept by the owner), batches 8 / 16 -1.6 / -1.9% at 256-token prompts, batch 1 unchanged. A refused capture's retry no longer inherits its failures |
| [W3: A2 bounded, the next job's reads ahead](#w3-a2-bounded-the-next-jobs-reads-ahead-killed-before-building-2026-11-24-card-0) | 2026-11-24 | killed before building: at batch 32's Step(512) the reads alone are 456 of 482 us in a capture's arena (bound 26.4 us a layer, 0.63 ms a step, 2.2%); Step(256) and batch 8 2.2-2.6% (3.7% at batch 8's Step(256)). With every unit reading at once the keys and values move at ~294 GB/s, the slowest unit's reads 1.44x the mean's; a unit's reads and kernels alternate, but other units read meanwhile. Next: attention's read rate and the units' spread, then the attended length |
| [W3: batched decode attention, several heads a job](#w3-batched-decode-attention-several-heads-a-job-2026-11-24-card-0) | 2026-11-24 | a job of `G` heads, each kernel over every head's tiles, bit for bit; every unit `ceil(heads / units)` heads or one fewer, in the same number of jobs. Batch-32 decode step **20.91 / 24.84 / 34.02 -> 18.96 / 23.26 / 28.96 ms** at 32 / 128 / 256-token prompts (1,687 tokens/s; 1.31x tt-metal at short context, 0.86x at 256); batch 16 -2 to -5%, batch 8 -1 to -3% but +2.0% at 256-token prompts. The probe at 1,024 items: 178 -> 106 us at `l` = 64, 556 -> 484 at 512, where reads are now most of it (A2 next). A capture refused for programs scattered between other traces' is taken again in a cleared cache |
| [W3: several prompts in one prefill chunk](#w3-several-prompts-in-one-prefill-chunk-2026-11-23-card-0) | 2026-11-23 | a chunk of every prompt a replay (`[B, c]`), written into each sequence's block of the batch cache: batch 32 prefill 782.8 -> **171.7 ms** at 32-token prompts, 1,016 -> 410.5 at 128; end to end 976 -> **1,375** and 793 -> 1,037 tokens/s; 256-token prompts still one at a time (32 x 256 rows do not capture: programs past a unit's program cache); decode unchanged |
| [W3: batched prefill and decode at long prompts, end to end](#w3-batched-prefill-and-decode-at-long-prompts-end-to-end-2026-11-21-card-0) | 2026-11-21 | end to end at batch 32 252 / 240 / 213 tokens/s at 32 / 128 / 256-token prompts (decoding 1,530 / 1,288 / 942): the prefill was ~80%, the join, now a block copy: **976 / 793 / 563 tokens/s**, the batch-32 prefill 6.82 -> 0.78 s. Of a sequence's prefill the chunk replay is 18.5 ms; the join (48 copies of the batch cache and row scatters) and its host jobs the rest, growing with the cache (1.87 s at 1,024 tokens, 4,096 positions, against 0.19 s). Batch 8 at 4,096 positions runs out of GDDR in the join |
| [W3 P1: attention's repacks and RMSNorm's statistic at batch 32](#w3-p1-attentions-repacks-and-rmsnorms-statistic-at-batch-32-2026-11-21-card-0) | 2026-11-21 | batch 32 22.52 -> **20.88 / 20.92 ms** (1,530 tokens/s): attention reads `q` and writes its rows in place (-1.62 ms); RMSNorm's statistic in groups lost (~52 against 29 us) and was deleted; rule 1 met (20.9 > 15.4) |
| [W3 P1: RoPE and the greedy pick at `B` rows](#w3-p1-rope-and-the-greedy-pick-at-b-rows-2026-11-20-card-0) | 2026-11-20 | 1.7B decode step (performance contract) at batch 32 **46.9 -> 24.0 ms, 1,332 tokens/s** (tt-metal 1,289), batch 8 32.4 -> 18.1; batch 1 unchanged. The first profile's cache-write and head causes corrected: a BF16 halfword repack of the composed RoPE's keys, and the composed pick's index table built every step |
| [W3 P1: the 1.7B at batch 1, 8, 16 and 32 through today's ops](#w3-p1-the-17b-at-batch-1-8-16-and-32-through-todays-ops-2026-11-19-card-0) | 2026-11-19 | decode step (performance contract) **7.79 / 32.4 / 37.1 / 46.9 ms** at batch 1 / 8 / 16 / 32, 682 tokens/s at 32 (tt-metal 1,289). Each sequence bit for bit its batch-1 run. The batch-32 profile: cache write 9.3 ms, head with the pick 11.4, products 12.9, RoPE ~6, attention 4.8. A BF16 `copy_into` as whole tiles: a batch-8 prefill 889 s -> 1.4 s |
| [W3 P0: the 1.7B's products at 1, 8, 16 and 32 rows](#w3-p0-the-17bs-products-at-1-8-16-and-32-rows-2026-11-19-card-0) | 2026-11-19 | products a step (BF16 x BFP8): **6.93 / 9.30 / 9.35 / 9.34 ms** at `m` = 1 / 8 / 16 / 32. Fidelity moves nothing at 32 rows (HiFi4 = HiFi2 = LoFi within 0.1%), so the contract stays at HiFi4. The +2.4 ms is one row to more than one (the packed row, prefetch and streamed `K` are `m` = 1 only; `down` 71 -> 136 us), not the batch |
| [W2: `A` laid by row killed](#w2-a-laid-by-row-killed-the-cards-products-no-faster-its-elementwise-ops-slower-2026-11-19-card-0) | 2026-11-19 | P4 lost: the 1.7B's prefill **+4.8% at 256 tokens, +3.4-6.4% at 512-2,000**, ViT-Tiny +62%, ResNet-18 +43% (ABBA). On the card the products' requests fell 2.6x and they ran +2%: `A`'s requests did not bind them in the model; elementwise ops on tensors laid by row lost 25-27% (a row's tiles on one channel). The vision models lost on the host (no DMA path). Deleted |
| [W2: default prefill chunks for a cache's length](#w2-default-prefill-chunks-for-a-caches-length-2026-11-19-card-0) | 2026-11-19 | `Shapes::for_cache`: `64,128,256` under 2,048 positions, then powers of two to 1,024 under the scores' cap and half the cache. At 2,048 positions 512 / 1,024 / 2,000-token prompts **-9.0 / -11.5 / -14.1%** (ABBA), short ones within noise. Killed by the 0.5% line under 2,048: a chunk past 256 costs a 256-token prompt ~1% there (more programs restored), for 11-13% at 496-1,000 tokens. A chunk the cache's length loses everywhere. Not for Qwen3.5's row-stepped DeltaNets |
| [W2: a capture's programs in the program cache](#w2-a-captures-programs-in-the-program-cache-the-capture-clear-kept-packing-killed-2026-11-19-card-0) | 2026-11-19 | a capture begins in a cache cleared of what no trace holds: the bench's second build no longer inherits the first's scattered addresses (an intermittent refusal), and the 1.7B's 128-token prefill **27.71 -> 26.49 ms** (-4.4%, ABBA; 1.85 -> 0.99 MB of programs restored a generation), the rest within 0.25%. Packing a capture's programs lost live (+11.9% at 128 tokens), BestFit and TopDown trade one prompt for another; all three deleted, with the offline replay (faithful only under the recording's own policy). A replay pays ~1.25 ms a MB restored |
| [W2: short-chunk follow-ups](#w2-short-chunk-follow-ups-gateups-choice-as-request-bound-and-512--1024-token-chunks-2026-11-17-card-0) | 2026-11-17 | `gate\|up`'s slower block: at 128 rows the program cache's fragmentation refuses the best (open), at 256 the candidate list missed it (fixed, `[4,8,9]` pulled: the 1.7B's 256-token prefill **1.036x**). `A` read a row a request bounded at 2.5-3.6 ms a 128-token chunk. 512- and 1,024-token chunks fit and pay 1.14-1.21x at 512-2,000 tokens. A wedge during one build's measurement, not reproduced |
| [W2: short-chunk products mapped before building](#w2-short-chunk-products-mapped-before-building-spreading-refuted-as-cost-the-lever-2026-11-17-card-0) | 2026-11-17 | P0 of the box, a probe only: the slope that chooses blocks is 12-26% under a product's span in a chunk (copies merged, no barrier); timed behind barriers, 88+ units lose at 128 rows with `A` (668 against 576 us a layer) and without it (498 against 336). `A`'s reads on today's blocks bound -5.8 / -6.0 ms a 128 / 256-token chunk; the model's `gate\|up` runs a slower block than the best (~1.0 / 1.9 ms) |
| [W2: the KV cache's chunk write as whole tiles](#w2-the-kv-caches-chunk-write-as-whole-tiles-2026-11-17-card-0) | 2026-11-17 | a 32-index batch that is one tile row is written as tiles, decided on the card: a layer's write 192.6 / 377.3 -> **29.3 / 48.8 us** at 128 / 256 tokens; the 1.7B's prefill **1.11 / 1.15 / 1.18x** at 32 / 128 / 256 tokens (4,573 tokens/s at 128), decode unchanged. Also: a measured choice skips a candidate that does not capture instead of falling back to `Auto` for the whole product |
| [Qwen3.5-4B's prefill and decode by op class](#qwen35-4bs-prefill-and-decode-by-op-class-2026-11-16-card-0) | 2026-11-16 | a 16-token chunk is **216 ms** on the card (~74 tokens/s at 128 tokens): the DeltaNets' token-at-a-time recurrence 126 ms (58%, 3,457 small products), barriers 43 ms over 5,688 ops, weight products only 24.5 ms. A decode step 35.5 ms: weight products 13.2 ms at 404 GB/s, the other 945 ops 22.3 ms |
| [The 1.7B's prefill by op class, at today's contract](#the-17bs-prefill-by-op-class-at-todays-contract-2026-11-16-card-0) | 2026-11-16 | a 128 / 256-token chunk is 29.6 / 50.0 ms on the card: products 55 / 48% (on 32-74 of 120 units, `A` re-read 23-59x: 2.9 GB of `A` a 128-token chunk against 87 MB of activations), **the KV cache's row scatter 16 / 18%** (192 / 377 us a layer for 1 / 2 MB, ~5 GB/s, control-bound), norms 11 / 7%, softmax 7 / 14%, barriers 10 / 6% |
| [W2: `A`'s reads inline beside a weight read by column](#w2-as-reads-inline-beside-a-weight-read-by-column-2026-11-15-card-0) | 2026-11-15 | the cheaper route chosen over the gather-ahead (deferred): a gather with a `B` span keeps `A`'s tiles in the inline loop. Strip 197.7 -> **191.3 cycles** a tile; H1 default 70.4 / 98.5 -> 70.2 / 99.2, multicast 78.9 / 94.8 -> **79.7 / 96.2**; the 1.7B unchanged. Small, no regression, kept; `A` laid by row is the large share left |
| [W2: block gathers read a weight a column a request](#w2-block-gathers-read-a-weight-a-column-a-request-2026-11-14-card-0) | 2026-11-14 | a by-column weight read a column a request costs ~86 cycles a tile against ~248 a tile at a time; block products take weights into L1 by column. H1 default 69.3 / 92.0 -> 70.7 / 98.7 TFLOPS, multicast 74.2 / 89.1 -> 79.3 / 95.3; the 1.7B's prefill +7-13%, decode unchanged |
| [W2: a stable measured block choice](#w2-a-stable-measured-block-choice-2026-11-14-card-0) | 2026-11-14 | the noise was path dependence: the climb from the fastest listed candidate missed H1's `[8,4,9]` basin. Three starts and near ties timed again: H1 LoFi `[8,4,9]` in 5 of 5 processes (92.0-92.6 TFLOPS), HiFi2 a 1% tie (68.8-69.5); the 1.7B's decode and prefill unchanged (ABBA) |
| [The movers' per-chunk code placement, tried and reverted; what moved the plain product](#the-movers-per-chunk-code-placement-tried-and-reverted-what-moved-the-plain-product-2026-11-14-card-0) | 2026-11-14 | the instruction cache is **2-way, 16-byte lines, 128 sets** (`instruction_cache_geometry_by_aliasing`). The 11-14 "placement moves a product by 20%" was **the measured block choice**, which differs from process to process (and once chose a block 14% slower). Placing B's and NC's per-chunk code (`exec` split hot / cold, rare record arms out of line, `.text.chunk`) gave the 1.7B decode step 1.5-2.1% for ~3.1 KiB on B and ~2 KiB on NC (`profile` room 764): **reverted**, not worth the room |
| [W2: a cheaper gather, the send-ahead kept, and B's code placement](#w2-a-cheaper-gather-the-send-ahead-kept-and-bs-code-placement-2026-11-14-card-0) | 2026-11-14 | a gather's tile read 386 -> **260 cycles** (safe; 374 -> 241 `fast-reads`): `dm::ReadPlan` and `record::Sink`, held to the general path by a host test; multicast product 61.9 / 67.7 -> **65.2 / 70.1 TFLOPS** with the send-ahead kept (`B` alone 90.4 -> 85.0); the 1.7B's prefill +7-11%, its decode unchanged. Found: **B's code placement moves a product by up to 20%** (the plain product's no-gathers HiFi2 132.4 -> 113.1, LoFi 76.5 -> 92.6, with nothing it runs changed) |
| [W2: what a sender's read costs, and what it is worth](#w2-what-a-senders-read-costs-and-what-it-is-worth-2026-11-13-card-0) | 2026-11-13 | a sender's strip read is bound by B's cost an entry (a `GATHER`'s 2,112-byte tile reads, each decoded and checked, ~330 ns), not GDDR, the in-flight cap (8, 16, 32 alike) or `fast-reads` (which does not reach a `GATHER`); every sender's reads skipped: 64.1 / 71.1 TFLOPS alone, **81.2 with NC sending ahead** (`[2048,8192]`: 59.3 -> 62.1 -> 81.2): the two bounds hide each other |
| [W2: sending ahead moves the wait to the sender's B](#w2-sending-ahead-moves-the-wait-to-the-senders-b-2026-11-13-card-0) | 2026-11-13 | NC sending strip `c + 1` before chunk `c`'s output wait lost (61.9 / 67.7 -> 60.6 / 63.9 TFLOPS), and B gathering ahead too lost more (53.1 / 56.2); both reverted. **The meter: NC's output wait was a symptom; the sender's B list (its own strip's read ~10 us, then ~12 us waiting for the other operand's) is the critical path** |
| [W2: a sender-side meter, and what holds the multicast product back](#w2-a-sender-side-meter-and-what-holds-the-multicast-product-back-2026-11-13-card-0) | 2026-11-13 | the pipeline detail told every multicast sender (its transfer credits named by stream) and NC logged entry by entry (`dm::nc_log`, `step275`, ttsim and card 0); default image unchanged (61.9 / 67.7 TFLOPS). **The `A` senders' reads are not the bound** (with them skipped and the multicasts still sent: 62.7 / 68.8; the old "reads skipped" 90-96 removed `A`'s traffic altogether). **What binds: a sender's NC sends strip `c + 1` only after its own T2 has pushed chunk `c`** (output wait 688 of 1,271 us on the slowest sender), and sending a strip (~11 us) costs about a kernel batch, so the two add; every reader waits for strips (credit wait 750 of 1,085 us) |
| [W2: the 2-D operand-multicast probe](#w2-the-2-d-operand-multicast-probe-2026-11-13-card-0) | 2026-11-13 | `TT_OPERAND_REUSE=mcast` over a grid rectangle (`TileChoice::Rect`), bit for bit (`step274`, ttsim and card 0, 8x8 to 10x12 at H1's shape): GDDR reads **~10x fewer** (H1 1,107-1,246 -> 121 MB), the same block 1.3-1.55x faster, but **61.8-67.5 TFLOPS on 10x12 against today's 70.5-76.9** (the measured block, unshared): ~55% of the grid's ceiling. With `A`'s traffic removed 90-96 (not its senders' reads alone: see the sender-side meter above). Refuted as the cause: credits, the corner, two `A` senders by parity or by row halves, `A`'s channels, the mover's entry cost |
| [W2 bounded: the kernel's ceiling at the performance contract, before multicast](#w2-bounded-the-kernels-ceiling-at-the-performance-contract-before-multicast-2026-11-13-card-0) | 2026-11-13 | roadmap W2's probe, first step: with every gather skipped, BF16 `A` prefill products run **118-186 TFLOPS** on 104-120 units (36.7-59.7 ns a K-tile pair a unit, near tt-metal's ~35), against 41-77 with their gathers: every shape is read-bound, 1.87-3.85x of headroom (the stale 28-30 ceiling was FP32 `A`, HiFi4, before F5). On 64 units the ceiling is 74-114, so an 8x8 grid caps the headline shape at 1.15x: the multicast deal must cover the whole grid |
| [W4: the wide-vocabulary greedy pick, one op for any vocabulary](#w4-the-wide-vocabulary-greedy-pick-one-op-for-any-vocabulary-2026-11-12-cards-0-and-1) | 2026-11-12 | roadmap W4's first two boxes: the 21.4 ms pick was the eight parts' slices (~1.5 ms a copy each), not the argmax; partials folded in levels (`tensor::argmax_fold`), one op for any width, 153 us on the card for 248,320 columns; **Qwen3.5-4B 54.71 -> 34.10 ms a step** (-37.7%, 0.90x tt-metal's 38.0 on the card), the 1.7B unchanged |
| [W1: a BF16 KV cache, the performance contract's default](#w1-a-bf16-kv-cache-the-performance-contracts-default-2026-11-12-cards-0-and-1) | 2026-11-12 | the 1.7B's decode with a BF16 cache against an F32 one: **18.89 against 19.44 ms at 2K (-2.8%), 38.67 against 43.44 at 8K (-11.0%)**, 7.84 against 7.70 at 32 tokens (+1.9%, a value cast a layer); prefill at 7,992 tokens 5,481 against 5,605 ms; half the cache's GDDR; `step269` 228 of 232, PCC 0.99976; the default (the plan's kill reads "and") |
| [W1: a BF16 KV cache bounded before building](#w1-a-bf16-kv-cache-bounded-before-building-2026-11-12-card-1) | 2026-11-12 | the 1.7B's decode with the batched products' keys and values not read: 19.54 -> 17.72 ms at 2,000 tokens, 43.48 -> 34.10 at 7,992; a BF16 cache predicted **~0.9 ms (4.7%) at 2K, ~4.7 ms (10.8%) at 8K**, ~0 at short context; built. The other ~26 ms of attention at 8K is not the cache |
| [W1: the BF16 defects fixed, the BF16 lookup, and one tied table](#w1-the-bf16-defects-fixed-the-bf16-lookup-and-one-tied-table-2026-11-12-cards-0-and-1) | 2026-11-12 | W1's leftovers: a cast widens a host BF16 tensor on the host; a retiling to the same matrix is a view (the BF16 Qwen3.5 holds 4.3 GB of host memory flat, not 40+); `expand` past 2,097,152 rows in chunks; a transposed BF16 `B` transposed by the unpacker; `SELECT_ROWS_BF16`; a tied table stored once, BF16 (owner's call): the 1.7B 7.52 -> 7.68 ms (+2.1%, 312 MB of GDDR less), Qwen3.5-4B 56.93 -> **54.47 ms**; `step167` BF16 229 -> 6.3 s |
| [W1: BF16 activations into the products, the performance default](#w1-bf16-activations-into-the-products-the-performance-default-2026-11-11-cards-0-and-1) | 2026-11-11 | the BF16 stream replaced: the residual and every op's arithmetic F32, a norm's output and `silu(gate) * up` rounded once to BF16 where made (one op each), products reading them as they lie with F32 results; decode unchanged (7.52 / 8.01 / 8.64 against 7.49 / 7.99 / 8.67 ms), prefill 1.06-1.09x (4,266 against 4,007 tokens/s at 256), `step269` the same 228 of 232: the performance contract's default; the BF16 stream deleted |
| [W1: burn-tt on BF16, and the 1.7B on a BF16 stream (an option)](#w1-burn-tt-on-bf16-and-the-17b-on-a-bf16-stream-an-option-2026-11-11-cards-0-and-1) | 2026-11-11 | native BF16's routing phase and a first model run: 21 Burn ops, products, BFP storage of BF16, casts over runs of tiles, RMSNorm on BF16; the 1.7B on a BF16 stream works but runs behind the FP32 stream (decode 9.20 against 7.51 ms at 32 tokens, prefill 2,936 against 4,004 tokens/s at 256) and trips step269's top-1 threshold by one position: the default stays the FP32 stream, the BF16 one an option; what it lacks, measured |
| [W1: products with a BF16 result, and a BF16 packed twin](#w1-products-with-a-bf16-result-and-a-bf16-packed-twin-2026-11-11-cards-0-and-1) | 2026-11-11 | native BF16's third phase: each output rounded in `Dst` once its `K` chain is done (the last `K` chunk's run), packed as BF16; every schedule but `K` blocks; the quantize costs 6-9% of a short-`K` chunk product and ~0 of `down` (BF16 x BFP8, card 1), below the BF16 `A`'s gain: not killed |
| [W1: BF16 tensors in their own slots, named in the tensor reference](#w1-bf16-tensors-in-their-own-slots-named-in-the-tensor-reference-2026-11-11-cards-0-and-1) | 2026-11-11 | native BF16's first phase: `TensorRef::slot` (word 6); `READ_RUN`/`WRITE_RUN`/`SCATTER` step and size GDDR by it, other records refuse it; `alloc_elem` gives BF16 2,112-byte slots; `dm_b` +364 bytes; the 1.7B within the run-to-run band under both contracts (a first cut that branched per tile in `GATHER` cost 0.3-0.7% and was redone) |
| [W1: native BF16 arithmetic bounded before building](#w1-native-bf16-arithmetic-bounded-before-building-2026-11-11-card-0) | 2026-11-11 | the 1.7B's chunk products with a BF16 `A` (BFP8 `B`, HiFi4): **1.19x** at 256 rows, **1.24x** at 512 (4.7 / 8.7 ms a chunk); a 256-token prefill predicted ~1.08x; decode ~0 at short context, at most ~0.9 ms at 2K from a BF16 cache (attention is not byte-bound); a BF16 edge equals its widened FP32 edge over all 65,536 patterns (`step270`, ttsim and card 0) |
| [W1: the one-row path for a BF16 `A`, its decode products at the FP32 `A`'s step](#w1-the-one-row-path-for-a-bf16-a-its-decode-products-at-the-fp32-as-step-2026-11-10-cards-0-and-1) | 2026-11-10 | roadmap W1's next box: a BF16 row packed in its own format (32-byte face rows, FP32-sized slots), prefetched, busy-prefetched and streamed as an FP32 row, bit for bit (card 0); decode products at `m` = 1, BF16 x BFP8 HiFi2 10.74 -> **6.99 ms** (FP32 `A` 7.00), BF16 x BF16 14.33 -> 10.34 (10.19); `down` 177 -> 71 us; no model gains until BF16 activations |
| [W1: a packed tile whole in `SrcB`, a BF16 `A` past the FP32 `A`'s rate](#w1-a-packed-tile-whole-in-srcb-a-bf16-a-past-the-fp32-as-rate-2026-11-10-card-0) | 2026-11-10 | roadmap W1's second box: a BF16/BFP `A` whole in `SrcB`, bit for bit (card 0), licensed in `whole_tile_unpack`; BF16 `A` HiFi4 prefill 22-30 -> **29-70 TFLOPS**, 1.13-1.32x the FP32 `A`, fidelity no longer binding; H13 1.27x (1.34x with BFP8); packer L1 accumulation's ceiling now <= 2.5% |
| [W1: BFP8 weights the inference default, behind the contract switch and a model gate](#w1-bfp8-weights-the-inference-default-behind-the-contract-switch-and-a-model-gate-2026-11-10-cards-0-and-1) | 2026-11-10 | roadmap W1's first box closed: `burn_tt::Numerics`, `Llama`/`Qwen35::for_inference`, the model gate `step269` (BFP8: top-1 98.28%, top-5 100%, PCC 0.99968 over 232 teacher-forced positions; BFP4 `gate\|up` 86.64% / 0.93, recorded). 1.7B decode under the performance contract **7.52 ms** (reference 9.81). Also: a fused, stored Llama held `q`, `k`, `v`, `gate`, `up` twice (135M BF16 543 -> 399 MB) |
| [W1 bounded: the performance contract on this stack, before any plumbing](#w1-bounded-the-performance-contract-on-this-stack-before-any-plumbing-2026-11-09-cards-0-and-1) | 2026-11-09 | roadmap W1's first box (absorbs H13): `silicon_probe_performance_contract` and the 1.7B end to end per weight format. BFP8 weights alone: decode 9.83 -> **7.51 ms** (BFP4 6.34), under W1's 8.0 ms kill; fidelity moves nothing at `m` = 1; a BF16 `A` is **slower** today (decode products 1.4x, prefill at HiFi4 1.4-2.0x): a packed `A` takes the faces pair order and misses the packed thin row and the weight prefetch. H13 killed (0.94x); the packer-L1-accumulation ceiling up to 24% of a product, only under a packed `A`. §6 issue 1 settled: no prefill regression, the ~2,100 tokens/s rows are the stream-ceiling probe's chunks of 64 |
| [Training on every tile, traced by default](#training-on-every-tile-traced-by-default-2026-11-09-card-0) | 2026-11-09 | roadmap W6/W8: every tile and traced training the defaults; MNIST 1.31 ms a step traced (eager 1 tile 2.17, burn-flex 2.3-2.6), the transformer 3.75 (8.52, 3.9-4.4); eager ops at `work:64:4`, captured on every unit (`set_capture_spread`); the "traced MNIST regression" bisected to `9977ad8` is the first step's block measurement (3.2 s once), not the steady state |
| [tt-metal on the same card: Qwen3.5-4B](#tt-metal-on-the-same-card-qwen35-4b-2026-11-09-card-1) | 2026-11-09 | tt-metal's `qwen36` path, unchanged, on card 1: 38.0 ms a decode step on the card, 44-46 host-timed (BFP4/BFP8, LoFi, host argmax), against our 62.5 (~41 without our 21 ms greedy pick, BF16 weights); no single-device batch 32 |
| [tt-metal on the same card: SmolLM2-1.7B and its products](#tt-metal-on-the-same-card-smollm2-17b-and-its-products-2026-11-09-card-1) | 2026-11-09 | roadmap W0, F1 closed: tt-metal v0.77 on card 1. SmolLM2-1.7B through `tt_transformers`, batch 1: 10.55 ms a step in performance mode, 11.3 all-BF16, 12.24 accuracy (ours 9.90, bit for bit). Batch 32: 24.82 ms, 1,289 tokens/s. TTFT 18.3 ms for a ~120-token prompt. Prefill GEMMs: BF16-HiFi2 122-204 TFLOPS, BFP8-LoFi 192-315 (ours 10.9-30.4). Decode products, DRAM-sharded BF16-HiFi2: 453-479 GB/s |
| [Qwen3.5-4B's step on the card: a third of it is the greedy pick; the even deal's 0.4% is the head](#qwen35-4bs-step-on-the-card-a-third-of-it-is-the-greedy-pick-the-even-deals-04-is-the-head-2026-11-08-cards-0-and-1) | 2026-11-08 | roadmap item 3 and 2b's last box: a replay's wall on the card 64.34 ms against 62.52 host-timed, so the time is on the card; the 21.5 ms in no span is `greedy`'s eight single-unit argmax parts (~2.7 ms each); the even deal's +0.19 ms is the head on 88 units, not 64 |
| [The even deal, the default: a 1.7B decode step 10.14 -> 9.90 ms](#the-even-deal-the-default-a-17b-decode-step-1014---990-ms-2026-11-07-cards-0-and-1) | 2026-11-07 | roadmap 2b, the owner's call over X10's narrow kill: in-span columns over the prefetching units too, `TT_EVEN_DEAL=0` off; bit for bit; Qwen3.5-4B 0.4% slower, the rest within noise; claims not built (C.0) |
| [X10, a deal sized to each unit's rate: bounded, killed (H18)](#x10-a-deal-sized-to-each-units-rate-bounded-killed-h18-2026-11-07-cards-0-and-1) | 2026-11-07 | roadmap 2b: `cargo xtask pipeline-report`; `gate\|up`'s spread is the deal's shape, then position; dealing in-span columns over the prefetching units too: the 1.7B 10.04 / 11.20 -> 9.82 / 10.98 ms bit for bit, but the slowest unit 1.094x (bar 1.10x); position weights 1.02x, slower |
| [The firmware diet: B's room 180 -> 10,356 bytes at the same speed; H16 and H17 killed](#the-firmware-diet-bs-room-180---10356-bytes-at-the-same-speed-h16-and-h17-killed-2026-11-06-cards-0-and-1) | 2026-11-06 | roadmap 2b's next levers need firmware room: guarded runs out of the role images (slots 9,600 -> 7,168, B +7,296 bytes), layer sub-traces and X9's two-copy layout retired; `cargo xtask fw-size`; every model within noise of `41575d1`; H16 (cold record arms, `opt-level = 2`) no gain, `opt-level = 2` 1.9% slower on ResNet-18; H17 (bank-affine at 16 KiB) bounded at 1.04-1.06x, killed |
| [Weights laid by column, one copy: a 1.7B decode step 11.00 -> 10.06 ms, the default](#weights-laid-by-column-one-copy-a-17b-decode-step-1100---1006-ms-the-default-2026-11-04-cards-0-and-1) | 2026-11-04 | roadmap 2b Phase C1: each stored weight's column contiguous in one channel, the same bytes; decode reads 16 KiB pieces, blocks a tile at a time; 1.7B decode 10.06 / 11.21 ms (`1ff07dc` 11.00 / 12.18), Qwen3.5-4B -2.1%, prefill and eager blocks unchanged, GDDR unchanged; the off path's per-tile code kept byte for byte (code placement cost 1.5-3%) |
| [X9's weight layout back to opt-in: a default must hold the weights once](#x9s-weight-layout-back-to-opt-in-a-default-must-hold-the-weights-once-2026-11-03-cards-0-and-1) | 2026-11-03 | roadmap 2b, owner's call: `TT_WEIGHT_LAYOUT=1` opts in, the default reads each weight as it lies (one copy, read-ahead cap 2); the second copy grows with the model and does not scale (the roadmap's new constraint); 1.7B decode 10.96 / 12.14 ms by default, 9.75 / 10.88 opted in (card 1), prefill unchanged; card 0 `step267`, `step12_mnist`, `step188` pass |
| [One copy of a relaid weight, bounded: the kill fires](#one-copy-of-a-relaid-weight-bounded-the-kill-fires-2026-11-03-cards-0-and-1) | 2026-11-03 | roadmap 2b Phase C0 (`tensor::probe_relaid_blocks`, bit for bit): every other product over a relaid weight read from its regions; eager products 1.34-3.38x slower, prefill over one-column runs 4-13% slower, decode unchanged; the decode deal's 1-2-column runs make ~4x the list entries; 8.3% of column-run tiles held twice; one copy closed in this form |
| [X9's weight layout, bit for bit: a 1.7B decode step 11.08 -> 9.90 ms](#x9s-weight-layout-bit-for-bit-a-17b-decode-step-1108---990-ms-2026-11-03-cards-0-and-1) | 2026-11-03 | roadmap 2b Phase B (opt-in, `TT_WEIGHT_LAYOUT=1`; briefly the default on 2026-11-03, ~3.4 GB more GDDR): each unit's share of a streamed weight copied into one channel in its read order, read in 16 KiB pieces (`record::BSpan`), reads ahead too at a cap of 1; bit for bit (`step267`, `step188`); decode 11.08 / 12.27 -> 9.90 / 10.94 ms at 32 / 256 tokens, prefill unchanged; large reads ahead at cap 2 slow the small ops (T8); host scans of ~11,500 regions cost ~0.6 ms a step until indexed by source |
| [H11's then step: contiguous weights in 16 KiB reads](#h11s-then-step-contiguous-weights-in-16-kib-reads-2026-11-02-card-1) | 2026-11-02 | roadmap 2b, Phase A (a timing probe, `tensor::probe_contiguous_b`): more requests at tile-sized entries buy nothing (stream cap 3-8); each unit's weight share contiguous in one channel, read in 16 KiB entries: `down` 1.34-1.43x on its slowest unit, `qkv` 1.4x, `gate\|up`'s mean unit 12-14% but not its slowest (evenness), `o` unchanged; layout alone nothing; the step 10.94 / 12.14 -> 10.55 / 11.95 ms measured, ~1 ms against its own cap; kill not fired, Phase B (bit-exact) next |
| [A decode product's pipeline metered from inside: read-bound by its reads in flight](#a-decode-products-pipeline-metered-from-inside-read-bound-by-its-reads-in-flight-2026-11-02-cards-0-and-1) | 2026-11-02 | `Detail::Pipeline` times each streamed batch on every unit (B's credits, T0's and T2's tables through an L1 log); the 1.7B's decode products are read-bound, not ring-bound: T0 starves 52-86% of the slowest unit's work, the ring waits 1-2%, perfect overlap saves 0-11%, `fast-reads` changes nothing; a unit reads ~4-5 GB/s, ~1.3 us a 2 KiB read under load: bytes in flight (H11) is the lever; found: the timestamper repeats and drops events in a burst |
| [Program restores on the card: paged programs copied back by the B movers](#program-restores-on-the-card-paged-programs-copied-back-by-the-b-movers-2026-11-01-cards-0-and-1) | 2026-11-01 | traces keep their programs in GDDR and a replay's B mover copies back what another trace evicted (H15); the host's restore was its cache bookkeeping more than its PCIe writes (410 us a unit, now ~55). 1.7B prefill 2,546 / 2,744 -> **3,040 / 3,827 tokens/s** at 128 / 256 tokens, within 1.2% of subblocks off; decode and the 7,992-token prefill unchanged, bit for bit; found and fixed: a measurement's capture unprotected the paused capture's programs |
| [The 128 / 256-token prefill drift located: F5's programs paged through the cache](#the-128--256-token-prefill-drift-located-f5s-programs-paged-through-the-cache-2026-11-01-card-1) | 2026-11-01 | F5's subblocked kernel is faster alone (a 256-token chunk 77.9 against 79.8 ms) but its programs do not fit the units' caches beside the generator's other traces: 0.6 / 2.0 MB restored a 128 / 256-token generation, ~8 ms a MB; with `TT_DST_SUBBLOCKS=0` prefill 3,061 / 3,875 tokens/s (F4b.2 2,778 / 3,335); fix open |
| [H14: short chunks' products, and the profile mode's measured blocks](#h14-short-chunks-products-and-the-profile-modes-measured-blocks-2026-10-31-cards-0-and-1) | 2026-10-31 | the profile mode timed measured blocks with its own stamps and chose 8-47 units where the default build runs 64 (fixed: `Session::unprofiled`); short-chunk blocks listed: the 1.7B's 64-row products 1.19x, prefill 1.11x at 64 / 256 tokens, decode unchanged; H14's kill does not fire, its prediction (set on the profile's numbers) is missed |
| [F4b's leftovers: the batched pull bounded, the eager slowdown located](#f4bs-leftovers-the-batched-pull-bounded-the-eager-slowdown-located-2026-10-31-card-0) | 2026-10-31 | attention's batched products with `A`'s re-reads made free: the 1.7B prefill 0.4 / 0.7 / 2.0% faster at 256 / 1,000 / 7,992 tokens (every `A` read free 3.4 / 4.9 / 9.8%), so the batched pull is not built; the eager product's 3-12% after a measured, pulled capture is all in its host build (`lower::jobs` 10.8 -> 11.4-12.1 ms) and follows the memory the measurement leaves live (+85 MB), not the trace or the device |
| [A 64-token prefill chunk: its products on 8-47 units](#a-64-token-prefill-chunk-its-products-on-8-47-units-2026-10-31-card-1) | 2026-10-31 | 1.7B `Chunk { c: 64 }` profiled whole: 45.9 ms on the card, products 36.2 (79%) at 167 GB/s; `o` on 8 units, `qkv` 16, `down` 32, `gate|up` 47; a layer's products 1.50 ms against 0.27 at 512 GB/s; `down` re-reads its 2 MB `A` 34 times |
| [Qwen3.5-4B's decode step profiled whole, but for nine ops](#qwen35-4bs-decode-step-profiled-whole-but-for-nine-ops-2026-10-31-card-1) | 2026-10-31 | 1,071 of 1,080 ops stamped: 44.0 ms on the card against 64.28 host-timed; the head 5.37 ms at 481 GB/s (a BF16 copy saves ~2.7, not 5); weight products 19.5 ms at 380 GB/s; 776 other ops 16.8 ms; ~20 ms unattributed, ops 1048-1056 never stamped |
| [H11's bound: a decode product's reads at large entries](#h11s-bound-a-decode-products-reads-at-large-entries-2026-10-31-card-1) | 2026-10-31 | the dataflow compiler review's top hypothesis, bounded before any build: today's decode deal (2,112-byte entries) already reads ~499 GB/s on 96 units, evenly; each unit's share contiguous at 16 KiB lifts 64 units 395 -> 499 but spreads their ends over 28-90 us; the read stream is not the products' limit, the pipeline inside a product is |
| [F6.0: register fusion and spatial pipelining bounded on the card](#f60-register-fusion-and-spatial-pipelining-bounded-on-the-card-2026-10-31-card-1) | 2026-10-31 | 1.7B decode with the 48 residual adds made free 10.82-10.85 / 12.05-12.07 ms against 10.94-10.99 / 12.14-12.18, the 24 `silu_mul`s adding ~0.02 more: **H10's decode bound 0.10-0.16 ms, its kill fires**; eager training's removable forward ops 1.7-3.2% of a step on the card; the products' tails 296-365 GB/s (not queue-bound), `gate\|up`'s tail slack 465 us a step: H5's bound clears, but with the barriers around `silu_mul` dropped (today's placement) the step is 0.17-0.23 ms slower. Found and fixed: a planned capture of a product half of whose output nothing reads was refused (`step219`) |
| [The merged tree, and edge credits on Qwen3.5](#the-merged-tree-and-edge-credits-on-qwen35-2026-10-31-card-1) | 2026-10-31 | F4a, F5 and Qwen3.5's traced generation on one tree: 1.7B decode 10.93 / 12.14 ms, H1 through Burn 30.6 / 22.5 / 11.4 / 14.3 TFLOPS; Qwen3.5 traced with `TT_EDGE_CREDITS=4` ABBA: decode unchanged (64.2 / 64.7 ms), prefill 1.4% faster, after the credit lowering's check was made linear (it had run past 40 minutes) |
| [F4a.1-F4a.3: the idle lists pumped, edge credits, and the three schedules](#f4a1-f4a3-the-idle-lists-pumped-edge-credits-and-the-three-schedules-2026-10-30-card-1) | 2026-10-30 | lane A, card 1: idle units' lists pumped and moved before their anchor's arrival 0.24 / 0.17 ms slower (opt-in); kept barriers lowered to per-edge credits, built and checked, +0.03 / +0.06 at fan 4 (opt-in); the handoff, second job and balanced deal not faster, retired; the lists' L1 room not built (a second job read ahead is slower). Close 10.98 / 12.18 ms against A0's 11.01 / 12.16, `Step(64)` 10.55 ms at 341 GB/s: **H4's kill fires** |
| [F5: `Dst` subblocks and half-sync](#f5-dst-subblocks-and-half-sync-2026-10-30-card-0) | 2026-10-30 | subblocks of up to four FP32 tiles a `Dst` half, math and pack on alternate halves, `A` held in `SrcB`, and the measured blocks re-swept: bit for bit; H1's shapes x five formats 0.96-1.35x (geometric mean **1.12x**, FP32 `B` 1.08x, H1 32.3 -> 34.4 TFLOPS), the kernel alone up to 1.46x, the model shape set 1.12x; H2's 1.4x not met, its kill not fired: a chunk's reload still stops the math role, and an `UnpackToDst` beside `MVMUL`s is wrong on silicon |
| [Qwen3.5-4B traced: the first decode step, and where it goes](#qwen35-4b-traced-the-first-decode-step-and-where-it-goes-2026-10-30-card-1) | 2026-10-30 | `TracedGenerator` over a hybrid cache: eager ~1.9 s a token on every tile, traced 68.5 / 68.9 ms at 32 / 256 tokens (`Tt`, BF16-stored weights), **64.2 / 64.6** with the decay a column of the state; the products 19.6 ms at 379 GB/s, the DeltaNet recurrence ~13 ms (a per-head decay expanded to the whole state, then laid as a column); the build host-bound, 1,108-1,487 s |
| [F4a.0: what overlap can buy a decode step; the tails split by unit](#f4a0-what-overlap-can-buy-a-decode-step-the-tails-split-by-unit-2026-10-29-card-1) | 2026-10-29 | 1.7B `Step(64)` 10.91 ms at 327 GB/s; a product's own units fall 92 -> 20 by its last eighth and nothing reads ahead in its tail (each unit's next list sits after its arrival): 2.45 ms of capacity unused; weights made free 5.33 ms; H4's kill does not fire. F4a.2: busy lists moved to before the arrival (B pumps them at the barrier), **11.32 / 12.69 -> 10.95 / 12.16 ms**, 340 GB/s, the default; idle lists moved too: 0.6 ms slower than off (their reads are in line), reverted |
| [F4b.2: a block measured on the card, `A` pulled where it gains](#f4b2-a-block-measured-on-the-card-a-pulled-where-it-gains-2026-10-29-card-1) | 2026-10-29 | the default since: sweeps of every block x pull at 10 prefill shapes (the best 1.0-2.1x `Auto`'s, ranked low by every model); `Auto`'s, 12 listed blocks and a climb timed in a capture as a difference of traces: 1.02-2.25x `Auto` over 50 cases, H1 FP32 35.5 / BF16 49.5 / BFP4 65.4 TFLOPS a product; through Burn H1 19.2 -> **29.2 TFLOPS**, 1.7B prefill 1.04-1.34x, models and decode unchanged; eager runs `Auto`'s |
| [D5 decided: `A` pulled from a few holders; a packed `B`'s block is the next lever](#d5-decided-a-pulled-from-a-few-holders-a-packed-bs-block-is-the-next-lever-2026-10-29-card-1) | 2026-10-29 | three prefill shapes x every `B` format x the schemes: `A` pulled 1.33-1.44x with FP32 `B` (H1 28.38 TFLOPS); `B` pulled loses; a packed `B` is bound by the block (H1 `[6,4,12]` + `A` pulled 44.5-45.8, 1.7x), shape-dependent |
| [F4b.1: a holder's credits as one run, no gain](#f4b1-a-holders-credits-as-one-run-no-gain-2026-10-29-cards-0-and-1) | 2026-10-29 | `dm::CREDIT_RUN` built and correct on card 0, measured off/on on card 1 within noise (`pull:1` 25.1 / 25.2, `pull:2,1` 15.3 / 14.9): a holder's round trips do not bind; retired |
| [F4b.1: larger GDDR blocks; the planner's block, not reads, binds a packed `B`](#f4b1-larger-gddr-blocks-the-planners-block-not-reads-binds-a-packed-b-2026-10-29-card-1) | 2026-10-29 | H1's shape: FP32 `B`'s planner block already reads least (larger ones do not fit L1); a packed `B` runs 1.31-1.63x faster at `[6,4,12]` (BFP8 / BFP4 / BFP2 34.4 / 41.1 / 43.1 TFLOPS against 26.3-26.5), BF16 1.13x, FP32 1.05x: the planner's block binds. Two re-weighed models measured at four shapes each lose up to 14-22% somewhere: reverted; a measured block choice is next |
| [F4b.1: `B` pulled too, the reads clause met and the rate lost](#f4b1-b-pulled-too-the-reads-clause-met-and-the-rate-lost-2026-10-29-cards-0-and-1) | 2026-10-29 | H1's product with both operands pulled: reads 2,062 -> **205-273 MB** (inside H1's ≤ 302), bit for bit on every tile, but 14-15 TFLOPS with seven readers a `B` holder (kill fires), 25.3-25.7 with one: the cost is a holder's fan-out |
| [F4b.1: `A` pulled from a few holders, the first measured scheme of D5](#f4b1-a-pulled-from-a-few-holders-the-first-measured-scheme-of-d5-2026-10-28-cards-0-and-1) | 2026-10-28 | H1's product with `A` shared, copied from 2-4 holders a group by `READ_L1`: 19.1 -> **25.98 TFLOPS** (86% of the ceiling), bit for bit; reads 2,062 -> 1,346 MB, `B` still read 8 times; a host-queueing deadlock at scale found and fixed (segments cut at the same chunks on every unit) |
| [F4b.0: what operand reuse can buy, the reads-free ceiling at prefill shapes](#f4b0-what-operand-reuse-can-buy-the-reads-free-ceiling-at-prefill-shapes-2026-10-28-card-1) | 2026-10-28 | H1's shape `[2048,2048]@[2048,16384]` 19.36 / 19.17 TFLOPS through Burn on card 1, reading 2,062 MB for 151 MB of operands; reads-free ceiling 30.3 (FP32 `B`) and 28.0 (packed `B`), so 35 is out of reach: reuse buys up to 1.51x for FP32 operands, at most 1.13x for packed weights; H1 restated (≥ 25.8 TFLOPS, ≤ 302 MB); found: `down` 1.7x slower through Burn than through the session |
| [F3: the tile-generic op, pointwise and reduction ported, before and after](#f3-the-tile-generic-op-pointwise-and-reduction-ported-before-and-after-2026-10-28-cards-0-and-1) | 2026-10-28 | B0 (`050cbbd`) against the pointwise family and the reduction on `TileOp`, word for word: their build stage first 20-50% slower (per-run allocations, up to 3.9% of a call), then within 1.8% of B0 on every call (`8011dc7`, ABBA); traced decode ABBA 0.997-1.005 of B0 against B0's own 1.5% drift; models and MNIST within drift; F3 closed: the matmul, allocation and channels as passes, eager step time (B1) within drift of F3.8's tree, ABBA |
| [A cross-core credit against the barrier (H8)](#a-cross-core-credit-against-the-barrier-h8-2026-10-28-card-1) | 2026-10-28 | F2: a credited handoff between two units 1.81 us, a two-unit barrier 2.66 / 2.59 us (polled / released); a 4 KiB page at depth 2 with the consumer's copy 9.39 us; H8's 1.5 us prediction missed, its claim held |
| [The GDDR write benches run again](#the-gddr-write-benches-run-again-2026-10-28-card-0) | 2026-10-28 | broken since the B/NC split (`3c7756b`: a barrier is B's, NC refused the lists); NC's writes now run in B's transfer packets behind B's barrier: NoC #1 writes 403-408 / 385-388 GB/s at 16 / 120 tiles, as before; 235 at 4 (was 299: the handoff on a short run) |
| [Why card-wide reads plateau at 469, and what it means for decode](#why-card-wide-reads-plateau-at-469-and-what-it-means-for-decode-2026-10-28-card-0) | 2026-10-28 | `fast-reads`: the 120-tile read loses ~30 GB/s of steady state to too many requests in flight a channel (knee ~32), ~15 to crossing the chip (each tile on its half's channels: ~505 steady, 495 overall) and the rest to an unfair finish; decode's caps re-swept: lowering any of them slows the step (B's own cap 2: +0.45 ms), the defaults stay; `fast-reads` decode 11.05 / 12.39-12.42 ms against the safe image's 11.38 / 12.55 |
| [One matmul for every format pair, and BFP weights through the model](#one-matmul-for-every-format-pair-and-bfp-weights-through-the-model-2026-10-28-cards-0-and-1) | 2026-10-28 | F1 closed: one builder for every edge-format pair (F1d), BFP weights from burn-tt (F1c), whole tiles for packed formats (H7: pair cost BFP 14.9 -> **22.4** and 11.7 -> **26.6-29.1 TFLOPS** at HiFi4, bit for bit); the default path unchanged within noise (1.7B BF16 decode 11.25 / 11.89 / 12.64 ms); BFP4 weights decode **10.31 / 10.86 / 11.46 ms**, 1.09x BF16: the 1.5x prediction refuted (a one-row product is unpack/math-bound); a tied BFP head widened at every step (37 ms), fixed |
| [Packed weights on the block-stream path: what bytes buy](#packed-weights-on-the-block-stream-path-what-bytes-buy-2026-10-28-card-1) | 2026-10-28 | BFP8/4/2 weights on BF16's product path, bit for bit (`step239`, card 1); one-row products take ~400-470 us whatever the weight's bytes in the probe's session (entry-bound, not the decode configuration): the 1.5x prediction not borne out there; at prefill BFP is 14.8 TFLOPS against BF16's 22.3 (face order, fidelity-bound), HiFi3 derived and exact 1.17x; next: whole tiles for packed formats (H7) |
| [Card-1 baselines for the dataflow compiler, and exact fidelity](#card-1-baselines-for-the-dataflow-compiler-and-exact-fidelity-2026-10-28-card-1) | 2026-10-28 | Stage 0 of `docs/completed-plans/dataflow-compiler.md` on card 1: matmul at prefill shapes, ResNet-18 / ViT-Tiny traced (host 38.45 / 26.77 ms), SmolLM2-135M decode **6.92 / 7.46 / 8.13 ms** and 1.7B **11.20 / 11.83 / 12.62** at the scoreboard's conditions (`TT_SPREAD=work:64:4` makes decode 9.9-11.1 and 18.7-21.4: not the decode condition), MNIST 1.398 / 2.882 / 8.290 ms/step; H3 confirmed: BFP8 at 2 phases and BFP4/BFP2 at 1 equal HiFi4 bit for bit (`step238`, `1793150259`) |
| [The card's GDDR reads over a decode step](#the-cards-gddr-reads-over-a-decode-step-2026-10-27-card-0) | 2026-10-27 | the profile mode now sums every unit's issued GDDR reads into the card's rate in eighths of each op's span (`READ_BYTES` marks), held against the card's 512 GB/s peak (not 469): the 1.7B `Step(64)` reads 3,568 MB at 328 GB/s (64%), at 90%+ for only 1.9 of 10.9 ms; every product starts near the peak and ends in a tail (`gate\|up` 634 -> 89 GB/s, `down` 617 -> 68), `down`'s middle half ~300, the small ops 319; the marks cost tile-sized plain reads ~1% in a `profile` image (~4% while a check sat in the list loop) and the decode step nothing |
| [F27 probed: bank-local reads, and what does not bind a decode product](#f27-probed-bank-local-reads-and-what-does-not-bind-a-decode-product-2026-10-27-card-0) | 2026-10-27 | the profile mode counts each op's reads by channel and NoC #0 endpoint (`channels.tsv`): the 1.7B's products read every channel evenly (busiest 1.00 of an even share), one endpoint 1.33x; `gddr_readers_by_channel`: a tile reads 2,112-byte entries at ~6.5 GB/s (safe) or ~35 (`fast-reads`), 1-8 tiles a channel at that size reach 51-425 / 89-466 GB/s, today's decode deal 364-449 / 429-491, long entries 505-510 at 2+ readers a channel: **bank-local reads add nothing**; with reads 5x cheaper a step moves 10.82 -> 10.60 ms (`down` 120.8 -> 114.9 us): **a unit's read rate does not bind a product**; F27 stopped, A2 and A3 not built |
| [The tt-mnist regression found, and RMSNorm's scale in its op](#the-tt-mnist-regression-found-and-rmsnorms-scale-in-its-op-2026-10-27-cards-0-and-1) | 2026-10-27 | the scoreboard's MNIST and transformer rows were 2026-10-03/04 numbers, MNIST since on a 5.3x larger model; the transformer's 9.2 -> 92 ms/step bisected to `c4255c7` (9.2 -> 22.6) and `6d979e7` (-> 329: the embedding gradient's ~20 ops an index); that gradient as one op, **92.5 -> 10.9 ms/step**, the same losses; cross-entropy's gather and scatter-add as one and a few ops: MNIST 784-128-10 **2.0 -> 1.39 ms/step** (`3344db6` 1.4), the transformer **-> 8.21** (`3344db6` 9.2); tt-mnist in `cargo xtask bench`; RMSNorm's scale inside the norm's op, a 1.7B step **11.31 -> 11.18 ms**; a residual sum and its norm as one op, bit for bit but slower (11.18 -> 11.26), opt-in; a ragged RMS statistic of 18-31 rows at 2048 columns hung (its unrolled programs past a program slot), fixed |
| [The decode and prefill streams merged](#the-decode-and-prefill-streams-merged-2026-10-27-card-0) | 2026-10-27 | the barriers pruned (S5) and each K-tile pair's tiles whole in their `Src` (P4) together, card 0: 135M **6.92 / 7.47 / 8.14 ms**, 1.7B **11.32 / 11.84 / 12.64**, the 1.7B prefill 283.7 / 5,983 ms at 1,000 / 7,992 tokens; every gate, conformance and the MNIST goldens hold; eight failing or hanging tests that predate both fixed |
| [Which barriers a decode step needs](#which-barriers-a-decode-step-needs-2026-10-26-card-0) | 2026-10-26 | a small op is 9.8 us on unit 0 (135M; 11.6 on the 1.7B), ~3 of it its barrier; 194 of the 135M step's 591 barriers (82 of the 1.7B's 403) order nothing the data needs, and a capture drops them: 135M **7.35 -> 6.97 ms**, 1.7B 11.76 -> **11.59**; sparse waits after products would save 0.03-0.07 ms (the barrier time there is the slowest unit's work); one launch for back-to-back ops ~0.12 ms at best |
| [Compact BF16 slots, and where a BF16 decode step goes](#compact-bf16-slots-and-where-a-bf16-decode-step-goes-2026-10-26-cards-0-and-1) | 2026-10-26 | a 1.7B BF16 step is products 8.37 ms + 283 small ops 2.98 (weights free 6.26 ms); compact BF16 `B` slots in L1, bit for bit, 11.78 -> 11.68 ms; more read ahead (`ring`, `wide`) does not shorten a product; `fast-reads` 11.74 -> **11.54 ms** (card 1), all of it the weight stream, nothing for small ops |
| [tt-metal's adjacent-core DRAM read gate on our mover](#tt-metals-adjacent-core-dram-read-gate-on-our-mover-2026-10-26-card-1) | 2026-10-26 | `gddr_adjacent_banks`: eight readers, one a channel, each on the tile beside its channel's NoC #0 endpoint, as tt-metal's Blackhole CI gate (490-512 GB/s): **507.7-508.3 GB/s** with a `fast-reads` image and tt-metal's 16 KiB packets as entries, **511.2** with 128 KiB entries (99.8% of 512), **496** the FF1 shape; the safe image 414 with packet entries (a safe entry costs ~359 cycles) and 511 with long ones |
| [Re-tuned for BF16 weights](#re-tuned-for-bf16-weights-2026-10-26-card-0) | 2026-10-26 | a BF16 weight stream on 96 units (64 for F32) at 3 reads in flight (2 for F32): the 1.7B's BF16 decode step 12.89 -> **11.72 ms** at a 32-token prompt |
| [A K-tile pair's order: each tile whole in its `Src`](#a-k-tile-pairs-order-each-tile-whole-in-its-src-2026-10-26-card-1) | 2026-10-26 | `B`'s tile whole in `SrcA` and `A`'s in `SrcB` (two unpacks a pair, rows reached through the RWCs), bit for bit, the default: its kernel 1.5-1.9x the faces kernel, and the products then bound by their gathers; the 1.7B's prefill of 1,000 / 7,992 tokens 346.8 / 6,386 -> **283.8 / 5,984 ms** (card 1); the unpacks never bound the pair |
| [Where a K-tile pair goes](#where-a-k-tile-pair-goes-2026-10-26-card-1) | 2026-10-26 | a blocked prefill product's pair is bound by `B`'s unpacks (each face twice a pair), not the Matrix Unit (HiFi4 = LoFi at ~15 TFLOPS with an F32 `B`), the drain or the unpackers' speed setting; a BF16 `B` lifts it to 16 (HiFi4) and 21.6 (LoFi) |
| [Attention's batched products as 2-D blocks](#attentions-batched-products-as-2-d-blocks-2026-10-26-card-0) | 2026-10-26 | attention's `P V` and `Q K^T` a head at a time as K-streamed 2-D blocks, bit for bit: the 1.7B's prefill of 7,992 tokens at chunks of 512 **8.42 -> 6.62 s**, 1,000 tokens 386 -> 375 ms |
| [BF16 weight storage: half the bytes a decode step reads](#bf16-weight-storage-half-the-bytes-a-decode-step-reads-2026-10-26-card-0) | 2026-10-26 | every 1.7B weight but the embedding table stored BF16, read as BF16 by each product, bit for bit the F32 step: decode **16.80 -> 12.95 ms** at a 32-token prompt (13.35 / 14.13 at 128 / 256), first token 40.6 -> 37.2 ms; found an F32 traced-generation token mismatch at 256 tokens that predates it |
| [The long-prompt softmax: a column read once a run, the statistics in the passes that make their input](#the-long-prompt-softmax-a-column-read-once-a-run-the-statistics-in-the-passes-that-make-their-input-2026-10-26-card-0) | 2026-10-26 | 1.7B prefill of 7,992 tokens at 8,192 positions **12.06 -> 10.92 s** at chunks of 64, **9.84 -> 8.42 s** at 512; `SUB_EXP` and `DIV` read their column a tile and were data-bound at ~290 GB/s; the chunked `Max` and `Sum` were full passes on 64 units; nothing else moved |
| [Fused `.ttinsn` push from the host, the default](#fused-ttinsn-push-from-the-host-the-default-2026-10-25-card-0) | 2026-10-25 | the math role's long programs as host-made, host-checked fused code in the program cache; the profile mode's push totals show nothing in the 1.7B pushing at the runner's rate after the staging (`silu_mul` 5.6, RMSNorm 7.3 cycles a word); bit for bit everywhere; the 1.7B's prefill 1.6-3.9% faster, decode 0.3-1.7%, ViT-Tiny 7.2%, ResNet-18 1.1%; on by default |
| [The long-context softmax: `SUB_EXP` and `DIV` push-bound, their row loops staged to replay](#the-long-context-softmax-sub_exp-and-div-push-bound-their-row-loops-staged-to-replay-2026-10-25-card-0) | 2026-10-25 | at 8,192 positions the softmax is 48% of a 64-token chunk's replay and its `SUB_EXP` and `DIV` push-bound (bodies past the replay buffer); split into replayed row loops, bit for bit: the 1.7B's prefill of 7,992 tokens **15.24 -> 12.28 s** (chunks of 64), **12.58 -> 10.00 s** (512); the softmax as one streamed op per tile row measured slower, opt-in (`TT_SOFTMAX_ROWS=1`); the `.ttinsn` trigger fired |
| [Residency plans over reused GDDR](#residency-plans-over-reused-gddr-2026-10-24-card-0) | 2026-10-24 | G2: chunk captures reuse their GDDR and keep their L1 residency plans; prefill 1.2-2.1% faster at reuse's free GDDR, the first build 2.4-6.6x longer |
| [Prefill products that reuse their operands](#prefill-products-that-reuse-their-operands-2026-10-24-card-0) | 2026-10-24 | 2-D blocked products, `K` streamed, partials in L1 (the default since; `TT_MATMUL_BLOCK=off` turns it off): the 1.7B's prefill products **2.9-3.6x** at `m` >= 512 (`gate\|up` 5.21 -> **18.23** TFLOPS at `m` = 2,048), compute-bound at ~0.4-0.6 us a K-tile pair; its prefill at 8,192 positions with chunks of 512 **1.24 / 6.81 / 18.33 -> 0.48 / 3.70 / 12.59 s** (1,000 / 4,000 / 7,992 tokens) |
| [GDDR reused within a capture](#gddr-reused-within-a-capture-2026-10-24-card-0) | 2026-10-24 | 1.7B at 8,192 positions, chunk captures reusing their intermediates' GDDR (the default since; `TT_CHUNK_REUSE=0` turns it off): GDDR free after the build **2.10 -> 17.78 GB**, the build 226 -> 127 s, prefill unchanged; chunks of 512 now capture: prefill 1,000 / 7,992 tokens 1,236 / 18,323 -> **1,011 / 16,877 ms** |
| [How much of the card's compute a long prefill uses](#how-much-of-the-cards-compute-a-long-prefill-uses-2026-10-24-card-0) | 2026-10-24 | 1.7B prefill at 8,192 positions: **1.1-1.7% of the ~166 TFLOPS derived peak** (1.87 TFLOPS over a 7,992-token prompt); a 64-token chunk's projections 3.73 TFLOPS with the Matrix Unit busy 4% of their span; products plateau at **5.2 TFLOPS** (`gate\|up`) and 2.8 (`down`) even at `m` = 2,048, GDDR-bound at ~400 GB/s: larger chunks do not raise the rate, operand reuse does |
| [A long prompt's prefill: chunks attend to a prefix, the GQA mask read as a block](#a-long-prompts-prefill-chunks-attend-to-a-prefix-the-gqa-mask-read-as-a-block-2026-10-24-card-0) | 2026-10-24 | 1.7B, 8,192-position cache, chunks of 64: prefill of 1,000 / 4,000 / 7,992 tokens **4.69 / 18.46 / 36.63 s -> 1.24 / 6.81 / 18.33 s** (213-218 -> 809 / 587 / 436 tokens/s); the mask's row gather alone was 36% of a chunk; decode unchanged |
| [The 1.7B at 8,192 positions from a 7,992-token prompt](#the-17b-at-8192-positions-from-a-7992-token-prompt-2026-10-24-card-0) | 2026-10-24 | traced prompt and 8 tokens 38.7 s against burn-flex's 1,847 s, the same tokens; chunks of 64 |
| [The 1.7B at its native 8,192 positions](#the-17b-at-its-native-8192-positions-2026-10-23-card-0) | 2026-10-23 | first run past a 512-position cache, after looped element-wise and reduce programs (`long-context.md`): builds (235 s first, 72.5 s second), **17.0 ms** a step after 32 tokens, **26.0 ms** after 1,000 (attention as the composition at `Step(1024)`); past 8,192 the traces do not fit the program cache |
| [Flash-decode's probe: a head's positions in two halves](#flash-decodes-probe-a-heads-positions-in-two-halves-2026-10-23-card-0) | 2026-10-23 | each head's attention as two halves on 64 units with **no exchange** (timing only): isolated, 80.6 -> 60.0 us at 512 positions; in a 1.7B step 16.81 / 18.19 -> **17.08 / 17.71 ms**, 19.7 us a layer at `Step(512)` before any exchange, below the 20 us-after-exchanges stop rule; stopped, A5 parked; today's job does not fit L1 past 512 positions, halves fit to 1024 |
| [A product's units metered, and a balanced deal](#a-products-units-metered-and-a-balanced-deal-2026-10-23-card-0) | 2026-10-23 | each unit's bytes in a product's span against its time (`skew.tsv`): `gate\|up`'s units 0-47 read 1.33 MB each at ~6 GB/s while its 40 prefetching units finish in 13 us; dealing those columns over all 104 units (opt-in, `TT_BALANCED_DEAL=1`) is bit for bit but **not faster** (16.81 / 18.21 -> 16.86 / 18.21 ms): each unit reads slower as more read, the span's aggregate rate stays ~350-390 GB/s, and the head gets slower (830 -> 925 us); the longest unit does not bind |
| [Layer sub-traces: stored bodies and calls](#layer-sub-traces-stored-bodies-and-calls-2026-10-23-card-0) | 2026-10-23 | one layer body a unit and a `CALL_BODY` a layer (opt-in, `TT_SUB_TRACES=1`), bit for bit: the 1.7B's trace streams 675 -> 384 MB (`Step` 19.3 -> 4.9 MB, `Chunk(64)` 107 -> 21), but a 1.7B step **0.15 ms slower** (16.77 / 18.19 -> 16.94 / 18.33) and the 135M 0.05-0.08; not the default |
| [Room for a second job's `B`: the trace arena and second jobs](#room-for-a-second-jobs-b-the-trace-arena-and-second-jobs-2026-10-23-card-0) | 2026-10-23 | a capture's region at the top of `PROGRAMS` and its `B` rings past `DATA`: 16.78 / 18.15 ms, unchanged; idle units taking a second job's `B` there: bit for bit, **slower** (17.18 / 18.54 against 16.77 / 18.14), 266 MB more read ahead but longer barriers; room for `B` no longer binds |
| [The mailboxes packed: the L1 map before room for a second `B`](#the-mailboxes-packed-the-l1-map-before-room-for-a-second-b-2026-10-22-card-0) | 2026-10-22 | the mailboxes moved into 40 KiB above the program slots, 88 KiB of capture-only L1 left beside `DATA`; nothing uses it yet: a 1.7B step 16.79 / 18.20 -> **16.76 / 18.17 ms**, the 135M, ResNet-18 and ViT-Tiny unchanged; a first form that grew `DATA` itself changed every arena-sized choice |
| [Each unit's own prefetch anchor](#each-units-own-prefetch-anchor-2026-10-22-card-0) | 2026-10-22 | each unit's prefetch anchored at the last weight-streaming product it took part in, not the last overall: `gate\|up`'s busy units that sat out `o` read under RoPE, the cache write and attention; a 1.7B step 16.87 / 18.29 -> **16.79 / 18.20 ms**, 429 GB/s, the same 3.48 GB read ahead (L1 holds one job a unit); the 135M 0.01-0.03 ms slower; on by default |
| [A column's `K` chain handed between two units](#a-columns-k-chain-handed-between-two-units-2026-10-22-card-0) | 2026-10-22 | `down`'s whole columns handed at a chunk to spare units, as a second op, bit for bit: a 1.7B step 16.88 / 18.32 -> **17.07 / 18.51 ms** (slower; opt-in): `down` 179 -> 172 us, but the halves contend at GDDR (up to 137 us, not ~88) and `qkv` 51 -> 72 us as the spare units start its read ahead later |
| [`down` prefetched, and the unit counts re-swept](#down-prefetched-and-the-unit-counts-re-swept-2026-10-22-card-0) | 2026-10-22 | each of 40 idle units reads a streamed column's first two chunks ahead: a 1.7B step 17.29 / 18.72 -> **16.87 / 18.30 ms**, 426 GB/s, `qkv` 90 -> 51 us a layer; the prefetch and stream unit counts kept at 40 / 64 / 40; `down`'s 24 busy units now bind it (a whole column each at one unit's rate) |
| [The weight stream metered](#the-weight-stream-metered-what-is-read-ahead-the-prefetchs-wait-and-each-units-own-time-2026-10-22-card-0) | 2026-10-22 | prefetched bytes charged to their product, the prefetch `WAIT` stamped, every unit timed: a 1.7B step's weights stream at **389 GB/s**, 2.97 GB read ahead; unit 0 waits 28 / 67 us a layer for its own prefetch in `qkv` / `gate\|up`; the units read unevenly by where they sit among the readers; a weight stream's reads at 2 in flight even them out: a 1.7B step 18.44 / 19.83 -> **17.27 / 18.71 ms**, 416 GB/s, the 135M unchanged |
| [Residency on by default, its region sized under the products' cliff](#residency-on-by-default-its-region-sized-under-the-products-cliff-2026-10-21-card-0) | 2026-10-21 | a region costs a product only past its plan's floor (110,464 bytes at `K` = 2048: +8-10% one 64-byte step past it); each plan's region sized under its graph's cap, plans cached, residency on by default: a 1.7B step 21.00 / 22.25 -> **20.07 / 21.28 ms**, nothing slower; builds +20-70% (open) |
| [Rows held by a few of their readers, and never-read writes dropped](#rows-held-by-a-few-of-their-readers-and-never-read-writes-dropped-2026-10-20-card-0) | 2026-10-20 | a row many units read whole, held by 2 of them instead of multicast to all, and the writes nothing reads dropped: with `TT_RESIDENCY=1` a 1.7B step 21.03 / 22.25 -> **20.06 / 21.28 ms** (card 0); of the probe's three ways, multicast acknowledgements counted once a run changed nothing |
| [Busy-unit prefetch and the prefetch pump](#busy-unit-prefetch-and-the-prefetch-pump-2026-10-20-cards-0-and-1) | 2026-10-20 | a product's own units read `B` ahead under the ops before it: the products 15.24 -> 11.66 ms, but the small ops' reads queue behind the prefetch (the residual add 14 -> ~100 us): the step 20.97 -> 21.58 ms, at best 20.74 / 21.76 with ID 6's cap at 2 / 1; opt-in |
| [The Phase 8 feasibility probe](#the-phase-8-feasibility-probe-the-step-without-its-weight-stream-and-under-one-2026-10-20-cards-0-and-1) | 2026-10-20 | a 1.7B decode step with its weights free is **7.85 ms** (today 20.92); under a ~300 GB/s stream on idle units its ops cost 1.6x, mostly drains waiting on reads; L1, not bandwidth, bounds a continuous stream; the packed-`A` ring wastes ~254 KB a product unit |
| [The token on the card, RoPE as one op, and three copies gone](#the-token-on-the-card-rope-as-one-op-and-three-copies-gone-2026-10-19-cards-0-and-1) | 2026-10-19 | a row's argmax as one native op and the greedy token read back alone; RoPE as one op; a no-op reshape, the value's copy and the context's repack gone: a 1.7B decode step -> **20.95 / 21.41 / 22.18 ms**, 135M -> **8.00 / 8.59 / 9.38**; sampling on the card works (112 ms a token) |
| [RMSNorm as one op, and one region a job](#rmsnorm-as-one-op-and-one-region-a-job-2026-10-19-cards-0-and-1) | 2026-10-19 | a job's kernels share one semaphore initialisation, so they run as one region (attention 35 -> 25 us a layer); RMSNorm's statistic and `DIV` as one op on 32 units: a 1.7B decode step -> **22.24 / 22.70 / 23.43 ms** |
| [Decode attention as one op](#decode-attention-as-one-op-2026-10-19-cards-0-and-1) | 2026-10-19 | a decode step's attention a key/value head on one unit, seven kernels in L1, bit for bit: a 1.7B decode step -> **22.78 / 23.26 / 23.98 ms**, 135M -> **9.58 / 10.11 / 10.96**; a head's rows at row 0 of its tile, or `SUB_EXP` and `DIV` cost ~8 us a score tile |
| [Decode products: their rows, a packed `A`, a streamed `K`, prefetched weights](#decode-products-their-rows-a-packed-a-a-streamed-k-prefetched-weights-2026-10-18-cards-0-and-1) | 2026-10-18 | the m = 1 kernel computes only its rows, a one-row `A` read packed, a blocked `K` streamed, the next product's weights read on idle units under the small ops, bit for bit: a 1.7B decode step -> **26.47 / 27.14 / 27.97 ms**, 135M -> **12.62 / 13.06 / 13.59** |
| [A position-major key/value cache](#a-position-major-keyvalue-cache-2026-10-18-cards-0-and-1) | 2026-10-18 | the cache stored `[1, 1, L, kv d]`, so a step writes its projection's row as it is (no repack), bit for bit: a 1.7B decode step -> **31.72 / 32.31 / 33.21 ms**, 135M -> **13.71 / 14.16 / 14.66** |
| [The cache write's and the embedding's moves spread](#the-cache-writes-and-the-embeddings-moves-spread-2026-10-18-cards-0-and-1) | 2026-10-18 | a repack's reads in flight together, one batch's row scatter split between units, and a ragged row select over every unit, bit for bit: a 1.7B decode step -> **33.05 / 33.59 / 34.51 ms**, 135M -> **14.04 / 14.45 / 15.04** |
| [Thin products on 64 units; attention's scale and mask as one op](#thin-products-on-64-units-attentions-scale-and-mask-as-one-op-2026-10-18-cards-0-and-1) | 2026-10-18 | a one-tile-row product over a long `K` on at most 64 units (~1.2 ms), and `mask ? -inf : s x` in one pass (~0.1-0.2 ms), bit for bit: a 1.7B decode step -> **34.35 / 34.87 / 35.76 ms**, 135M -> **14.28 / 14.68 / 15.25** |
| [RoPE's sum as one op](#ropes-sum-as-one-op-2026-10-18-cards-0-and-1) | 2026-10-18 | `x cos + rotate(x) sin`'s second product and sum in one pass (`MUL_ADD`, a chain fuser), bit for bit: a 1.7B decode step -> **35.64 / 36.22 / 37.20 ms**, 135M -> **14.43 / 14.92 / 15.46** |
| [Attention's softmax in four ops](#attentions-softmax-in-four-ops-2026-10-18-cards-0-and-1) | 2026-10-18 | `exp(x - max)` in one pass and each clamp on its reduction, bit for bit: a 1.7B decode step -> **36.12 / 36.52 / 37.54 ms**, 135M -> **14.80 / 15.29 / 15.86** |
| [The bound on a decode product's `A` reads](#the-bound-on-a-decode-products-a-reads-2026-10-18-card-0) | 2026-10-18 | every block reading only `B` (a timing probe): a 1.7B layer's products ~143 us faster (`down` 270 -> 198 us), ~3.4 ms a step at most for reading `A` once a product |
| [A stacked product's tail rows left unread](#a-stacked-products-tail-rows-left-unread-2026-10-17-cards-0-and-1) | 2026-10-17 | a batched product's padded left blocks no longer read their tail rows as zeros under a stacked output: a 1.7B decode step -> **36.89 / 37.30 / 38.36 ms**, 135M -> **16.05 / 16.48 / 17.29** |
| [A transposed `B` transposed by the unpacker](#a-transposed-b-transposed-by-the-unpacker-2026-10-17-cards-0-and-1) | 2026-10-17 | a matmul's transposed `B` read as it lies and transposed by unpacker 0 (`Haloize_mode`, faces swapped), not by the mover at ~10 us a tile: bit for bit; a 1.7B decode step -> **37.24 / 38.66 / 40.50 ms**, 135M -> **17.10 / 17.52 / 18.25** |
| [Element-wise ops on a decode row's row groups](#element-wise-ops-on-a-decode-rows-row-groups-2026-10-17-cards-0-and-1) | 2026-10-17 | lanewise SFPU kinds on a `[1, W]` row run 1 of 8 row groups: a 1.7B decode step 38.93 / 41.38 / 44.58 -> **37.69 / 40.20 / 43.41 ms**, 135M -> **17.51 / 17.97 / 18.76** |
| [Captured barriers on the units an op ran on](#captured-barriers-on-the-units-an-op-ran-on-2026-10-17-cards-0-and-1) | 2026-10-17 | a captured op's barrier counts the units it ran on (waits for a unit that sat ops out, in its stream): no step time change (1.7B 38.93 / 41.38 / 44.58 ms); the condition for a cross-op prefetch |
| [A traced cache written in place](#a-traced-cache-written-in-place-2026-10-17-cards-0-and-1) | 2026-10-17 | a traced step's cache donated and written in place (no tile copy, no write-back; a stale read refused by name), the write's indices read as a row: a 1.7B decode step 41.83 / 44.25 / 47.40 -> **38.97 / 41.41 / 44.58 ms**, 135M 20.03-21.19 -> **18.59 / 19.07 / 19.79** |
| [Decode products against their weight stream](#decode-products-against-their-weight-stream-2026-10-17-card-0) | 2026-10-17 | the card reads a weight at **~488 GB/s** (95% of 512) as consecutive tiles on 120 units, 446-458 dealt a column a unit (one channel a column: ~7%, not P5's bound); 64 units saturate; an `m = 1` product takes 1.2-1.8x its weights' stream (`o` 74 against 38 us, `down` 269 against 150): `A`'s reads, a ~15 us kernel tail, the last round |
| [The 1.7B against its roofline, and a prefill product's rate](#the-17b-against-its-roofline-and-a-prefill-products-rate-2026-10-17-cards-0-and-1) | 2026-10-17 | 1.7B prefill re-measured: **315 / 741 / 861 tokens/s** (was 267 / 657 / 771), decode unchanged (41.80-47.44 ms); a prefill-shaped product reaches 2.0-4.2 TFLOPS (~2.5% of HiFi4's ~166), bound by GDDR: `B` re-read per tile row of `A`, `A` per column block (3.2 GB for 77 MB of operands at 390 GB/s) |
| [A decode step in bytes, and the activation once a unit](#a-decode-step-in-bytes-and-the-activation-once-a-unit-2026-10-17-cards-0-and-1) | 2026-10-17 | the profile mode counts every captured op's GDDR bytes and entries (`ops.tsv`, a "Step budget" a trace): a 1.7B step moves 9.6 GB, 20.5 ms at 469 GB/s, against 42.3 ms; its weights 14.8 ms; `A` 1.25 GB; the cache copies 0.83 GB; `gate\|up` at 367 GB/s, not ~490. A unit's later blocks of a product skip `A` (`GATHER_A_RESIDENT`): 1.7B **41.83 / 44.25 / 47.40 ms**. Cross-op prefetch into L1 capped at ~4.4 ms a step |
| [RMSNorm's statistic over a decode row's row groups](#rmsnorms-statistic-over-a-decode-rows-row-groups-2026-10-16-cards-0-and-1) | 2026-10-16 | the statistic kernel runs only the row groups a tile row's rows occupy (1 of 8 for a decode row): its kernel 14.95 -> 5.58 us a norm; a 1.7B decode step 43.42 / 45.85 / 49.00 -> **42.97 / 45.41 / 48.59 ms**, 135M 20.20-21.34 -> **19.94 / 20.42 / 21.11**. Reading only the rows used (a thin `READ_RUN`, ~74% fewer bytes) made the read slower, 19.15 -> 21.01 us, and was reverted |
| [Decode fusers: sigmoid, SiLU and RMSNorm](#decode-fusers-sigmoid-silu-and-rmsnorm-2026-10-16-cards-0-and-1) | 2026-10-16 | decode runs on `Tt` (burn-fusion), with three chain fusers bit for bit `TtBackend`: Burn's sigmoid composition as the native sigmoid, `silu(gate) * up` as one SFPU pass, RMSNorm's statistic as one reduction kernel. A 1.7B decode step 45.23 / 47.71 / 50.78 -> **43.42 / 45.85 / 49.00 ms** (23.0-20.4 tokens/s), 135M 22.46-23.63 -> **20.20 / 20.66 / 21.34**. A norm that also divided in one kernel was 640 us a norm (71.5 ms a 1.7B step): one unit pushed `DIV`'s instructions for 64 tiles |
| [Block views: RoPE and SiLU without repacks or copies](#block-views-rope-and-silu-without-repacks-or-copies-2026-10-16-cards-0-and-1) | 2026-10-16 | element-wise ops read a block of a buffer in place, RoPE runs in the projection's layout (its table laid over the heads once a step, its halves swapped by tile copies): a 1.7B decode step 47.90 / 50.37 / 53.53 -> **45.23 / 47.71 / 50.78 ms** (22.1-19.7 tokens/s), 135M 22.91-23.98 -> **22.46 / 22.95 / 23.63**; RoPE's four repacks a layer gone, the key write now repacks (S1d); F0: the step under burn-fusion is +1.5 / +2.2 ms (its sigmoid is Burn's 8-op composition) |
| [Decode matmuls read only the activation rows they use](#decode-matmuls-read-only-the-activation-rows-they-use-2026-10-16-cards-0-and-1) | 2026-10-16 | P3 (fused `q\|k\|v` and `gate\|up`, `Llama::fused`): 1.7B **47.90 / 50.37 / 53.53 ms**, 135M **22.91-23.98**; `gate\|up` at ~490 GB/s. P0-P2: an `m = 1` product's `GATHER` reads each `A` tile through row `r` of face 1 (one entry, ~27% of the bytes), not the whole tile, and a one-tile-row product's last round is spread over the units: a 1.7B decode step 57.21 / 59.64 / 62.81 -> **49.78 / 52.27 / 55.44 ms** (20.1-18.0 tokens/s), its matmuls 33.8 -> 26.3 ms; two face-row reads a tile instead were *slower* on the 135M (the mover's cost is per entry); what is left is entry-bound on B |
| [A cache write of one row a head](#a-cache-write-of-one-row-a-head-2026-10-16-cards-0-and-1) | 2026-10-16 | `scatter_nd` with `Assign` is one row scatter at resident indices (NC's `SCATTER_ROWS`), and `FixedCache` writes a step with it: a 1.7B decode step 73.65 / 76.08 / 79.30 -> **57.21 / 59.64 / 62.81 ms** (17.5-15.9 tokens/s), the 135M step 25.81-26.99 -> 24.40-25.53 (burn-flex 26.66-31.12); the cache write is 5.0 of 56.8 ms a 1.7B step, was ~20 |
| [Where a SmolLM2-1.7B step goes: the profile mode](#where-a-smollm2-17b-step-goes-the-profile-mode-2026-10-15-cards-0-and-1) | 2026-10-15 | the first profile from the profile mode (`cargo xtask bench --profile`): a 1.7B decode step is 46% matmuls (~200 GB/s), **24% the cache write's `expand`** (32 key/value heads), ~30% small ops; stamping compiled in costs 0.46 ms a 135M step, so it is now a build feature |
| [SmolLM2-1.7B-Instruct on the card](#smollm2-17b-instruct-on-the-card-2026-10-15-card-1) | 2026-10-15 | the first model past 1B parameters, traced, F32, every tile: decode 13.6-12.6 tokens/s (burn-flex 3.4-3.0), prefill 267-771 tokens/s (burn-flex 7.6-24.7); decode reads its weights at 86-93 GB/s, 17-18% of GDDR's 512 |
| [Decode length and trace size](#decode-length-and-trace-size-2026-10-15-cards-0-and-1) | 2026-10-15 | one GDDR region a unit a trace (traces 3,754 -> 563 MB, build 44.9 -> 18.8 s); grouped-query attention without `repeat_kv` and steps attending to 64/128/256/512 positions: decode over a 512-position cache 32.29 -> 26.13-27.31 ms, a generation 0.60x-0.90x burn-flex's time |
| [Traced generation, end to end](#traced-generation-end-to-end-2026-10-15-cards-0-and-1) | 2026-10-15 | `TracedGenerator`, token ids in and logits out, the step and chunks of 64/128/256 over one cache: the four traces hold 81 KB of the 240 KB program cache together; a decode step costs its cache's length (512 positions 32.3 ms, 320 28.5, 64 26.5); over 320 positions a 256-token prompt plus 64 tokens takes 1,860 ms against burn-flex's 2,996, first token 61.7 against 1,020 |
| [A traced replay's fixed cost](#a-traced-replays-fixed-cost-2026-10-15-cards-0-and-1) | 2026-10-15 | the 37.2 ms traced SmolLM2 decode step broken down op by op (unit 0's mover stamps): ~84 ops a layer at ~13 us, not the barrier; five fixes (matmul padding off `K`, a kept zero row, a kept transpose, the model's mask and RoPE, thin downloads untilized by the card) bring it to 26.46 ms, burn-flex 26.42 |
| [SmolLM2 prefill chunk size](#smollm2-prefill-chunk-size-2026-10-15-cards-0-and-1) | 2026-10-15 | a traced prefill chunk (`Llama::step_chunk`) costs ~33 ms + 0.18 ms a token on every tile: 256 tokens in 79 ms (burn-flex 1,040), so a prompt wants one chunk that covers it (buckets), not small chunks; one tile captures only single tokens |
| [SmolLM2 decode step traced](#smollm2-decode-step-traced-2026-10-15-cards-0-and-1) | 2026-10-15 | a fixed-shape decode step (`Llama::step_fixed`) captured once and replayed at every position, the cache written back on the card: 37.1 ms a token on every tile (burn-flex 26.6; eager 86.9 at best) |
| [ViT-Tiny traced](#vit-tiny-traced-2026-10-15-card-1) | 2026-10-15 | a replayed ViT-Tiny forward: 12.6 ms on every tile with the default spread (burn-flex 107.6, 8.5x faster), 61.9 at `work:64:4`; one tile does not capture; a decode step cannot be traced yet (its shapes grow a position a step) |
| [Attention scores kept in tile rows, and a kept causal mask](#attention-scores-kept-in-tile-rows-and-a-kept-causal-mask-2026-10-15-cards-0-and-1) | 2026-10-15 | ViT's scores stay a head per whole tile rows from `Q K^T` to `P V` and the causal mask is kept per attachment: ViT-Tiny 173.5 -> 129.1 ms on every tile (burn-flex 109.3), 481.9 -> 368.3 on one; a prefill call 13 -> 11 jobs |
| [Attention products in one job](#attention-products-in-one-job-2026-10-14-cards-0-and-1) | 2026-10-14 | a batched matmul takes a ragged `m` and heads stacked by rows (one row gather, not a repack a head): attention 64 -> 10 server jobs a decode call, 28 -> 10 a ViT call; ViT-Tiny 283.4 -> 173.5 ms on every tile (burn-flex 107.2), the SmolLM2 decode step 99.6 -> 86.5 |
| [Slices and swaps as views](#slices-and-swaps-as-views-2026-10-14-card-0) | 2026-10-14 | a positive-step slice is a view, a swap of a view stays one, a ragged view is a tile copy: ViT-Tiny 401.4 -> 283.4 ms on every tile (burn-flex 106.7), the SmolLM2 decode step 108.5 -> 99.6 |
| [Cache writes as a tile copy and written rows](#cache-writes-as-a-tile-copy-and-written-rows-2026-10-14-card-0) | 2026-10-14 | `slice_assign` of whole rows copies the destination by tile runs and writes only the value's rows: a SmolLM2 cache write 254 -> 25 us of server time, the decode step 117.3 -> 108.5 ms on every tile |
| [Native `cat`](#native-cat-2026-10-14-card-0) | 2026-10-14 | `cat` and `repeat_dim` are one row gather or one element repack, not a zero-fill and a `slice_assign` a piece: the SmolLM2 decode step 232.6 -> 117.3 ms on every tile (burn-flex 26.3), 623.9 -> 458.1 on one; its 121 `cat`s 196.6 -> 4.6 ms of server time |
| [Decode step: where the host time goes](#decode-step-where-the-host-time-goes-2026-10-14-card-0) | 2026-10-14 | jobs and server-thread time per Burn op: on one tile the SmolLM2 decode (624 ms) waits on m=1 matmuls; on every tile (233 ms) `cat`'s zero-fill and `slice_assign` are 61% of the server thread; ViT-Tiny is attention and repacking `swap_dims`/`slice`, not per-op submission |
| [Chunk-free convolution and max pooling](#chunk-free-convolution-and-max-pooling-2026-10-14-cards-0-and-1) | 2026-10-14 | one tap select and one product a convolution, NHWC views between layers: ResNet-18 16.3 s -> 782 ms on one tile (5.0x burn-flex), 131 ms on every tile at `work:64:4` (burn-flex 151) |
| [tt-metal reference: DRAM reads by core count](#tt-metal-reference-dram-reads-by-core-count-2026-10-13-card-1) | 2026-10-13 | tt-metal's compiled reader takes ~125 cycles a 4 KiB page, ours 359 safe / 175 fast; at scale ours reaches 94-97% of the card, the plain interleaved tt-metal pattern 71-81% |
| [Host-encoded read entries](#host-encoded-read-entries-2026-10-13-card-0) | 2026-10-13 | a build-time mode of the B mover: a read entry 359 -> 175 device cycles (215 with the semantic guard); real flows 1.0x-1.95x; default stays safe |
| [Read-loop probe](#read-loop-probe-what-the-interpreter-costs-per-read-entry-2026-10-13-card-0) | 2026-10-13 | a shipped mover read entry is 359 device cycles; a bare loop 90-106; the host-timed 0.48 us includes ~0.21 us of list upload; the in-flight cap does not matter past 4 |
| [Open-all made strictly better](#open-all-made-strictly-better-2026-10-14-cards-0-and-1) | 2026-10-14 | no per-op loop over every open tile, and a tile's catch-up rides in its first list for the op: 120 tiles at a fixed spread match the best small session (transformer 77.9 against 79.8 on 2 tiles, MNIST 2.2 = 8 tiles), and a per-op spread now pays on mixed sizes (a 2048^2 add 725 us against 1,054 at a fixed 4, small ops 19.4 us both) |
| [Per-op tile spread](#per-op-tile-spread-2026-10-14-card-1) | 2026-10-14 | `Session::set_spread` / `TT_SPREAD`: a session can open every tile and give each op a few; at 120 tiles a fixed spread of 4 gives MNIST 2.2-2.3 ms/step (6.7 on every tile, 2.1 on an 8-tile session) and the transformer ~80 (96.8; 74-76 on 2 tiles); spreads that vary per op lose to churn; the default stays every tile |
| [Barriers on the units an op ran on](#barriers-on-the-units-an-op-ran-on-2026-10-14-card-0) | 2026-10-14 | a tile an op does not use no longer enqueues a barrier list for it: the all-tiles transformer 404-422 -> 96-98 ms/step (now faster than one tile), all-tiles MNIST 12.9-13.4 -> 6.7, one tile unchanged, losses and accuracy identical |
| [Descriptor runs in a trace's prologue](#descriptor-runs-in-a-traces-prologue-2026-10-14-card-0) | 2026-10-14 | `record::POKE_RUN`: a trace's 51 `POKE`s become 9 records, 8,824 -> 4,892 device cycles a replay; a replay is 2.3-4.6 us shorter host-timed, its stream 124 -> 91 entries, and the 8-tile chunk boundary is gone |
| [Trace replay breakdown](#trace-replay-where-a-replayed-ops-device-time-goes-2026-10-14-card-0) | 2026-10-14 | a replayed tiny streaming op costs ~7.4-8.7 us, about half of it control (pair begin ~1.05 us, finish ~1.3-1.6, credits ~0.9, barrier ~0.6-0.7 on many tiles); the 51-`POKE` prologue is 7.2 us a replay; a chunk boundary is 0.75 us; the host adds ~2 us a tile |
| [Trace footprint](#trace-footprint-what-a-trace-costs-a-tile-2026-10-14-ttsim) | 2026-10-14 | a captured op costs ~18 stream entries (~0.6 KiB) but ~8 KiB of GDDR (whole-slot sections) and, per distinct op, ~4 KiB of pinned program cache (~0.6 KiB a program); programs are shared by hash; chunk padding is 0-1% |
| [Records and NC writes](#per-tile-cost-of-the-movers-records-and-ncs-writes-2026-10-13-cards-0-and-1) | 2026-10-13 | A record's tile costs a plain entry's ~340 cycles on B (read) and ~320-345 on NC (write); only plain entries gain from encoding |
| [Firmware image budget](#firmware-image-budget-and-core-assignment-2026-10-13-card-0) | 2026-10-13 | B's 24 KiB slot repacked to 42 KiB at no speed cost; `opt-level` 2 is as fast as 3 and 1.7 KB smaller, `s`/`z` are 1.6-7x slower |
| [Row select: an embedding lookup without staging](#row-select-an-embedding-lookup-without-staging-2026-10-13-card-0) | 2026-10-13 | a SmolLM2 token's lookup 15.9 s -> 260 us; the F32 SmolLM2 gate 575 s -> 33 s; a decode step is the host-bound 623 ms again |
| [Model ladder: real models on the card](#model-ladder-real-models-on-the-card-2026-10-12-cards-0-and-1) | 2026-10-12 | ResNet-18 105x, ViT-Tiny 7.8x and a SmolLM2 decode step 25x slower than burn-flex; a token embedding alone 15.9 s; 32-row chunking with host-built tables in convolution, pooling and gathers is the cost |
| [Accurate matmul cost](#accurate-matmul-cost-2026-10-12-card-0) | 2026-10-12 | opt-in F32-accuracy matmul on the Matrix Unit: 19x to 64x slower than the fast one; the element-wise work around the matmuls dominates |
| [Exact matmul cost](#exact-matmul-cost-2026-10-11-card-0) | 2026-10-11 | opt-in F32 matmul 1,000x to 22,000x slower than the fast one; linear in products |
| [`.ttinsn` push fusion, precise `gelu`](#ttinsn-push-fusion-precise-gelu-2026-10-10-card-0) | 2026-10-10 | experiment: 2.77x on a push-bound kernel; not adopted |
| [X6 mover NIU fast path](#x6-mover-niu-fast-path-2026-10-10-card-0) | 2026-10-10 | |
| [Approx transcendentals, per-tile saving](#approx-transcendentals-per-tile-saving-2026-10-10-card-0) | 2026-10-10 | |
| [P2 K-blocking and R3 norm release baselines](#p2-k-blocking-and-r3-norm-release-baselines-2026-10-10) | 2026-10-10 | |
| [ADC Z/W plane-copy tranche](#adc-zw-plane-copy-tranche-2026-10-06) | 2026-10-06 | contains the 2026-10-07 explicit L1 movement APIs |
| [ADC rectangle-copy instruction tranche](#adc-rectangle-copy-instruction-tranche-2026-10-06) | 2026-10-06 | |
| [Resident matrix chain benchmark](#resident-matrix-chain-benchmark-2026-10-06) | 2026-10-06 | |
| [Native operation baselines](#native-operation-baselines-2026-10-05) | 2026-10-05 | |
| [BF16 and mesh operation baselines](#bf16-and-mesh-operation-baselines-2026-10-05) | 2026-10-05 | |
| [Packed BF16 update](#packed-bf16-update-2026-10-05) | 2026-10-05 | |
| [Streaming ownership rollout](#streaming-ownership-rollout) | 2026-10-03 to 2026-10-04 | undated heading; overlap thresholds 2026-10-04 |
| [GDDR6 through the data mover](#gddr6-through-the-data-mover) | 2026-10-02 to 2026-10-03 | undated heading; pre-streaming baseline |
| [Core path: B → T0/T1/T2](#core-path-b--t0t1t2) | pre-streaming | undated heading |
| [Ethernet and 800G](#ethernet-and-800g) | pre-streaming | undated heading |
| [Reader / writer specialisation](#reader--writer-specialisation-2026-10-03) | 2026-10-03 | refers back to the GDDR6 section above it |

## Change log

Newest first within this table. Run = the `target/silicon/bench/<stamp>` it came from.
The dated `###` subsections after this table are in the order they were appended (oldest
first) and are kept in that order because they cross-reference each other ("continuation
below"); the dated top-level sections of this file are ordered newest-first (see the index at
the top). Use each section's own date, and this table for the chronology.

| Date | Run | Change | Scoreboard effect |
|---|---|---|---|
| 2026-12-05 | `1796430918`; `1796433171`, `1796434790`, `1796446713`; `1796436451`; `1796438444` (cards 0 and 1, `qwen4-35b`) | Qwen4-35B-A3B on two cards ([plan](../plans/qwen4-35b-a3b.md) phase 5), performance contract, BFP8 experts dealt by id, traced on `TtBackend`: four layers on two cards bit for bit their one-card oracle (309 s); all 40 layers **81.9-82.0 ms** a decode step (median of 31; `1796446713` the same to the digit), prompts 1.6-1.9 s, top-1 94.53% / top-5 100% against HuggingFace, PCC 0.993082 against burn-flex's emulation; the reference contract's arithmetic on the same stored values 0.992340 (the floor's baseline: routing near-ties, [operating notes](silicon-operating-notes.md#qwen4-35b-a3b-on-two-cards-gddr-the-caches-placement-and-the-distance-from-burn-flex-2026-12-05-cards-0-and-1)). One card, first four layers (`step305_qwen4`): 13.1 ms a step traced, 523 ms a token eager under the reference contract | New row: Qwen4-35B-A3B on two cards |
| 2026-12-01 | `1796090854`, `1796091605` (profiles); `1796095852`, `1796096354`, `1796096858`, `1796097385` (ABBA); `1796093845`, `1796095055`, `1796098245`, `1796099447` (gates) (cards 0 and 1, `tp-inkling`) | T5's index window in the B mover (experts dealt by expert read only a card's own; `GATHER_INDEXED` windows, zero-filled `B` in L1): profiled first, the step bound by op count (~3,700 ops a card, ~21 us each; routed products 1.32x an op for 1.89x the bytes). ABBA, Inkling BFP8 on two cards, `Tt`, performance contract: **window 92.78 / 92.85 ms against the remap's 91.04 / 90.98 (+1.8 ms)**, predicted -2 to -4, kill below 1.5 ms gain: **killed**, deleted. Multi-slot fills: BFP4 `TtBackend` 106.91 against 105.63, BFP8 `Tt` wrong (not found). `step280` 3/3, `step12_mnist` 8/8 with it ([plan](../plans/tensor-parallelism.md) T5; [failed-approaches](failed-approaches.md)) | None: the T5 row stands at 90.75 |
| 2026-12-01 | `1796083701`; `1796084511`; `1796082469` (cards 0 and 1, `tp-inkling` `1d68380`) | T5, Inkling 2 Mini on two cards, first form (experts dealt by id as `[E0..63, Z]` / `[E64..127, Z]`, each card's routed `down` a `K` half summed card 0's first, the rest replicated), performance contract, traced: **BFP8 experts on `Tt` 90.75 ms** a step (median of 31) against one card's BFP4 on `Tt` 79.70 (`inkling_traced_generation`, the same day): +13.9%, predicted ~87 (80-95), kill above 110: kept. Quality with BFP8: top-1 99.22%, top-5 100% against HuggingFace, PCC 0.999372 (least 0.9919) against burn-flex's emulated BFP8 model. BFP4 on two cards on `TtBackend` 105.63 ms, its one-card oracle 107.80, every teacher-forced logit row bit for bit. Load ~280 s a run, traces 200-370 s. On `Tt` the oracle differs from two cards (the prelude probe `1796081890`/`1796082099`: a context-dependent sigmoid fusion) ([plan](../plans/tensor-parallelism.md) T5) | New row: Inkling on two cards, BFP8 |
| 2026-11-30 | `1796074546`, `1796074769`, `1796074937`, `1796075104`, `1796075330`; pre-merge `1796075561`, `1796075729`, `1796075989` (cards 0 and 1, `0356146` and `0ca26bc`) | tp-mesh merged with main (G2.1/G2.2 chain fusion), the 1.7B traced decode step, performance contract, `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`, ABBA: **two cards 7.272 / 7.333 ms**, one card 7.628 / 7.612 / 7.610 (**-4.2%**); one card with `TT_ROW_PARALLEL=halves` 8.614. Digests: two cards `c708b02bac699b60` = the halves oracle's; one card `15722c463ea4d37f` (both unchanged by the merge). The pre-merge tree in the same window: one card 7.642, two cards 7.280, so the merge costs nothing; the ~1% above the earlier windows' 7.19 / 7.55 is drift between windows. No element-wise graph fuses on the 1.7B under the performance contract (`fused_counts` empty); each decode step holds 49 exchanges (48 partials, the pick), as before. `silicon_tp_decode` (now metering the exchanges), `silicon_tp_gather`, `step299` 15/15 (`1796073821`); `step285` 7/7, `step12_mnist` 8/8 (`1796071078`); conformance 2,973 of 3,025, 52 expected, 0 unexpected ([plan](../plans/tensor-parallelism.md#status-2026-11-30)) | TP row: 7.30 against 7.62 on the merged tree |
| 2026-11-30 | `1796025737`, `1796025965`, `1796026192`, `1796026418`, `1796026646`, `1796026871`; profile `1796027044` (cards 0 and 1, `b61c101`) | T4 item 16, the residual's add reading the other card's half dense (no put-back): put back 7.206 / 7.181 ms, read dense 7.215 / 7.107, compute alone 7.181; one card 7.549; every split digest `c708b02bac699b60`. -0.03 ms, predicted -0.12 to -0.2, kill below 0.08: **killed**, deleted. The put-back cost ~0.5 us inside its op (13.0 against 13.5 us), overlapped with the add's reads. **Final: two cards ~7.19 ms against one card's 7.55 (-4.8%)**, bit for bit the one-card halves oracle ([plan](../plans/tensor-parallelism.md#t4-the-17bs-decode-split) item 16) | TP row: 7.19 against 7.55 |
| 2026-11-30 | `1796022990`, `1796023220`, `1796023447`, `1796023675`, `1796023904`, `1796024132`, `1796024358`; profile `1796024528` (cards 0 and 1, `9fe72ad`) | T4 item 16 (b), the halves' sum fused into the residual add (`kind_sfpu::ADD_ADD`, bit for bit the two ops), the 1.7B traced decode step, performance contract, `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`, every split arm digest `c708b02bac699b60`: the sum apart 7.504 / 7.466 ms, **fused 7.245 / 7.180**, compute alone 7.564 / 7.089; one card 7.555. -0.27 ms, predicted -0.15 to -0.3: kept; **two cards 4.5% faster than one**. Profile: the residual's add with the sum 13.5 us (was 22.4) ([plan](../plans/tensor-parallelism.md#t4-the-17bs-decode-split) item 16) | TP row updated (7.21 against 7.555) |
| 2026-11-30 | `1796020150`, `1796020383`, `1796020616`, `1796020846`, `1796021074`, `1796021303`, `1796021533`; profile `1796021707` (cards 0 and 1, `38d98d5`) | T4 item 16 (a), the dense pack dealt as its product (no barrier between them in a trace), the 1.7B traced decode step, performance contract, `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`, every split arm digest `c708b02bac699b60`: own deal 7.654 / 7.785 ms (drifting up in the window), **dealt 7.522 / 7.485**, compute alone 7.714 / 7.412; one card 7.551. -0.22 ms, predicted -0.15 to -0.25: kept; **two cards slightly faster than one**. Profile: the packs merged into `o`'s and `down`'s ops (18.6 against 15.1 + 5.7 us, 36.6 against 36.0 + 7.3), the dense exchanges 4.9 / 5.7 us, the unpack, sum and add 22.4 us ([plan](../plans/tensor-parallelism.md#t4-the-17bs-decode-split) item 16) | TP row updated (7.50 against 7.55) |
| 2026-11-30 | `1796016658`, `1796016887`, `1796017117`, `1796017346`, `1796017575`, `1796017801`, `1796018030`; profile `1796018200` (cards 0 and 1, `9197ea5`) | T4 item 15 lever 3, dense partial rows, the 1.7B traced decode step, performance contract, `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`, every split arm digest `c708b02bac699b60` (the oracle's): whole tiles (`38be11c`'s step) 8.207 / 8.138 ms (12,484 KiB a sender, span 1,189.6 us); **dense 7.543 / 7.560** (394 KiB, span 157.7); compute alone 7.153 / 7.480; one card 7.562. -0.62 ms (-7.6%), predicted -0.5 to -0.9: kept; **two cards equal one card**. The pack 5.7-7.3 us an op (barrier 2.1-3.4), the unpack ~4 us inside the sum's op: ~0.5 ms a step ([plan](../plans/tensor-parallelism.md#t4-the-17bs-decode-split) items 15, 16) | TP row updated (7.55 against 7.56) |
| 2026-11-30 | `1796011873`, `1796012099`, `1796012327`, `1796012555`, `1796012780`, `1796013003`, `1796013230`, `1796013399`, `1796013580`, `1796013759`; profile `1796013933` (cards 0 and 1, `598b418`) | T4 item 14, the Megatron layout, the 1.7B traced decode step, performance contract, `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`: columns (V2-13a) 8.485 / 8.497 ms (97 exchanges, span 1,505.5 us, digest `15722c463ea4d37f`); **Megatron 8.093 / 8.186** (49 exchanges, span 1,187.7 us, digest `c708b02bac699b60`, bit for bit its oracle); compute alone 7.085 / 7.113; one card 7.593 / 7.554; one card with `TT_ROW_PARALLEL=halves` 8.585 / 8.544 (+13%, Megatron's digest). -0.35 ms (-4.1%), predicted -0.03 to -0.44: kept, the only layout (v1 and the columns layout deleted); one card keeps its default. Profile: card 0's replay 8,022 us, products 3,295 at 349 GB/s; `o` 64 units 15.0 us (no gain), `down` 64 units 33 us (~285 GB/s, read-bound), the halves' sum with the residual add 17 us twice a layer; the exchanges ~26 us each, the long wait alternating between the cards, the senders' span ~24 us each (256 KiB at ~11 GB/s) ([plan](../plans/tensor-parallelism.md#t4-the-17bs-decode-split) items 14, 15) | TP row updated (8.14 against 7.57) |
| 2026-11-30 | `1796009645` (meter); profiles `1796009724`, `1796010133`, `1796010512`, `1796010914` (card 0, `f89091d`) | T4 item 13d, a decode unit's GDDR read rate: **set by the entry size, not the queue depth** (~0.33 us an entry at any size or cap): 1,152 B 3.0-3.5 GB/s a unit at caps 1-8 (120 units 335-409 card-wide), 4,608 B 10-14 (64 units 420-484), 16 KiB 25-45 (32 units 410-470), 64 KiB 25-56 (32 units 440-470); R1 fires. One card's `Step(64)` replay 7,649 us (products 5,063 at 404 GB/s, barriers 1,635, weights at 264 GB/s); `TT_PROBE_STREAM=skip` 5,355 (barriers 986): the weight reads ~2.3 ms of the step; `TT_STREAM_CAP_BF16=8` 7,587 (-0.8%, noise), `TT_PREFETCH_CAP=4` 8,095 (+5.8%): deeper queues lose or do nothing (failed-approaches row). Multi-tile entries for streamed products bounded as item 13e ([plan](../plans/tensor-parallelism.md#t4-the-17bs-decode-split) 13d, 13e) | new unit-read row |
| 2026-11-30 | `1796007707`, `1796007883`, `1796008107`, `1796008329`, `1796008552`, `1796008779`; profile `1796008950` (cards 0 and 1, `c1e76a4`) | T4 item 13a, one product per projection a card: the 1.7B traced decode step, performance contract, `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`, every V2 digest `15722c463ea4d37f`: one card 7.586 / 7.553 ms, split (V2) 8.386 / 8.359 (exchange span 1,502.7 / 1,499.9 us), compute alone (N) 7.091 / 7.008. Against `ff4af98`: V2 -0.96, N -0.94 ms (predicted -1.2, kill below 0.6): **kept**. Profiled N: replay 6,876 us, products 3,363 at 340 GB/s (was 4,527 at 258); `qkv` one product on 96 units 22.3 / 25.5 us (was 41.6), `gate\|up` one on 120 units 29.3 (was 61.8); `o` 12.9 and `down` 32.8 us on 32 units. `silicon_tp_decode`, `step299` 7/7; conformance (ttsim) 2,973 of 3,025, 52 expected, 0 unexpected ([plan](../plans/tensor-parallelism.md#t4-the-17bs-decode-split) 13a) | TP row updated (8.37 against 7.57: still slower than one card) |
| 2026-11-30 | `1796001245`, `1796001415`, `1796001639`, `1796001861`, `1796002082`, `1796002306`, `1796002475`, `1796002707`; profiles `1796002935`, `1796003511`, `1796005006` (cards 0 and 1) | T4 item 12's meter at `ff4af98`, the 1.7B traced decode step, performance contract, digest `15722c463ea4d37f` on every real arm: one card 7.563 / 7.551 ms, split (V2, HEAD) 9.211 / 9.459, compute alone (`TT_TP_EXCHANGES=none`) 8.017 / 7.953, V1 11.430, V1 compute alone 7.825. The exchanges ~1.48 ms a step on card 0 (NoC-in 446, wire 236, remote 737 us). **The compute did not halve** (predicted 5.6-5.9): a card's products 4,527 us for half the bytes (258 GB/s) against one card's 5,064 (404 GB/s): half-width products on fewer units, `qkv` / `gate\|up` as 3 / 2 products a card, fixed costs per product. `silicon_tp_decode` 4/4 ([plan](../plans/tensor-parallelism.md#t4-the-17bs-decode-split) item 13) | TP row updated (still slower than one card) |
| 2026-11-30 | `1795996025`, `1795996200`, `1795996432`, `1795996666`, `1795996899`, `1795997131` (cards 0 and 1) | T4 ABBA at `4a316d0`: the 1.7B's traced decode step, performance contract, bit for bit (digest `15722c463ea4d37f`): one card ~7.63 ms, v1 (every product gathered) ~11.32, part 1 (results held split) ~10.00; prefill 14.7 / 21.9 / 19.3 ms. v1 predicted 6.9-7.3: missed by ~4 ms; two cards ~31% slower than one; kill criterion 2 fails. Decomposition next ([plan](../plans/tensor-parallelism.md#t4-the-17bs-decode-split)) | none (a regression against one card, not shipped as a default) |
| 2026-11-30 | `1795995944` (cards 0 and 1) | E1's small-request rate (`ping_pong_pieces`): ~430 ns a strided piece, flat over 32-256 pieces, 32 or 64 B; the row form by pieces killed ([failed-approaches](failed-approaches.md)) | new row |
| 2026-11-29 | `silicon_tp_decode` at `7925d8e` (598 s) and `4a316d0` (484 s), cards 0 and 1 | T4: the 1.7B's decode split over two cards, v1 (every product gathered) and v2 part 1 (results held split, `silu * up` on alike splits): every logit row bit for bit one card's, tokens `[504, 3575, 282, 4649, 314, 7042, 30, 2, 198, 2, 1, 9690, 198, 2, 198, 1]`, burn-flex F32 top-1 17/17; the doubled-half control bites; the withheld gather reported 3.0 s after the park. `silicon_tp_gather` 3/3. Correctness only: the bench is staged ([plan](../plans/tensor-parallelism.md#t4-the-17bs-decode-split)) | none yet |
| 2026-11-29 | `tt-mnist` at `9704020` (cards 0 and 1) | The batch from a resident set (`--resident-data`): one card 1.05 ms (-4.5%), data-parallel over Ethernet 1.62 ms (-9%), ~1.29x. [Section](#data-parallel-training-over-the-cards-ethernet-2026-11-29-cards-0-and-1). | Data-parallel row updated. |
| 2026-11-29 | `tt-mnist` at `05835e6` (cards 0 and 1) | Data-parallel over Ethernet with the W9 sync fix: MNIST 1.82 ms per 128 images (~1.23x one card's 1.12), the transformer 4.25 per 8 (~1.76x one card's 3.73). [Section](#data-parallel-training-over-the-cards-ethernet-2026-11-29-cards-0-and-1). | Data-parallel row updated. |
| 2026-11-29 | `1795967663`, `1795967676`, `tt-mnist` (cards 0 and 1) | Data-parallel over Ethernet, bucketed, one trace a card: MNIST 2.92 ms per 128 images, the transformer 4.45 per 8. [Section](#data-parallel-training-over-the-cards-ethernet-2026-11-29-cards-0-and-1). | Data-parallel row updated. |
| 2026-11-29 | `1795962490`, `1795962504`, `tt-mnist` (cards 0 and 1) | Data-parallel training, host-staged all-reduce, two traces a card: MNIST 3.97 ms per 128 images (one card 1.34 per 64), the transformer 4.77 per 8 sequences (3.76 per 4). [Section](#data-parallel-training-on-two-cards-host-staged-2026-11-29-cards-0-and-1). | Data-parallel rows added. |
| 2026-11-09 | card 0, `tt-mnist` | Every tile and traced training the defaults; eager `work:64:4`, captured on every unit. MNIST 1.31 ms a step traced, the transformer 3.75, both under burn-flex. [Section](#training-on-every-tile-traced-by-default-2026-11-09-card-0). | Training rows replaced. |
| 2026-11-09 | card 1, `qwen35-4b-demo.summary.log` | tt-metal `qwen36` on our Qwen3.5-4B weights: 38.0 ms on the card, 44-46 host-timed. [Section](#tt-metal-on-the-same-card-qwen35-4b-2026-11-09-card-1). | Qwen3.5-4B row in the parity table. |
| 2026-11-09 | ttnn-1794195777, `crates/tt-tests/bench/ttnn_parity/results-2026-11-09` | tt-metal v0.77 on card 1, same model and shapes (roadmap W0, F1): SmolLM2-1.7B batch 1 10.55 / 11.3 / 12.24 ms (performance / all-BF16 / accuracy) against our 9.90; batch 32 24.82 ms, 1,289 tokens/s; prefill GEMMs 122-315 TFLOPS against our 11-31. [Section](#tt-metal-on-the-same-card-smollm2-17b-and-its-products-2026-11-09-card-1). | New parity table in the scoreboard. |
| 2026-10-17 | 1792258449 / 1792258565 / 1792258604 | Roofline check for SmolLM2-1.7B (F32, one card): the generation re-measured (prefill 315 / 741 / 861 tokens/s, decode 41.80 / 44.24 / 47.44 ms) and a new traced product bench, `matmul_throughput` (2.0-4.2 TFLOPS at prefill shapes, GDDR-bound by operand re-reads). | New Roofline section; 1.7B prefill row and a matmul-rate row updated. |
| 2026-10-16 | 1792170667 / 1792171171 / 1792172763 / 1792174412 / 1792174499 / 1792172342 / 1792174906 | Block views (`decode-small-ops.md` S1, S2a; gate `step192`): element-wise ops on a block of a buffer read in place (`Session::eltwise_blocks`), RoPE in the projection's layout (`Strided::layout_moves`: the table laid over the heads once a step, the halves swapped by tile copies), a regrouped GQA `q` made plain once for attention. SmolLM2-1.7B decode 47.90 / 50.37 / 53.53 -> **45.23 / 47.71 / 50.78 ms**; 135M 22.91-23.98 -> **22.46 / 22.95 / 23.63** (burn-flex 29.5-31.0); card 1, every tile. F0: the same steps on `Fusion<TtBackend>` 47.49 / 49.90 / 53.08 and 24.00 / 24.52 / 25.15. | Decode rows updated. |
| 2026-10-16 | 1792161551 / 1792161623 / 1792162031 / 1792162257 | Fused projections (`decode-matmul-bandwidth.md` P3, `Llama::fused`, gate `step191`): a layer's 7 products become 4, bit for bit. SmolLM2-1.7B decode 49.78 / 52.27 / 55.44 -> **47.90 / 50.37 / 53.53 ms**; 135M 24.14-25.25 -> **22.91 / 23.35 / 23.98** (burn-flex 26.43-30.65); card 1, every tile. | Decode rows updated. |
| 2026-10-16 | 1792114379 / 1792114782 / 1792115180 / 1792115571 / 1792115848 / 1792118484 / 1792118871 / 1792119119 | Decode matmul bandwidth (`decode-matmul-bandwidth.md` P1, P2): thin `A` reads (`record::gather_rows`), first as two face-row reads a tile (1.7B 55.69-61.30 ms, 135M *slower*, 25.43-26.51), then as one prefix read (1.7B 51.15-56.71, 135M 24.07-25.21), then the last round of a one-tile-row product spread over the units (`tensor::thin_runs`). SmolLM2-1.7B decode 57.21 / 59.64 / 62.81 -> **49.78 / 52.27 / 55.44 ms**; 135M 24.40-25.53 -> 24.14-25.25 (burn-flex 26.05-30.44); card 1, every tile. | 1.7B decode row updated. |
| 2026-10-15 | 1792034179 / 1792034180 / 1792034647 / 1792035075 / 1792035466 / 1792035579 / 1792036613 / 1792036724 / 1792036850 / 1792036818 | A traced replay's fixed cost (`replay-fixed-cost.md`): P0 profile (2,418 ops, replay 36.0 ms; per op ~13 us; the barrier 0.6 us of it), then matmul padding off `K`, a kept zero row, a kept transpose for `B`, the model's mask expanded once a step and RoPE's sign in its table, thin downloads untilized by the card. SmolLM2 decode traced 37.2 -> **26.46 ms** (burn-flex 26.42), prefill 256 tokens 79.0 -> 73.1 ms, ViT-Tiny traced 12.6 -> 11.6, ResNet-18 traced 17.6 -> 17.2; card 1, every tile. | Rows updated. |
| 2026-10-15 | 1792031467 / 1792032275 / 1792032323 | SmolLM2 prefill chunk sweep (`smollm2_prefill_chunk_sweep`, traced `Llama::step_chunk`, 512-position cache): every tile 1 / 32 / 64 / 128 / 256 tokens a replay in 43.8 / 40.2 / 44.3 / 55.2 / 79.0 ms (burn-flex prefill of 32 / 128 / 256 tokens 175 / 514 / 1,040 ms), card 1; one tile does not capture 32 and up; `work:64:4` 228-418 ms. | New scoreboard row. |
| 2026-10-15 | 1792029144 / 1792029158 / 1792029169 | SmolLM2 decode step traced (`smollm2_decode_traced`, fixed shapes, cache as written-back state): 37.1 ms a replay on every tile with the default spread, 83.5 at `work:64:4`, 478.3 on one tile (burn-flex 25.5-26.6), card 1, bit for bit the eager fixed step. | New scoreboard row. |
| 2026-10-15 | 1792026627 / 1792026634 / 1792026639 | ViT-Tiny forward traced (`vit_tiny_forward_traced`): 12.6 ms a replay on every tile with the default spread, 61.9 at `work:64:4` (burn-flex 107.6), card 1, bit for bit the eager forward; one tile does not capture (program cache). | New scoreboard row. |
| 2026-10-15 | 1792026124 / 1792026138 | Attention's scores kept a head per whole tile rows (`padded_attention`) and the causal mask kept per attachment: ViT-Tiny 173.5 -> 129.1 ms on every tile at `work:64:4` (burn-flex 109.3), 481.9 -> 368.3 on one tile, card 1; the decode step unchanged (86.9; its single query keeps the stacked path); see "Attention scores kept in tile rows". | ViT rows updated in place. |
| 2026-10-14 | 1792019870 / 1792019882 / 1792019917 | Attention products in one job (ragged `m`, heads stacked by rows gathered once): ViT-Tiny 283.4 -> 173.5 ms and the SmolLM2 decode step 99.6 -> 86.5 ms on every tile at `work:64:4` (burn-flex 107.2 and 26.5), card 1; one tile ViT 481.9, decode 449.7; see "Attention products in one job". | ViT and decode rows updated in place. |
| 2026-10-14 | 1792000003 | ResNet-18 forward traced, every tile: 17.6 ms a replay against 205.7 untraced and burn-flex 151.7, card 1, bit for bit the eager forward; one tile does not capture (program cache); see "Chunk-free convolution and max pooling" below. | New scoreboard row. |
| 2026-10-14 | 1791996580 / 1791996716 / 1791996730 | Chunk-free convolution and max pooling (NHWC tap select, one product, views between layers): ResNet-18 forward 16,288 -> 782.3 ms on one tile, 131.1 ms on every tile at `work:64:4` (burn-flex 151-157 ms), card 1, top-1 validated; see "Chunk-free convolution and max pooling" below. | ResNet-18 rows updated in place. |
| 2026-10-13 | 1791851940 / 1791852097 | Row select (`Session::select_rows`, B's `SELECT_ROWS`): the embedding lookup of SmolLM2's 49,152 x 576 table, 15.9 s -> 260 us a token, validated against the host's rows; a decode step from a token id 623 ms; see "Row select" below. | Scoreboard rows updated in place. |
| 2026-10-12 | 1791846735 / 1791846823 | Model ladder: ResNet-18, ViT-Tiny and SmolLM2-135M forward passes against burn-flex on the same weights, cards 0 and 1 (one job per card), validated; see "Model ladder" below. | New scoreboard rows. |
| 2026-10-12 | 1791818553 | Accurate matmul (`MatmulMode::Accurate`) against the fast Matrix Unit matmul, seven shapes, card 0, validated; see "Accurate matmul cost" below. | New scoreboard row. |
| 2026-10-11 | 1791761944 | Exact matmul (`MatmulMode::Exact`) against the fast Matrix Unit matmul, four shapes, card 0, validated; see "Exact matmul cost" below. | New scoreboard row. |
| 2026-10-10 | 1791597495 | Release card-0 smoke tier after the Phase 10 close-out: 486/486 pass (baseline before the close-out: 258/258, run `1791558187`). | None; correctness record. |
| 2026-10-10 | 1791600377 | X6 mover NIU fast path: request initiator 1 keeps its registers, fast/slow 0.96-0.97 on every shape (about 17 ns of 0.48 us per request); opt-in, see "X6 mover NIU fast path" below. | None; not the default. |
| 2026-10-10 | (`silicon_perf::approx_per_tile_saving`) | `MathMode::Approx` saves 1.24x-8.24x per tile on six transcendentals; see "Approx transcendentals" below. | None; Precise stays the default. |
| 2026-10-10 | 1791593690 / 92 / 99 | P2 K-blocking and R3 norm release baselines, both cards, validated; see "P2 K-blocking and R3 norm release baselines" below. | None; baselines recorded. |
| 2026-10-06 | 1791256590 | Direct matrix RHS tile/face/RWC addressing replaces expanded resident RHS materialization. Same M1 release conditions, both cards, two tiles, validated warmups and seven host-timed samples. | Ragged row multiplication: F32 ~1.13 ms → 42 µs (27×), BF16 ~1.16 ms → 61 µs (19×); zero staging transfer packets. Equal-shape paths remain comparable. No MNIST timing claim. |
| 2026-10-06 | 1791255969 | M1 native matrix ELW add/subtract/multiply; final explicit Dst setup, packed BF16 inputs/F32 accumulation, all RHS broadcasts. Both cards, two tiles, two warmups/seven host-timed samples, validation outside timing. | Equal-shape packed BF16 avoids widening and improves the measured adapter workload; F32 is slower and broadcast materialization dominates. 192 validated comparisons; no universal speedup. Conditions/results below. |
| 2026-10-05 | 1791160155 (gates) | Final BF16/pooling gates include integer/Boolean casts, analytic norm derivatives, mixed F32-loss SGD, BF16 trace temporary holds, matmul-to-pooling ADC reset, partial ceil windows and exact max-pool zero/NaN value/index selection. | Both cards pass 24/24. Max pooling uses SFPU argmax plus a raw-bit OR fold; the arithmetic gather negative control changed signed zero/NaN payloads and failed. This adds correctness coverage, not a speedup. |
| 2026-10-05 | 1791158550 | Packed BF16 versus resident F32→TF32 operands for MNIST's 64×784×128 and 64×128×10 forward GEMMs. Both p150a cards, one gate tile, HiFi4, pipeline off, role profiling off, 1350 MHz AICLK, 16000 MT/s GDDR, eight channels, SHA `0d6ba5227fdb+dirty`; one warm-up, nine completed host-timed samples, output validated every run outside timing. | Card 0: TF32 93.964/18.135 us, BF16 661.742/80.840 us. Card 1: TF32 93.102/18.294 us, BF16 663.076/82.012 us. Current per-tile BF16 gather/mask path is slower; storage savings do not establish an MNIST speedup. No full MNIST performance run. Results: `target/silicon/bench/1791158550.{jsonl,md}`. |
| 2026-10-05 | 1791158962 (gates) | Native BF16 storage/layout/casts, packed MMA, arithmetic adapters, normalization derivatives, F32-loss/BF16 SGD, trace temporary holds and NCHW pooling/backwards. GMPOOL/GAPOOL encodings measure required bit 19 while preserving AddrMod at 15. | Both-card correctness: 22/22. BF16 narrowing refuses pinned ttsim mode `0x105`; those arithmetic gates are silicon-only. Pool window staging remains a coverage path, not a performance optimization. |
| 2026-10-04 | unrun | Reduction/scan and ALU extensions; `silicon_bench_path::tensix_extensions` stages one warm-up and nine completed host-timed runs with per-run output validation | No measured claim: no cards available. Run `cargo xtask bench --device all --filter tensix_extensions`; record run IDs before changing the scoreboard. |
| 2026-10-04 | 1791079782 | Overlap decided per `tensor::Overlap` (off, fresh, captured) with shares measured on NC ownership; `HostStage::Check` splits list checks from the ring write; a trace's program holds carry the cache generation (a release after recovery no longer unholds a newer trace's program) | Fresh 8-tile 2048² add 1.07 -> 1.00 of serial; traced 8/32-tile adds 1.00 -> 0.77-0.95 from 512-1024²; one-tile small reductions 1.00 -> 0.91; enqueue unchanged. Silicon 306/306 (run 1791079893). |
| 2026-10-03 | — | B a pure reader, NC a pure writer. `SIGNAL` / `WAIT_PEER`, `dm::Peer` and B's NoC #1 writes removed; standalone transfers are kernel-less reader/writer packets (`Step::Transfer`, `dataflow::Stream::Transfer`); `Mover::permits` is the one direction table; `FILL_PAD` split with a new `PAD_WRITE`; each image compiles in only its direction. | B 24,240 -> 20,856 B (3.7 KB free from 0.3), NC ~22.9 -> 14.8 KB. Compute and the models unchanged (MNIST 1.3 ms/step, transformer 8.72); large host uploads -31%; small uploads on many tiles +5-8%, a one-tile 64×10 upload +2 µs. Silicon 296/296. |
| 2026-10-03 | 1791063177 / 1791063683 | Consolidate GDDR compute under fixed streaming ownership; remove legacy scheduler selection and reject nonstreamable compute instead of falling back. Both firmware images required by `enable_dram`. | Full initial hardware audit 295/295, final strict ownership/cache/profile/benchmark checks 22/22, full host/simulator suite 710 passed. Mixed stress 60 s each on one/eight tiles, 39971/72561 rounds. Traced identity remains 357 / 329 GB/s combined at 32 / 120 tiles. Known fresh-dispatch regressions accepted; no universal speedup claimed. |
| 2026-10-03 | 1791060908 / 1791061578 / 1791061613 | Remeasure raw GDDR/Ethernet and add a true streaming identity payload benchmark, repeated once. No Ethernet firmware change. | Raw 120-tile read / NoC #1 write / mixed: 469 / 389 / 403 GB/s (device). NC NoC #1 write: 74.94 GB/s on one tile. Streaming traced identity: 355 GB/s combined at 32 tiles, 328 at 120, versus legacy 216 / 244. Fresh still regresses. Two-link Ethernet one-way: 27.03 GB/s host end-to-end. |
| 2026-10-03 | — | Asynchronous dispatch (B8): burn-tt's device calls return at once -- the caller names each result (a process-wide id, never reused) and computes its shape; the server thread translates ids and runs jobs in order; only downloads, traces and queries wait. A failed op poisons its result and is reported, with the op's name, at the attachment's next wait. | Per call, caller's side: 30-40 us -> 0.2 us. **MNIST** 1.8 -> 1.4 ms/step (burn-flex 0.5). **Transformer** 11.1 -> 8.6 ms/step (burn-flex 4.3): 2.0x. What is left is the server's own work per op, now all seen as the step's one wait (MNIST: 1.1 ms of 1.4; the transformer: nearly all of its step) -- building each op's lists and writing them over PCIe; traces and smaller lists are its levers. |
| 2026-10-03 | — | `APPROX_MIN_TILES` and `SOFTMAX_DEVICE_MIN_TILES` removed: approximate ops follow their data at every size (exact mode alone keeps them on the host). Decided, not measured into: data is not to come back to the host to save a call; MNIST is to be made fast otherwise. | **MNIST** 1.1 -> 1.8 ms/step (burn-flex 0.5): 43 device calls a step at ~33 us each are ~1.5 ms of it (B8). **Transformer** 12.0 -> 11.1 ms/step (burn-flex 4.4); 0.16 MB downloaded over 50 steps -- the loss's last `mean` -- from 11.65. |
| 2026-10-03 | — | Indexing on the card (D4): the loss's gather and its backward on the SFPU; `select`/`select_add`, so `nn::Embedding` and its gradient, on the mover (`gather_rows`, `write_rows`, `rows_add`). `tt-mnist --model transformer` prints where the time went per step. A latent race closed in `copy`/`copy_blocks` (a `WAIT` between reads and writes). | **Transformer** 11.9-12.0 ms/step (burn-flex 4.4-4.6), from 8.4-10.3: the embedding on the card costs ~0.9 ms a step against the host's free lookup -- its lists, two 32-byte entries a row a tile column, written over uncached PCIe (a record carrying the indices would cut that ~18x). Per step: 125 element-wise calls 4.5 ms at 36 us each, 16 uploads 1.7 ms, 14 downloads 1.0 ms, 27 matmuls 1.0 ms, 25 reductions 0.8 ms, outside calls 2.8 ms -- ~7 ms of 12 is the per-call round trip (B8). **MNIST** 1.1 ms/step, unchanged. `APPROX_MIN_TILES` at 0 measured again: transformer 10.0-11.0 with almost nothing downloaded, MNIST 1.7-1.8; kept at 8. |
| 2026-10-03 | — | Batched matmuls and strided views (B6, P1b): `Session::matmul_dram_batched` gathers each batch element's operand blocks where they lie (a `TensorRef` moved to the block's first tile); `Session::copy_blocks` moves whole tiles into any arrangement, transposing them with a new `READ_RUN` flag (bit 3, through the silicon-proven `READ_TRANSPOSED`); burn-tt keeps reshapes and swaps as strided views of one buffer (`views.rs`), so attention's heads, `K^T` and their gradients move nothing. Rank-N sums and maxima along the last dimension, sums over leading dimensions in Flex's order, `mean_dim` composed on the card. Full silicon suite 550/550 on both cards with the mover change. | **Transformer** (50 steps, 1 tile): 21.5 -> 8.4-10.3 ms/step (bimodal across runs; burn-flex 4.5-4.7): 2.2x Flex, from 5.5x. Every matmul on the card, none host-staged; 0.63 MB a step over PCIe, from 1.2. **MNIST** unchanged: 1.0-1.1 ms/step, burn-flex 0.5, golden bit for bit.<br>`APPROX_MIN_TILES` re-measured with batched submission: without it the transformer gains (9.0) and MNIST loses (1.0 -> 1.6: its small log-softmax still ends in a host loss), so it stays at 8 until a lookahead (B16) or the loss on the card (D4). |
| 2026-10-03 | — | burn-flex baselines, and a general model beside MNIST. `tt-mnist --model transformer` trains `tt_mnist::transformer` (Burn's `Embedding`, one pre-norm `TransformerEncoder` layer, d 64, d_ff 128, 2 heads, a `Linear` head; batch 4 x seq 32) on the card and on burn-flex from the same weights, and prints burn-tt's per-op report (`burn_tt::report`). Rank-N Linears fold their batch into the rows (`float_matmul`, `linear_{weight,bias}_backward`), so a `[b, s, d]` Linear is one rank-2 device matmul. | **MNIST** (937 steps, 1 tile): burn-tt 1.0 ms/step, burn-flex 0.5 (re-measured; the 9.0 number holds); 91.96% vs 91.97%. Per step, caller's side: 21 server calls, ~28 us each for the queued ones, and the step's one download 240 us (it waits for the queue).<br>**Transformer** (50 steps, 1 tile): burn-tt 21.5 ms/step, burn-flex 3.9 (5.5x); 1.2 MB a step over PCIe. 700 of 1000 matmuls on the card; the other 300 are attention's batched products, host-staged (28 MiB). Host ops between device ops download 26 MiB: the heads' reshapes (13.3), rank-N `sum_dim` (9.4, softmax's and layer norm's), `mean_dim` (Flex; layer norm), `embedding_backward`. Before the fold, nothing ran on the card (every operand stayed a host tensor; matmuls staged 11 MiB per 3 steps on ttsim). |
| 2026-10-03 | — | Tilizing on the card, measured and kept as an option (`Session::set_tilize`, burn-tt `TT_TILIZE=card`): mover ops `TILIZE` / `UNTILIZE` turn a row-major block in L1 into a tile slot's datums and back (16-word face rows unrolled: a `memcpy` call cost 7.4 -> 2.6 µs a tile); rows cross PCIe and each unit tilizes its chunks (a tile row across up to 96 tile columns). **The default stays the host's tilize.** | **Upload to its end, card / host tilize:** 64×784 on 1, 8, 32 tiles 168 / 45, 137 / 56, 373 / 207 µs; 1024² 3.5 / 0.76, 1.02 / 0.48, 0.98 / 0.55 ms; 8192×1024 26.6 / 5.3, 5.6 / 2.7, 4.7 / 2.9 ms; downloads alike. The host copies the rows into pinned memory either way, at about what tilizing them cost, so the card saves the host nothing and adds ~2.6 µs a tile of mover time. Where it would pay: a tilize on the Tensix unpacker (tt-metal's), or rows the card reads from the caller's memory without a copy.<br>**Gates:** `step58_tile_layout` (the ops against the host tilizer, ragged; every host / card combination round-trips, views and a tensor wider than a chunk). |
| 2026-10-03 | — | Host transfers, the host's side.<br>• Each unit's share of a transfer is a contiguous run of tiles, a batch of 64 being one host move of its consecutive slots and one `READ_RUN` / `WRITE_RUN` record, not two entries a tile.<br>• The host tilize and detilize run on up to 16 threads, 256 tiles each.<br>• A large download's output is backed by 2 MiB pages (`MADV_HUGEPAGE`): every 4 KiB first touch faulted.<br>• Uploads and writes are queued behind the ops, with a barrier, as an op is, through a staging ring that syncs only when it wraps onto a transfer still queued; a write through the BAR still syncs first.<br>• The session's in-flight-cap warning is gone: the tile cap is by design, and every large move waits under it (`Session::throttle` still counts).<br>• Every upload takes the DMA, however small (it was 4 tiles and up), and the host's core count is asked once: `available_parallelism` reads cgroup files on every call, ~40 µs. | **`Session` transfers, 8 tiles:** 8192×1024 upload 4.0 -> 11.2 GB/s (the card's part ~20 GB/s), download 1.4 -> 11.0; 1024² 3.7 / 2.8 -> 6.6 / 5.6; 64×784 upload 102 -> 19-33 µs (queued: the host's part), 64×10 download 48 -> 9 µs.<br>**Streamed steps** (`streamed_steps`, upload a batch then multiply, unsynced): 64×784×128 on 8 tiles 63 µs/step queued, 88 with a sync after each upload, 1544 through the BAR (1 tile 101 / 111 / 1663); 512×1024×1024 1.12 / 1.15 / 15.5 ms (1 tile 6.98 / 7.10 / 23.1).<br>**MNIST:** traced inference batch 8 tiles 0.237 -> 0.205 ms (312k images/s), 1 tile 0.305 -> 0.267; training 1 tile 1.1 ms/step, 8 tiles 1.3. |
| 2026-10-03 | — | Tensors move between host and card by the card's own DMA (`dm::op::HOST_READ` / `HOST_WRITE`): the session pins one 1 GiB hugepage (`PIN_PAGES` with `NOC_DMA`; the guest's IOMMU is identity, so contiguous memory is the only kind that pins), tilizes uploads straight into it, and each unit moves its share host -> L1 -> GDDR, or back, in double-buffered batches. The host's own copies through a BAR run uncached under this VM (`ttsim-divergence.md` row M). The host tilize and detilize are now one copy pattern each, checked byte for byte against `tt_layout`'s (which took ~18 µs a tile). On by default (`Session::set_host_dma`); with no pinnable memory, the BAR, said once. | **The card's DMA, raw** (`host_dma_bandwidth`): host -> card 19.4 GB/s on one tile, ~21 on 2-32; card -> host 24.4 / ~27 (Gen4 x16). BAR: 0.15 and 0.04.<br>**`Session` upload / download** (`session_transfers`): 64×784 2.8 / 2.2 GB/s (BAR 0.12 / 0.03); 1024² 3.2-4.2 / 2.3-3.1; 8192×1024 2.8-4.0 / 1.2-1.4 (the host's tilize, detilize and page faults, not the card).<br>**MNIST:** traced inference batch, 8 tiles, 2.6 -> 0.24 ms (input write 2.3 -> 0.09, logits 0.15 -> 0.009; 270k images/s); untraced 0.46 -> 0.33; 60k-image preload ~1.7 -> 0.53 s; training 1 tile 1.2 -> 1.1 ms/step.<br>**Gates:** `step57_host_dma` (ttsim, whose DMA callbacks now serve host regions, then card 0 alone); 116/116 ttsim binaries and 268/268 silicon tests with every transfer on this path. |
| 2026-10-03 | — | Measured: trace replay against queueing fresh (`trace_replay_vs_fresh`), a layer's forward pass (matmul, add a row, relu, matmul), 50 back to back. Captures run plain (pipelining is off while capturing). | **End to end, µs an op, MNIST size (64×784×128×10):** 1 tile fresh 26.1 (pipelined) / 28.7 (plain), replayed 30.3; 8 tiles 28.8 → 11.2; 32 tiles 51.4 → 11.5. Past one tile the replayed pass is the device's, ~45 µs, whatever the tile count.<br>**512×1024×1024×1024:** device-bound, replay within 1% on 1 and 8 tiles, 8% faster on 32 (176 → 161).<br>**A served batch** (input written, replayed, output read): the 200 KB input write 2.3-2.7 ms and the 2.5 KB read 0.15 ms against a 65-123 µs replay. Host↔card copies run uncached under this VM's passthrough (`ttsim-divergence.md` row M): 80 MB/s writes, 28 MB/s reads. That is what `tt-mnist --infer --trace` measures, not the replay. |
| 2026-10-03 | — | Host time per op split (`Session::host_times`, `host_time_per_op`, checklist 9.17), and three fixes it found:<br>• `DataMover::enqueue` read the queue's progress (two uncached PCIe reads) on every list; now only when the host's own count says the ring or slots are full.<br>• A multi-unit op's barrier rides at the end of each unit's last list instead of a list of its own.<br>• Matmul and reduce kernels carry a fresh empty loop table each, so the program memo (keyed by allocation) missed on every one; an empty table is now one key. | **Host µs an op, 50 queued** (before → after): add 64×784 on 8 tiles 64.6 → 28.9, on 32 260.7 → 117.3; matmul 256³ on 8 101.8 → 35.6, on 32 311.6 → 109.9. PCIe reads an op on 32 tiles 127 → 4. One tile unchanged: there the host waits for ring room, which is the device's time.<br>**What is left, a unit:** ~3.4 µs on 32 tiles: the list's three posted writes 1.3, reserve 0.6, segments 0.6, placement 0.3; building the op ~11 µs an op.<br>**MNIST, 300 steps:** 1 tile 1.4 → 1.3 ms/step, 8 tiles 2.1 → 1.6, 32 tiles 2.4; same loss and accuracy.<br>**Gates:** 267/267 silicon, ttsim workspace. |
| 2026-10-03 | — | Measured: one mover image for B and NC, or one specialised to each direction? (`mover_mixed_directions`). The same 128 reads and writes, one tile, as all reads, all writes, alternating, and in blocks of 8 (a gather record's worth, then a scatter's, as pipelined lists run). **Decision: keep the shared image.** | **Mixed against the pure lists' average, per entry:** blocks of 8 1.003-1.006x (~2 cycles of ~337), alternating one by one 1.05x; the same on B and NC, at 64 B, 1 KiB and 4 KiB. Reads 316 cycles an entry, writes 355.<br>The read and write paths barely evict each other in a ~4 KiB instruction cache, and with the split each core only runs one direction's code anyway, so a specialised image could save under 1%. It would cost a second image to keep in step, and B-only mode needs both directions in one. Image size frees nothing: NC's region is reserved either way. |
| 2026-10-03 | — | Scatters on NC, opt-in (`Session::set_scatter_mover`, burn-tt `TT_SCATTER=nc`): in a pipelined group B gathers and launches, and signals NC after each kernel's wait; NC writes that block out on NoC #1 and signals back. Block k's launch waits for NC to have written out block k-2 (same half); B's list ends waiting for NC's last, so B's done means the unit is idle and an NC failure fails B's wait.<br>With NC running, B's timestamper events come out garbled (an entry's end repeated 2 cycles apart): the NC sweeps time from the host. | **Against pipelined B-only, end to end** (`SWEEP_NC=1`): one tile, add 512² and up 0.70-0.80; exp, matmuls ~1.00; reductions 0.95-1.04; adds of 64 tiles or fewer 1.05. Eight tiles: matmuls 1.06-1.18 (a second list a unit to queue, checklist 9.17); 2048² add 0.99, exp 1.02. Off by default: it pays only for write-heavy, mover-bound ops on few tiles.<br>**Gates:** `step56_scatter_on_nc`, 267/267 silicon, `stress_pipeline` with `STRESS_NC=1` 120 s each on 1 and 8 tiles, bits equal. |
| 2026-10-03 | — | Element-wise ops and reductions pipelined too, on by default where `tensor::pipelined_runs`: runs in alternating halves of the arena, the same number on every unit, at least two a unit of 12+ tiles, and a unit's share at least `PIPELINE_SHARE` (48; reductions 192) tiles per unit -- the host queues units one at a time, so the more units, the more each must do before the extra runs pay.<br>• Blocks of resident programs group whatever their loop tables (an element-wise run's repeat is its length); before, runs of unequal length silently ran unoverlapped.<br>• The host encodes and hashes each role program once, not once per kernel enqueued (`stored_program`, `ProgramCache::place_hashed`). | **Device time, on/off** (`sfpu_pipeline_sweep`): one tile, add 0.73-0.84, exp 0.94-0.98, sums and maxima 0.57-0.81 (50 to 4096 tiles); two tiles, add 0.74-0.77, reductions 0.59-0.69 from 1024² up; 8 tiles, 2048² add 1.00, exp 0.96.<br>**Found on the way:** on 8 and 32 tiles these ops are bound by the host's per-unit queueing (a 50-tile max: 54 µs on 8 tiles, 155 on 32), checklist 9.17.<br>**MNIST:** unchanged (its tensors are under the share).<br>**Gates:** 266/266 silicon; `step55_pipeline_sfpu`; `stress_pipeline` (matmul, add, max) 120 s each on 1 and 8 tiles, bits equal. |
| 2026-10-03 | — | Pipelining on by default (`TT_PIPELINE=0` turns it off in burn-tt), where `tensor::pipelining_pays`: K whole in half the arena, at least two half-arena blocks a unit, and the half-arena plan gathering at most twice the plain plan's bytes.<br>• A session queues an op's lists round-robin across units: queuing one unit's whole share before the next blocked the host on that unit's ring (pipelined 1024³ on 8 tiles: 4.8× the plain path, 1.3× after; the rule excludes the rest, degenerate 1×2 half blocks).<br>• `stress_pipeline`: pipelined matmuls and adds queued back to back, every result against the plain path's bits. | **Sweep, on/off, device time** (`matmul_pipeline_sweep`): 1 tile 512³ 0.75, 1024×256×1024 0.75, 256³ 0.87, 64×784×128 0.87; 8 tiles 512³ 0.77, 1024×256×1024 0.89; 32 tiles, nothing pipelines (1.00 ± 0.02 once the arms' order is swapped; the second arm is ~10% slower on 256×1024×256 either way).<br>**MNIST train, 300 steps:** unchanged (1.4 ms/step one tile, 2.2 eight), same loss and accuracy: its matmuls are mostly too small to pipeline.<br>**Gates:** 264/264 silicon tests; `stress_pipeline` 120 s each on 1 and 8 tiles, ~34 000 overlapped blocks each, bits equal. |
| 2026-10-03 | — | Matmul blocks overlap their moves with compute (`Session::set_pipeline`, off by default).<br>• Blocks double-buffered in two halves of the arena.<br>• `LAUNCH` / `KERNEL_WAIT` entries.<br>• A unit's list runs `LAUNCH k, scatter k-1, gather k+1, KERNEL_WAIT k`.<br>A pipelined profile is the mover's alone (`set_profile_roles`): with mover and roles storing to the timestamper at once, card 0's streams lost events. | **matmul 512³, one tile:** 1416 → 1066 µs. Gathers grow (393 → 696 µs, half-size blocks) but hide under compute; the wait for the roles falls to 269 µs; the roles are busy 97% of the op.<br>**Single-block matmuls and element-wise:** unchanged.<br>**Bits:** identical to the plain path on ttsim and card 0 (`step54_pipeline`, one and three tiles, transposes). |
| 2026-10-03 | — | A record's plain moves go straight to the issue (`record_entry`, beside `issue` in `.text.hot`), not through `exec` and `Entry::decode` | **matmul 512³:** 1441 → 1416 µs (gather 414 → 393).<br>**128³:** 29.4 → 28.8.<br>**add, 64 tiles:** 72.1 → 69.7.<br>An out-of-line variant ran the matmul faster (1396) but added 14% to add's runs: the code's placement decides speed. |
| 2026-10-03 | — | Hardware integer divide allowed (the gate's T2 claim was a misreading of the vector `vdiv` caveat); `record::div_rem` removed | **matmul 32×256×32:** 11.9 → 8.5 µs.<br>**128³:** 33.5 → 29.4.<br>**512³:** 1537 → 1441 (gather 493 → 414) |
| 2026-10-03 | — | Records walk rows with a cursor (one division per row, not per tile); GDDR moves checked once per descriptor and issued from registers (`DramMove`, `issue_dram_on`) | **matmul 512³, one tile:** gather 1061 → 493 µs, scatter 162 → 91, op 2176 → 1537.<br>**matmul 128³:** 46.4 → 33.5.<br>**add, 64 tiles:** 139 → 73.5.<br>**exp, 64 tiles:** 579 → 535.<br>**Per entry:** 4 KiB read 354 → 314 cycles, write 397 → 355 |
| 2026-10-02 | — | Option C: NoC #1 owns port 0 on channels 4–7 (port 1 on 0–3), so its writes use eight rows instead of four. The host uses CMFW's endpoint | **Card writes on NoC #1, 120 tiles:** 268 → 378 GB/s.<br>**16 tiles:** 296 → 421.<br>**Reads + writes:** 344 → 396.<br>**Reads:** unchanged (469). |
| 2026-10-02 | — | NC mover (`dm_nc`), `SIGNAL` / `WAIT_PEER`, `copy_pipeline` | NC costs what B does per entry. Split copies run 1.6× at 4 KiB entries on 1–16 tiles and converge at 120 |
| 2026-10-02 | — | Tile movers default to an in-flight cap of 8 (`dm::TILE_IN_FLIGHT_CAP`); `write_noc::ALTERNATE` added | **Card reads:** 120 tiles 425 → 467 GB/s at 64 KiB, 496 at 16 KiB.<br>**One tile:** 3–4% off small reads.<br>**Writes:** unchanged.<br>**Alternating writes:** no gain at 120 tiles (263 against 268 on NoC #1).<br>**Stress (cap 8, all write modes):** 60 s clean. |
| 2026-10-02 | 1790971715 | NoC ownership.<br>• Each GDDR endpoint is one NoC's (NoC #1 port 1; NoC #0 ports 0 and 2), refused otherwise.<br>• Every request on static VC 1.<br>• Writes may go out on NoC #1 (`dm::WRITE_NOC`); reads stay on NoC #0.<br>• The host fences through NoC #0's ports only. | **Card reads:** 120 tiles 127 → 429 GB/s, no collapse past 4.<br>**Card writes:** 52 → 266 GB/s on NoC #1, 161 on NoC #0.<br>**Card reads + writes:** 343.<br>**One port's writes:** 28.5 → 62.9 GB/s.<br>**Per entry:** 4 KiB reads 328 → 339 cycles, `WAIT` 115 → 136 (NIU chosen per request; issue specialised per NIU).<br>**Stress:** 10 min, 120 tiles, both NoCs, 133 GiB, clean. |
| 2026-10-02 | 1790959226 | Experiment: every tile reading on NoC #1, and tiles split across NoCs | NoC #1 reads stuck at one link (4 tiles 86 GB/s, 120 tiles 58). Splitting tiles across NoCs on shared ports hung card 0 (SYS-1419). Replaced by the row above |
| 2026-10-02 | 1790956433 | No arithmetic on B (firmware benchmarks) | Per entry: 4 KiB reads 333 → 328 cycles (baseline 317), `WAIT` 120 → 115 (back to the baseline's 116), 16 KiB unchanged. Card totals, core path, matmul and SFPU device times, Ethernet: within 1%. New: sum over rows on the SFPU, 1 tile 4.7 µs, 64 tiles 87 µs on the device |
| 2026-10-02 | tt-mnist, card 0 | No arithmetic on B: element-wise and the sum over rows on the SFPU only (in-order sum, chunked past 16 row tiles); image gate refuses F instructions | MNIST 1 tile 2.0 → 1.7 ms/step; 8 tiles 1.9–2.0 → 2.2 ms/step (small ops spread thin pay the SFPU kernel's launch, which the old cost model avoided). Golden unchanged |
| 2026-10-02 | 1790953809 | Cap mover NoC requests in flight at 128 per transaction ID (fixes the 8-bit counter wrap); waits counted and reported | Per entry: 4 KiB 317 → 333 cycles, 16 KiB unchanged (357), `WAIT` 116 → 120. Card totals unchanged (reads 319 GB/s at 4 tiles, 129 at 120). The cap binds only under contention (120-tile reads: 2023 waits per run; one channel: 4235) without lowering throughput. 120 tiles × 300 requests on one channel completes exactly: 48 GB/s, 8762 waits per run |
| 2026-10-02 | 1790950685 | Baseline: device-timed benchmarks; trace events in B, T0–T2 and E1 | — |

### R1c / P2 benchmark backlog (2026-10-04)

General-axis repacking and K-blocked resident matmul are implemented and
simulator-gated (`step67`/`step68`). Repacking currently sends per-element
coordinate metadata and may reload a partially assembled tile across several
transfer batches; split-K matmul uses one output tile per job and serial
accumulator reloads. These are coverage paths with no performance claim.
Both-card correctness passed in run `1791145571`. *Superseded 2026-10-10:* the release
baselines were measured; see "P2 K-blocking and R3 norm release baselines" below. The text
that follows is the backlog as written on 2026-10-04.
Before recording a score, run release silicon on both cards, validate outputs,
warm each shape/route/fidelity, report medians with host timing and
`dataflow_stats`, and record run IDs. Compare new general reductions with the
existing matrix-axis paths and forced K blocks with unsplit products where
they fit; include `[64,8192] @ [8192,64]` and fresh/traced execution.


### Convolutional MNIST application observation (2026-10-06)

Run `1791252065`, isolated release runner, card 0, one discovered Tensix tile,
TF32 Src/F32 storage/HiFi4, native `tt_mnist::cnn::Cnn` (938 parameters): Conv2D
1→8, 5×5 stride 4, ReLU, average pool 2×2, Linear 72→10. One epoch of 59,968
resident images, batch 64, 937 SGD steps at lr 0.1; all 10,000 test images.
Native accuracy 78.60%, Flex 78.66%; first/final-100-step-mean losses
2.301632/0.595991 versus 2.301627/0.595428. Training wall time including model/data
preload and one scalar loss per step, excluding accuracy evaluation:
226.410 ms/step native versus 1.040 ms/step Flex. This is one full learning run,
with no warmups or repeated median; simulator regressions and builds ran
concurrently on the host. It establishes working classification and an initial
cost, not a controlled acceleration comparison. Current per-datum patch/overlap
metadata and many small dispatches make fresh CNN training expensive; no
performance improvement is claimed. Outputs and logs are under
`target/silicon/out/1791252065-*` and `target/silicon/cnn-full-epoch.log`.


### Kernel Fusion & Traced Execution Performance Comparison (2026-10-06)

Run `1791257827`, isolated release runner, Blackhole card 0 and card 1, single Tensix tile `(3, 4)`, batch size 64, MNIST MLP forward pass (`784 -> 128 (ReLU) -> 10`). Gate: `step12_mnist::compare_all_four_execution_modes_latency_and_traffic`.

Measured results across all four execution modes on physical hardware:

| Mode | Card 0 Wall (us/batch) | Card 0 Replay (us/batch) | Card 1 Wall (us/batch) | Card 1 Replay (us/batch) | Device PCIe Traffic |
|---|---:|---:|---:|---:|---|
| **1. Unfused Eager** (`TtBackend`) | 488.64 | — | 486.15 | — | 2 uploads, 2 downloads |
| **2. Fused Eager** (`burn_tt::Tt`) | 535.00 | — | 560.00 | — | 2 uploads, 2 downloads |
| **3. Unfused Traced** (`Trace` on `TtBackend`) | 216.06 | 156.94 | 224.94 | 157.25 | Direct buffer writes/reads |
| **4. Fused Traced** (`Trace` on `burn_tt::Tt`) | **212.44** | **149.83** | **208.49** | **149.83** | Direct buffer writes/reads |

**Key Findings:**
- **Combined Fusion + Traced is fastest**: Replaying a fused trace achieves the absolute lowest card execution time (**149.83 us/batch**, down from 156.94 us/batch unfused), saving ~14.5 us per batch in kernel dispatch and L1/DRAM round trips.
- **Trace eliminates host graph overhead**: While eager fusion incurs modest host client overhead for real-time IR pattern matching (535 us vs 488 us wall time), tracing captures the fused graph *once*. Trace replays run the fused compound hardware kernels (`ADD_RELU`) directly on Blackhole without any runtime IR graph overhead.
- **Identical numerical outputs**: All four execution modes produce equivalent logits within derived numerical error bounds. Outputs logged under `target/silicon/out/1791257827-*`.

### M1 matrix elementwise comparison (2026-10-06)

Initial M1 run `1791255969`, both p150a cards, two ARC-discovered compute tiles per
card, release SHA `6d979e7c5606+dirty`. Resident inputs; default streaming/pipeline
policy, no role timestamp profiling. F32 uses TF32 Src, packed BF16 uses BF16 Src,
HiFi4 multiplication. Two warmups and seven completed host-timed samples per
case; dispatch through synchronization is timed, output validation/readback and
freeing are outside timing. Every run validates its output. Inputs are exactly
representable constants 2 and 3, isolating execution cost from numerical error.
Clocks were not independently sampled in this run; this is a baseline under the
runner's existing card policy. Conditions are in the raw child outputs under
`target/silicon/out/1791255969-*`; medians, p10/p90 and `dataflow_stats` are in
`target/silicon/bench/1791255969.{jsonl,md}`. All 192 route/shape/operation/card
comparisons pass, including ADD/SUB/MUL, equal/row/column/scalar RHS, F32/BF16,
aligned 64×64 and ragged 65×70. Repeat with
`cargo xtask bench --device all --filter matrix_vs_sfpu_release_baseline`.

Representative medians (µs); each cell is SFPU / matrix:

| Operation/storage/geometry | Card 0 | Card 1 |
|---|---:|---:|
| Add F32, equal 64×64 | 22.181 / 24.626 | 21.891 / 24.826 |
| Mul F32, equal 64×64 | 21.990 / 24.156 | 21.810 / 24.755 |
| Add F32, equal 65×70 | 25.817 / 42.269 | 26.198 / 42.248 |
| Mul F32, equal 65×70 | 25.737 / 41.826 | 25.957 / 41.778 |
| Add BF16, equal 64×64 | 105.056 / 40.204 | 108.592 / 41.878 |
| Mul BF16, equal 64×64 | 101.708 / 40.486 | 100.575 / 40.795 |
| Add BF16, equal 65×70 | 115.233 / 62.516 | 118.339 / 63.067 |
| Mul BF16, equal 65×70 | 129.600 / 61.384 | 132.274 / 61.663 |
| Mul F32, RHS row 65×70 | 29.024 / 1128.878 | 29.204 / 1132.564 |
| Mul BF16, RHS row 65×70 | 97.691 / 1157.330 | 99.054 / 1161.196 |

The BF16 SFPU baseline includes widening both packed operands, SFPU arithmetic,
and narrowing the result; matrix includes final narrowing only. This comparison
measures the actual selected packed-storage routes, not isolated instruction
throughput. F32 matrix is slower here; the initial broadcasts cost roughly 1–3 ms through
resident coordinate materialization, well above the SFPU broadcast paths. Even
for equal shapes matrix jobs are bounded to one physical tile, and their fixed
packet/setup costs are visible: aligned F32 add records 36 batches/18 pack waits
versus SFPU's 18 batches/0 waits over warmups and samples. BF16 equal add records
72 batches/36 waits versus the SFPU adapters' 126/54. These counters describe
scheduler work, not an NC timestamp estimate. SFPU remains the default; this
baseline establishes a packed BF16 benefit for these equal-shape workloads.
The broadcast staging cost is addressed in the continuation below; per-tile
dispatch remains an optimization opportunity.

### Direct matrix RHS broadcast comparison (2026-10-06)

Run `1791256590` repeats the M1 benchmark after removing expanded RHS tensors.
Both p150a cards, two discovered tiles, release, TF32 Src for F32/BF16 Src for
packed BF16, HiFi4, resident operands, two warmups/seven samples, default
streaming policy. Host timing spans dispatch through sync; every output is
validated outside timing, including packed output narrowing. No NC timestamps
are used. The raw conditions contain SHA `6d979e7c5606+dirty`; clocks were not
independently sampled. The MNIST simulator regression ran concurrently on the
host, so the cross-run ratios are baselines, not an isolated instruction ceiling.
All 192 ADD/SUB/MUL, geometry, storage and card comparisons pass. Artifacts:
`target/silicon/bench/1791256590.{jsonl,md}` and raw
`target/silicon/out/1791256590-*` (same benchmark command as above).

Ragged 65×70 multiplication medians (µs), initial materialized RHS → direct RHS:

| RHS / storage | Card 0 | Card 1 |
|---|---:|---:|
| Row / F32 | 1128.878 → 41.605 | 1132.564 → 41.988 |
| Column / F32 | 1103.410 → 41.958 | 1103.100 → 42.728 |
| Scalar / F32 | 1137.273 → 41.386 | 1139.826 → 42.218 |
| Row / BF16 | 1157.330 → 60.793 | 1161.196 → 61.293 |
| Column / BF16 | 1157.168 → 62.746 | 1166.045 → 61.804 |
| Scalar / BF16 | 1252.574 → 62.376 | 1255.642 → 62.896 |

Direct broadcasts cost about the same as equal-shape matrix arithmetic now:
F32 equal multiply 41.186 / 41.978 µs and BF16 60.091 / 61.594 µs. In the new run,
SFPU row/column/scalar multiply is F32 29.193 / 76.833 / 22.972 µs on card 0
(28.883 / 77.092 / 22.952 on card 1). Matrix still loses F32 row/scalar, but wins
this column workload. Packed BF16 matrix beats the widening/narrowing adapters
in all three measured geometries (card 0 SFPU 123.930 / 154.085 / 93.793 µs;
card 1 123.758 / 153.684 / 87.412). No application speedup is inferred.

Across warmups and samples, F32 row multiplication staging transfer packets fall
108 → 0; compute counters remain 18 regions, 81 batches, 63 pack waits. This
isolates removal of coordinate transfers and expanded GDDR staging while
preserving the bounded tile scheduler. Resident Burn views may still materialize
before entering the kernel. SFPU remains the default.

### Mixed BFP storage: measured conversion overhead (2026-10-06)

Run `1791300393`, `cargo xtask bench --device all --filter
step94_bfp_storage::benchmark_resident_bfp_conversion_and_packed_product`.
Release `c55a447f382e+dirty`, two discovered Tensix tiles, default streaming,
AICLK 1350 MHz, eight GDDR channels at 16000 MT/s. Counter rates measured
1350.080 / 1350.080 MHz (cards 0 / 1). Host `Instant` timing includes completed
submission and synchronization; uploads/downloads and validation are outside
the samples. Two warmups, nine samples, medians below. Inputs are
exact unit values, products validated at every repetition. Shape is
`37x65 @ 65x35`; pack/unpack cover **both** operands, product consumes packed
operands directly with HiFi4 and F32 accumulation/output.

| Format | Slot bytes | Pack card 0 / 1 (µs) | Unpack card 0 / 1 (µs) | Packed product card 0 / 1 (µs) |
| --- | ---: | ---: | ---: | ---: |
| BFP8 | 1152 | 47.936 / 46.342 | 249.233 / 251.037 | 71.568 / 71.036 |
| BFP4 | 640 | 47.825 / 46.622 | 248.643 / 245.226 | 71.958 / 71.166 |
| BFP2 | 384 | 48.046 / 46.833 | 243.583 / 238.293 | 72.328 / 71.326 |

Each format's eleven repetitions produce 1232 scheduled batches and 924 NC
release waits per card, with zero standalone transfer packets: packed and
widening transfers share kernel scheduling. The bounded eight-bank widening
path reuses output scratch only after NC release. Physical images, headers,
exponents and 64-byte slot alignment are included in the allocations; raw
diagnostic readback excludes alignment slack. These sizes reduce resident
operand memory. The conversion overhead is substantial; no model speedup
or larger-GEMM throughput improvement is claimed. Raw results and percentile
spread are in `target/silicon/bench/1791300393.{jsonl,md}`.

### Mixed-storage MNIST policy observations (2026-10-06)

Both-card run `1791300035` agrees with simulator `step96_mixed_bfp_mnist`.
Four real training images, full-batch SGD, four updates at lr=0.05; MLP
784→16→10 with seed 23; CNN uses its existing deterministic Init. F32 master
parameters, gradients and loss inputs; biases/input/logits are explicitly F32.
Mixed columns name hidden/conv weight, ReLU activation and head weight formats.
This tiny training-set diagnostic records compression effects; it does not
establish held-out accuracy or convergence. The F32 golden remains unchanged.

| Model / policy | First → fourth loss | Final training accuracy |
| --- | --- | --- |
| MLP F32 | 2.336746 → 2.067829 | 3/4 |
| MLP BFP2 / BFP4 / BFP8 | 2.320056 → 2.177817 | 1/4 |
| MLP BFP4 / BFP2 / BFP8 | 2.335825 → 2.155071 | 1/4 |
| MLP BFP8 / BFP4 / BFP2 | 2.322205 → 2.221868 | 1/4 |
| CNN F32 | 2.227119 → 2.173344 | 1/4 |
| CNN BFP2 / BFP4 / BFP8 | 2.238755 → 2.192377 | 1/4 |
| CNN BFP4 / BFP2 / BFP8 | 2.264418 → 2.229749 | 1/4 |
| CNN BFP8 / BFP4 / BFP2 | 2.258909 → 2.228090 | 2/4 |

All masters changed, tested gradients/master updates stayed F32, training had
no intermediate downloads, and changed-image traces matched fresh execution
bit-for-bit. Named precision boundaries are shared model code, not a Burn fork.

## Inkling 2 Mini: the loop's baseline profile (2026-12-08, cards 0 and 1)

The measurements behind [inkling-loop.md](../plans/inkling-loop.md), git `d3f9633`, performance contract (BFP4 experts
on card 0, BFP8 on cards 0 and 1), release, `silicon_bench_models::inkling_traced_generation`, block choices pinned
(`TT_BLOCK_CHOICES`), `TT_PROBE_TRACE_DIGEST=1`.

| Run | What | Result |
|---|---|---|
| `1796699037`, `1796699831` | One card, baseline | 79.685 / 79.672 ms |
| `1796699269`, `1796700008` | Two cards, baseline | 90.577 / 90.611 ms; exchange meter 48 exchanges, 168 / 172 us a step |
| `1796699482` | One card, `TT_PROBE_STREAM=skip` | 66.457 ms (-16.6%) |
| `1796699648` | Two cards, `TT_PROBE_STREAM=skip` | 74.125 ms (-18.2%) |
| `1796700222` | One card, `TT_RESIDENCY=0` | 85.140 ms (+6.9%) |
| `1796701649` | One card, nine element-wise labels freed | 69.046 ms (-13.4%) |
| `1796700390` | One card, `--profile` | `Step(64)` 85.35 ms a replay, all 3,691 entries covered; barrier 16.85 ms, control 8.66 |
| `1796700917` | Two cards, `--profile` | 97.01 / 96.82 ms of spans; routed products 16.22 ms |
| `1796701824` | One card, `TT_PROFILE_DETAIL=pipeline` | routed products 65% starving, 17% computing; the residual mix one unit at 4.8 GB/s |
| `1796702436` | `step278_inkling::decode_timed_fusion --profile` | 85.35 ms a replay (P1 reproduced); `Chunk(8)` 367.0 ms |
| `1796706941` | `silicon_tp_inkling` BFP8 gate `--profile` | top-1 99.22%, PCC 0.99937; 95.96 / 95.91 ms a replay |
| `1796702989` | Context probe, 2,048, `--profile` | `Step(2048)` 120.4 ms against `Step(64)` 96.2 (attention as its composition past one op's fit); `Chunk(8)` 405-464 ms |
| `1796705898` | Context probe, 4,096 | refused: chunk traces of 1.5-2.5 GB leave no 21.6 MB contiguous on channel 0 |

New tooling (`d3f9633`): `roofline.py`'s MoE floor (8.83 ms one card, 9.67 the busiest of two), the stream skip and the
two-card exchange meter in `inkling_traced_generation`, and each mesh trace's exchange-list size in the startup report
(`Step(64)` 3,840 B, `Chunk(8)` 30,720 B of 49,152). Verdict: a coupled valley (barrier and control 29.5% / 24.4% of
spans, 2,233 entries under 20 us) with greedy sub-spans; the cards are in the plan.

## A trace build cut (2026-12-08, cards 0 and 1)

Items (m), (a), (p) and (b) of [trace-build.md](../plans/trace-build.md) built and measured, and (c) measured and
killed. Release, performance contract, block choices warm, `TT_PROBE_TRACE_DIGEST=1`.

| | Four layers, card 0 | Whole model, two cards |
|---|--:|--:|
| Runs, before | `1796677970`, `1796678090` | `1796678205`, `1796679465` |
| Runs, after | `1796690665`, `1796692286` | `1796691018`, `1796692541` |
| Build | 56.5 -> **36.3 s** | 388.8 -> **214.7 s** |
| Analyse (a card's thread) | 11.7 -> 2.2 s | 121.7 (both, serially) -> 14.5 s each, at once |
| Store (a card's thread) | 8.3 -> 0.76 s | 74.4 (both, serially) -> 11.4 / 10.6 s, at once |
| Digests | the three planned traces' equal | all six equal |
| Accuracy | max \|flex - device\| 1.1771e-2 | top-1 94.53%, PCC 0.993082 |
| Decode | 13.05 ms (baselines 12.9, 13.15) | 82.02 / 82.06 ms (81.88 / 81.90 that day; scoreboard 81.9-82.0) |

- **(m)** `Mesh::end_trace` on `Mesh::each_card`. The two-card four-layer gate `silicon_tp_qwen4::four_layers_on_two_cards…`
  passes bit for bit in 136 s (188 before).
- **(a)** streams encoded into the staging ring (`trace::encode_region`) and written by the card
  (`tensor::host_bytes_upload_jobs`): 3.5 GB a card in 0.75-1.6 s of host time; through the BAR it was 0.14 GB/s.
  Gate `step307_trace_store_dma` (ttsim, card 0): the same capture stored both ways reads back byte for byte. Its
  first silicon run failed: the first capture's block choices were measured cold, which put its programs elsewhere
  in the cache (run `1796690821`); the gate now takes and releases a capture first.
- **(p)** `Session::begin_trace_planning`: the four layers' three plan passes are neither analysed nor stored.
- **(b)** a shared floor for unplaced moves instead of a merge into every (op, unit); a sorted call index instead of a
  scan of every `PAIR_CALL` (in the analysis, the residency graph, its signatures and the store's `op_stamps`, where
  it was most of the 9-11 s of host work a card); exact extent search; incremental classes; the dependency pass split
  by address space over threads. `Dependencies` 78.2 s serial -> 7.3 s a card. Held to the old analysis field by
  field (`barriers::reference`). The sweep (eight channels) is now linear in every stage.
- **(c)** `TT_PROBE_WARM_UPS` (deleted): with no warm-up the first capture refused a model table's first upload
  (`1796692371`); with the first only, the build was 32.2 s against 36.3 but Chunk(8)'s planned capture was refused
  and every digest moved (`1796692421`). [failed-approaches](failed-approaches.md) has the row.
- What remains on two cards: warm-ups 72.3 s, and the captures' own run and host build (~115 s of the 142 s of
  `Capture`).
- After merging `main` (#64, chunks reading the embedding table through a resident row select): one row select's
  footprint was 17.1 s (`1796696684`), every 32-row band of the 248,320-row table expanded; now the first and last
  16 (`barriers::indexed`, exact for interleaved tables). Four layers' build 59.0 -> 30.5 s, digests unchanged
  (`1796697201`, block choices pinned to the 2026-12-07 file).

## A trace build by sub-stage (2026-12-07, cards 0 and 1)

[trace-build.md](../plans/trace-build.md) has the full tables and the plan. The setup:

- **Meter:** `burn_tt::startup`, with `Analyse`, `Plan` and `Store` split into sub-stages, a line per stored trace
  and, under `TT_PROBE_TRACE_DIGEST=1`, a digest of its words.
- **Runs:** release, performance contract, block choices warm, git `e86aa0f+dirty`.
  - Qwen4's first four layers on card 0 (`step305_qwen4`, `1796677970` and `1796678090`): build 56.5 / 56.6 s,
    max |flex - device| 1.1771e-2, decode 12.9 ms. The two runs' six digests are equal. A cold run's are not
    (`1796677764`: a block question measured inside a capture moves its allocations).
  - The whole model on two cards (`silicon_tp_qwen4`, `1796678205` and `1796679465`): build 388.8 / 390.2 s, load
    114.7 / 120.3 s, top-1 94.53%, PCC 0.993082 (least 0.951759), decode median 81.88 / 81.90 ms. The six digests are
    equal across the two runs.

| Seconds | Four layers, card 0 | Whole model, two cards |
|---|--:|--:|
| Warm-ups | 15.7 | 72.7 |
| Analyse: `Dependencies` / `Footprints` / rest | 4.7 / 2.7 / 4.3 | 78.2 / 23.6 / 19.9 |
| Plan (residency) | 4.9 | - |
| Store: BAR writes / host encoding / drain | 6.95 / 1.3 / 0.03 | 49.2 / 24.8 / 0.4 |

- **Store is the BAR:** 7.06 GB of streams on two cards at 0.14 GB/s, against the card's ~20 GB/s DMA. The host
  encoding is a word at a time into a zeroed region-sized buffer.
- **Analysis is close to linear in entries:** 0.36-0.66 s per million. The host sweep
  (`barriers::tests::barrier_analysis_by_capture_length`) finds one quadratic loop, `Classes` over a fully pruned
  run (0.16 / 0.59 / 2.32 s at 500 / 1,000 / 2,000 ops). It also finds `Dependencies` ~6x slower after one
  unplaceable move, since `last_unknown` is never reset.
- **Two cards:** both cards' analysis and store run one after the other on the TP engine's thread.
- **One card:** plan passes are analysed and stored in full, then dropped: 486 of 949 MB, 6.4 s and 4.2 s.
- **Warm-ups keep no tensor on Qwen4.** Its weights are not F32, so no plain transpose is kept.
- **Streams:** the Step(64) stream is 199 MB a card (whole model) and 23.4 MB (four layers). Streaming it from the
  host every step would cost 11.6% / 8.6% of the step at ~21 GB/s, so it is not built
  ([failed-approaches](failed-approaches.md)).
- **One unit holds 23-25% of a chunk trace's entries** (94 MB on the whole model): a prefill lead.

## Startup: a load and a build by stage, choices kept, weights packed on the host (2026-12-07, card 0)

Qwen4-35B-A3B's first four layers, performance contract, card 0, `step305_qwen4::the_first_four_layers_trace_under_the_performance_contract_as_flex_emulates_them`
([startup-cache.md](../plans/startup-cache.md)). Times are host-measured by `burn_tt::startup` (exclusive seconds a
thread; the caller and the card's server thread run at once).

| Run | What | Load | Build | Decode step |
|---|---|--:|--:|--:|
| `1796661048` | before (meter only) | 45.7 s | 121.7 s | 13.0 ms |
| `1796661382` | choices kept, cold (fresh cache) | 46.0 s | 120.3 s | 13.1 ms |
| `1796661617` | choices kept, warm | 46.0 s | **55.7 s** | 13.1 ms |
| `1796662284` | + BFP packed on the host, warm | **26.3 s** | 56.7 s | 13.1 ms |
| `1796662980` | + the decode fused and parallel | **15.6 s** | 57.3 s | 13.1 ms |

The whole model on two cards (`silicon_tp_qwen4::the_whole_model_on_two_cards_agrees_with_transformers`, cards 0 and 1;
every run top-1 94.53% / top-5 100% against HuggingFace, PCC 0.993082 (least 0.951759) against the emulation):

| Run | What | Load | Build | Decode step | The gate |
|---|---|--:|--:|--:|--:|
| `1796446713` (2026-12-05) | before | 394-406 s | 458-461 s | 81.9-82.0 ms | 1,608 s |
| `1796664141` | experts dealt and packed on the host, the decode parallel | 192.4 s | 396.1 s | 82.03 ms | 1,333 s |
| `1796665719` | + the halves' layout in parallel, a card's column half packed where it lies | **108.7 s** | 385.5 s | 82.02 ms | 1,233 s |

In the last run the caller decodes for 41.0 s (3.3 GB/s) and copies for 20.4 s; the server threads tilize and pack
for 41.1 s and upload 53.9 GB. The build is the six captures: analysis 121.5 s and store 74.9 s on the server, warm-ups
72.6 s; no product was measured (the two-card build's questions were all in the cache).

Every run: max |flex - device| 1.1771e-2 against a largest logit of 4.7563, top-1 margin 0.0010.

- **Before.** Load: the caller's checkpoint decode 15.9 s (0.96 GB/s) and host copies 18.6 s (0.91 GB/s); the server's
  F32 upload 15.8 GB at ~10 GB/s, its tilize 2.4 s, the card's BFP pack 9.8 s. Build: `measure_thin` 64.6 s inclusive
  (18 questions; 1,683 analyses and 1,020 stores of candidates' traces), the real captures' analysis and store ~20 s,
  residency planning 4.8 s, warm-ups 15.6 s.
- **Choices kept.** The warm build analyses 15 and stores 6 traces (11.5 s and 8.4 s): what remains is the captures,
  their analysis and store, planning and warm-ups.
- **Packed on the host.** Upload 15.8 -> 6.3 GB; the card's packing 9.8 -> 2.1 s (what is left: non-expert BF16
  matrices widened on the host before they are stored, zero-copy H2); host copies 18.6 -> 4.2 s. What is left of the
  load is the caller's decode, 16.6 s at 0.93 GB/s (FP8 experts dequantised and the BF16 checkpoint decoded,
  single-threaded where it is not per expert).
- **The decode fused and parallel.** Decode 16.6 -> 5.7 s (2.7 GB/s): FP8 experts dequantised and transposed straight
  into place in parallel, the BF16 shards decoded in parallel. The load is now 5.7 s decode, 4.0 s host copies, and
  the card's upload and packing.
- **Inkling 2 Mini, one card, BFP4 experts** (`step278_inkling::the_model_traced_under_the_performance_contract_agrees_with_transformers`,
  `1796663086`, choices cold): load **62.8 s** (251 s recorded in `sparse-moe.md`), the same agreement (top-1
  92.19%, top-5 99.22%, PCC 0.999693 against the emulation), decode 92.48 ms on `TtBackend`. Its build, 268.3 s, is
  captures: analysis 63 s and store 54 s (664 / 422 spans), residency planning 28 s, measurement 25 s.
- **Qwen4, four layers on two cards** (`silicon_tp_qwen4::four_layers_on_two_cards_are_the_one_card_oracles_bit_for_bit`,
  `1796663938`): the experts dealt on the host, each card sent its half packed; bit for bit the one-card oracle, load
  26.1 s, the gate 188 s (309 s recorded).

## Serving: `tt-serve` end to end, and Inkling's served context (2026-12-04, cards 0 and 1)

`crates/tt-serve` ([serving.md](../plans/serving.md)), performance contract, release builds, host-timed through the
HTTP router (streamed requests, prefill included).

| Run | Model, cards, cache | Result |
|---|---|---|
| `1796347636` | SmolLM2-1.7B, card 0, 256 positions, 64-token chunks | load 86.0 s, build 57.5 s; 32 tokens in 0.25-0.26 s a request (~7.8 ms a token) |
| `1796360647` | SmolLM2-1.7B, cards 0 and 1, 256 positions, 32-token chunks | load 143.6 s, build 28.5 s; 32 tokens in 0.26 s; sampled choices bit for bit the one-card halves oracle's |
| `1796361202` | Inkling 2 Mini, BFP8 experts, cards 0 and 1, 2,048 positions, 8-token chunks | load 290.9 s, build 597.6 s; 32 tokens in 4.36-4.87 s a request (~20-token prompts) |
| `1796358341` | the same, the context probe | decode 90.73 ms after 32 tokens, 94.52 after 256, 113.94 after 1,024; first token 16.4 s after 256 tokens, 65.2 s after 1,024 (~16 tokens/s); program cache 241,008 of 245,760 bytes a unit |
| `1796366420` | the same, a sampled step | **66.5 s** (`temperature` 1, `top_p` 0.95; greedy 90.90 ms): `choose` eager over a ~200k vocabulary |
| `1796347903`, `1796354611`, `1796357128`, `1796359322` | Inkling, two cards | 4,096 positions refused (an eager warm-up's repack); 2,048 with chunks of 64/256, 32 or 16 refused (a mesh trace's exchanges outgrow one loaded list, 49,200 of 49,152 bytes) |
| `1796391826` (profiled) | Inkling, two cards, the probe | a profiled decode step 96.4 ms on the card (3,738 ops; 514 stamped); an 8-token chunk 542.4 ms on the card (10,903 ops); host: `int_gather` 320 s and `float_matmul` 233 s across the build |
| `1796393861`-`1796394163` | one sampled choice, eager, card 0 every tile | vocabulary 49,152: 6.4 s (`top_k` none), 98 ms (`top_k` 50); 200,058: 27.3 s, 331 ms; profiled: `int_gather` 95%, 1,632 jobs at 68 ms of host each (the general gather path, O(outputs x row)) |
| `1796408792` (the probe after the rebuild) | one sampled choice, eager, card 0 every tile, `gather_flat` and the sort-free sampler | 49,152: 9.2 / 22.5 / 23.5 / 27.4 ms (temperature alone / top-k 8 / top-p 0.95 / both); 200,058: 33.3 / 103.2 / 100.2 / 107.7 ms; profiled before the last two changes: the dense layout's padding ~55 ms of host work, the native top-k and its values' pick ~100 ms (dropped) |
| `1796409355` | Inkling, two cards, 2,048 positions | a sampled step (temperature 1, top-p 0.95) 336.7 ms (from 66.5 s); greedy 90.74 ms |
| `1796416869` / `1796416907` | one sampled choice from a trace's output, `fold_row` and the dense draw, one card / two cards | 49,152: 2.6 / 6.9 / 7.4 / 11.4 ms (temperature alone / top-k 8 / top-p 0.95 / both); 200,058: 7.5 / 13.7 / 14.1 / 20.5 ms one card, 14.3 / 24.8 / 25.4 / 36.0 ms two; the host's Gumbel draws 0.7-0.9 ms (3.1 on one core) |
| `1796415911` | Inkling, two cards, 2,048 positions | a sampled step (temperature 1, top-p 0.95) 136.3 ms (was 336.7); greedy 90.84 ms |
| `1796420597`, `1796422460` | Inkling, two cards, the sampled choice captured after each trace | a sampled step 95.7 ms (136.3 eager; the first 655 ms, its capture); greedy 91.1 ms; a 32-token sampled request 4.48 s against 4.36 s greedy |
| `1796489483`, `1796489819` | The logits' join recorded in the sampler's capture (`TpEngine::begin_trace` leaves another trace's split results split), not made eagerly before each pick (2026-12-05) | unchanged: the 1.7B's seeded sampled request 0.11 s on two cards; Inkling a 32-token sampled request 4.48 s; both captured bit for bit eager |
| `1796423459`, `1796422099` | SmolLM2-1.7B served, the choice captured | a seeded sampled request of 7 tokens 0.09 s one card (0.14 eager), 0.11 s two cards (0.23 eager); greedy 0.08 s |

## G2.2: a convolution's row sum and a column in a chain (2026-11-30, card 0)

[G2.2](../plans/kernel-ceiling-and-l2-graph.md#g22-chains-reach-the-rest-a-row-sum-as-a-link-the-convolutions-broadcasts-a-lead):
G2.1's chains past one shape. A depthwise convolution at a decode row, `(window taps).sum_dim(1)` then its tail, is
one chain op (`tt_kernels::sfpu::chain::SUM_ROWS`, the separate sum's own program, as a link); a two-operand chain
takes its second operand as a column (a softmax's `exp(x - max)`); the graph fuser outscores a fixed pattern where
it removes more ops (`o sigmoid(g)`). Bit for bit the separate ops (`step285`, the unit gate `sfpu::chain`).
`TT_CHAIN_REACH=0` gives G2.1's graphs (A arms).

**Runs:** card 0, ABBA, host-timed decode-step medians, git `97d6877+dirty`, performance contract (Inkling with BFP4
experts), warmups 2, samples 9, output validated.

| workload | arm | runs | step (ms) | vs off |
|---|---|---|--:|--:|
| Inkling 2 Mini (`inkling_traced_generation`, `Tt`) | off | `1796057695` / `1796060036` | 80.768 / 80.811 | |
| | G2.2 | `1796058165` / `1796059569` | 78.940 / 78.891 | **−1.87 (−2.3%)** |
| Qwen3.5-4B (`qwen35_traced_generation`, 32-token prompt) | off | `1796064842` / `1796065748` | 32.870 / 32.850 | |
| | G2.2 | `1796065144` / `1796065445` | 32.629 / 32.644 | −0.22 (−0.7%) |
| 1.7B batch 1 (`traced_generation_stream_ceiling`, `TT_GEN_PROMPTS=32`, `Tt`) | off | `1796063142` / `1796064421` | 7.556 / 7.558 | |
| | G2.2 | `1796063568` / `1796063996` | 7.557 / 7.559 | 0 (no graph found) |
| Inkling, with the killed lead | off / lead | `1796056201` / `1796056689` | 80.761 / 88.013 | +7.25 (+9.0%) |

Predicted before the code: Inkling −2.7 to −4.3 ms (the convolutions −1.4 to −2.0, the gates' second halves −0.6
to −1.0, the router and the residual softmaxes −0.6 to −1.0, the output gate −0.1 to −0.3), Qwen −0.1 to −0.5, the
1.7B unchanged; kill under 2.4 ms on Inkling. Two parts were not built: the gates' second halves needed a lead
(killed, failed-approaches: the fuser open past a block's first op changes burn-fusion's search, and the model's L2
clips and sigmoids ran as their ops), and the router's division is a staged kind at whole tiles. What was built
predicted −2.0 to −2.9 ms; it measured −1.87 ms. The profile (`1796058687`, `Step(64)`, against G2.1's
`1795998239`): a replay 87.76 -> 85.53 ms on the card; the convolutions' entries 5.59 -> 3.70 ms, the attention
residuals' softmaxes 9.24 -> 8.70 ms. Under the 3% line; the owner landed it (bit for bit, no default slower).

## G2.1: element-wise chains as single ops (2026-11-29, card 0)

[G2.1](../plans/kernel-ceiling-and-l2-graph.md#g21-element-wise-chains-one-sfpu-op-where-it-pays-found-by-a-burn-fusion-fuser):
burn-fusion's blocks of element-wise ops on plain F32 tensors of one shape, found by `burn_tt::fusion::dag` and run as
`tt_kernels::sfpu::chain` kinds. Each link is its kind's own program, handing over in `Dst`, so a chain is the
separate F32 ops bit for bit (`step285`, the unit gate `sfpu::chain`). `TT_CHAIN_FUSION=0` turns it off (A arms).

**Runs:** card 0, ABBA, host-timed decode-step medians, git `528fe22+dirty`, performance contract (the inference
default; Inkling with BFP4 experts), warmups 2, samples 9, output validated.

| workload | arm | runs | step (ms) | vs off |
|---|---|---|--:|--:|
| Inkling 2 Mini (`inkling_traced_generation`, `Tt`) | off | `1795990550` / `1795992031` | 85.096 / 85.107 | |
| | chains | `1795991094` / `1795991571` | 80.782 / 80.768 | **−4.33 (−5.1%)** |
| Qwen3.5-4B (`qwen35_traced_generation`, 32-token prompt) | off | `1795994329` / `1795995243` | 32.995 / 32.964 | |
| | chains | `1795994635` / `1795994939` | 32.897 / 32.845 | −0.11 (−0.3%) |
| 1.7B batch 1 (`traced_generation_stream_ceiling`, `TT_GEN_PROMPTS=32`, `Tt`) | off | `1795992667` / `1795993916` | 7.599 / 7.551 | |
| | chains | `1795993091` / `1795993506` | 7.564 / 7.514 | −0.04 (noise; no chain found) |

Predicted before the code: Inkling −2.5 to −4.5 ms, Qwen −0.3 to −1.0, the 1.7B unchanged; kill under 2.6 ms on
Inkling or another model 0.5% slower. Inkling's tokens were the same in all four runs. Its trace build ran 4,279
`tt_chain` ops, which took all 672 `tt_mul_add` and 1,680 of the 2,352 `tt_sigmoid` (fixed patterns). Its build
took 208 s against 276-339 s. Qwen ran 360 chains; its DeltaNet chains were mostly already fixed patterns
(`tt_silu_mul`, `tt_sigmoid`), so the gain is under the prediction. A gate found on the way:
`step278`'s toy traced on `Tt` beside `TtBackend` (`1795988740`). The chains' programs are the fused generator's
own, and a capture's programs lay scattered in a unit's cache. The step's in-place cache write then panicked on that
recorded refusal instead of letting the capture be taken again. Fixed in the same change (`server::scatter_rows_into`,
`Session::capture_failed`).

## G2.0: small-op families bounded by the free-op probe (2026-11-29, card 0)

The review's G2.0 ([plan](../plans/kernel-ceiling-and-l2-graph.md#g20-fusion-bounded-a-family-at-a-time-epilogues-and-small-op-chains-owner-2026-11-29-before-g1))
bounds each fusion family before any is built. **The meter:** `burn_tt::probe_free` / `TT_PROBE_FREE_OPS=<labels>`
(dev-only, timing only). An outermost Burn op with a named label is not run. Its result is its last operand of the
same shape, dtype and device, else a zero stand-in. Index labels are refused. Gate: `step284_probe_free`. It
replaces F6.0's 1.7B-only hook (`TT_PROBE_FREE=adds`), which it reproduced within noise (7.489 against
7.459-7.531 ms).

**Runs:** card 0, ABBA, host-timed decode-step medians. Every arm is performance contract unless marked
reference. Qwen3.5-4B runs with `TT_RESIDENCY=0` in every arm: with `tt_silu_mul` or the top-level `float_add` freed,
its planned capture writes a zero-length attention-rows entry (code 5, `1795926274`), a G1.2 item.

| workload | arm | runs | step (ms) | vs off |
|---|---|---|--:|--:|
| 1.7B batch 1 (`traced_generation_stream_ceiling`) | off | `1795911762` / `1795913847` | 7.774 / 7.812 | |
| | `float_add` | `1795912242` / `1795913450` / `1795914744` | 7.508 / 7.531 / 7.459 | −0.27 to −0.33 (−3.5 to −4.2%) |
| | `float_add,tt_silu_mul` | `1795912681` / `1795913066` | 7.426 / 7.439 | −0.36 (−4.6%) |
| 1.7B batch 1, reference | off | `1795915145` / `1795917236` | 9.781 / 9.807 | |
| | `TT_ADD_RMS_NORM=1` (built) | `1795915555` / `1795916767` | 9.855 / 9.857 | +0.06 (+0.6%) |
| | `float_add` | `1795915966` / `1795916363` | 9.618 / 9.656 | −0.16 (−1.6%) |
| 1.7B batch 32 (`traced_batched_generation`) | off | `1795927989` / `1795937070` | 17.126 / 17.087 | |
| | `float_add` | `1795929937` / `1795935245` | 16.723 / 16.740 | −0.38 (−2.2%) |
| | `float_add,tt_silu_mul` | `1795931771` / `1795933508` | 16.041 / 15.999 | −1.09 (−6.4%) |
| Qwen3.5-4B (`qwen35_traced_generation`) | off | `1795926781` / `1795927780` | 34.921 / 34.935 | |
| | `float_add,float_mul,float_sub,tt_silu_mul` | `1795926991` / `1795927587` | 29.825 / 29.887 | −5.07 (−14.5%) |
| | `float_mul` | `1795927184` / `1795927385` | 33.096 / 33.098 | −1.83 (−5.2%) |
| Qwen3.5-4B, the split (off `1795963082` / `1795964627`: 34.911 / 34.898) | `float_add` | `1795963288` / `1795964403` | 33.809 / 33.792 | −1.10 (−3.2%) |
| | `float_sub` | `1795963492` / `1795964125` | 33.986 / 34.008 | −0.91 (−2.6%) |
| | `tt_silu_mul` | `1795963701` / `1795963912` | 33.840 / 33.961 | −1.00 (−2.9%) |

**Prefill's `norm_tail`** (the probe's one label inside an op: an RMSNorm of more than one row runs its statistic and
leaves out its `DIV` and gamma `MUL`, `tt_kernels::session::probe_norm_tail`; the 1.7B,
`traced_generation_stream_ceiling`, host-timed prefill of one prompt):

| prompt | off | `norm_tail` freed | vs off |
|---|---|---|--:|
| 128 tokens | `1795968457` / `1795969685`: 26.104 / 25.888 | `1795968870` / `1795969278`: 23.987 / 23.960 | −2.02 (−7.8%) |
| 256 tokens | `1795970099` / `1795971314`: 43.222 / 43.242 | `1795970506` / `1795970911`: 40.811 / 41.041 | −2.31 (−5.3%) |

The tail costs about 41-47 us a norm at either length: its ops' floors, not its bytes.

**Inkling 2 Mini** (`silicon_bench_models::inkling_traced_generation`, new; `Tt`, BFP4 experts, card 0, decode-step
medians): off `1795972929` / `1795975365`, 85.429 / 85.335 ms. Freed `float_add, float_sub, float_mul, float_tanh,
float_neg, float_mul_scalar, float_div_scalar, float_add_scalar, float_sub_scalar, tt_sigmoid` (34,397 ops a run):
`1795973483` / `1795974948`, 66.561 / 66.519, **−18.84 ms (−22.1%)**. Freed `float_tanh` (4,711): `1795973920` /
`1795974432`, 83.400 / 83.391, −1.99 ms (−2.3%). The labels reach past the three chains predicted (6-12 ms) to the
model's other element-wise ops.

**Against the predictions** (written before the runs):
- The 1.7B batch 1 arms fall inside theirs.
- At batch 32, the adds fall inside (0.15-0.35 ms) but `silu_mul` misses: 0.71 ms by difference, because its
  operand is four times an add's bytes, and at 32 rows bytes, not the floor, set a small op's cost.
- Qwen misses 3-8x high (0.6-1.5 ms). `float_mul`'s count includes the muls inside the DeltaNet chains.
- Qwen's split: the adds and subs fall inside theirs (0.6-1.2 and 0.8-1.8 ms); `silu_mul` misses high (1.0 ms against
  0.4-0.8 for 32 ops of 433 us of spans: freeing it also frees `down`'s wait). The three add up to 3.01 ms of the
  3.24 freed together.
- The built add+norm keeps nothing of its 0.16 ms bound (`TT_ADD_RMS_NORM`, deleted: failed-approaches).

**Verdict:** `tt_silu_mul` goes to G2.1 first (−4.1% at batch 32, −2.9% on Qwen); Qwen's adds and subs only as links
of the DeltaNet chains. Prefill's `norm_tail` clears too (128 tokens inside its 1.5-2.5 ms prediction, 256 just
under its 2.5-4.5), but its planned two-op build keeps about half, ~1 ms: borderline. Inkling's element-wise ops bound 22% of its step,
the largest G2.1 target; `float_tanh` alone is under 3%. `float_add` alone does not, being under 3%
at batch 32 and only borderline at batch 1. The batch-32 build took 1,617-1,838 s, shorter in the arms that free more
ops.

## F3: the writer's drain bounded (2026-11-28, card 0)

The review's D3 left F3 open ([plan](../plans/kernel-ceiling-and-l2-graph.md#d3-the-per-op-floor-roadmap-w9-f16-and-edge-credits-again-h4s-revisit)):
an op would finish when its reader and kernels are done, and the next op's barrier would wait for its writes only
where it reads them. The writer-wait phase is 5.0% / 4.7% / 5.9% of a step (D3a), so its whole was over the line.

**The meter** (the profile mode, `210427f`): the capture's barrier analysis says, per op and unit, whether the next
op, on any unit (its own too), reads or overwrites none of what that unit wrote (`barriers::Analysis::unread`,
`OpRecord::writes_unread`, summed over the ops a pruned run merges); each unit's B stamps its waits for its writer
(`WRITER_WAIT`) and `skew.tsv` gains `writer_us`, `unread_ops` and `ops`. `summary.md`'s per-op floor gains F3's
ceiling on unit 0 and on each op's last unit to arrive: the upper bound is an op's whole writer wait where any op
merged into it leaves its writes alone; pro rata, the wait times that share.

**Prediction** (written before the runs): a decode step is a chain whose one-row activations every unit of the next
op reads, so the upper bound under 1% at batch 1 and on Qwen3.5-4B decode, under 1.5% at batch 32.

**Runs:** card 0, performance contract, safe image, `TT_PROFILE_DETAIL=pipeline`: `traced_generation_stream_ceiling`
(`TT_GEN_PROMPTS=32`) `1795884839`, `traced_batched_generation` (`TT_GEN_BATCH=32 TT_GEN_PROMPTS=32`) `1795885871`,
`qwen35_traced_generation` `1795887300`. Every covered op's footprint was known. % of the covered span, upper bound /
pro rata:

| trace | ops | writer wait, unit 0, ms | unit 0 | last to arrive |
|---|--:|--:|--:|--:|
| 1.7B batch 1, `Step(64)` | 273 | 0.394 | 0.8% / 0.6% | 1.1% / 0.9% |
| 1.7B batch 1, `Step(128)` | 274 | 0.409 | 0.9% / 0.7% | 1.2% / 1.0% |
| 1.7B batched run, `Step(64)` / `Step(128)` | 405 / 407 | 0.601 / 0.610 | 1.2% / 0.7%, 1.2% / 0.8% | 1.6% / 1.1%, 1.5% / 1.0% |
| Qwen3.5-4B decode, `Step(64)` / `Step(512)` | 1,082 / 1,080 | 1.619 / 1.621 | 1.9% / 0.9% | 2.2% / 1.1% |
| 1.7B prefill, `Chunk { c: 64, len: 64 }` | 64 | 0.120 | 2.6% / 1.9% | 3.4% / 2.6% |
| Qwen3.5-4B prefill, `Chunk { c: 16, len: 512 }` | 1,080 | 3.649 | 4.7% / 3.5% | 5.3% / 2.9% |

- **Few writes are left alone.** Of a decode step's ops, 9-27% precede a next op that leaves some of their writes alone
  (28 of 273 ops at batch 1 on unit 0, 284 of 1,080 on Qwen decode): the decode chain reads what it just wrote.
- **Against the prediction:** batch 1 held (0.8% on unit 0); batch 32 and Qwen decode came out over the predicted
  1.5% / 1% as an upper bound (1.6%, 2.2%), under them pro rata.
- **Prefill is where it is larger:** Qwen's 16-token chunk, thousands of tiny per-token products, 4.7-5.3% as an
  upper bound. Edge credits won 3.3% there too (D3b).

**Verdict: killed for decode, not built** (failed-approaches row "F3"). D3, and with it Phase D, is closed.
## Data-parallel training on two cards, host-staged (2026-11-29, cards 0 and 1)

Roadmap W10 (B14), [data-parallel-training.md](../plans/data-parallel-training.md). Release, `tt-mnist`,
every tile of each card, a step after the first; the owner's runs, the host quiet but for ttsim work. A
replica a card, 64 images (4 sequences) a card a step, the gradients all-reduced in card order:
downloaded, written to the other card, folded there (`burn_tt::distributed`), as two traces a card
(`tt_mnist::dp::TracedDp`: forward and backward; then the fold and SGD).

| Run | One card | Two cards | Throughput |
|---|---|---|---|
| MNIST 784-512-256-10 traced | 1.34 ms / 64 images, first step 7.52 s | 3.97 ms / 128, first step 8.05 s | 0.68x (predicted ~1.1x) |
| MNIST eager | 1.55-1.81 (2026-11-09) | 5.67 ms / 128 | |
| Transformer traced | 3.76 ms / 4 sequences (burn-flex 4.22) | 4.77 ms / 8 (burn-flex DP 8.34) | 1.58x (predicted ~1.7x) |

- **Gates** (one gate tile a card): `step294_dp_mnist` 3/3 (`1795962490`), `step293_dp_all_reduce` 3/3 and
  `step295_dp_traced` 1/1 (`1795962504`): every step's all-reduce the host fold bit for bit, runs and
  replicas identical, traced = eager for the MLP and the transformer, step 0 within 0.048 of the derived
  bound of one card's. Accuracy after 300 steps: 89.58% (two cards) against 89.63% (one).
- **The miss** (K3 fires): 2.63 ms over one card's step where 0.83 ms of all-gather was predicted. From the
  two models (2.63 ms over with 2.14 MB of gradients, 1.01 ms with 0.17 MB): ~0.82 ms a MB and ~0.87 ms
  fixed, i.e. ~2.4 GB/s a direction a card for the gradients against the 5.6-6.6 GB/s of one card's 4 MB
  transfers that the prediction used. Inferred, not metered: `tt-mnist` now prints each step's
  breakdown (each card's backward write / replay / read, update write / replay, the host's staging,
  the trace I/O bytes), which the next run on the cards splits it by.
- **Not in `tensor_traffic`:** a trace's input writes and output reads, so the DP runs' "MB down" omit the
  all-reduce (also true of one-card traced training's batch and loss).
- **Metered** (the breakdown `tt-mnist` prints; owner's runs): MNIST 3.38 ms a step this run (37,883 images/s);
  per rank backward write 0.05, replay 1.04, read **0.77**; update write **0.54**, replay 0.61; host staging
  0.002; 4.29 MB read and 4.69 MB written a step. `--hidden 128`: 2.10 ms (60,938 images/s), read 0.20, write
  0.10, update replay 0.47. The transformer 4.76: backward replay 3.41, read 0.34, update write 0.17, replay
  0.50. One card alone at these sizes (`silicon_bench_host_dma::session_transfers`, `1795962943`, host-tilize
  path): 64x784 4.6 GB/s both ways, 4 MB 8.0 up / 5.5 down, 32 MB 9.6 / 6.7. **The gradients move at ~2.8 GB/s
  down and ~4.3 up a card with both cards at once**: the two cards contend for the host. Next: the all-reduce
  over the cards' Ethernet (`tt_kernels::mesh`), plan "Stage 2".
## Data-parallel training over the cards' Ethernet (2026-11-29, cards 0 and 1)

[data-parallel-training.md](../plans/data-parallel-training.md) Stage 2. Tree `5d40530` (`dp-training`, `tp-mesh` at
`bd26a7d`: E1 on NoC #1), release, every tile of each card, cards reset first; the owner's runs. A replica a card,
the gradients exchanged card to card as their tiles (`Mesh::exchange_many`, one exchange a step), folded on each card,
the whole step one trace a card (`tt_mnist::dp::TracedDpMesh`).

| Run | One card | Host-staged, two traces a card | Ethernet, one trace a card |
|---|---|---|---|
| MNIST 784-512-256-10 | 1.36 ms / 64 (~47,060 images/s) | 3.40 ms / 128 (37,649; 0.80x) | **2.92 ms / 128 (43,887; 0.93x)** |
| Transformer | 3.77 ms / 4 | 4.75 ms / 8 (1,685/s; 1.58x) | **4.45 ms / 8 (1,799/s; 1.70x)** |

- **Gates:** `step296_dp_ethernet` 4/4 (`1795967663`); `step294_dp_mnist::training_over_ethernet_is_the_host_staged_run`
  pass (`1795967676`): bit for bit the host-staged runs.
- **MNIST over Ethernet, rank 0:** write 0.170 (both cards' batches, one thread), replay 2.352, read 0.012.
- **Against the prediction** (MNIST ~1.6-1.8 ms, the transformer ~3.85): both miss. From the two models, the step's
  excess over one card is ~0.43 ms a MB of gradients plus ~0.57 ms fixed. The exchange's own cost from the TP lane's
  measurements (~9.5 GB/s over the slope, read, send and write serial; 18-24 transfers of up to 128 KiB a direction for
  MNIST's 561 tiles) is ~0.25 ms of it; the fixed part is the pair's one thread (batch writes, list reloads, card 1's
  replay started a replay start after card 0's, two syncs). ~0.6 ms of MNIST's excess is unexplained. Metered next:
  the replay's issue / wait split and `TT_PROFILE` on the pair, both built.
- **Z-#5 (parameters in place), MNIST profile (card 0, 100 steps):** the six `copy_into`s share one list with SGD
  (101.5 us of an 831.5 us replay); by bytes ~29 us, 2.1% of the 1.36 ms step. The transformer's profile directory
  was empty. Not decided.

- **Metered** (owner, `c60e0eb`): MNIST 2.83 ms a step (45,220 images/s); a replay 2.360 = **issue 0.759** (both
  senders' lists reloaded over the BAR, both traces started, one after the other) + **wait 1.601**. The transformer
  4.51 ms (1,775/s): issue 0.314 + wait 3.940. The issue, which grows with the transfer lists, is most of the "fixed"
  cost; the TP lane's decomposition (`1795968174`) leaves ~0.5 us a KiB on the Tensix side of a traced exchange
  unaccounted, the likely largest part of the wait past one card's work.
- **Z-#5 killed:** MNIST's six copies' run reads ~22.9 us a replay, 1.7% of the step (`TT_PROFILE_DETAIL=full`); the
  transformer's update fell outside its profile's stamp windows (estimated 0.5-1.6%).

- **After the TP list fix** (`aef418b`; owner, `f4aa420`): MNIST **2.58 ms** per 128 images (49,552/s, **1.00x** one
  card's 1.29 ms per 64), issue 0.435, wait 1.604, write 0.175; the transformer **4.20 ms** per 8 (1,903/s, **1.79x**),
  issue 0.058. The lists are no longer reloaded; MNIST's issue is its traces' unit starts: up to 120 units a card
  against the transformer's 16 (one-card profiles), ~1.8 us a unit (`CALL` over the BAR), two cards in turn: W9's
  "replay's start".

- **Both cards issued at once** (`2fa2a06` cherry-picked, per-card writes and reads through `Mesh::each_card`; owner,
  `c5ba8ec`): MNIST **2.44 ms** per 128 images (52,546/s, ~1.06x one card), issue 0.318, wait 1.571, write 0.172; the
  transformer **4.41 ms** per 8 (1,815/s, worse than 4.20), issue 0.131. A thread spawned per `each_card` call (three a
  step, ~0.07-0.1 ms in all) costs the transformer more than the overlap saves it; a persistent worker (TP lane) next.

- **Card 1 on a kept worker thread** (`98f9547`; owner, `3215cf9`): `step296` 5/5 on silicon. MNIST **2.26 ms** per 128
  images (56,596/s, **~1.14x** one card), issue 0.259, wait 1.577, write 0.162; the transformer **4.25 ms** per 8
  (1,883/s, ~1.78x), issue 0.073. MNIST's issue is now the replay start (W9 lane: 107 us of host issue at 120 units on
  card 0, 97% the per-unit `CALL` writes; a card-side start in progress).

- **With the W9 sync fix** (`9f816f9` merged; owner, `05835e6`, clean checkout, cards reset): `step296` 7/7 (both
  twelve-tile barrier gates) and `step294`'s Ethernet test pass. MNIST **1.82 ms** per 128 images (~70,200/s; issue 0.244,
  wait 1.149, write 0.168) against one card's **1.12** per 64 (~57,100/s): **~1.23x**. The transformer **4.25** per 8
  (1,883/s) against **3.73**: **~1.76x**.

- **The batch from a resident set** (`burn_tt::resident`, `tt-mnist --resident-data`; owner, `9704020`): one card 1.10 ->
  **1.05 ms** (-4.5%); data-parallel over Ethernet 1.77 / 1.82 -> **1.62 / 1.63 ms** (-9%; the write 0.17 -> 0.013), the
  same losses; two cards against one, both resident, **~1.29x**. `step300` 3/3 and `step294`'s resident test pass.

## F2: an Ethernet hop and a two-card exchange, device-driven (2026-11-29, cards 0 and 1)

Roadmap W10, `docs/plans/tensor-parallelism.md` T1. The E1 movers' queue mode: lists loaded once, each transfer started
by a doorbell (E1's own word, or a Tensix credit word E1 reads over the NoC) with no host write, the receiver signalling
by a NoC atomic. **Conditions:** tree `6b23252`, release, cards 0 and 1 (two p150a, two links), AICLK 1350 MHz, E1
counter 1350 MHz, GDDR 16000 MT/s x 8; run by the owner; the host was building and running ttsim for another agent at
the time, so host-timed rows may be noisier (p10-p90 spreads were under 0.01 us). Each row: the median of 7 chains of
1,000 round trips (or rounds) after a warm-up chain, host-timed from one ring to the last arrival, checked bit for bit.

- **Stage 1, run `1795960778`** (`silicon_eth_clock`, `silicon_bench_eth_hop::ping_pong_one_link`; both processes passed):

  | one link, Tensix L1 -> Tensix L1, a hop (half a round trip) | 4 KiB | 8 KiB | 16 KiB | 64 KiB |
  |---|--:|--:|--:|--:|
  | host | 1.406 us | 1.583 | 1.961 | 4.163 |
  | card 0's E1 counter (99 consecutive round trips) | 1.472 | 1.649 | 2.021 | 4.224 |

- **Stage 2, run `1795960810`**, first process (passed):

  | | 4 KiB | 8 KiB | 16 KiB | 64 KiB |
  |---|--:|--:|--:|--:|
  | hop over two links (out on one, back on the other) | 1.555 us | 1.738 | 2.102 | 4.310 |
  | hop, one link, GDDR -> GDDR | 1.654 | | 2.254 | |
  | **exchange round**: both cards send a half at once, each on its link, rung through a Tensix credit word read over the NoC, signalled into the other card's | **2.458** | **2.631** | **2.998** | **5.199** |

  Second process: `exchange` stalled in its 64 KiB chain after 4 / 8 / 16 KiB passed with the same numbers (card 0's
  arrival word 5,932 of 6,001; `TimedOut { seq: 6001, acked: 5932 }`): mid-run, still unexplained.

- **Stage 2's exchange rerun, run `1795962449`** (tree `c39b0cb`, the bench with every end dumped on a stall): first
  process passed, 2.460 / 2.632 / 2.999 / 5.208 us at 4 / 8 / 16 / 64 KiB. The second stalled at 4 KiB, chain 0, card
  1's credit word 1,000 of 1,001 with every end idle at its limit and no error: the bench's own start (a host write of
  card 1's word landing after card 0's first half had added to it), fixed in `tensor-parallelism.md` T1. Not a
  silicon fault.

- **With the bench's start fixed (`866ad97`), 2026-11-29, run by the coordinator:**
  - `1795962800`, `exchange`: 4 KiB 2.465 us a round, then the first process stopped at 8 KiB, chain 5: card 0's word
    6,000 of 6,001, every end idle at its limit, both receivers at 6,000 signals -- an acknowledged atomic addition not
    counted, mid-run. Open (`tensor-parallelism.md`, "E1 hangs and lost additions").
  - `1795962852`, `ping_pong_striped`, first process passed: one link against both links, a hop **1.584 -> 1.522 us at
    8 KiB, 2.687 -> 2.076 at 32 KiB, 7.098 -> 4.279 at 128 KiB** (1.66x). The second process's E1 on card 1, X 3 end,
    stopped (heartbeat frozen, no error) in its receive of transfer 2,014 in the striped 128 KiB step. Open.
  - `1795962825`, `silicon_bench_mesh_exchange` (sessions on every tile; 4 of 4 in both processes, bit for bit): a
    traced chain of 96 `Mesh::exchange`s **38.72 us an exchange at F32 `[1, 512]` (64 KiB of tiles), 59.27 at
    `[1, 2048]`**; eager 79.2-79.6 / 101.4-102.0 us. Per byte through GDDR pieces 9.3 GB/s; fixed ~31 us: the exchange op and the E1 path (no allocation op: see
    below), taken apart by `traced_exchange_decomposed`.

- **The hang found: E1 on NoC #0, H1 (2026-11-29, `silicon_probe_eth_hang`, tree `c703d99`, run by the coordinator):**
  base firmware's NoC #0 activity with E1 idle (`1795964913`); 3 of 3 NoC #0 stress runs stopped on a request that never
  completed (`1795965023`/`-26`/`-29`); NoC #1 40 of 40 clean (`1795965201`-`1795965347`). On NoC #1: a round trip 2.96
  us at 4 KiB, 8.49 at 64 KiB, as on NoC #0 (`1795965092`); the exchange through Tensix credit words **2.66 us (4 KiB),
  5.41 (64 KiB)** a round. Every E1 user is on NoC #1 since (`silicon-operating-notes.md`).

- **Everything on NoC #1, after a reset (2026-11-29, tree `bd26a7d`, run by the coordinator):**
  - `1795967515`: `step65_burn_mesh` and `step147_mesh_trace` (the Phase 8 fabric) 10 of 10.
  - `1795967565`: `silicon_eth_clock` and `silicon_bench_eth_hop` 12 of 12 in both processes (exchange and striping
    used to fail in the second). One-link hop **1.48 / 1.66 / 2.04 / 4.24 us** at 4 / 8 / 16 / 64 KiB (NoC #0 was 1.41
    / 1.58 / 1.96 / 4.16: ~5% slower at 4 KiB, ~2% at 64); exchange round **2.66 / 2.84 / 3.22 / 5.41**; two-link
    hop, now rung through Tensix credit words, 2.03 / 2.27 / 2.55 / 4.78; striped against one link 1.66 -> 1.60 (8
    KiB), 2.78 -> 2.16 (32), 7.18 -> 4.43 (128); GDDR hop 1.65 / 2.26 (4 / 16 KiB).
  - `1795967599`, `silicon_bench_eth::mover_breakdown` (Z0 c): staged -> landed (E1 L1 to E1 L1) runs at **95-99%
    of the link** a byte with 0.85 us fixed; Tensix -> Tensix at 44-45% with 1.56 us fixed. At 128 KiB: the NoC #1
    read, Tensix -> TX stage, **1.835 us (~71 GB/s)**; the NoC #1 write, RX -> Tensix, **2.099 us (~62 GB/s)**; record
    sent -> acknowledgement 3.64 us. The wire is at rate and a NoC #1 read is not slow: the loss is the stages in
    series (Z1's evidence).
  - `1795967612`, `silicon_bench_mesh_exchange`: eager 81.0 / 104.9 us, traced chain **39.23 / 60.90 us** at F32
    `[1, 512]` / `[1, 2048]`, as on NoC #0. `traced_exchange_decomposed` failed before measuring: its "allocation
    alone" trace captured nothing (`Session::empty` is host-only, no op), so the exchange has no allocation op and its
    ~33 us is the exchange op and the E1 path. Fixed (`Mesh::null_exchange`, the op alone; ttsim gate
    `the_decomposition_benchs_traces_capture_and_replay`).
  - `1795968174`, `traced_exchange_decomposed` (Z0 a, tree `223007b`, unprofiled), both processes passed: the exchange
    op alone (no transfer, both cards) **1.15 us**; a chain into preallocated tensors **10.48 us** an exchange at F32
    `[1, 32]` (4 KiB of tiles) and **39.27 us** at `[1, 512]` (64 KiB); folded into one op a card (Z0 b) 10.40 /
    39.24, no gain. E1 counters at 4 / 64 KiB: pickup -> pieces read 0.55 / 2.27, -> data sent 0.07 / 0.63, -> record
    0.11, record -> acknowledgement 1.61 / 3.90; receiver landed 0.05, pieces written 0.46 / 2.05, signal 0.49; the
    chain's **period pickup to pickup 2.88 / 7.47 us**. **Diagnosis (2026-11-29, from the code and these numbers):** the
    host time a replay is `Mesh::replay`'s reload of both senders' lists, written word by word over the uncached BAR
    (`eth_write_fenced`, not the write-combining path, which takes Tensix L1 only), before either card's trace starts:
    96 entries and one 32-byte piece a tile, ~1,536 words a replay at 4 KiB and ~26,112 at 64 KiB. Fitting the
    unexplained time a replay (96 x (10.48 - 2.88) = 730 us; 96 x (39.27 - 7.47) = 3,053 us) as fixed + per word gives
    **~95 ns a word** and ~585 us fixed (replay start, the senders' settle, both syncs): the "~2 GB/s with the payload"
    is the pieces' count, not Tensix work. The data-parallel lane's meter agrees (MNIST's replay issue 0.76 ms of a
    2.83-ms step, `c60e0eb`). Fixed: a sender's list is loaded once a trace (`Mesh::replay`; ttsim gate
    `replays_reuse_each_senders_list_and_reload_only_on_a_change`, its mutation fails it). Predicted on rerun: the
    replay's issue time falls by ~0.15 / 2.5 ms (both lists), the chain to **~8.9 / ~13.6 us** an exchange (period +
    the fixed share); the bench now reports issue and wait apart.
  - `1795968219`, the same with `--profile`: **failed** on card 0 (`queued list 398, trace ... did not finish`), as
    the data-parallel lane's profiled mesh exchange did. Cause: the profile mode syncs every op and replay at once
    (`Session::replay`, `submit_jobs_on`), so card 0 waited for data that card 1's not yet issued half would send,
    until the list's deadline; batching off did the same. Fixed: `Mesh` issues both cards' halves before either syncs
    (`Session::defer_sync` / `finish_deferred`; ttsim gate `an_exchange_between_unbatched_sessions_issues_both_halves_first`,
    which fails with the deferral removed).
  - **The rerun at `aef418b`** (queue mode, lists loaded once a trace; cards 0 and 1, reset before and after):
    `1795971805`, `traced_exchange_decomposed` passed in both processes: the chain into preallocated tensors **3.116 /
    7.697 us** an exchange at `[1, 32]` / `[1, 512]` (from 10.48 / 39.27; predicted 8.9 / 13.6, the fixed share was
    smaller than fitted), folded 3.079 / 7.691, the op alone 1.143; the host's issue a 96-exchange replay **5.32 /
    5.42 us**, its wait 293.9 / 733.6 us; the E1 period 2.864 / 7.452. **The exchange is now E1's own period**: kill
    criterion 1 (15 us) and the zero-copy 6-us bar met at 4 KiB. `1795971832` (`--profile`): passed, profile written.
    The data-parallel lane at `f4aa420` (merged): MNIST `--ethernet` 2.58 ms a step (1.00x one card), its replay issue
    0.435 ms (each card's per-unit trace start, card 0's then card 1's; not a list reload), transformer 4.20 ms, 1.79x.
  - **Z0 (d) and Z1 on silicon, at `0e23e41`:** `step297_eth_push` (then numbered `step292`) on card 0, 1 / 1 / 4 of 4
    (`1795971933`, `-934`, `-936`): each enabled Ethernet tile's NIU #0 and #1 read its translated coordinate, and
    NC's writes and credits into an Ethernet tile's L1 on NoC #1 land byte for byte. `ring_small` (`1795971944`):
    passed, 200 runs bit for bit, 29.58 us host doorbell to settled for 8 x 4 KiB at depth 2. `ring_throughput`
    (`1795971955`), E1 counter, passed but **slow**: Tensix -> Tensix 4 KiB (1 page) 1.98 us, 16 KiB 2.55, 64 KiB (4 x
    16 KiB, depth 8) 5.07 (12.9 GB/s), 128 KiB 8.40 (15.6 GB/s), 16 x 8 KiB 14.20 (9.2 GB/s), depth 4 9.15; GDDR ->
    GDDR 64 KiB 9.12 (7.2 GB/s), **2,304 KiB 209.9 us (11.2 GB/s)** against the predicted 55-70. The slope 16 -> 128
    KiB is ~19.5 GB/s, **under Z1's 30-GB/s kill line** and queue mode's ~22, with ~0.9 us a page fixed: the stages
    do not overlap. `1795971979`, `silicon_bench_mesh_exchange` on the ring: eager passed; `traced_exchange_chain`
    refused cleanly (the 96-exchange `[1, 2048]` trace's descriptors exceed `ring::DESCRIPTORS`); decomposed 7.165 /
    11.681 us (worse than queue mode's 3.12 / 7.70), folded 3.179 / 7.751, op alone 1.233, host issue 685 / 1,119 us
    a replay. **`Mesh` went back to queue mode**; the ring stays for its diagnosis (`ring_meter`: per-page stamps at
    both ends, the landing watermark's and TX queue's stall counts, and the watermark's A/B).
  - **At `81facad`** (threads; the ring metered): `1795972743`, `traced_exchange_decomposed` passed, but a thread
    spawned a replay **regressed** it: host issue 104.4 / 87.4 us a replay (5.3 / 5.4), exchange 3.80 / 8.30 us
    (3.12 / 7.70), folded 3.64 / 8.33, op alone 1.52, wait 265.3 / 709.6. The data-parallel lane at `c5ba8ec`
    (`2fa2a06`): MNIST `--ethernet` **2.44 ms** a step (2.58), issue 0.318 ms (0.435), write 0.172, wait 1.571;
    transformer 4.41 ms (4.20), issue 0.131 (0.058): ~0.07-0.1 ms a spawned thread. Replaced by one kept thread
    (`98f9547`). `1795972756`, `ring_meter`: **H-a refuted** -- no landing stall in any case, each page landed ~0.07
    us after its record, and trusting the TX queue's order ran no faster (8.32 against 8.36 us, 9.15 against 9.18
    GB/s), bit for bit. The sender's per-page stamps advance ~1.07 us a 16-KiB page and ~0.8 a 8-KiB one, pickups
    ~0.5-0.8 us apart whatever the size, the queue never busy: **the sender's loop bound the pages**, ~3 passes a
    page (one fill a pass, data and record on separate passes) of ~0.35 us each (every configuration and
    descriptor word re-read from L1 a pass, a fence a stamp). Fixed (next row's commit): tables cached while a side
    is idle, a page's descriptor read once into its slot's cache, every eligible fill a pass, up to four queue
    commands a pass, stamps without a fence.
  - **At `98f9547` / `085e32a`:** `1795975987`, the kept worker: host issue **33.6 / 26.9 us** a 96-exchange replay (104 /
    87 a spawned thread; 5.3 single-threaded on this one-unit trace: a handoff costs ~20-30 us), exchange 3.26 / 7.85
    us, folded 3.23 / 7.84, op alone 1.22. The data-parallel lane at `3215cf9` (`98f9547` picked): `step296` 5 of 5,
    **MNIST `--ethernet` 2.26 ms** a step, 56,596 images/s (~1.14x one card; issue 0.259, wait 1.577, write 0.162),
    **transformer 4.25 ms**, 1,883 sequences/s (~1.78x; issue 0.073). The ring's loop rewrite (`1795976112` meter,
    `-122` throughput, `-136` push, all passed bit for bit): pull 8 x 16 KiB 7.03 us (18.7 GB/s; trusting order 7.15),
    16 x 8 KiB 11.57 (11.3); 4 / 16 / 64 KiB 1.92 / 2.57 / 4.77 us; GDDR 64 KiB 9.29, **2,304 KiB 180.7 us (13.1
    GB/s)** against 70-90 predicted; **push** (a Tensix NC writing the TX slots, first run) 8 x 16 KiB 9.44 us (13.9
    GB/s), 32 x 16 KiB 34.6 (15.1), 64 x 8 KiB 61.6 (8.5), 16 x 32 KiB at depth 4 22.6 (**23.2 GB/s**, the best),
    **2,304 KiB 152.1 us (15.5 GB/s)** against 55-65 predicted. The meter's tables: the sender now puts 8 x 16 KiB on
    the wire in ~3.3 us (~39 GB/s); the losses are at the ends -- a pull's 16-KiB NoC #1 reads issue ~0.3 us apart
    and sends wait behind them, and a push's producer pays ~1 us a page (its writes' acknowledgements before each
    credit, T7, one NC). Neither mode reaches 30 GB/s end to end. The decisive check, the slot protocol alone (E1 L1
    -> E1 L1, `ring_l1_to_l1`), is next.
  - `1795976350`, `ring_l1_to_l1` at `3df7e3d` (the slot protocol alone: no Tensix, host-filled slots, no write-out, 64
    pages): **16 KiB pages at depth 8 27.56 us, 38.05 GB/s** (queue never busy); 32 KiB at depth 4 55.90 us, 37.52 GB/s
    (busy 65 passes); but 8 KiB 27.09 us (19.35 GB/s) and 4 KiB 26.98 us (9.72 GB/s): 64 pages ~27 us whatever their
    size, **a ~0.42-us floor a page** in the protocol and the loop (with the trace ring's stamps on, ~6 a page). By
    the plan's rule the ring survives (>= ~35 GB/s at 16-32 KiB); the floor is the next work.
  - **Stage 1 at `69e1955`** (batches under one record; stamp-free spans), all four benches passed: `ring_l1_to_l1` 4
    KiB **13.63 GB/s** (19.23 us for 64 pages; was 9.72), 8 KiB **23.62** (was 19.35), 16 KiB 36.59 (was 38.05; queue
    busy 4 passes), **32 KiB at depth 4 28.01 (was 37.52; busy 160)**. Pull and push unchanged (8 x 16 KiB 7.03 us;
    2,304 KiB 175.6 / 151.9 us). **Why:** a batch could be the whole ring, and the receiver acknowledges a batch only
    whole, so the sender sent a lap and waited out the acknowledgement's round trip (~1.5 us) with nothing to send:
    at 32 KiB x 4 a lap was 128 KiB under one record; at 4 KiB the 8 slots held only 32 KiB (~0.7 us of wire) against
    that round trip, ~2.4 us a lap, the ~0.3 us a page measured.
  - **Stage 1b and push batches at `dfab01a`** (all passed): `ring_l1_to_l1` with records | data only (the probe): 4 KiB
    x 32 **18.17 | 21.34 GB/s**, 8 KiB x 16 **30.38 | 35.71**, 16 KiB x 8 **39.44 | 51.29**, 32 KiB x 4 **46.88 |
    50.33**, 4 KiB x 8 13.30 | 21.31, 8 KiB x 8 24.09 | 35.67: the protocol is fixed at 8 KiB and up (beyond the
    prediction at 16-32 KiB); at 4 KiB even data alone is 21 GB/s, ~0.19 us a page of loop. Push, a credit a page ->
    batched: 8 x 16 KiB 13.78 -> **21.28 GB/s** (4 a credit), 32 x 16 KiB 15.15 -> 19.38, 64 x 8 KiB 8.49 -> 15.20
    (depth 16, 8 a credit), 64 x 4 KiB (depth 32, 16 a credit) 9.49, 16 x 32 KiB 23.09 (1) / 21.85 (2), **2,304 KiB
    151.96 -> 127.15 us** (predicted 65-75): the producer NC is the bound. Pull: 8 x 16 KiB 7.22 us, GDDR 2,304 KiB
    178.95 us. **`027f4ab` (fills six pages ahead) made the pull worse** (7.65 us; 2,304 KiB 207.5 us): reverted, a
    failed-approaches row.
  - **The ends metered at `167bbff`:** `1795977270`, `nc_write_rate`: one NC into a Tensix L1 198.4 us for 256 x 16 KiB,
    **21.14 GB/s**; into E1's TX slots 199.1 us, **21.07 GB/s**: one NC writes ~21 GB/s whatever the target, its
    cost an entry (~0.47 us an entry of its own, silicon-operating-notes 2026-11-26, plus the request), not E1's
    ingress. Then the third case (a `CREDIT` of a **parked** E1's doorbell after every page; list 43 of the NC) never
    finished (`TimedOut`, bounded; cards reset): silicon-only (ttsim finishes the same list), where every push bench
    crediting a running E1 passed; the bench now credits a live E1 only and runs those cases last. `e1_read_rate`
    (after the reset): from one Tensix L1, 1 x 16 KiB 0.539 us (30.4 GB/s), 64 x 16 KiB 29.09 us (**36.1 GB/s**); from
    GDDR (4 x 4 KiB a page, 4 channels), 1 page 1.289 us (12.7), 64 pages 68.05 us (**15.4 GB/s**): the pull from GDDR
    is bound by NoC #1's GDDR reads (one port a channel; the known NoC #1 read collapse).
  - `1795977504` (`85c0cea`), `nc_write_rate`: one NC into a Tensix L1 21.22 GB/s, into E1's slots 21.22; **two NCs
    into one E1 26.15 combined, four 29.32**: an E1's L1 takes NoC #1 writes from Tensix at ~30 GB/s, under the wire's
    39-47 (its inbound *read* data reached 71 GB/s, `1795967599`, so the cap is the write path, not the tile's link;
    cause not established). Then the credit-a-page case hung again with E1 **live** (ring mode, nothing loaded),
    `TimedOut { seq: 85, done: 84 }`; ttsim finishes the same stream (step298
    `an_unconsumed_credit_stream_into_a_live_e1_finishes`). `e1_read_rate`: GDDR in 8 channels a page **8.8 GB/s**
    (worse than 4's 15.4: smaller pieces): pulling GDDR on NoC #1 is a dead end.
  - **Credit probes at `b88c5e5`:** credits alone into a live idle E1 140.3 / 139.4 us for 200 (both processes);
    writes into E1 with each credit into a Tensix word 276.6 / 276.8; writes then credits into E1 (the "failing
    pattern") **passed**, 270.2 us; the paced variant failed fast on a bench bug (600 entries, past a list's 512:
    `Invalid(LENGTH)`). So no hardware hazard: both earlier stalls were a bench deadlock (a gated list needing two
    enqueues, the 512-entry ring full behind the gate; operating notes).
  - **`5d5c2bf`, all passed:** `nc_write_rate` one NC into a Tensix L1 21.30 GB/s, into E1 21.13; two NCs 26.09 combined,
    four 29.46; **one NC with a `CREDIT` a page 10.23 GB/s; four, a credit a page, 16.85 combined** (a credit waits
    for its page's write acknowledgements: batch them); the paced credit probe 160 pages in 287.4 us.
  - `1795978440`, `ring_push_producers` at `7a6e646`: one E1, one producer, 2,304 KiB in 16-KiB pages, 4 a credit: host
    from the gate 223.38 us (10.56 GB/s), the E1's span **125.46 us (18.81 GB/s)**. The second case (two producers)
    stopped at once with E1 error 10, `RING`: a race, not the design -- E1 re-read the producer words on every idle
    pass, even with no list loaded, and the host wrote `PRODUCERS` = 2 before `BATCH`, which the previous case had
    left 0; on silicon E1 ran between the two writes (ttsim only runs E1 when ticked). Fixed: E1 reads them only
    once `TX_LEN` (written last) is set, the host writes `BATCH` first, and step298
    `a_half_written_producer_configuration_is_not_read` stages that state (fails with the old read).
  - **At `77c88f5`, all passed:** `ring_push_producers` (2,304 KiB, 16-KiB pages, 4 a credit; host from the gate | the
    slowest E1's span): one E1 with 1 producer 217.88 | **123.65 us (19.08 GB/s)**, 2 producers 316.51 | 211.40 (11.16),
    4 producers 468.87 | 367.12 (6.43); both links' E1s with 2 each 399.01 | 142.72 (16.53). `ring_push_throughput`
    unchanged (2,304 KiB 152.04 / 122.14 us at 1 / 4 a credit). More producers slow the ring: its 128 KiB of slots hold
    two batches, so several producers each hold one, write at once (sharing E1's write-in) and wait for the send and
    acknowledgement together. **Several producers a ring killed** (failed-approaches), its code deleted.

- **What it means:** an exchange of a decode row's half (4-16 KiB) costs 2.5-3.0 us on the E1s, against the 15-us kill
  line and tt-metal's ~5-us all-gather. The doorbell read and the signal's atomic add ~1 us to a hop. The per-byte
  slope is 22.3 GB/s (4 -> 64 KiB), the store-and-forward stages in series (NoC in 74, wire ~49, NoC out 70 GB/s ->
  20.8), not the wire. The op and barrier a split step adds to each exchange are stage 3's (`silicon_bench_mesh_exchange`).

```
cargo xtask bench --release --device all --filter silicon_eth_clock --filter silicon_bench_eth_hop::ping_pong_one_link
cargo xtask bench --release --device all --filter silicon_bench_eth_hop::exchange --filter silicon_bench_eth_hop::ping_pong_two_links --filter silicon_bench_eth_hop::gddr_hop
```

## W9: a replay's start and its sync, metered (2026-11-29, card 0)

Roadmap W9, "The replay's start"; plan [replay-start.md](../plans/replay-start.md). `w9-replay-start` at `fb04df3`,
release, card 0 (cards reset first; the coordinating session ran them). `silicon_probe_trace_replay::replay_start`: a
one-`relu` trace a tile a unit, 31 replays a case, medians. Runs `1795976190` (unprofiled) and `1795976201`
(`--feature profile`, which adds the skew).

| Units | Issue (`Session::replay`) | a unit | `CALL` stores (`ReplayCall`) | PCIe writes | Sync after it | Start skew on the card (profile build) |
|---|--:|--:|--:|--:|--:|--:|
| 1 | 1.1 us | 1.1 | 0.8 | 3 | 13.3 us | 0 (first unit 3.6 us after the call) |
| 16 | 12.8 | 0.80 | 12.2 | 48 | 52.9 | 20.0 |
| 64 | 54.1 | 0.85 | 52.4 | 192 | 183.7 | 88.0 |
| 120 | **107.3** | 0.89 | **104.2 (97%)** | 360 | **341.0** | **180.7** (issue 185.8 in that build) |

- **The issue is the stores:** three a unit (the entry, its slot, the head), ~0.29 us each; the checks 2.5 us and the
  catch-ups 0.3 at 120 units. The DP lane's inferred 1.8 us a unit was twice this.
- **The card starts the units one by one as their stores land:** the last unit starts at the end of the issue, so the
  issue is also the trace's start skew on the card, and a traced step's first barrier waits for it.
- **The sync grows 2.8 us a unit, and it is the host's completion poll:** a drained queue cost five uncached reads
  (`DataMover::refresh` read the error word and `QUEUE_DONE`, `wait_for` then read `TRACE_PROGRESS` and refreshed
  again), ~0.56 us each. Neither the start (absorbed in the issue) nor the end barrier (13.3 us on one unit, op
  included) grows with the units.
- **The "after a 2-unit trace" case measured no catch-up:** it synced between the traces, and a sync marks every unit
  caught up. Since corrected (unsynced) in the bench.
- **Built from it** (silicon pending): the poll reads `QUEUE_DONE` alone for a drained queue (a read a unit, not five);
  and a replay's units started by the card's go: start records in pinned host memory and one `START_GO` on unit 0's
  B, multicast to the others, each B reading its own record (`docs/plans/replay-start.md` Phase 2). Predicted at 120
  units: issue ~10-15 us, skew ~3-5 us, sync ~80 us.

## W9: the card's go and the sync's read on silicon (2026-11-29, card 0)

`w9-replay-start` `62970fd`, release, card 0, the owner's runs. **Correctness:** `step283_replay_go`, `step208`, `step39`,
`step172`, `step173` 17 of 17 (`1795978827`); `step12_mnist`'s single-card tests 7 of 7 (`1795978856`); `step188`'s
`traced_generation_equals_the_eager_one` (`1795978870`); smoke 840 of 841 (`1795979110`), the miss
`step168_smollm2_mixed_precision::f16_weights` timing out at 120.41 s, which passes at 120.01 s without this change (a
gate at the default limit: given 240 s in `LONG`).

**The meter, the go against `CALL`s** (`1795980527`; issue / sync, us):

| Units | Back to back, go | Back to back, `CALL`s | After an unsynced 2-unit trace, go | ... `CALL`s |
|---|--:|--:|--:|--:|
| 16 | 2.9 / 27.7 | 13.0 / 27.6 | 16.9 / 27.6 (catch-ups 14.2) | 23.9 / 27.6 (10.9) |
| 64 | 5.8 / 74.9 | 51.9 / 70.2 | 69.9 / 75.8 (64.2) | 101.1 / 70.6 (49.1) |
| 120 | **10.0 / 130.4** (6 PCIe writes) | 100.4 / 121.6 (360) | 134.3 / 131.2 (124.3; 478 writes) | 200.3 / 121.9 (95.9; 714) |

- **The go's sync is ~9 us longer because the issue no longer hides the card's run.** With `CALL`s the early units run
  their trace while the host is still writing the late ones' (100 us), so the sync finds them done; with the go the
  issue returns after 10 us and the sync waits for the whole run, plus the go's own latency (unit 0's list, the
  release's multicast, each unit's 32-byte read of its record from host memory). Replay and sync together: **140.4
  against 222.0 us at 120 units, 80.7 against 122.1 at 64.**
- **The go's catch-ups cost 4 stores a unit, the `CALL` path's 3** (124.3 against 95.9 us, 478 = 6 + 118 x 4 writes):
  a catch-up is the first list a unit gets after a start by the card, so it also writes `dm::START_SLOT` into the
  start's slot. Unsynced after another trace, catch-ups dominate the issue (Phase 1 would fold them into the records).
- **The sync's read:** with a read a drained queue, the sync after a one-`relu` replay at 120 units is 121.6 us (was
  341.0, `1795976190`), ~0.9 us a unit.

**`bench_training`, card 0, ms a step** (ABBA):

| Step | `main` | W9 | W9, `TT_REPLAY_GO=0` | W9, go |
|---|--:|--:|--:|--:|
| MNIST, the default | 1.31, 1.34 | 1.15, 1.14 | 1.13, 1.10 | 1.14, 1.13 |
| MNIST 784-128-10 | 1.12, 1.11 | 0.91, 0.96 | 0.94, 0.93 | 0.97, 0.93 |
| The transformer | 3.75, 3.76 | 3.73, 3.74 | 3.74, 3.74 | 3.75, 3.73 |

Runs: `main` `1795981006`, `1795981215`; W9 `1795981069`, `1795981142`; the go's own ABBA `1795980636`, `1795980710`,
`1795980781`, `1795980849`. **The sync's read is the win (-13% / -16%); the go gains nothing on one card.** Every
burn-tt traced run syncs before its inputs' write and after the replay (`burn_tt::server::run_trace`,
`run_generic_trace`), so the go's ~80 us at 120 units is the only difference left; the step does not show it.
Next: the sync's read alone against `main` on the 1.7B decode (the 0.5% rule), and the go on the two-card DP step
(where card 1's start is on the critical path) before its kill.

**The go on the DP pair, and its kill** (owner's runs, cards 0 and 1, `w9-dp-measure` `6c3a58b` = `62970fd` merged into
dp-training `3215cf9`, `tt-mnist --data-parallel 0,1 --ethernet`, ABBA, A `TT_REPLAY_GO=0`, B the go; `cargo run`, no
run IDs):

| Step | A (`CALL`s) | B (the go) | |
|---|--:|--:|--:|
| MNIST, ms | 1.74 / 1.80 (issue 0.265 / 0.240, wait 1.136 / 1.153) | 2.04 / 2.03 (issue 0.383 / 0.356, wait 1.246 / 1.229) | **+15%** |
| The transformer, ms | 4.23 / 4.20 (issue 0.076 / 0.072) | 5.33 / 5.33 (issue **1.159 / 1.138**) | **+26%** |

The go loses on the pair too, its issue 15x on the transformer (not isolated). **Killed and deleted** (failed-approaches,
"Firmware"); B's profile room back to 1,180 bytes. **The sync's read on the pair:** arm A is dp-training with the read
and without the go: DP MNIST **1.74-1.80 ms against 2.26** at `3215cf9` (-20 to -23%).

**The 1.7B decode at batch 1, the 0.5% rule** (card 0, `traced_generation_stream_ceiling`, the performance contract,
32-token prompt; ABBA, A `main` `2051b59` `1795982118` / `1795983278`, B `w9-sync-read` `9f816f9` `1795982513` /
`1795982895`): decode step **7.809 / 7.823 -> 7.578 / 7.542 ms (-3.2%)**; 32-token prefill 18.236 / 18.222 -> 18.008 /
17.985 ms (-1.3%). It clears the rule and gains.

## A sync, a read a unit (2026-11-29, card 0)

Roadmap W9 (`w9-replay-start`, `docs/plans/replay-start.md` there). `silicon_probe_trace_replay::replay_start` (runs
`1795976190`, `1795976201`) found a sync after a replay growing **2.8 us a unit** (341 us at 120 units for a one-`relu`
trace): the host's completion poll. A drained queue cost five uncached reads, ~0.56 us each: `DataMover::refresh` read
`QUEUE_ERROR` then `QUEUE_DONE`, and `wait_for` read `TRACE_PROGRESS` and refreshed again before its first test. Now
`refresh` reads `QUEUE_DONE` first and the error word only while a list is left (the mover counts a list done only
once it has succeeded, and stops at one that fails), and `wait_for` returns on its first refresh: one read a drained
queue. Host-only; no firmware.

ABBA on card 0, `bench_training`, ms a step, `main` against `w9-replay-start` `62970fd` (which also starts replays by
the card's go; the go alone, `TT_REPLAY_GO=0` against the default in one build, was flat: `1795980636`, `1795980710`,
`1795980781`, `1795980849`), runs `1795981006` (main), `1795981069`, `1795981142` (W9), `1795981215` (main):

| Step | main | W9 | |
|---|--:|--:|--:|
| MNIST, the default (784-512-256-10) | 1.31, 1.34 | 1.15, 1.14 | **-13%** |
| MNIST 784-128-10 | 1.12, 1.11 | 0.91, 0.96 | **-16%** |
| The transformer | 3.75, 3.76 | 3.73, 3.74 | flat |

**The 1.7B decode at batch 1, the 0.5% rule** (card 0, `traced_generation_stream_ceiling`, the performance contract,
32-token prompt; ABBA, A `main` `2051b59` `1795982118` / `1795983278`, B `w9-sync-read` `9f816f9` `1795982513` /
`1795982895`): decode step **7.809 / 7.823 -> 7.578 / 7.542 ms (-3.2%)**; 32-token prefill 18.236 / 18.222 -> 18.008 /
17.985 ms (-1.3%). It clears the rule and gains.

## B's read table read in place: the merge's 0.4 ms back (2026-11-28, card 1)

Release, card 1, the performance contract, traced, batch 1; Inkling 2 Mini `step278_inkling::decode_timed` (both
backends a run, 23 steps, medians); the merged tree (`inkling-2-mini` with main `c25f94c`).

- **Bisected** (each point the pre-merge tree plus main up to it, one run of both backends; `Tt` / `TtBackend`):
  before the merge 85.21 / 91.62 (`1795846423`/`1795849542`); through `d0e3088` 85.15 / 91.55 (`1795894908`);
  through `ba49884` 85.23 / 91.63 (`1795896007`); through `c8ec5e5` (B reads a gather row in one small loop)
  **85.62 / 92.07** (`1795897043`); the merged tip 85.61 / 92.03 (`1795898084`). `c8ec5e5` alone is the +0.40 /
  +0.41 ms. Profiled (`1795893797` against `1795850562`): the kernels unchanged, the 96 two-unit streamed products'
  entries 31.1 -> 32.6 us each, outside their kernels.
- **The cause:** `c8ec5e5`'s `dm::ReadTable` (the chip's GDDR endpoints, with the reply address and ID) was cached in
  a 120-byte `static` in L1, keyed by (usable channels, tile, ID). Every `run_record` loaded the key and copied the
  26-word table into its sink, and a decode product's records are short (a row of `B` is one or two tiles at batch
  1), so that per-record cost outweighed the per-tile gain. B's L0 data cache is 64 bytes
  ([riscv-guide-review](riscv-guide-review.md) X2), so the table does not stay there.
- **The fix:** the table is the endpoints alone (they depend only on the usable channels, which `firmware_main`
  reads once), built at start in B's local data RAM (`.local`), read in place by reference; the reply address and
  ID come from the `ReadPlan`, `ReadPlan::read_from(&table, ..)`. Read for read and refusal for refusal
  `ReadPlan::read` (`a_read_table_reads_as_its_plan_does`, and one table serving every tile and ID of its chip,
  another chip's refusing its channels: `one_read_table_serves_every_tile_and_id_of_its_chip`). B's safe image
  192 bytes smaller than at `c8ec5e5`.
- **Inkling 2 Mini, R / W / R** (R the fix, W `c8ec5e5`'s tree): `Tt` **85.19** / 85.61 / **85.15**, `TtBackend`
  **91.59** / 92.07 / **91.64** (`1795904760`, `1795905803`, `1795906819`), the same tokens: the 0.4 ms back, to the
  pre-merge 85.21 / 91.62.
- **The gather kept** (`silicon_bench_memory::mover_gather_rate`, profile image, ABBA R / W / W / R, `1795909023`,
  `1795909043`, `1795909045`, `1795909046`): a `GATHER` tile read at cap 8 **213.6** / 216.6 / 216.6 / **213.6**
  cycles; a multicast sender's `A`-only strip 257.3 / 263.4 / 263.6 / 257.3. The probe's decomposition arms moved
  both ways (the expansion alone 112 -> 126), so they do not compare across builds; the read as built does.
- **The others** (R, one run each): the 1.7B 7.763 / 8.221 / 8.671 ms at 32 / 128 / 256-token prompts
  (`1795907859`, against 7.753 / 8.253 / 8.734 on the merged tree, `1795889195`); Qwen3.5-4B 33.218 / 33.688
  (`1795908693`, against 33.377 / 33.849, `1795890047`).
- **Gates** (card 1, `1795903642`, 102 of 102): `step12_mnist`'s single-card tests, `step172`, `step173`, `step229`,
  `step274`, `step200`, `step194`, `step270`, `step47`, `step281`, `step209`, `step273`, `step219`, `step282`,
  `step237`, `step171`, the Inkling toy, `step263_qwen35_traced`, the 1.7B smoke. ttsim: `step172`, `step173`,
  `step229`, `step274` in both read modes.
- **Lesson:** on B a per-record cost is paid once a tile row at decode; keep per-chip state in `.local`, made once.

## `SILU` on a decode row's rows (2026-11-28, card 1)

[inkling-speed.md](../plans/inkling-speed.md) 4f. Release, card 1, the performance contract, traced, batch 1, 32
greedy tokens; `qwen35_traced_generation` (32- and 256-token prompts, chunks of 16, steps 64-512, a 512-position
cache); before the merge of main (`a1a5c8a` plus the change).

- **Who runs a lone `silu` at decode:** not Inkling 2 Mini (its experts' `sigmoid` was already row-limited), not
  SmolLM2-1.7B (its MLP's fused `tt_silu_mul` already was; profile `1795880884`), but Qwen3.5-4B's DeltaNet
  convolution, `tt_silu` on `Tt`, 24 a step inside an 11-op entry of ~73 us (profile `1795882847`).
- **Built for the row's rows** (`SILU` in `sfpu::ops::row_limited`, as `SILU_MUL`): 33.239 / 33.370 / 33.336 /
  33.193 ms (32-token prompt) and 33.735 / 33.889 / 33.851 / 33.687 (256), ABBA B / A / A / B (`1795883475`,
  `1795883768`, `1795884063`, `1795884357`): **-0.14 / -0.16 ms, -0.4%**, both B runs below both A runs. The same
  bits by construction (the unit gate and `step200` against the whole-tile program); the golden's two `SILU`
  `[1, 2048]` cases re-blessed.
- **The merged tree** (main `c25f94c`, which carries the W3 attention items, merged as `8567b24`, plus this change),
  card 1: 68 gates pass (`1795884769`: `step12_mnist`'s single-card tests, `step200`, `step194`, `step270`, `step47`,
  `step281`, `step209`, `step273`, `step219`, `step282`, `step237`, `step278_inkling`'s three agreement gates,
  `step263_qwen35_traced`, the 1.7B smoke). Inkling 2 Mini **85.61 ms** on `Tt` and **92.35** on `TtBackend`
  (`1795888077`, the same tokens), against 85.21 / 91.62 before the merge (`1795846423`/`1795849542`, which agreed
  to 0.02 ms): +0.40 / +0.72 ms. A re-run of the merged tree gave 85.61 / 92.03 (`1795898084`; the 92.35 was
  noise), and bisection put the +0.40 / +0.41 in main's `c8ec5e5`, fixed since
  ([B's read table read in place](#bs-read-table-read-in-place-the-merges-04-ms-back-2026-11-28-card-1)). The 1.7B 7.753 / 8.253 / 8.734 ms at 32 / 128 / 256-token prompts (`1795889195`, against 7.785 /
  8.177 / 8.665 in `1795831057`); Qwen3.5-4B 33.377 / 33.849 (`1795890047`, against 33.467 / 34.011 in
  `1795831867`, before this change).

## Inkling 2 Mini: broadcasts left to the kernels (2026-11-28, card 1)

[inkling-speed.md](../plans/inkling-speed.md) phase 4d. Conditions as phase 1's.

- **Before** (`1795840706`): 451 lone `broadcast/expand` entries a step (11.3 us each, row-gather and block-copy
  lists, no kernel), 5.1 ms: the model's explicit `expand`s (the dynamic key and value convolutions' lags, the
  experts' and the router's weights).
- **The same values, no copies**: a decode row's dynamic taps added to the static taps by head as a column broadcast
  (`Broadcast::Col`), the weights broadcast implicitly: **85.2 ms** on `Tt`, ABBA 85.21 / 91.48 / 91.51 / 85.21, and
  **91.6** on `TtBackend`, 91.63 / 97.94 / 97.90 / 91.61 (`1795846423`, `1795847436`, `1795848487`, `1795849542`):
  -6.3 ms each, the same tokens. 93.3 ms a replay on the card (`1795850562`, from 100.2), 3,625 entries (from
  4,199); lone broadcasts 3.
- **Phase 4**: 108.5 -> 85.2 ms on `Tt` (-23.3), against an estimate of 30-45 ms; the step 139.0 -> 85.2 over the
  four phases.

## Inkling 2 Mini: long lanewise programs built for a decode row (2026-11-28, card 1)

[inkling-speed.md](../plans/inkling-speed.md) phase 4c. Conditions as phase 1's.

- **Before** (`1795828937`): the experts' activation chain 47 entries of 106.7 us a step (5.0 ms), kernels 52.6 us,
  push 66.0; `tanh`, `div_scalar` and the other long lanewise programs ran all four row groups of a one-row tile
  (`tanh` 4,615 words a tile pushed, 579 for its row).
- **Built for up to 8 rows** (`sfpu::ops::row_limited_at`, 16 kinds; `SILU` left out, its jobs pinned in a golden):
  **91.5 ms** on `Tt`, ABBA 91.50 / 94.64 / 94.66 / 91.51, and **97.9** on `TtBackend`, 97.90 / 101.04 / 101.02 /
  97.93 (`1795836509`, `1795837556`, `1795838596`, `1795839648`): -3.1 ms each, the same tokens. 100.2 ms a replay on
  the card (`1795840706`, from 103.4): the activation chain 70.3 us (-1.7 ms), the message gates -0.5, the head's
  softcap -0.4.
- **SmolLM2-1.7B and Qwen3.5-4B**: decode 7.854 / 8.142 / 8.621 ms (`1795841749`) and 33.336 / 33.827 ms
  (`1795842560`), unchanged within single runs' spread.

## Inkling 2 Mini: on fusion, its embedding, and an L2 clip one op (2026-11-28, card 1)

[inkling-speed.md](../plans/inkling-speed.md) phase 4. Conditions as phase 1's (performance contract, BFP4 experts
routed, traced, batch 1, 24 greedy tokens, card 1); each run logs one residency-planned capture refused and captured
plainly, before and after.

- **On `Tt` (`Fusion<TtBackend>`)**, the custom ops registered in the fusion stream: 101.6 ms against 108.5 on
  `TtBackend` (`1795816965`-`1795819548`), the same tokens. The difference is the embedding (7,342 us on
  `TtBackend`, 85 us on `Tt`; profiles `1795810421`, `1795814691`), not the fusers.
- **`TtBackend`'s embedding**: the generated dispatch widened a BF16 table to F32 a call (955 MB read, 1.85 GB
  written); as a `storage` op it selects BF16 rows: **101.0 ms**, ABBA 101.05 / 108.46 / 108.46 / 101.03
  (`1795824722`, `1795825771`, `1795826838`, `1795827886`), -7.4 ms.
- **The L2 clip one op on `Tt`** (`chain::L2_CLIP`, `Statistic::L2Clip`): **94.6 ms**, ABBA 94.60 / 101.64 / 101.66 /
  94.67 (the same runs), -7.0 ms; 103.4 ms a replay on the card (`1795828937`, from 109.9), 4,199 ops.
- **SmolLM2-1.7B and Qwen3.5-4B**: decode 7.785 / 8.177 / 8.665 ms (`1795831057`) and 33.467 / 34.011 ms
  (`1795831867`), unchanged.

## D1: one-tile-row products in streamed blocks (2026-11-28, card 0)

The review's D1 ([kernel-ceiling-and-l2-graph.md](../plans/kernel-ceiling-and-l2-graph.md#d1-streamed-k-and-prefetch-for-a-multi-row-a-roadmap-w3-batched-decodemds-deferred-lever)).
A product with one tile row of `A` and 2-32 live rows (batched decode) shared nothing or pulled `A` from holders.
Every unit read all of `A`. Its measured choice (`Session::measure_thin`, in the capture) now also times blocks
`[1, kq, nb]` (`tensor::THIN_BLOCKS`: `kq` 16 / 32 / 64, `nb` 2 / 4). One chunk of `A` then serves `nb` columns, so
fewer units read it. Each product keeps the fastest, all bit for bit (ADR 0005). Before the build, the bound was
2.28 ms a batch-32 step.

ABBA, performance contract, safe image, `traced_batched_generation` (`TT_GEN_MODEL=smollm2-1.7b-instruct
TT_GEN_BATCH=8,32 TT_GEN_PROMPTS=32`, 64 tokens), host-timed medians of 9 after 2 warm-ups. A is the checkout
without D1 and B the worktree with it, both at `4091d75` + the D3a meter. Runs: A `1795808642`, B `1795812723`,
B `1795816873`, A `1795820987`; batch 1 (`traced_generation_stream_ceiling`, `TT_GEN_PROMPTS=32`) A `1795825169`,
B `1795825572`, B `1795841171`, A `1795841561`.

| | A1 | B1 | B2 | A2 | B against A |
|---|--:|--:|--:|--:|--:|
| batch 32 decode step, ms | 19.021 | 17.373 | 17.196 | 18.995 | **-1.72 ms (-9.1%)** |
| batch 32 end to end, tokens/s | 1,465 | 1,583 | 1,596 | 1,473 | +8.2% |
| batch 8 decode step, ms | 15.858 | 14.322 | 13.718 | 15.472 | **-1.65 ms (-10.5%)** |
| batch 8 end to end, tokens/s | 486 | 535 | 557 | 497 | +11% |
| batch 32 prefill one at a time / together, ms | 778.8 / 199.4 | 771.0 / 199.4 | 766.1 / 199.6 | 768.7 / 193.8 | ~0 |
| batch 1 decode step, ms | 7.819 | 7.861 | 7.804 | 7.780 | +0.4% |

- **The means agree with the medians** (32 / decode tokens/s): batch 32 19.02 / 19.00 -> 17.37 / 17.20 ms, batch 8
  15.86 / 15.47 -> 14.32 / 13.72. So the medians did not land on different traces' steps (Step(64) and Step(128)
  share a 32-token prompt's decode).
- **The measured choices** (B2, the same at both batches): `o` (`[1, 64, 64]` tiles) 51.7 -> 29.0 us at
  `[1, 32, 2]`; `qkv` (`[1, 64, 192]`) 71.8 -> 49.0 at `[1, 32, 4]`; `down` (`[1, 256, 64]`) 139.0 -> 82.5 at
  `[1, 32, 2]`; `gate|up` (`[1, 64, 512]`) 142.0 -> 127.9 at `[1, 32, 4]`. The head (`[1, 64, 1536]`) keeps the pull
  at batch 32 (536.7 us) and is unshared at batch 8, since its blocks lose (703-890 us).
- **Against the prediction** (written before the run): batch 32 at 17.2-17.9 ms held. Batch 8's -0.3 to -0.8 ms
  missed by 2x on the good side. The prediction scaled by `A`'s live rows, but `A` is one whole tile row at 8 rows
  as at 32, so a block saves the same reads.
- **Batch 1 cannot change.** A `ThinQuestion` needs `m` > 1, and the B runs logged no measurement. +0.4% is inside
  the 0.5% line. D3b's off arms on the B build (below) agree: 17.16 / 17.13 ms, prefill together 199.4 / 199.6. Batch 32's prefill together at 193.8 ms in A2 is an outlier of the A build
  itself: A1 gave 199.4 and D2's safe runs 199.6 / 199.4. Those products have more than one tile row, so they never
  reach the choice.
- **Gates** (card 0): `step244` (20), `step229` (8), `step277` (6, two wide cases with `K` = 1,024 and `ff` =
  2,816), `step269` (2), `step12_mnist` single-card (7). Every batched sequence is checked by the bench bit for bit
  against its batch-1 run.

## D3b: edge credits at batch 32 and on Qwen3.5-4B, deleted (2026-11-28, card 0)

H4's revisit, the review's D3b ([plan](../plans/kernel-ceiling-and-l2-graph.md#d3-the-per-op-floor-roadmap-w9-f16-and-edge-credits-again-h4s-revisit)).
Kept barriers were lowered to per-producer credits at fan 8 (`TT_EDGE_CREDITS=8`). ABBA off, fan 8, fan 8, off, on the
D1 build, performance contract, safe image, host-timed medians of 9 after 2 warm-ups. Runs: Qwen3.5-4B
(`qwen35_traced_generation`, defaults) `1795825995` `1795826751` `1795827649` `1795828536`; the 1.7B at batch 32
(`traced_batched_generation`, 32-token prompts) `1795829296` `1795832205` `1795835296` `1795838252`.

| ms | off | fan 8 | fan 8 | off | fan 8 against off |
|---|--:|--:|--:|--:|--:|
| 1.7B batch 32, decode step (mean, from decode tokens/s) | 17.16 | 18.92 | 18.84 | 17.13 | **+1.72 (+10%)** |
| Qwen3.5-4B decode step after 32 / 256 | 33.68 / 34.16 | 33.84 / 34.31 | 33.90 / 34.33 | 33.70 / 34.14 | +0.5% / +0.5% |
| Qwen3.5-4B prefill, 32 / 256 tokens | 395.6 / 3,165 | 382.9 / 3,062 | 382.9 / 3,062 | 396.5 / 3,168 | **-3.3% / -3.3%** |
| 1.7B batch 32, prefill together | 199.4 | 210.1 | 197.2 | 199.6 | noise |

- **Batch 32's median is not the measure.** A 32-token prompt's 64 steps are half Step(64) and half Step(128).
  The median lands on either trace (p10 ~17.1, p90 ~18.9 in all four arms), so the row is the mean from decode
  tokens/s (1,864 / 1,868 off, 1,691 / 1,698 at fan 8). Fan 8 lowered 122 of 272 kept barriers in a Step trace:
  20,900 credits and 7,700 waits a replay.
- **Against the prediction** (written before the run): batch 32 within +-0.3 ms and Qwen decode at 0 to -1.0 ms.
  Both missed on the bad side. The ceiling counted barrier time saved, not what a consumer's waits for eight
  producers' credits cost.
- **Qwen's prefill gained 3.3%**: its chunks are thousands of tiny per-token products, where a barrier's skew is most
  of an op. The owner chose deletion over a prefill-only rule. That rule is the retry condition, only if chunked (WY)
  prefill is not built (failed-approaches, H4).
- **Deleted:** the knob, `barriers::credit` and its count, `Capture::insert_entries`, and gate `step265`. The
  firmware's `CREDIT` / `WAIT_CREDIT` stay for multicast strips, and `channel::Graph::check` stays for
  `tile_op::channels`.

## Inkling 2 Mini: attention with a bias and sinks, one op (2026-11-27, card 1)

[inkling-speed.md](../plans/inkling-speed.md) phase 3. Conditions as phase 1's.

- **Before** (`1795799810`): the attention core composed, ~194 us a visit (~9.3 ms a step) in 16 ops: seven
  broadcasts (~70 us), `max_pair` composed (28 us), the scale, bias, mask, `exp`, sum and division a few each.
- **One op** (`tt_kernels::attention::Softmax::BiasSink`, `burn_tt::attention_sinks`,
  `tt_models::attention_sinks`): **108.5 ms** a step, ABBA 108.49 / 122.49 / 122.52 / 108.45 (`1795807020`,
  `1795808777`, `1795809317`, `1795809880`), -14.0 ms, the same tokens and quality figures; 116.6 ms a replay on the
  card (`1795810421`), 4,402 ops; attention ~70 us a visit.
- **SmolLM2-1.7B and Qwen3.5-4B**, whose clamped job was refactored: decode 7.778 / 8.186 / 8.698 ms
  (`1795812432`) and 33.475 / 34.001 ms (`1795813269`), unchanged.

## Inkling 2 Mini: the routed products measured (2026-11-27, card 1)

[inkling-speed.md](../plans/inkling-speed.md) phase 2. Conditions as phase 1's.

- **A visit's routed products** (after phase 1, `1795799810`): `gate` 52.3 us, `up` 51.9, `down` 68.8 (96, 96 and 72
  units), three packs of their `A` ~24 us: ~197 us a visit, ~9.5 ms a step, for 39.8 MB (~85 us at 470 GB/s). Every
  entry on unit 0 (`1795802009`): reads at the card's rate, then the kernel's wait and the barrier's for the slowest
  unit; the math role pushing at ~185 cycles a word ([operating notes](silicon-operating-notes.md#a-routed-bfp4-product-is-bound-by-its-units-compute-and-its-ops-fixed-costs-2026-11-27-card-1)).
- **`gate` and `up` as one op** (`x` packed once, one launch, one barrier): **121.47 ms** against 122.50
  (`1795804142`), bit for bit by `step280`; not kept: planned residency reads stale data in the toy model's trace
  (`1795803465`, `1795804870`; passes with residency off, `1795804060`). Reverted (`c4ba976`, `da70208`).
- **120 units** for every BF16/BFP product (`TT_THIN_STREAM_UNITS_BF16`): 123.45 ms (`1795803499`), slower.

## Inkling 2 Mini: the router found once (2026-11-27, card 1)

[inkling-speed.md](../plans/inkling-speed.md) phase 1. BFP4 experts, routed, traced, batch 1, performance contract;
release, card 1, every tile, steps attending to 64 positions, chunks of 8, capture reuse on, the residency region above
`DATA`; one process a run, 23 timed steps a run, medians.

- **Where the router's 25.9 ms went** (`1795775969`, a visit's ops in step order): the top-k twice (the router's and
  `moe_experts` finding the ids again from the weights, 88 us each), Burn's gather of the chosen scores staged (~116
  us), `min_dim` composed and the mask below the `k`-th (~156 us), the logits (~91 us): ~539 us a visit, 48 visits.
- **The ids once** (`tt_models::moe::Routing`, the routed experts reading the router's ids and `[t, k]` weights; no
  threshold, no mask): **125.6 ms** a step, ABBA B / A / A / B 125.57 / 139.04 / 139.00 / 125.59 (`1795791567`,
  `1795792135`, `1795792673`, `1795793222`), -13.4 ms, the same 24 greedy tokens; 135.2 ms a replay on the card
  (`1795793769`, from 150.2), 5,338 ops (from 5,603).
- **A gather of `k` indices a row as one op** (`Session::pick_columns` past one index a row: each index column copied
  to a tile of its own, `INDEX_PICK`, copied into its output column; burn-tt's last-dimension `float_gather` takes it):
  Burn's staged gather of `[1, 128]` by `[1, 8]` was ~110 us, staging the row once an element. **122.5 ms** a step,
  ABBA 122.50 / 125.59 / 125.53 / 122.51 (`1795796855`, `1795798187`, `1795798713`, `1795799265`), -3.05 ms, the same
  tokens; 131.7 ms a replay (`1795799810`), 5,314 ops.
- **The router now** ~181 us a visit, ~8.7 ms a step: the logits' operands (a `[2304, 1]` broadcast and the product,
  37 us), their F32 sum on 4 units (54 us: Flex's order down a column, a column tile a unit), the top-k with the gather,
  the sum and the normalisation's broadcasts (67 us), the division (~17 us).
- **Not built:** a native F32 row-by-matrix product for the logits, at most ~37 us a visit (~1.7 ms, 1.3%), for a new
  SFPU op.

## Inkling 2 Mini: a residency region above `DATA` (2026-11-27, card 1)

[residency-region.md](../plans/residency-region.md). BFP4 experts, routed, traced, batch 1, performance contract; release,
card 1, every tile, steps attending to 64 positions, chunks of 8, capture reuse on; one process a run.

- **Why the region was 0 bytes:** every high need in the captures is a choice sized from the arena: the `K` = 2304
  products' 2-column blocks (probed with `A` unpacked) leave 10,624 bytes, their pipelined plans none, the embedding
  cast 1,152, `[1, k, 2304]` products 8,192, the head's soft cap 51,072 (a temporary log, run `1795753539`).
- **A fixed region at `DATA`'s top** narrows the products past 10,624 bytes: 16 / 32 / 64 / 96 KiB 144.92 / 142.95 /
  140.08 / 139.56 ms against 143.12 with none (`1795754098`, `1795754652`, `1795755225`, `1795755781`, `1795753539`).
- **96 KiB above `DATA`** (the trace arena), every layout as without a region: **139.04 / 139.08 ms** against 143.15 /
  143.12 (ABBA `1795768287`, `1795768818`, `1795769352`, `1795769897`), -4.1 ms, the same tokens; with P3's rings past
  `DATA` 139.04 / 139.02 against 143.14 / 143.15 (`1795756979`-`1795758605`). On the card 150.2 ms a replay against
  153.8 (`1795759175`, `1795720978`). Now the default where `DATA`'s top has too little room.
- **SmolLM2-1.7B and Qwen3.5-4B**, with room at `DATA`'s top, keep it there: decode 7.758 / 8.195 / 8.677 ms (32 / 128 /
  256 tokens, `1795772908`; 7.775-7.797 / 8.188-8.203 / 8.659-8.695 before, `1795764648`, `1795765455`, `1795772064`) and
  33.48-33.50 / 33.99 ms (`1795773755`, `1795774025`; 33.48-33.52 / 34.00-34.01 before, `1795767351`, `1795767620`).
  The 1.7B's 128-token first token spreads 27.06-28.22 ms from process to process with the programs restored.
- **The products' +6.3 ms with residency on** (2026-11-26) was the profile's runs regrouping as barriers go, not slower
  products (a product alone 24.0 against 24.4 us a run).

## D2: the shipped read mode, safe against `fast-reads` against the guard (2026-11-27, card 0)

Roadmap W9's open box, the review's D2: is the `fast-reads` image (host-encoded reads, the card checks a checksum) or
`fast-reads` + `encoded-guard` (the card's semantic check too) worth shipping instead of the safe image? Order safe,
`fast-reads`, guard, guard, `fast-reads`, safe, at `f9a39e3` (the row loop in every image), card 0, performance
contract, host-timed medians of 9 after 2 warm-ups. Each pass: `traced_generation_stream_ceiling`
(`TT_GEN_PROMPTS=32,256`, 512 positions), `traced_batched_generation` (`TT_GEN_MODEL=smollm2-1.7b-instruct
TT_GEN_BATCH=32 TT_GEN_PROMPTS=32`), `qwen35_traced_generation` (defaults: chunks of 16, 512 positions). Runs, in
order: `1795730251` `1795730655` `1795733495` (safe), `1795734261` `1795734665` `1795737485` (fast), `1795738238`
`1795738644` `1795741496` (guard), `1795742231` `1795742634` `1795745260` (guard), `1795745992` `1795746401`
`1795749016` (fast), `1795749743` `1795750147` `1795752763` (safe). Each cell the two runs' medians.

| ms | safe | `fast-reads` | guard | fast / guard against safe |
|---|--:|--:|--:|--:|
| 1.7B prefill, 32 tokens | 18.21 / 18.23 | 17.95 / 17.98 | 17.98 / 17.97 | **-1.4% / -1.4%** |
| 1.7B prefill, 256 tokens | 43.65 / 43.45 | 43.33 / 43.39 | 43.39 / 43.32 | -0.4% / -0.5% |
| 1.7B decode step after 32 / 256 | 7.79 / 7.82, 8.68 / 8.71 | 7.82 / 7.85, 8.71 / 8.74 | 7.84 / 7.83, 8.72 / 8.72 | **+0.3% / +0.3%** |
| 1.7B batch 32, decode step | 18.96 / 18.96 | 18.71 / 18.70 | 18.66 / 18.79 | **-1.3% / -1.3%** |
| 1.7B batch 32, prefill one at a time / together | 772.1 / 760.9, 199.6 / 199.4 | 767.1 / 749.0, 198.9 / 199.1 | 764.4 / 753.2, 198.8 / 198.9 | -1.1% / -1.0%, -0.3% / -0.3% |
| Qwen3.5-4B decode step after 32 / 256 | 33.69 / 33.71, 34.17 / 34.19 | 33.72 / 33.71, 34.13 / 34.15 | 33.66 / 33.69, 34.09 / 34.11 | ~0, -0.1% / -0.2% |
| Qwen3.5-4B prefill, 32 / 256 tokens | 401.5 / 401.9, 3215.8 / 3214.1 | 398.0 / 398.8, 3184.4 / 3191.3 | 399.1 / 397.8, 3190.6 / 3183.2 | -0.8% / -0.8% |

- **No workload clears the 3% line.** The largest gains are 1.3-1.4% (a short 1.7B prefill, the batch-32 step); the
  1.7B's batch-1 step is 0.3% *slower* in both fast images (all four fast runs above both safe ones; inside the 0.5%
  line). **The default stays safe;** the security trade (the card trusting a checksum) buys ~1%.
- **The guard is free on these paths** (within run noise of `fast-reads` everywhere): it runs per encoded entry, and
  the traces hold none.
- **Against the prediction** (written before the run, plan D2): batch-1 decode within 0.5% and Qwen's decode within 1%
  held, and the guard ~0; the batch-32 step gained 1.3% where ~0 was predicted (its per-sequence attention ops send
  more plain reads outside traces, or B's faster gather in the fast image), and the 256-token prefill gained 0.4%
  where 1-3% was predicted (its products' `A` gathers are a smaller share of the prefill than of H1).
- **Why so little:** the host encodes only the plain single-request `READ`s it uploads (`DataMover::upload_form`);
  a trace's lists and every record are not encoded (an encoded entry inside a trace fails its check by design,
  `dm::encoded`), so on traced models the images differ only in B's own paths. Encoding gather records as per-tile
  reads (99 cycles a tile against 181.6) is the only remaining lever in this direction; it is unbounded, prefill-only,
  and needs a trace-scoped key (the plan's D2 notes).

## Residency's planner scaled, and Inkling 2 Mini with residency (2026-11-26, card 1)

[residency-scaling.md](../plans/residency-scaling.md). The planner (`residency::Plan::make_rows`) now sorts the
leaving-out order once, skips the fits a live-bytes lower bound rules out, and first-fits through op buckets: the same
plans, field for field (random graphs and every recorded capture against the old planner, kept test-only).

| Captures (host-only, recorded) | Old | New |
|---|--:|--:|
| toy Inkling decode step (12,822 ops) | 675.8 s | 0.21 s |
| SmolLM2-1.7B, 6 | 8.3 s | 0.43 s |
| Qwen3.5-4B, 4 (1,916 to 8,575 ops) | 767 s | 1.4 s |

**Qwen3.5-4B's trace build** (`step263`, card 1): 905.1 s (`1795716028`) -> **139.6 s** (`1795717959`): the roadmap's
"644-1,487 s, cause not found" was this planner.

**Inkling 2 Mini with residency** (BFP4 experts, routed, traced, batch 1, performance contract, card 1, by process ABBA):
off 146.26 / 146.23 ms (`1795719064`, `1795720545`), on **143.13 / 143.23 ms** (`1795719446`, `1795719993`): -3.1 ms,
the same tokens, traced bit for bit. On the card 153.8 ms a replay (`1795720978`) against 157.3: 99 ops fewer and the
elementwise chains faster, the products' classes +6.3 ms (the activation chain's ops joining the products' runs as barriers go, not slower
products: [residency-region.md](../plans/residency-region.md) 1b). The plan holds **nothing** resident here (its budget is 0:
some products' layouts need the whole arena); the gain is the planned capture's **dropped writes** (2,502 tensors of the
step's 14,650 made and never read). Trace build ~287 s against ~120 s. Now the model's default.

## Inkling 2 Mini routed: the experts chosen on the card, read alone (2026-11-26, card 1)

[sparse-moe.md](../completed-plans/sparse-moe.md): the router's top `k` ids chosen on the card (`burn_tt::top_k_ids`, one
op), and each token's expert products reading only those experts' blocks of a layer's whole matrices
(`burn_tt::matmul_routed`, `record::GATHER_INDEXED`), bit for bit the dense form (`step278_inkling`,
`1795710623`). Release, card 1 (p150a), every tile, traced (steps attending to 64 positions, chunks of 8), capture
reuse on, residency planning off (it never planned this model: operating notes). The performance contract, **BFP4
experts**, BFP8 projections, BF16 tables and KV cache, an F32 router.

**Decode, batch 1: 146.3 ms a step** host-timed (median of 23, 146.19-146.28, `1795710240`), from 312.1 with every
expert computed (`1795647097`): -53%, the same greedy tokens. On the card 157.3 ms a replay (profile mode, median of
394, `1795711095`; 5,529 ops, 158.6 ms of their spans), from 323.7. Loading 248 s, the traces' build 115-123 s.
With the router's weights scattered into `[1, 128]` (Burn's `scatter`, which composes one op an index on the card)
the step was **198.4 ms** (`1795708998`, the scatter's ops ~45 ms of 212 on the card, `1795709401`); the router
now masks below the `k`-th chosen score.

| Op class (the step, on the card) | Ops | ms | % |
|---|--:|--:|--:|
| other products (projections, gates, mixes, head) | 1,241 | 26.4 | 16.6 |
| MoE: router (logits, scores, top-k twice, gathers, normalisation, mask) | 384 | 25.9 | 16.3 |
| other elementwise and layout | 1,104 | 22.1 | 13.9 |
| norms and L2 clips | 812 | 18.7 | 11.8 |
| broadcasts (expand) | 1,006 | 13.7 | 8.7 |
| MoE: routed expert products (with what fused after them) | 144 | 11.5 | 7.3 |
| attention core and attention-residual mixes | 120 | 9.2 | 5.8 |
| embedding lookup (widens the BF16 table) | 2 | 7.3 | 4.6 |
| short convolutions | 152 | 6.6 | 4.2 |
| MoE: activation chain | 48 | 5.8 | 3.6 |
| message gates | 96 | 4.6 | 2.9 |
| attention: KV cache writes | 96 | 3.0 | 1.9 |
| concatenations | 180 | 2.9 | 1.9 |
| MoE: `A` packed as a row | 144 | 0.9 | 0.6 |
| **step** | **5,529** | **158.6** | |

The MoE, ~190 ms dense, is **44.1 ms**: the routed products read 1.77 GB in their unfused 7.2 ms (~247 GB/s, half the
card's rate: small products on few units), where the dense form read 30.5 GB; the activation chains run a token's
8 experts. The predicted ~156 ms saving measured 165.1 on the card.

**What is worth what now:** the router (25.9 ms: two top-k a visit, `min_dim` composed by Burn's defaults, ~10 small
ops; ~8-10 ms by passing the ids once and a native `min_dim`); fusers (4,683 of the ops are under 40 us, 83.1 ms;
the elementwise, broadcast, norm, convolution and gate classes 72 ms in ~3,300 ops: up to ~30-45 ms); the fused
attention (~12-20 ms); the embedding lookup (7.3 ms). The step is op count now, as Qwen3.5's.

## A gather row in one small loop (2026-11-26, card 0)

The owner chose to tighten the expansion (the ~149 cycles of a tile read that are neither its checks nor its issue).
A new probe mode, `dm::probe_gather::SKIP_REQUEST`, split it (`fast-reads`): the record's own expansion ~126 cycles,
building each tile's request ~24. The disassembly put the expansion's cost in `run_record`'s state spilling to the
stack on every tile. Commit `c8ec5e5`:

- `record::Sink::row` hands a sink a gather row's whole tiles in one call (`A` untransposed: a row of `kt` tiles;
  `B` untransposed: a row of `cols`); its default is the per-tile reads in order, so the host's expansion is
  unchanged (`tt-isa`'s 324 tests).
- `dm::ReadTable` is a `ReadPlan`'s endpoints looked up once, read for read and refusal for refusal the plan's own
  `read` (`a_read_table_reads_as_its_plan_does`); B caches it a chip and transaction ID.
- B's `planned_row` is out of line, its state in registers, each tile's request from the table; a refusal still
  falls back to the checked entry.

| a tile read (2,112 bytes), cycles | safe | `fast-reads` |
|---|--:|--:|
| `GATHER`, before (`1795724967` / `1795724989`) | 265.9 | 246.1 |
| `GATHER`, a row in one loop (`1795725757` / `1795725778`) | **214.8** | **181.6** |
| a multicast sender's `A`-only strip (cycles a tile) | 304 -> 261 | 288 -> 227 |

Products (performance contract, card 0): H1 `[2048,2048]@[2048,16384]` 70.5 / **100.0** TFLOPS BF16-HiFi2 /
BF16 x BFP8 LoFi (`1795725862`; LoFi 98.0 on the parent), the 1.7B's 512-row `gate|up` 83.3 -> 88.7; the 2-D
multicast `[7,8,7]` on 10x12 80.7 / 86.1 -> **82.7 / 89.4** (`1795726139`). Without `A`'s gathers H1 LoFi is still
126.1: the gather remains the products' bound, now ~100 cycles a tile of loop, request and checks beside the ~76 of
its issue.

The 1.7B (`traced_generation_stream_ceiling`, 2,048 positions, performance contract, card 0; this commit
`1795726261` against the parent's `tt-isa`, firmware and memory bench `1795727860`, one run each, medians of 9):

| | 32 tokens | 256 tokens | 1,000 tokens |
|---|--:|--:|--:|
| prefill, ms | 18.23 / 18.50 (-1.4%) | 43.75 / 43.62 (+0.3%, inside p10-p90) | 193.85 / 196.07 (-1.1%) |
| decode step after it, ms | 7.826 / 7.822 | 8.759 / 8.790 | 18.067 / 18.115 |

Under the 3% line end to end, but no workload regresses by 0.5% and the gate set held in both read modes (step172,
step173, step229, step274 on ttsim and card 0); shipped B +12 bytes. Landed as a cost cut in B's shared gather path
(every image, safe and `fast-reads`). Decode is flat: its weight reads are per-column `READ`s and block records, not
`A` rows.

## A gather's tile read taken apart: the expansion, not the checks (2026-11-26, card 0)

G1 found the multicast senders bound by their `A` gathers, and `A`'s gathers bind the default products too (H1 LoFi
98.0 against 126.1 without them). The owner chose sealed gather records (W9 P4: the host validates a record once, the
card skips its per-tile checks) and a bound first. `dm::PROBE_GATHER`, a `profile` image's word (compiled out of every
other image: the shipped ones are byte for byte unchanged), makes B's gather skip each tile read's checks
(`ReadPlan::read_unchecked`, the NoC-owned endpoint kept: SYS-1419), its issue (nothing read), or both;
`silicon_bench_memory::mover_gather_rate` times the same records (a sender's strip pair, BF16 `A` 7 x 4 and `B` 4 x 8,
interleaved) each way, at cap 8. Card 0, runs `1795724967` (safe), `1795724989` (`fast-reads`).

| a tile read (2,112 bytes), cycles | safe | `fast-reads` |
|---|--:|--:|
| `GATHER`, as built | 265.6 | 246.2 |
| without its checks | 261.5 | 228.8 |
| without its issue | 170.7 | 170.0 |
| without its checks or issue | **149.4** | **148.8** |
| the same reads as plain `READ` entries | 467.0 | **99.0** (host-encoded) |

- **The checks are ~17 cycles** (~4 in the safe image, whose issue path differs), **the NIU issue ~76, the record's
  expansion ~149** (its cursor, address and port arithmetic and the sink's dispatch, with the probe's own call).
- **Sealing records is bounded out:** it removes the checks, ~7% of a tile read, under 1% of a product. Not built
  (failed-approaches).
- **A host-encoded per-tile read costs 99 in all,** 2.5x under a gathered tile: the expansion, not the reads, is what
  B pays. Encoded reads cannot sit in a trace today (each checksum is bound to a per-start key, the tile, the chip and
  the op), and a trace holding a request a tile grows by 32 bytes a 2 KiB tile.

## G1 levers 1-3: one entry a strip; rows and the gather-ahead bounded out (2026-11-26, card 0)

The owner's order after G1's measurements: (1) a strip in one NC entry, (2) rows that do not straddle the non-Tensix
columns, (3) the sender's gather of chunk `c + 1` before its wait for chunk `c`'s strips (roadmap W2's (2)).

**1, built (`d54f486`).** A `WRITE_L1_MCAST` moves up to `dm::MCAST_LEN_MAX` (16 requests), decoded and checked once,
its requests issued back to back; the multicast transform sends a strip a rectangle as one entry. Rate probe
(`1795722614`, `1795722828`): a column's multicast 24.9 -> **38.4 GB/s** a receiver (a link's ~43), a row's 12.8 ->
19.1, one unit 34.3 -> 33.8 (one request's worth either way). H1 products on 10x12 (`1795722698`, `1795722717`):
`[7,8,7]` 80.5 / 85.1 -> **80.7 / 86.1 TFLOPS**; `[7,4,9]` 78.9 / 82.0. Kept: bit for bit (step274 on ttsim and card 0),
nine times fewer NC entries a strip, NC +256 bytes; but the products moved 0-1%.

**Why, by the meter** (`[7,8,7]` on `[2048,2048]@[2048,4096]`, LoFi, `1795722957`): the slowest sender's B gathers its
16 strips in 192 us (~12 us a strip, ~260 cycles a tile read) and then waits 219 us for the other operand's strips; its
NC waits 337 us on that gather and multicasts in 77. Readers wait 277 of 418 us on credits; the kernel runs 40%. A
sender's NC already multicast strip `c` while its B gathered `c + 1` (the transfer stream is two deep).

**2, bounded out:** rows that do not straddle the gap would shorten only the multicast, which is off the critical
path; under 1%. Not built.

**3, killed at its first step** (its plan's rule, fixed 2026-11-15: predict the tail times the slowest sender's
batches, build only above 3%). `PipeStats::packing_tail`, each batch's T0 pop to its T2 push (run `1795723101`): ~4
us over the slowest sender's 16 batches, of a 530 us pipe: **0.75%**. The guard on "packed" costs almost nothing; what
stops a gather ahead is that chunk `c - 1`'s half is still the kernel's until about when the wait for `c` ends, and a
third half (~236 KB at `[7,8,7]`) does not fit beside both FP32 sets.

**What binds instead:** the `A` senders' gathers. Without their GDDR reads `[7,8,7]` reaches 88.0 / 101.1 TFLOPS
(+9% / +17%), without every sender's 92.5 / 104.8. Their cost is B's per-tile entry (~260 cycles), which `fast-reads`
does not reach; the levers left are fewer tile reads a strip (a strip's row contiguous on a channel) or the strip split
over more senders (two a row lost at `[7,4,9]`-era blocks, when the senders' reads were not the bound).

## G1: the multicast's own rate, and deep-`kq` blocks at large sides (2026-11-26, card 0)

G1's first two measurements (`docs/plans/kernel-ceiling-and-l2-graph.md` G1).

**1. The multicast's own rate** (`silicon_probe_multicast_rate`, a new dev probe, `Session::probe_multicast`; runs
`1795721120`, `1795721315`; the facts in
[silicon-operating-notes](silicon-operating-notes.md#riscv-ncs-l1-to-l1-writes-cost-a-request-each-a-rows-multicast-is-two-2026-11-26-card-0)):
NC pays ~0.47 us a request whatever its size up to 16 KiB, so one stream tops out near 34 GB/s; a column's multicast
(one rectangle) runs 25 GB/s a receiver, a row's 13.7, because a 10x12 rectangle's rows straddle the non-Tensix columns
and every piece goes as two requests. The product's sender (G1 step 0: ~6.6 us a 135 KB strip, ~20 GB/s) sits between
the two, as a mix of `A` rows and `B` columns would. Settling a strip once (the product's form) is ~40% better than a
request at a time; the sending end of a row or column does not matter.

**2. Deep `kq` at large blocks under multicast** (H1 on 10x12, block fixed; runs `1795721193`, `1795721213`,
`1795721233`):

| block | TFLOPS, HiFi2 / LoFi | GDDR read MB | without any sender's reads | every gather skipped |
|---|--:|--:|--:|--:|
| `[7,8,7]` | **80.5 / 85.1** | 130 / 98 | 90.3 / 102.0 | 138.8 / 157.2 |
| `[8,8,6]` (96 units) | 69.8 / 72.9 | 138 / 107 | 82.5 / 90.6 | 120.9 / 137.4 |
| `[6,8,8]` | 55.1 / 60.8 | 190 / 127 | 71.3 / 79.1 | 98.3 / 109.8 |

Against the unicast default's 71.1 / 98.0 and `[7,4,9]` multicast's 76.0 / 91.6 (K0): `[7,8,7]` is the best HiFi2
product measured (+13% on unicast), with a deep `kq`; LoFi still loses to unicast. Its reads are 5x fewer than
unicast's.

**What G1 can build on, by the meter and the probe:** a sender's strip is ~9 pieces, each ~0.5 us of NC's per-request
cost, twice for a row: an NC entry that issues a strip's pieces as one loop (no decode a piece) would show the NIU's own
rate; a grid whose rows do not straddle the non-Tensix columns (or `A` sent down columns) halves a row's requests; and a
sender's gather of strip `c + 1` overlapping its multicast of `c` (W2's (2)) removes the series.

## G1 step 0: single-sender multicast at deep-`kq` blocks (2026-11-26, card 0)

`docs/plans/kernel-ceiling-and-l2-graph.md` G1: K0 found LoFi multicast losing because the kernel outran its senders;
a deep `kq` (four chunks a product, not ~21) cuts the handshakes a byte. Does the single sender keep up there?

**Conditions.** `TT_OPERAND_REUSE=mcast TT_CONTRACT_GRID=10x12`, the block fixed (`TT_MATMUL_BLOCK`), BF16 `A`, BF16 `B`
HiFi2 and BFP8 `B` LoFi, card 0, `profile` image, tree `a46321e`. H1 runs `1795720552` (`[4,16,4]`), `1795720580`
(`[2,16,8]`): the pipeline meter overflowed (17 jobs a unit do not fit a window), so it was taken on
`[2048,2048]@[2048,4096]` (four jobs a unit; the same rates): `1795720642`, `1795720656`.

| TFLOPS, HiFi2 / LoFi, H1 | `[4,16,4]` | `[2,16,8]` | K0's multicast `[7,4,9]` / `[7,4,11]` |
|---|--:|--:|--:|
| default | **48.6 / 52.6** | 43.9 / 57.1 | 76.0 / 91.6 |
| without `A`'s traffic | 86.3 / 110.4 | 62.5 / 84.6 | 93.6 / 109.3 |
| without any sender's reads | 59.0 / 67.2 | 49.1 / 66.1 | 84.2 / 99.4 |
| every gather skipped | 145.0 / 164.6 | 132.7 / 150.8 | 117.5 / 140.1 |

**The meter** (`[4,16,4]` LoFi, the narrow product, 48.4 TFLOPS): a unit's kernel runs 154 of its 578 us pipe (26%),
T0 starving 391 and B waiting 416 on credits for strips. The 22 senders gather a strip (64 tiles, ~135 KB) in ~8 us,
their NC multicasts it in ~6.6 us (~20 GB/s) after waiting on its own B (270 us a sender), and B waits on the other
operand's strips (352): ~15 us a strip in series, where the row's kernel takes ~9 us of it. `[2,16,8]` is worse (47.3),
its `B` strips the larger, and without `A`'s traffic gains less (63 against 95).

- **A deep `kq` does not rescue single-sender multicast:** a unit receives `1/mb + 1/nb` tiles a pair (0.5 at
  `[4,16,4]` against 0.25 at `[7,4,9]`), so the strips' bytes a FLOP double while the handshakes a byte fall. The
  measured choice's `[7,4,9]` stays the better multicast block.
- **The bound is a sender's delivery rate:** gather and multicast in series (~9 GB/s a row against ~15 needed), and
  NC's multicast at ~20 GB/s, well under a NoC link's ~43. Without any sender's reads 62-67 TFLOPS: the exchange
  itself, not GDDR, caps it.
- **What G1 needs:** a sender whose gather of strip `c + 1` overlaps its multicast of `c` (W2's deferred (2); at best
  ~max(8, 6.6) us a strip here), a faster multicast (fewer, larger transactions; its per-strip settle and copy), or
  fewer strip bytes a FLOP (larger blocks, which L1 limits beside a deep `kq`).

## Deep-`kq` blocks in the measured choice; an unresolved time no longer wins (2026-11-26, card 0)

Review K1 found deep `K` chunks the kernel's lever (H1 `[4,16,4]` 184 / 210 TFLOPS with its gathers skipped), but
small blocks re-read their operands. Deep chunks at large blocks fit beside both FP32 sets and a climb from
`[8,3,9]` cannot reach them (`[8,5,9]` and deeper do not fit): `[8,8,6]`, `[6,8,8]`, `[7,8,7]`, `[8,8,5]`, each with
`A` pulled, join `tensor::MEASURED_BLOCKS`.

**The probe** (`silicon_probe_performance_contract::prefill_products`, performance contract, card 0, run
`1795712587`): `[2048,8192]@[8192,2048]` BF16 x BFP8 LoFi chose `[8,8,6]`, 735 us against `[6,5,9]`'s 804-822 in three
processes (`1795707047`, `1795709960`; `Auto` ~1,154 in all): **-9 to -11%**, 84.3 -> 92.7 TFLOPS. H1, the 512-row
chunk's `gate|up` and `down` kept their blocks.

**A bug the first model run found.** `Session::time_candidate` took a product's time as the difference of traces of
one and two copies, clamped to `f64::MIN_POSITIVE`; where noise made the longer trace no slower the candidate looked
infinitely fast and won. The 1.7B's `qkv` at 256 rows took `[5,8,8]` at "0.0 us" (a 256-token prompt 2.3% slower,
`1795713141`; D0's run showed the same). Now an unresolved difference is timed once more, then the candidate is
skipped and named (`product_time`, unit test `a_product_time_that_does_not_resolve_is_none`).

**The 1.7B end to end** (`traced_generation_stream_ceiling`, performance contract, a 2,048-position cache, default
chunks 64-1,024, `TT_GEN_PROMPTS=256,1000`, both sides with the fix, tree `f25e27c`; B `1795716663` with the
candidates, A `1795718322` without; medians of 9):

| | B | A |
|---|--:|--:|
| prefill, 256 tokens | **43.45 ms** | 43.95 |
| prefill, 1,000 tokens | **193.96 ms** | 196.43 |
| decode after 256 / 1,000 | 8.74 / 18.10 ms | 8.79 / 18.12 |
| programs restored a generation, 256 / 1,000 | 0.94 / 2.70 MB | 1.11 / 3.39 |
| first build | 1,294 s | 1,316 |

The 1,024-row `gate|up` takes `[8,8,6]` (828 against `[8,4,9]`'s ~856 us). B restored fewer programs (~0.2 / ~0.9 ms
at ~1.25 ms a MB), so the candidates' own share is ~0.6-0.8%; nothing slower, decode unchanged. Kept as the default.
One A/B, not ABBA: the restores' variation between processes is the larger term.

## H23 bounded: the per-`B`-tile base rewrite (2026-11-26, card 0)

At a deep `kq` the block kernel's ceiling is T0 again (review K1): ~8.8 words a K-tile pair on a first chunk at
`[4,16,4]` (`matmul::tests::block_kernel_census`), ~4.5 of them each further `B` tile's base rewrite in a `K` step (a
wait for the unpacker to idle, the add, the settle, the `WRCFG`, a `NOP`, the stall), whose body also overflows the
32-slot replay buffer so every `K` step is pushed whole. The bound: `matmul::probe_one_b_column` unpacks every `B` tile
of a subblock's step from its first column with none of that (wrong results by design, reads in the block's own `B`
half), the same blocks fixed as the K1 sweep, every gather skipped, card 0, `profile` image, tree `8ad69c9`; runs
`1795712980` (`[4,16,4]`), `1795713040` (`[2,16,8]`), `1795713091` (`[8,4,9]`).

| block | the K1 sweep's ceiling | no rewrite | no rewrite, no reload |
|---|--:|--:|--:|
| `[4,16,4]` | 183.9 / 209.7 | **219.9 / 256.4** | 245.7 / 284.3 |
| `[2,16,8]` | 183.3 / 209.4 | **222.7 / 258.7** | 237.4 / 284.1 |
| `[8,4,9]` | 129.1 / 139.7 | 143.3 / 154.1 | 197.8 / 220.2 |

(TFLOPS, HiFi2 / LoFi.) T0 pushes 40k words, not 183k, and waits (15.7 cycles a word, its drains 88-115 us: the
unpacker busy); T1 and T2 then run ~590 / ~500 us of a ~600 / ~520 us pipe. **H23 clears its line by 20-24%** at the
deep-`kq` blocks: an address counter that steps a subblock's `B` tiles (by column, `count` slots apart; tt-metal's
matmul unpack steps tiles the same way) would take the ceiling toward ~220 / 256 TFLOPS, bit for bit under either
contract. Like the deep `kq` itself, it reaches a model only with its operands shared (G1).

## Review K1 bounded: a deeper `kq` lifts the kernel's ceiling, the accumulation does not (2026-11-26, card 0)

K2 put the kernel's ceiling in its reload (T0) and its FP32 packs a chunk (T2), both once every `kq` `K` tiles. K1's
packer L1 accumulation would remove the reload and free the second FP32 set for a deeper `kq`; its read-modify-write
costs 2-5x a plain 128-bit write (`WormholeB0/TensixTile/L1.md`, shared by Blackhole). First, what a deeper `kq` buys
with neither change (`docs/plans/kernel-ceiling-and-l2-graph.md` K1 step 1).

**Conditions.** H1 `[2048,2048]@[2048,16384]`, BF16 `A`, BF16 `B` HiFi2 and BFP8 `B` LoFi, the block fixed
(`TT_MATMUL_BLOCK`; operand reuse off), card 0, release, safe image with `profile`, tree `f2045e7`; runs
`1795711797` (`[8,3,9]`), `1795711821` (`[8,4,9]`), `1795711842` (`[4,8,9]`), `1795711864` (`[6,8,6]`), `1795711885`
(`[4,16,4]`), `1795711908` (`[2,16,8]`). Every block fits beside both FP32 sets.

| block | `kq` | default | every gather skipped | the reload skipped too | T0 / T2 cycles a word (gathers skipped) |
|---|--:|--:|--:|--:|---|
| `[8,3,9]` | 3 | 47.3 / 57.7 | 111.1 / 121.7 | 156.9 / 179.0 | 5.5 / 7.7 |
| `[8,4,9]` | 4 | 49.2 / 61.1 | 129.1 / 139.7 | 171.3 / 196.2 | 6.6 / 9.3 |
| `[4,8,9]` | 8 | 35.4 / 50.7 | 156.3 / 176.4 | 181.9 / 209.5 | 10.3 / 14.8 |
| `[6,8,6]` | 8 | 37.3 / 47.5 | 160.2 / 180.8 | 185.9 / 215.9 | 10.3 / 14.8 |
| `[4,16,4]` | 16 | 26.7 / 33.9 | **183.9 / 209.7** | 196.6 / 225.8 | 5.1 / 24.3 |
| `[2,16,8]` | 16 | 21.1 / 31.9 | 183.3 / 209.4 | 198.0 / 227.4 | 5.1 / 24.3 |

(TFLOPS, HiFi2 / LoFi; the defaults are lower than the measured choice's 71 / 98 because a fixed block runs without
`A` pulled.)

- **A deeper `kq` is the kernel's lever, bit for bit, under either contract:** 111 -> 184 TFLOPS at HiFi2 with today's
  reload, past every reload-free figure at `kq` 3-4. The reload and the packs fall to once every 16 `K` tiles.
- **The accumulation's ceiling is small:** at `kq` 16 the reload costs ~7% (183.9 -> 196.6, 209.7 -> 225.8), ~3.7
  cycles a K-tile pair, while a plain FP32 pack is ~10.6 cycles a pair there (~170 cycles a tile, 1/16 a pair). An
  accumulating pack 1.35x a plain one already loses; the L1 page's atomic and non-atomic modes are 5x and 2x a write.
  And its freed set is small at deep `kq` (`[4,16,4]`'s outputs are 66 KB a set): the blocks are limited by `A`'s and
  `B`'s halves, not the outputs. K1 is below its line (failed-approaches), the isolated pack bench not needed to kill
  it; it is the bench that would reopen it.
- **The catch is the reads:** blocks of `mb x nb` <= 16 re-read their operands 2-4x more a pair; with the gathers on
  they run 21-61 TFLOPS. The deep-`kq` kernel needs its operands shared, not re-read: G1's multicast, whose senders
  must first keep up (K0).
- **At `kq` 16 T0 binds again:** ~10.5 words a pair at 4.5-5.1 cycles a word, pushing for the whole pipe at LoFi (T2
  waits, 24 cycles a word). The census's per-`B`-tile base rewrite (wait, add, settle, `WRCFG`, `NOP`, `STALLWAIT`: six
  words a tile) is its likely bulk: H23.

## Review K2: the instruction census; the reload and the packs bind, not the feed (2026-11-26, card 0)

K0 found the block kernel's T0 and T2 pushing ~15 and ~11 words a K-tile pair for ~90% of the pipe at its ceiling
(`docs/plans/kernel-ceiling-and-l2-graph.md` K2). Which words, and whether removing words buys time.

**The census** (host-side, `matmul::tests::block_kernel_census`; words the runner pushes a K-tile pair, a continuing
chunk, by mnemonic): H1 HiFi2 `[8,3,9]` T0 **14.7** (a first chunk 4.9: the reload's `SETDMAREG` 3.8, `WRCFG` 2.9 and
`STALLWAIT`s switch unpacker 0's configuration to `Dst` and back for every subblock, ~9.8 words a pair; the
`UnpackToDst` ~0.3), T1 6.3, T2 **10.4** (5.0 of it `REPLAY`: each tile's 15 `PACR`s a one-instruction loop the replay
buffer repeats a word each). H1 LoFi `[8,4,9]` T0 11.1, T2 7.8; the 512-row `down` T0 10.8, T2 2.7.

**Two experiments** (release, safe image with `profile`, card 0, performance contract; the meter on the variant with
every gather skipped):

| TFLOPS, HiFi2 / LoFi | the ceiling (`1795707431`) | the reload skipped (`1795709731`) | the pack under the `MOP` (`1795709960`) | both (`1795709960`) |
|---|--:|--:|--:|--:|
| H1 | 111.0 / 138.2 | **170.3 / 177.5** | 129.5* / 143.3 | 171.3 / 177.5 |
| `[2048,8192]@[8192,2048]` | 101.3 / 101.3 | 123.7 / 107.7 | **93.1** / 101.9 | 130.1 / 108.8 |
| `gate\|up` at 512 rows | 125.2 / 125.8 | 163.2 / 171.2 | 126.4 / 125.9 | 159.0 / 165.7 |
| `down` at 512 rows | 48.5 / 61.9 | 54.7 / 64.8 | 48.8 / 55.5* | 55.0 / 66.4 |

\* on another block than the ceiling's (H1 HiFi2 `[8,4,9]` against `[8,3,9]`; `down` LoFi `[4,8,7]` against `[4,8,6]`):
the probe measures its block choice each process. With the gathers on, the default moves 0-2% in every column (H1
71.6 / 98.3 with the reload skipped; 70.4 / 97.4 with the `MOP`): it is read-bound.

- **The reload binds the kernel:** skipped, the ceiling is 1.28-1.53x, and T0 pushes 75k words, not 270k, now waiting
  (12.4 cycles a word). It does not show by default because the reads bind there first; it pays once they are cheaper.
- **The feed does not:** under the `MOP` T2 pushes 89k words, not 144k, in the same ~723 us at the reload-free ceiling
  (6.8 -> 11 cycles a word), and where the block held the product was 0 to -8%. T2's time is the packer's: an FP32
  partial of every output tile packed each `K` chunk, ~1 / `kq` packs a pair (H1 HiFi2: ~5.8k tile packs a unit,
  ~170 cycles each). **Killed** (failed-approaches), with fused code for T0 and T2, whose words would be the same
  symptoms; `probe_pack_mop` deleted.

**Verdict (K2):** cut the reload and the packs a pair, not words: K1's packer L1 accumulation removes the reload and
frees the second FP32 set, whose room buys deeper `kq` (fewer packs a pair); H22 (the reload's switch by configuration
bank) would remove most of the reload's words under either contract. Both pay end to end only with cheaper reads (G1).

## Review K0: the GEMM kernel's roles metered; its feed binds (2026-11-26, card 0)

The external review's #2 (`docs/plans/kernel-ceiling-and-l2-graph.md` K0): which of the roles, the reload, the
batches' lockstep retirement and drains binds a prefill product once its operands are free. The meter is new
(`ddcc09e`): each role's run totals (push, drain, words, stream wait, `retire_batch`) in the pipeline detail.

**Conditions.** Tree `7b083e6`, safe image with `profile`, release, card 0, performance contract operands (BF16 `A`;
BF16 `B` at HiFi2, BFP8 `B` at LoFi). `silicon_probe_performance_contract::prefill_products` with
`TT_CONTRACT_PIPELINE=1` (the meter on one product, captured, three replays): default `1795707047`, every gather skipped
(`TT_CONTRACT_PIPELINE_SKIP=all`) `1795707431`, multicast on 10x12 (`TT_OPERAND_REUSE=mcast TT_CONTRACT_GRID=10x12`)
`1795707799`. The probe's own TFLOPS are timed apart from the meter.

**TFLOPS** (HiFi2 / LoFi):

| shape | default | `A`'s gathers skipped | every gather skipped | the reload skipped |
|---|--:|--:|--:|--:|
| H1 `[2048,2048]@[2048,16384]` | 71.1 / 98.0 | 73.7 / 126.1 | 111.0 / 138.2 | 71.4 / 98.2 |
| `[2048,8192]@[8192,2048]` | 65.8 / 84.3 | 97.1 / 98.7 | 101.3 / 101.3 | 66.8 / 86.0 |
| the 512-row chunk's `gate\|up`, `[512,2048]@[2048,16384]` | 71.5 / 83.3 | 83.8 / 110.9 | 125.2 / 125.8 | 71.6 / 84.2 |
| the 512-row chunk's `down`, `[512,8192]@[8192,2048]` (32 / 44 units) | 36.1 / 47.2 | 46.3 / 59.9 | 48.5 / 61.9 | 36.5 / 47.0 |

**The roles with every gather skipped** (the slowest unit; its pipe is its first grant to its last push):

| shape | pipe us | T0 words a K-tile pair | T0 cycles a word | T0 push | T2 cycles a word | T2 push | T1 retire | drains |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| H1 HiFi2 `[8,3,9]` | 1,228 | ~15 | 5.50 | 1,100 us (90%) | 7.72 | 1,134 us | 38 us (3%) | <=16 us |
| H1 LoFi `[8,4,9]` | 951 | ~11 | 5.88 | 855 us (90%) | 8.25 | 881 us | 28 us (3%) | <=12 us |
| `[2048,8192]` HiFi2 `[8,4,6]` | 731 | | 6.41 | 650 us (89%) | 9.41 | 680 us | 29 us (4%) | <=17 us |
| `gate\|up` 512 HiFi2 `[8,4,9]` | 258 | | 6.58 | 239 us (93%) | 9.23 | 246 us | 7 us (3%) | <=4 us |
| `down` 512 HiFi2 `[4,12,8]` | 345 | | 4.96 | 324 us (94%) | 19.64 | 330 us | 11 us (3%) | <=4 us |

- **The kernel is bound by its instruction feed, not its Matrix Unit.** T0's cycles a word are the same at HiFi2 and
  LoFi (5.50 / 5.88 on H1, ~5 on `down`), though LoFi has half the math phases: a stall behind the FPU would grow with
  fidelity. At ~15 words a pair and ~5.5 cycles a word T0 takes ~85 cycles (~63 ns) a K-tile pair, the measured 70.9.
  The runner pushes 2.8 cycles a word in runs of sixteen and ~7.6 one at a time (`role_push_rate`): a loop body
  shorter than sixteen words pushes word by word. T1's fused code runs as long as the pipe (its words are not counted);
  T2 pushes ~11 words a pair at 7.7-9.4 cycles a word, as long again. Both T0 and T2 must be cut: either alone moves
  the bound to the other.
- **The batches' lockstep retirement is 2-4% of the pipe** (T1's spin, the longest), the coprocessor drains ~1%, and
  skipping the reload gains 0-2% with the gathers on: H21 (retire a job) is under its 3% line and not built; the
  reload's removal (H19) buys words on T0, not time of its own.
- **With the gathers on** the pipe is the reads': T0 waits 24-27% of it for its data on H1 (`starve`), and `A`'s
  gathers alone cost LoFi 98.0 against 126.1. A faster kernel raises the ceiling the reads then meet.
- **LoFi multicast loses because the kernel outruns the senders** (multicast 76.0 / 91.6 against 71.1 / 98.0; LoFi
  `[7,4,11]`, HiFi2 `[7,4,9]`): the mean reader's B waits 987 of its 1,546 us on credits (strips not yet sent), T0
  starves 506 us; the senders gather 377-472 us and their NC waits 553-765 us on its own B before each multicast. At
  HiFi2 the slower kernel hides that supply, so multicast wins there. A faster kernel (K2) will meet the same supply at
  HiFi2: without any sender's reads multicast reaches 84.2 / 99.4, without `A`'s traffic 93.6 / 109.3.

**Verdict (K0):** K2 (the instruction feed) goes first, for T0 and T2 together; its first step is a census of the
block kernels' words a pair by class (host-side, no card), to find what MOP/`REPLAY` or fused code can remove. K1
(packer L1 accumulation) follows: it removes T0's reload words and frees L1 for deeper `kq`, which amortises the per-
output words. K3 is under its 3% line. G1 must first fix the senders' supply (gather and send-ahead), or a faster
kernel turns HiFi2 multicast into a loss as well.

## Review D0: batch-1 decode at BFP8, what binds now (2026-11-26, card 0)

The external review's #3 (`docs/plans/kernel-ceiling-and-l2-graph.md` D0): batch-1 decode reads its weights at
~245-262 GB/s, ~50% of GDDR, so its products are "request-starved". The quoted figure was the F32 era's
(2026-10-19); the bound named for the products ("reads in flight", 2026-11-02) was metered under BF16 weights, never
under BFP8.

**Conditions.** Run `1795706103`, tree `ddcc09e` (the K0 meter in the `profile` image), safe image, release, card
0. The 1.7B under the performance contract (BFP8 weights, BF16 activations into the products, BF16 KV cache),
`traced_generation_stream_ceiling` with `TT_GEN_PROMPTS=32`, `--profile`, `TT_PROFILE_DETAIL=pipeline`: the decode
trace Step(64), 352 replays, every op covered. The pipeline detail's stamping slows the host-timed step (113 ms), not
the on-card spans.

**The step on the card: 7.66 ms a replay** (the covered ops' spans 7.82 ms):

| part | ops | us | MB moved | GB/s | us at 512 GB/s | us over it |
|---|--:|--:|--:|--:|--:|--:|
| products | 121 | 5,086 | 2,044 | **402** | 3,992 | 1,094 |
| everything else | 152 | 2,729 | 26 | 9 | 50 | **2,678** |
| all | 273 | 7,815 | 2,070 | 265 | 4,043 | 3,772 |

- **The products are not request-starved at ~50%:** 402 GB/s in their own spans, 981 of the weights' 2,033 MB read
  ahead of their product during other ops (RMSNorm, the residual adds, `silu * up` and RoPE read ahead at 145-380 GB/s
  in their spans). The ~50% is the whole step's average: 265 GB/s, the small ops' time in the denominator.
- **They are bound by their reads:** T0 starves 63-75% of a product's pipe; T1 pushes at 132 cycles a word and T2 at
  155 (backpressure behind the data, not their feed; the K0 roles table); `cargo xtask pipeline-report` puts every
  class's slowest unit within **0.044 ms a step** of its ideal deal (whole columns). The slowest unit is 1.18-1.53x the
  mean, as before.
- **What is left is the small ops:** 152 ops move 26 MB in 2.73 ms, barriers 1.67 ms of the step. By label (us a
  step): RMSNorm 911 (49 ops), RoPE + cast + the cache's scatters 814 (24), the fused attention 658 (24, 20 GB/s: its
  kernel at 32 positions), the residual adds 426 (48), `silu * up` 325 (24).

**Verdict (D0):** batch-1 decode's gap to 90-95% of GDDR is not in the products' reads: they run at ~80% of the card
inside their spans with nothing left to the deal. It is the ~2.7 ms of small ops' fixed cost and their barriers, which
is D3 (the per-op floor) and fusion's (G2, `kernel-fusion.md`). Product-read schedule work at batch 1 stays closed
(failed-approaches' decode rows); a hypothesis for the small ops must remove ops or their barriers, not bytes.

## Inkling 2 Mini on card 1: traced, a dense MoE, and where its step goes (2026-11-25, card 1)

The Inkling 2 Mini lane ([inkling-2-mini.md](../plans/inkling-2-mini.md)): a 24-layer looped
mixture-of-experts decoder (48 layer visits a token, 128 experts, top 8), on card 1 with every expert
computed and the unrouted ones weighted zero (no device-selected expert reads yet). Release, card 1
(p150a), every tile, traced (`TracedGenerator`, steps attending to 64 positions, chunks of 8), capture
reuse on.

**Contract and quality.** The performance contract with **BFP4 experts** (dense, in chunks of 32 of
one shape), BFP8 projections and message gates, the checkpoint's BF16 embedding table and head, a
BF16 KV cache, an F32 router. Teacher-forced over HuggingFace's prompt set (128 positions,
`step278_inkling`, run `1795647097`): top-1 **92.19%**, top-5 99.22% against HuggingFace; PCC
**0.999717** (least 0.986) against burn-flex computing the same stored values (the experts rounded to
BFP4, the projections to BFP8): the card computes its model. The format costs the rest: burn-flex
with BFP4-rounded experts gives 91.41% / 99.22% and PCC 0.947 against F32; burn-flex F32 gives 100% /
100%. BFP8 experts do not fit one card dense (below).

**Decode, batch 1: 312.1 ms a step** host-timed, greedy on the card, a token read back a step
(median of 31, 311.99-312.28; `1795647097`); 325.5 ms on the card in the profile mode (median of 394
replays, `1795650717`, 6,545 of the step's 6,647 ops stamped, 323.7 ms of their spans). Loading and
storing 270 s, the traces' build 217 s; 17.2 GB of GDDR free after loading, 8.6 GB after the
traces.

| Op class (the step, on the card) | Ops | ms | % |
|---|--:|--:|--:|
| MoE: expert weight products (30.5 GB of BFP4 a step, 374 GB/s) | 385 | 81.6 | 25.2 |
| MoE: activation chains (softcap SwiGLU over `[1, 36864]` a chunk: whole 32-row tiles for one row) | 192 | 74.2 | 22.9 |
| MoE: router top-k (a sort of 128, the mask) | 192 | 20.3 | 6.3 |
| MoE: routing-weight scaling | 191 | 10.9 | 3.4 |
| MoE: router logits (F32 products, an SFPU sum) | 48 | 2.7 | 0.8 |
| attention: scores, position bias, sink softmax, clips, KV writes | 569 | 21.6 | 6.7 |
| attention residual mixes | 120 | 9.2 | 2.9 |
| norms | 596 | 9.2 | 2.8 |
| short convolutions | 169 | 7.5 | 2.3 |
| message gates | 96 | 4.7 | 1.4 |
| other products (projections, mixes) | 1,408 | 25.6 | 7.9 |
| other elementwise and layout ops | 2,576 | 45.0 | 13.9 |
| head and lookup (the lookup 7.3 ms: it widens the whole BF16 table a step) | 3 | 11.3 | 3.5 |
| **step** | **6,545** | **323.7** | |

Classes are by each fused op's label (a fused op is counted where its first-named work is), the
products by the GDDR they read; the method is in `tt-tests/tests/step278_inkling.rs::decode_timed`
and the profile's `ops.tsv`.

**What the next steps are worth, by these numbers:**

- **The sparse MoE** (device-selected expert reads,
  [proposal](../proposals/moe-device-selected-expert-reads.md)): the products read 8 of 128 experts
  (1.9 GB, ~5 ms at the measured rate), the activation chains and the scaling run 1/16 of the width:
  **~156 ms** of the 324 (from 166.7 to ~10.4), a step of ~168 ms. Without it, laying a chunk's
  `[1, 36864]` activations as `[32, 1152]` before its elementwise ops (the chains now compute 32
  rows of a tile for one) bounds ~70 ms of the activation chains alone, with no new kernel.
- **The fused decode attention** (relative bias, sink and gate in `tt_kernels::attention`): the
  attention's composed core is 21.6 ms (569 ops); with its share of the layout ops at most ~20-35 ms,
  6-11% of today's step, 12-20% of one with the sparse MoE.
- **What neither touches:** ~5,600 small ops at ~22 us each (norms, mixes, convolutions, gates,
  projections, layout), ~125 ms: the step's floor after both is op count, as Qwen3.5's (`docs/plans/
  roadmap.md`), not GDDR. The model's bandwidth floor with routed experts is ~7 ms (BFP4 experts, BFP8
  rest, at 460 GB/s).

**What did not fit, and why** (each recorded in [inkling-2-mini.md](../plans/inkling-2-mini.md)):

- One product over a layer's 128 experts: two layers filled a unit's program cache (244 of 246 KB);
  chunks of 32 of one shape share their programs (the whole model's traces fit).
- BFP8 experts dense: 24 layers' BFP8 experts leave ~611 MB a channel and the two BF16 tables need
  ~232 MB a channel each, in runs the stored experts leave shorter; loaded the other way (tables
  first, experts staged in chunks of 8, 10.6 MB a channel), the channels fragment to runs of 5.5 MB
  (2026-11-26). Today every stored matrix passes through the card as F32 first. What fits: the
  experts first, then the tables in 64 pieces (~3.6 MB a channel each), run eagerly (the traces'
  8.6 GB do not fit): **BFP8 experts on card 1, top-1 99.22%, top-5 100%** against HuggingFace, PCC
  0.999243 (least 0.978) against its emulated values (`1795656360`, 2026-11-26; ~7.3 s a position
  eagerly).
- The step's capture without reuse: every visit's intermediates held (a one-row activation is whole
  32-row tiles, the MoE's ~4.7 MB each) filled GDDR by its 301st op.

## W3: attention's read rate metered; the mask read once a unit (2026-11-24, card 0)

The batched-decode plan's box after A2 (`docs/plans/batched-decode.md`, P1, "attention's read rate"; results in
its Results, "P1: attention's read rate"). A2 left the batched decode attention at batch 32's Step(512) as its reads,
said to move 134 MB a layer at ~294 GB/s with the slowest unit's reads 1.44x the mean's. The decision rules were
written before any run.

**The meter.** `silicon_probe_attention_rows::attention_rows_read_ahead_bound`, extended:
- each variant's bytes as its capture's records count them (`Session::set_count_trace_bytes`, `OpBytes`): the
  gathers' `B` (keys and values in their slots) apart from the rest (the mask's runs, the query rows);
- two more variants without the mask's reads (`attention::probe_skip_mask`, timing only), and the mask's bound;
- B's cap swept by process (`TT_IN_FLIGHT_CAP`), `TT_ATTENTION_ITEMS` to pick the item counts;
- in the pipeline detail (`TT_ATTENTION_PIPELINE=1`, a `--profile` build) every unit's issue time set against its
  grid position and its read bytes by channel (`tt_tests::pipeline_meter::ranked_units`); the profile mode's
  `skew.tsv` gains a unit's span reads by channel (`ch0_mb`..`ch7_mb`, `OpBytes::span_channels`).

Tree `d3d0674` + the meter, release, card 0, the performance contract's operands, a capture's arena.

**The bytes** (batch 32, Step(512), a layer): **178.6 MB**, not 134: 138.4 MB of keys and values in 2,112-byte slots
and **39.9 MB of the mask**, which every job read again (a `READ_RUN` of 16 FP32 tiles, 66.6 KB a job, 512 jobs at
`G` = 2), and 0.3 MB of query rows. The whole op moves them at ~372 GB/s, the reads alone at ~391.

**The sweep** (us a layer, batch 32; runs `1795537393` cap 8, `1795537400` cap 2, `1795537408` cap 3,
`1795537415` cap 4; `1795537354` cap 8 at batches 32 and 8):

| Step(512) | cap 8 | cap 4 | cap 3 | cap 2 |
|---|--:|--:|--:|--:|
| whole op | 480.6 | 480.5 | 482.4 | 495.2 |
| reads alone | 457.0 | 434.1 | 425.8 | 415.8 |
| whole op, no mask | 431.0 | 437.9 | 443.9 | 455.8 |
| reads alone, no mask | 373.2 | 346.9 | 337.2 | 327.8 |

At Step(256) the whole op is 249.9 / 253.7 / 257.0 / 265.4 at caps 8 / 4 / 3 / 2, and the mask's bound 8.2 us.
- **The cap evens the readers but does not speed the op:** the reads alone reach 430 GB/s at cap 2, but in the
  whole op a unit's reads alternate with its kernels while other units read, and a lower cap only slows a unit's own
  reads. R1a (attention's gathers as streams) was not built, as fixed beforehand.
- **The mask's bound** is 49.6 / 54.9 us a layer at Step(512) (two processes), over the 36 us rule: R1b built.

**Which units are slow, and why** (`1795537457`, cap 8, Step(512), 1,024 items):
- **reads alone: by grid row, nothing else.** Mean issue by translated row y = 2..11: 408, 404, 380, 343, 308, 266,
  228, 213, 197, 194 us; by column 286-301; by the channel a unit reads most 284-299. The 1.47x spread is the
  unfair service by position among the readers (operating notes, 2026-10-22), not the channels a head lies on;
- **whole op: 1.16x, by the deal.** The slowest units are those with 9 heads (kernel 258 us against 231 for 8);
  rows move it little (165-184 us of issue). Without the mask 1.08x and flat by row, column and channel.

**R1b, the mask read once a unit.** The mask's slot first in the job's arena (`attention::plan_slots`), where it does
not move with a job's heads, and read only by each unit's first job (`attention::job_units`, which the session's
round robin now shares). The same bytes in the same slot: bit for bit. The probe (`1795537853`):

| us a layer, cap 8 | before | R1b | change |
|---|--:|--:|--:|
| batch 32, Step(512) | 480.6 | **437.2** | -43.4 (-9.0%) |
| batch 32, Step(256) | 249.9 | 243.8 | -6.1 |
| batch 8, Step(512) | 157.6 | 150.9 | -6.7 |
| batch 8, Step(256) | 85.7 | 86.5 | +0.8 |

The bytes at Step(512) 178.6 -> 146.7 MB. The A2 bound reopens a little (whole less reads alone, 45.5 us a layer at
Step(512)), still under the 3% rule.

**Gates** (card 0): `step209_attention_rows` 7 of 7 (`1795537760`), with the new
`a_unit_s_later_jobs_reuse_its_mask` (ttsim and silicon; watched failing with the mask's slot after the keys, 1,152
of 1,280 outputs; its control, the mask unread, 704 / 1,280 differ); `step273_bf16_kv_cache` 4 of 4
(`1795537769`); `step277_batched_decode` 4 of 4 (`1795537775`); `step12_mnist` 8 of 8. On the final tree:
`step209_attention_rows` 7 of 7 (`1795660018`, and ttsim), `step269_performance_contract` 2 of 2 and
`step277_batched_decode` 4 of 4 (`1795660045`).

**In the model** (`traced_batched_generation`, SmolLM2-1.7B, performance contract, BF16 cache, card 0; decode step
median, ms):

| batch 32 | 32-token prompts | 128 | 256 |
|---|--:|--:|--:|
| before (`1795502484`, `1795505252`) | 18.97 / 18.96 | 23.24 / 23.28 | 28.96 / 28.96 |
| **R1b** (`1795538581`, `1795541578`) | **18.95 / 18.98** | **23.15 / 23.15** | **28.49 / 28.45** |
| change | 0.0% | -0.5% | **-1.7%** (-0.49 ms) |

**Below the 3% line, and why the probe overstated it.** The probe predicted -1.04 ms (43.4 us a layer). Profiled in
the model (`--profile`, the same binary, the old every-job read restored by a temporary switch, since deleted):

| batch 32, Step(512), a layer | R1b (`1795544423`) | the mask every job (`1795548659`) |
|---|--:|--:|
| attention, us | **505.1** | 518.1 |
| GDDR reads, the records' count, MB | 138.67 | 138.67 |
| GDDR reads, the card's count, MB | 139.40 | 139.50 |
| a replay, ms | 28.50 | 28.82 |

In the model's capture the mask is not read from GDDR: the records count no mask bytes, and reading it every job
adds 0.09 MB a layer on the card. The probe's mask was a GDDR tensor, 40 MB a layer. So R1b saves 13 us a layer in
the model (0.31 ms a replay, profiled; -0.47 / -0.51 ms in the two benches), from repeated reads that never reached
GDDR. Where the model's mask lives (likely the residency plan's L1) was not separated. **Kept by the owner as an
exception** (2026-11-25): bit for bit, no knob, -1.7% at batch 32's 256-token prompts.

**Batches 8, 16 and 1.** For the A runs the old behaviour was restored in the same binary by temporary switches
(the mask's slot after the keys, read every job), since deleted.

| decode step, ms | old (`1795652386`) | R1b (`1795630858`, `1795656167`) |
|---|--:|--:|
| batch 8, 32-token prompts | 15.70 | 15.69 / 15.45 |
| batch 8, 128 | 17.12 | 17.06 / 17.03 |
| batch 8, 256 | 20.02 | **19.72 / 19.70** |
| batch 16, 32-token prompts | 17.06 | 17.36 / 16.64 |
| batch 16, 128 | 19.32 | 19.39 / 19.31 |
| batch 16, 256 | 23.06 | **22.66 / 22.61** |

- **The 32-token rows are not a change:** 64 steps from 32 tokens are half Step(64), half Step(128), and the median
  falls between the two (p10 15.34-15.35 / 16.59-16.61, p90 15.92-15.94 / 17.40-17.54 in all three runs). Read
  them by p10 and p90, not the median.
- **Batch 1**, ABBA (A the old slot order): 7.958 / 7.832 / 7.861 / 7.849 ms at 32-token prompts, 8.245 / 8.230 /
  8.234 / 8.211 at 128, 8.730 / 8.704 / 8.725 / 8.736 at 256 (`1795634623`, `1795636339`, `1795637890`,
  `1795639442`): within 0.5%. At `G` = 1 a unit's only job reads the mask, as before.

**The bench's capture retry, fixed.** The first R1b bench (`1795537901`) died in the build: a decode step's capture
was refused for scattered programs at its argmax (`TtError::ProgramsScattered`), and its retry, in a cleared cache,
failed at its first in-place cache write with "an earlier device op failed": the refused capture's argmax failure
stayed the attachment's (`Ids::failed`). `TracedInference::capture_pass_packed` now forgets the failures recorded
inside the capture it retries, and no earlier one (`Ids::forget_failures_since`, unit test
`a_refused_capture_s_failures_are_forgotten_and_no_earlier_one`). Seen working: the every-job profile's build
(`1795548659`) met the same refusal at its argmax, captured again and passed.

## W3: A2 bounded, the next job's reads ahead: killed before building (2026-11-24, card 0)

The batched-decode plan's box A2 (`docs/plans/batched-decode.md`, Results, "P1: A2 bounded"): at batch 32 a unit of
the fused decode attention reads job `j + 1` only after job `j`'s kernels are packed (each block's gather waits for
every earlier batch packed, `Release::Packed`, depth 1). Before any design, how much could reading ahead save?

**The probe.** `silicon_probe_attention_rows::attention_rows_read_ahead_bound`: the 1.7B's batch-32 operands
(`Batch32`, as `attention_rows_batched`), 1,024 and 256 items, `l` = 256 and 512, traced (`op_us`), each variant
in turn:
- the whole op (its replay checked bit for bit against the eager run, on the rows its items write);
- reads and writes beside one small kernel (`attention::probe_stages(1 << 2)`, the maximum; `qk` may now be left
  out, the reads going with the first kernel kept);
- kernels and writes with no reads (`attention::probe_skip_gathers`, new; timing only);
- the regions, batches and slot-reuse waits of each variant's eager run (`DataflowStats`).

`TT_ATTENTION_ARENA=capture` plans the traced ops under a 96 KiB residency region (`Session::set_l1_region`), so
`G` is a model capture's (2 at `l` = 512, 4 at 256). `TT_ATTENTION_PIPELINE=1` in a `--profile` build meters each
variant in the pipeline detail; the meter the performance-contract probe printed is now shared
(`tt_tests::pipeline_meter`).

Tree `b642b83` + the probe, release, card 0, the performance contract's operands (BF16 keys and values, HiFi4):

| us a layer (eager `1795536139` / capture `1795536146`) | whole | reads alone | kernels alone | bound |
|---|--:|--:|--:|--:|
| batch 32, `l` 512, eager | 488.5 | 455.9 | 290.1 | 32.6 |
| batch 32, `l` 512, capture | 482.5 | 456.1 | 288.9 | **26.4** |
| batch 32, `l` 256, eager | 243.8 | 223.6 | 146.4 | 20.2 |
| batch 32, `l` 256, capture | 249.1 | 227.6 | 155.9 | **21.5** |
| batch 8, `l` 512, eager | 156.7 | 136.5 | 99.5 | 20.2 |
| batch 8, `l` 512, capture | 157.0 | 135.3 | 98.6 | **21.8** |
| batch 8, `l` 256, eager | 85.8 | 59.9 | 53.4 | 25.9 |
| batch 8, `l` 256, capture | 85.6 | 59.1 | 53.9 | **26.5** |

- **The bound against the steps** (x 24 layers): batch 32 at 256-token prompts (Step(512)) 0.63 ms of 28.96 (2.2%),
  at 128 (Step(256)) 0.52 of 23.26 (2.2%); batch 8 0.52 of 20.02 (2.6%) and 0.64 of 17.04 (3.7%).
- **The kill fired** (fixed before the run, the plan's A2 box): at batch 32's Step(512) the reads alone are within 36
  us of the whole op. Not built; the design would also have cut `G` (1 against 2 at `l` = 512 with two input sets).
- **Every variant runs one region a unit** (120 regions), so no job waits for the previous job's writes either: the
  exploration's reading that a job's large gather starts a new region did not hold.

**The pipeline detail** (`1795536198`, the capture's arena, `l` = 512, us):

| 1,024 items | batches | work | issue | starve | kernel | out_wait |
|---|--:|--:|--:|--:|--:|--:|
| whole op, mean unit | 35 | 461 | 173 | 197 | 245 | 20 |
| whole op, slowest unit | 35 | 508 | 207 | 232 | 258 | 20 |
| reads alone, mean unit | 5 | 338 | 294 | 310 | 15 | 11 |
| reads alone, slowest unit | 5 | 475 | **422** | 446 | 15 | 11 |
| kernels alone, mean unit | 35 | 293 | 2 | 22 | 252 | 20 |

- In the whole op a unit's reads (173 us issuing) and its kernels (245) alternate, T0 starved while B reads. But the
  card's reads are not idle meanwhile: other units read while one computes, and the reads alone, every unit at once,
  take 456 us, the whole op's time less 26.
- **The reads' rate is the bound:** 134 MB of keys and values a layer at ~294 GB/s, against the ~470 GB/s the products
  stream; and the units are uneven, the slowest issuing for 422 us against the mean's 294 (1.44x).
- Each head's keys and values lie on two of the eight channels: the cache is `[B max_len, 2,048]` interleaved by
  tile, tile `(i, j)` on channel `j % 8` (64 tile columns). Whether that, or the units' NoC distance, makes the slow
  units is not measured; it is the roadmap's next attention box.

## W3: batched decode attention, several heads a job (2026-11-24, card 0)

The batched-decode plan's P1 box "the attention kernel itself" (`docs/plans/batched-decode.md`, Results). At batch 32
the fused decode attention (`attention::attention_rows`) runs 1,024 items, one (sequence, kv head) each, on 120 units.
Each item is a job of seven blocks (`qk`, scale and mask, max, `SUB_EXP`, sum, `DIV`, `pv`), each block a gather, a
kernel and a scatter.

**The meter first (A0).** `silicon_probe_attention_rows::attention_rows_batched`: the 1.7B's shape (32 sequences x 32
heads, `d` = 64, BF16 keys and values, `Placement` as burn-tt builds it), eager, the 896 KiB arena. Run
`1795472834` (one head a job):

| one head a job, us | `l` 64 | 128 | 512 |
|---|--:|--:|--:|
| whole op (1,024 items) | 178.4 | 224.6 | 555.9 |
| reads, `qk` and writes only | 139.3 | 192.9 | 502.6 |
| each other block left out, its own time | 15.6-23.2 | 13.7-24.7 | 10.9-23.1 |
| 1 / 4 / 8.53 items a unit | 22.1 / 81.4 / 177.8 | 28.1 / 99.2 / 223.4 | 57.2 / 244.4 / 552.2 |

- **At short context each block's time is per item, not per byte:** an item past the first costs ~20 us at `l` = 64.
  A block left out saves 2-2.7 us an item, about the 3.5 us a block the 2026-10-19 probe measured.
- **At `l` = 512 it is the reads:** reads, `qk` and writes are 503 of 556 us.
- Predicted for several heads a job: 60-90 us at `l` = 64 (seven blocks a unit's job, not 7 x 9).

**The change (A1).** A job is `G` heads (`attention::items_per_job`): `ceil(items / units)`, capped by what the data
arena holds, a list's entries and each kernel's plan. Every kernel runs over all `G` heads' tiles, each head in its own
slots:
- `qk` and `pv` take output tiles over the heads;
- scale and mask, `SUB_EXP` and `DIV` run over `G nt` tiles;
- the maximum's and the sum's `B` steps a slot a head (`sfpu::kernel::Layout::b_per`);
- the mask's run of `nt` is read once a job and cycled for each head.

Each head's tiles go through the same programs in the same order, so every bit is kept (ADR 0005). `G` is 1 wherever
`items <= units`, so batch 1's trace is unchanged. At `d` = 64 BF16 the arena holds `G` = 15 / 9 / 5 / 2 heads at `l` =
64 / 128 / 256 / 512, and 13 / 8 / 4 / 2 inside a model's capture (800 KiB, under the residency region).

**The deal.** `G` heads a job at first gave `ceil(1,024 / G)` jobs dealt round robin (`tensor::runs`): at Step(256)'s
`G` = 4 in a capture, 256 jobs on 120 units put three jobs (12 heads) on 16 units, against 9 heads a unit evenly. The
128-token prompts' decode, all on Step(256), slowed 24.84 -> 25.78 ms (`1795475146`); the profile showed
Step(256)'s attention at 406.5 us a layer against 370.1 with one head a job (`1795478305` against `1795482373`).

The second deal gave every unit the same number of jobs, `rounds = ceil(heads / (units G))` (`1795486599`,
`1795489337`, the batch-32 runs below). Equal jobs are not equal heads: at batch 8 (256 heads, Step(512)'s `G` = 2),
8 units ran 4 heads where 3 would do, and 256-token prompts slowed 19.63 -> 20.91 ms (`1795463246` against
`1795493360`). The probe at 256 items and `l` = 512 reproduced it, 196 against 160 us with one head a job. At batch
32, Step(512)'s `G` = 2 put 10 heads on 32 units where 9 would do.

**The deal kept** (`attention::deal`, unit-tested in `deal_tests`):
- every unit gets `ceil(heads / units)` heads or one fewer, and the same number of jobs (`rounds`, as above);
- the units that get the extra head are spread over the grid (`(u + 1) r / units > u r / units`), not the first `r`;
- a unit's share is cut into `rounds` runs (`tensor::runs`), and each unit's run sizes are rotated by `u % rounds`, so
  a round's large jobs fall on different units;
- jobs are numbered round by round with consecutive heads, so the session's round robin (job `j` to unit
  `j % spread`) lands each where it was dealt;
- at one head a job it is the plain order, so batch 1's trace is unchanged.

The variants measured on the way (the probe, 1,024 items whole op / 256 items, us; runs `1795497280`-`1795498421`,
the table's first row re-run between variants as the control):

| deal | `l` 64 | 128 | 256 | 512 |
|---|--:|--:|--:|--:|
| equal jobs a unit, the first runs larger | 106 / 43 | 148 / 57 | 263 / 86 | 470-480 / 197 |
| fewest jobs, the extra heads on the first units | 101 / 33 | 146 / 47 | 256 / 77 | 505-513 / 162 |
| fewest jobs, the extra heads spread | | | | 500 |
| equal jobs, the extra heads spread | | | 243 | 491-501 |
| **equal jobs, spread, sizes rotated (kept)** | **105.8 / 42.4** | **149.9 / 55.8** | **242.0 / 84.8** | **484.2 / 157.1** |

None wins everywhere. Which units hold the larger jobs moves the result by ~5% in opposite directions at short and
long context, and that is not explained. The kept deal was the best net estimate over batch 32's buckets (Step(64)
and Step(128) for 32-token prompts, Step(256) for 128, Step(512) for 256). Measuring candidate deals in the capture,
as `Session::measure_thin` does for products, would settle it (a follow-up). The probe's eager arena holds more heads
a job than a capture at `l` <= 256 (15 / 9 / 5 against 13 / 8 / 4), so its `G` is not the model's there.

**The probe after the change** (A1 against one head a job in the same build; `probe_heads_a_job(1)` caps `G` at 1 in
the probe; one head a job `1795478228` / `1795478215`, the kept deal `1795498421`):

| us | `l` 64 | 128 | 256 | 512 |
|---|--:|--:|--:|--:|
| one head a job | 179.3 | 225.8 | 323.6 | 552.4 |
| A1, round robin | 105.2 | 148.5 | 263.9 | 519.5 |
| **A1, the kept deal** | **105.8** | **149.9** | **242.0** | **484.2** |
| reads, `qk` and writes only (kept deal) | 67.9 | 115.4 | 225.4 | 456.7 |

The prediction at `l` = 64 is missed at its low end (105 against 60-90 us): reads, `qk` and writes alone are 68 us.

**The model.** `TT_GEN_MODEL=smollm2-1.7b-instruct TT_GEN_BATCH=32 cargo xtask bench --device 0 --timeout-secs 5400
--filter silicon_bench_models::traced_batched_generation`, twice for each deal (the second deal `1795486599`,
`1795489337`; the kept deal `1795502484`, `1795505252`), and once at `TT_GEN_BATCH=8,16` (`1795498691`):
- tree `3a1d004` + this change, release, card 0;
- the performance contract (BFP8 weights, BF16 activations into the products, a BF16 cache, HiFi4), 512-position
  cache, 64 new tokens;
- host-timed medians of 9 after 2 warm-ups;
- each sequence bit for bit its batch-1 run.

| batch 32, decode step | before (`1795460420`) | A1, round robin (`1795475146`) | A1, the second deal | **A1, the kept deal** | change |
|---|--:|--:|--:|--:|--:|
| 32-token prompts | 20.91 ms | 18.99 | 18.96 / 18.96 | **18.97 / 18.96** | -9.3% |
| 128 | 24.84 | 25.78 | 23.26 / 23.32 | **23.24 / 23.28** | -6.4% |
| 256 | 34.02 | 30.78 | 29.46 / 29.48 | **28.96 / 28.96** | -14.9% |

- **Throughput:** decode 1,687 / 1,376 / 1,105 tokens/s at 32 / 128 / 256-token prompts (52.7 / 43.0 / 34.5 a
  user); end to end 1,375 -> **1,498**, 1,037 -> 1,090 and 565 -> 619 tokens/s.
- **Against tt-metal's 24.82 ms:** 1.31x ahead at 32-token prompts, 1.07x at 128, 0.86x at 256 (0.73x before).
- **Kept:** the rule was 3% (0.63 ms) or more at batch 32, and every prompt length gained at least 1.5 ms. The kept
  deal against the second: -0.51 ms at 256-token prompts, the rest within 0.05 ms (the probe's estimate was -0.5,
  -0.3 and +0.1).

| decode step, ms | before (`1795463246`) | the second deal (`1795493360`) | **the kept deal** (`1795498691`) | change |
|---|--:|--:|--:|--:|
| batch 8, 32-token prompts | 15.91 | 15.40 | **15.44** | -3.0% |
| batch 8, 128 | 17.25 | 17.04 | **17.04** | -1.2% |
| batch 8, 256 | 19.63 | 20.91 | **20.02** | +2.0% |
| batch 16, 32-token prompts | 17.53 | 16.70 | **16.70** | -4.8% |
| batch 16, 128 | 19.68 | 19.65 | **19.33** | -1.8% |
| batch 16, 256 | 23.54 | 23.42 | **23.06** | -2.0% |

- End to end, batch 8: 484 -> 498, 433 -> 438 and 353 -> 347 tokens/s; batch 16: 856 -> 895, 718 -> 729 and
  528 -> 534.
- **Batch 8 at 256-token prompts is A1's, not drift:** the same build with `G` capped at 1 (a temporary switch,
  deleted), ABBA, `TT_GEN_BATCH=8 TT_GEN_PROMPTS=256`: one head a job 19.60 / 19.63 ms (`1795508181`,
  `1795512676`), the kept deal 20.02 / 20.01 (`1795509688`, `1795511183`), +0.40 ms (+2.0%). The eager probe at
  that shape (256 items, `l` = 512, `G` = 2 in both) says the opposite, 157.1 against 160.4 us (`1795498421`): a
  head's 16 us a layer lost in the capture that the probe does not see. Only 16 of 120 units have a third head
  there, so `G` = 2 saves one job on those 16 and moves the rest; whether the loss is `G` or where the deal puts the
  heads is not separated. Both are what the deal measured in the capture would choose (the plan's box).
- **Batch 1:** 7.840 / 8.268 / 8.739 ms at 32 / 128 / 256-token prompts through the batched path, 7.854 / 8.225 /
  8.739 alone (`1795492970`; `1795492549`: 7.848 / 8.278 / 8.723). Unchanged, as it must be: 32 heads on 120 units
  is `G` = 1 in the plain order, the trace byte for byte the one before.
- **Gates:** `step209_attention_rows` (ttsim and card 0), with new grouped cases on one unit and on three (a ragged
  deal), multi-head and grouped, F32 and NaN-laden masked positions, each bit for bit the composition. Watched failing
  on ttsim: the maximum's and the sum's `B` held at the job's first head (1,152 of 1,280 outputs differ); two heads
  reading each other's keys (256). The deal's unit tests (`attention::deal_tests`): each head dealt once, no unit
  over `ceil(heads / units)`, every unit the same number of jobs of neighbouring heads, the plain order at one head a
  job. Card 0, with the kept deal: `step209`, `step277_batched_decode`, `step273_bf16_kv_cache`,
  `step219_residency_decode`, `step12_mnist`, all pass.
- **Where the time is now** (the eager probe at the kept deal): at `l` = 512, which 256-token prompts replay, reads,
  `qk` and writes are 457 of 484 us. A unit still reads its next job only after its previous `pv` is packed. That
  overlap is A2 (the plan's next box), bounded first.

**A capture refused for programs scattered between other traces' programs.** The first A1 batch-32 build failed
(`1795474286`). The capture of `Chunk { c: 64, len: 64 }`, beside the four step traces, was refused a 13 KB list for
the argmax gather. Its own programs held 150 KB of the unit's 240 KB, and the 95 KB free lay in runs of at most 11 KB,
scattered between programs the other traces hold. Attention is not the cause: the 2026-11-23 build with an 8,192-row cap
(`1795456764`) was refused in the same form, a list too long for the largest free run, before A1 existed. Measured block candidates were skipped for the same reason (`1795474286`,
`1795486599`).

A capture refused this way now fails as `TraceError::ProgramsScattered` when its programs would fit once other traces'
programs are evicted. burn-tt then clears every unit's cache of everything but the capture's own programs
(`Session::clear_unprotected_programs`, `ProgramCache::clear_unprotected`) and captures again. The traces kept put
their programs back when replayed (`ProgramCache::restore`).

The gate is `program_cache::a_capture_scattered_between_held_programs_fits_once_taken_again_in_a_cleared_cache`,
with the error's mapping in burn-tt's error tests. The bench's later builds did not hit the refusal, so the retry has
not yet run on the card. Whether 32 x 256-row chunks (refused on 2026-11-23 at 8,192 rows) capture with it is
untested.

## W3: several prompts in one prefill chunk (2026-11-23, card 0)

The batched-decode plan's box "several prompts in one chunk" (`docs/plans/batched-decode.md`, Results). A batched chunk
is `tokens [B, c]` at one start. The products run on `B c` rows. Attention is an item a (sequence, kv head) over each
sequence's own block of the batch's cache. The cache write scatters each sequence's rows into its block in place.
Each sequence keeps its batch-1 chunk schedule, so it is bit for bit its batch-1 prefill.

**Conditions.** `TT_GEN_MODEL=smollm2-1.7b-instruct TT_GEN_BATCH=32 cargo xtask bench --device 0 --timeout-secs 7000
--filter silicon_bench_models::traced_batched_generation`:
- run `1795460420`, tree `2d657ac` + this change, release, card 0, every tile;
- the performance contract, 512-position cache, 64 new tokens;
- the prefill timed both ways in one process, host-timed medians of 9 after 2 warm-ups. One at a time is
  `TracedBatch::prefill_each`; together is `prefill_tokens`, which reads back only the `B` ids;
- every pass's first tokens equal across the two ways, and each sequence's tokens and logits bit for bit its batch-1
  run.

| batch 32 | prefill, one at a time | prefill, together | end to end | decode step |
|---|--:|--:|--:|--:|
| 32-token prompts | 782.8 ms | **171.7 ms** | 976 -> **1,375 tokens/s** | 20.91 ms |
| 128 | 1,016.1 | **410.5** | 793 -> **1,037** | 24.84 |
| 256 | 1,488.4 | 1,483.5, one at a time (refused) | 563 -> 565 | 34.02 |

- **The row cap is measured.** An earlier build with an 8,192-row cap (`1795456764`) failed in the capture of
  `Chunk { c: 256, len: 256 }` at batch 32. The `argmax gather`'s programs did not fit a unit's program cache: the
  capture in progress held 186 KB of 240 KB, and the largest run left was 8.4 KB. 4,096 rows (32 x 128) captured, so
  `BATCHED_CHUNK_ROWS` is 4,096.
- **Room:** on one tile (the gate's default before this change), a chunk of 8 sequences of 8 tokens did not fit
  either. `step277` now runs on every tile.
- **The capture's error now names the op.** A capture that failed said only "an op failed during the trace capture".
  It now names the first failing op and its error (`trace::Capture::failed`).
- **Batch 1 is untouched** (`1795455843`): its prefill is the batch-1 chunks', 24.3 / 31.1 / 46.0 ms. Its decode step
  through the batched path is 7.970 / 8.236 / 8.729 ms against 7.841 / 8.236 / 8.725 alone in the same process. The
  32-token median is within its spread (p10 7.780 / 7.766); the batch-1 decode trace is unchanged by construction.
- **The build is long:** batch 32 took 2,625 s, against ~280 s for batch 1. Each batched chunk key's capture times its
  products' candidates at 2,048-4,096 rows. A first batch-32 build with batches 8 and 16 behind it ran past the
  bench's 900 s limit (`1795455843`).
- **128-token prompts are slower than predicted:** 410 ms against 250-350. 4,096 rows cost 2.4x the 2,048 rows' 172
  ms. Not profiled yet.

**Batches 8 and 16** (run `1795463246`, same conditions). Prefill one at a time against together, in ms, with end to
end in tokens/s (before this change in brackets, `1795294000` at 32-token prompts):

| prompts | batch 8 prefill | batch 8 end to end | batch 16 prefill | batch 16 end to end |
|---|--:|--:|--:|--:|
| 32 tokens | 195.9 -> **55.2** | **484** (426) | 395.5 -> **92.2** | **856** (683) |
| 128 | 253.4 -> **96.6** | 433 | 498.5 -> **186.8** | 718 |
| 256 | 371.1 -> **215.0** | 353 | 743.8 -> **457.1** | 528 |

- **4,096 rows a chunk cost more a row than 2,048:** batch 16 x 256 is 457 ms and batch 32 x 128 is 410 ms, against
  92 ms for 16 x 64 and 172 ms for 32 x 64. Per row that is ~100-110 us, against ~84 us at 2,048 rows.
- **The builds:** batch 8 took 1,424 s, batch 16 2,135 s.

## W3: batched prefill and decode at long prompts, end to end (2026-11-21, card 0)

The batched bench (`silicon_bench_models::traced_batched_generation`) gained `TT_GEN_PROMPTS`, `TT_GEN_SAMPLES` and an
end-to-end row: the batch's `new` tokens each over the prefill and `new - 1` median steps. Performance contract, the
1.7B, 64 new tokens.

**End to end at batch 32** (from `1795279385`, 512-position cache): 252 / 240 / 213 tokens/s at 32 / 128 / 256-token
prompts, against 1,530 / 1,288 / 942 decoding. The prefill is 6.82 / 6.96 / 7.49 s of 8.1-9.6 s.

**At a 4,096-position cache** (`1795287137`, 3 samples). Batch 1:

| prompt | decode step | prefill, batched path | `TracedGenerator` prefill (`1795059079`) |
|---|--:|--:|--:|
| 1,024 | 18.31 ms | 1,866 ms | 192.6 ms |
| 2,048 | 23.02 ms | 2,168 ms | 493.2 ms |
| 4,000 | 23.02 ms | 3,191 ms | 1,522.7 ms |

- 2,048 and 4,000 decode alike because both attend to the 4,096 bucket.
- **Batch 8 ran out of GDDR** in the join's row scatter (`OutOfMemory` in "checked resident row scatter", 11.6 MB the
  largest free run): the join scatters into a copy of the batch cache, so it holds the cache twice.
- Batch 1's build took 2,294 s at 4,096 positions, batch 8's 611 s.

**Where a batched prefill goes** (`--profile`, `TT_GEN_BATCH=1,32 TT_GEN_PROMPTS=32,256 TT_GEN_NEW=8`, run
`1795290202`; wall times are the profile's, the card's from the stamps). A sequence is a chunk replay, then the join:
for each of the 48 cache tensors (24 layers' `k` and `v`), a copy of the batch's tensor and a row scatter of the
sequence's 2 MiB into it.

| per sequence, 512-position cache | batch 1 | batch 32 |
|---|--:|--:|
| chunk replay on the card, 32 / 256 tokens | 18.5 / 40.3 ms | 18.5 / 40.3 ms |
| the join's copies on the card (48) | 48 x 0.09 = 4.3 ms | 48 x 1.34 = 64 ms (64 MiB each, ~50 GB/s) |
| the join's row scatters on the card (48) | 48 x 0.62 = 30 ms | 48 x 0.62 = 30 ms (2 MiB each, ~3.4 GB/s) |
| unprofiled wall, 32-token prompt | 141 ms | 213 ms |
| the rest: host (wall less card) | ~88 ms | ~100 ms |

- **The prefill itself is 13% of a batch-1 short prefill:** the join's copies, scatters and their host jobs are the
  rest, and grow with the cache, not the prompt (~130 ms at 512 positions, ~1.7 s at 4,096).
- **What to build** (plan P2, slots): each sequence's chunks write its keys and values into its slot of the batch
  cache, with no join, which bounds the prefill at its chunk replays (32 x 18.5 = 0.59 s for 32 x 32 tokens, against
  6.82 s). Then prefill several prompts in one chunk, the products on their rows together.

**The join replaced** (same day). `SharedStateTraces::write_state_block(slot, values)` writes a sequence's block of
each state tensor on the card and keeps the others. A block of whole tile rows is a tile copy into a row view of the
state's buffer; a smaller one is the decode's in-place row scatter (gate
`step199::a_block_of_the_state_is_written_and_the_others_kept`, ttsim and card 0, F32 and BF16, negative control a
write to another block, each path watched failing with its block at 0). The batch's cache is no longer copied, and no
longer held twice.
- **First cut** (`1795292069`): the batch-32 prefill 6.82 -> 3.27 s at 32-token prompts. Profile `1795293020`: the 48
  copies were 59.6 ms on the card, a job a tile (`bf16::copy_into`), 2 MiB at ~1.7 GB/s.
- **BF16 copies of whole tiles as runs** (`Session::copy_into_bf16`): `READ_RUN` / `WRITE_RUN`, 128 tiles a job, as
  the F32 copy (gate `step90::bf16_copy_into_moves_whole_tiles_and_ragged_edges` gains a 64 x 96 case, watched
  failing with the run's destination its source). Parameter-update traces take the same path; `step12_mnist` passes.

| run `1795294000` (`1795279385` before) | prefill, batch 1 | prefill, batch 32 | end to end, batch 32 |
|---|--:|--:|--:|
| 32-token prompts | 141.5 -> **25.5 ms** | 6,818 -> **779 ms** | 252 -> **976 tokens/s** |
| 128-token prompts | 157.7 -> 41.8 ms | 6,965 -> 1,016 ms | 240 -> 793 tokens/s |
| 256-token prompts | 173.7 -> 57.4 ms | 7,491 -> 1,497 ms | 213 -> 563 tokens/s |

Decode unchanged (batch 32 20.94 / 24.87 / 34.02 ms; batch 1 7.856 against 7.858 alone). Batch 8 and 16 end to end at
32-token prompts: 426 and 683 tokens/s. A sequence's prefill is now its batch-1 prefill: 24.3 ms each at batch 32
against 25.5 ms alone.

**At a 4,096-position cache after the change** (`1795294920`, 3 samples), batch 8:

| prompt | decode step (batch 1, `1795287137`) | prefill, 8 sequences | a sequence (`TracedGenerator`) | end to end |
|---|--:|--:|--:|--:|
| 1,024 | 51.1 ms (18.3) | 1.75 s | 218 ms (192.6) | 103 tokens/s |
| 2,048 | 84.1 ms (23.0) | 4.14 s | 517 ms (493.2) | 54 tokens/s |
| 4,000 | 84.1 ms (23.0) | 12.33 s | 1,541 ms (1,522.7) | 29 tokens/s |

- A sequence's prefill is its batch-1 prefill plus its block copy (768 MiB at 4,096 positions).
- **Decode at long context is attention:** at the 4,096 bucket a step reads 6 GiB of cache in 84 ms, ~77 GB/s against
  the card's 512 (a ~13 ms floor); batch 8 is 3.7x batch 1 there, 2x at short context.
- Long prompts are prefill-bound end to end: 12.3 s of prefill against 5.3 s of decode at 4,000 tokens.
- **Batch 16 at 4,096 positions does not fit,** alone too (`1795298068`: `no room in GDDR for 16384 tile slots per
  channel`, 15.5 MB free on the refusing channel). The batched build's eager warm-up step (one of each length,
  `TracedBatch::capture_steps`) writes the cache by value, so the batch's 12 GiB cache is held twice while it runs.
  The warm-up cannot simply go: without it the first captured length is slower (batch 1 9.04 against 7.84 ms, batch
  32 21.55 against 20.94; the later lengths unchanged; same 279 ops, ~200 MB more read a replay, `1795301338`,
  profile `1795300615`). Two explanations refuted: one warm-up step over a batched cache of the shortest length (9.03,
  `1795302011`), and the state made of computed tensors (9.00, `1795302667`). What the warm-up settles is open; the
  warm-up is kept.
- A batch's build at 4,096 positions takes ~40 min (2,432 s for batch 8): each `TracedBatch` captures its own batch-1
  chunk traces.

## W3 P1: attention's repacks and RMSNorm's statistic at batch 32 (2026-11-21, card 0)

SmolLM2-1.7B, the performance contract (BFP8 weights, BF16 activations into the products, a BF16 cache, HiFi4),
`traced_batched_generation`, the first measurement's conditions (512-position cache, one shared position, host-timed
medians of 567 steps, each batch first checked token and logit for token against each sequence's batch-1 run).

**The bound, from profile `1795251130`** (each an op of its own, so its span is what removing it saves at most):
- attention's two repacks, 38 us a layer each:
  - `q` into items before attention: a sequence's query row is not its tile's first, which a batched product's
    blocks need, so `operand_blocks` made `q` plain;
  - the context after it: the stacked result was one row of every head of every sequence (`[1, 32 x 2048]`), and
    `o` reads `[32, 2048]`;
  - together **1.84 ms (8%)**;
- RMSNorm's statistic, one job a tile row, so all 32 rows on one unit: 32 us a norm, **1.53 ms (7%)**.

**The repacks: removed, kept.** `attention::Placement` reads each head's query rows where they lie and writes its
output rows where its query lay (each row its own 64-byte face rows, at any row of its tile). burn-tt takes it when
the query is a view covering its buffer once with `d == dv`: a batch's queries as RoPE leaves them, multi-head or
grouped, whose context is then the projection's `[B, hidden]` rows. Batch 1's layout is unchanged.

| batch | 32-token prompts | 128 | 256 | before (`1795250143`) |
|--:|--:|--:|--:|--:|
| 1 | 7.840 / 7.843 (alone 7.813 / 7.798) | 8.236 / 8.297 (8.237 / 8.301) | 8.722 / 8.746 (8.721 / 8.739) | 7.836 / 8.227 / 8.723 |
| 8 | 15.90 | 17.28 | 19.63 | 17.03 / 18.41 / 20.75 |
| 16 | 17.56 | 19.70 | 23.56 | 18.93 / 21.02 / 24.90 |
| 32 | **20.88 / 20.92** | 24.85 | 33.98 | 22.52 / 26.51 / 35.63 |

(Runs `1795278351` / `1795279385`. The first stopped at its 900 s limit after batch 32's short prompts; the
second ran batch 1 and 32 with `--timeout-secs 2400`.)
- **Kept:** batch 32 -1.62 ms (7.2%, against 3%), **1,530 tokens/s** (tt-metal 1,289). The prediction was ~20.8.
- **Rule 3:** batch 1 through the batched path is 7.836-7.864 ms in four runs, and its trace is byte for byte the
  one before. Its reference alone varies 7.798-7.852, so the gap is +0.35% and +0.58% in the two runs; rule 4
  asks for both.
- **The profile** (`--profile`, `TT_GEN_NEW=16`, run `1795280011`):
  - 21.04 ms a replay on the card, against 23.24;
  - 279 ops, against 327, and no repack.

**RMSNorm's statistic in groups of rows: lost, deleted.** Each job read only its 4, 8 or 16 rows (two face-row runs
a tile) into rows `0..n` of its slots and ran the `n`-row programs. It was bit for bit the model on ttsim, a
misrouted group caught. On card 0 (probe, run `1795279290`), in us:

| `[rows, 2048]` | one job (32) | 16 a job | 8 a job | 4 a job |
|---|--:|--:|--:|--:|
| 8, the statistic | **21.6** | 53.1 | 53.0 | 51.7 |
| 32, the statistic | **29.0** | 55.5 | 53.1 | 51.6 |
| 32, the norm with its division | **36.2** | 64.1 | 61.6 | 61.6 |

A job's 128 small entries cost ~0.33 us each, more than all the kernel work it saves (failed-approaches).

**The batch-32 step by op class now** (profile `1795280011`, 21.04 ms a replay):

| what | batch 32, ms | batch 1, ms | note |
|---|--:|--:|---|
| the products, the head among them | 11.03 | 4.3 | `A` pulled where it gains; `down` unshared |
| attention | 4.80 | 0.64 | 1,024 items on 120 units, 200 us a layer; 415 MB at 85 GB/s |
| RoPE and both cache writes | 1.85 | 0.79 | |
| RMSNorm | 2.56 | 0.82 | the statistic on one unit (1.53), the division and scale on 64 (1.03) |
| SiLU-mul, the pick, the rest | ~0.8 | | |

Gates:
- `step209_attention_rows` on ttsim and card 0. New: a batch's queries and context stay in their rows, from 3 to
  34 sequences, multi-head and grouped. Each output is the composition's bits and each sequence's context its own;
  from a fresh query, one job for attention and one for the projection, where the stacked layout took three. The
  test was watched failing with the placement off. A placement's rows land where its items say: two heads swapped
  are caught, and overlapping rows are refused.
- `step277_batched_decode`, `step273_bf16_kv_cache` and `step219_residency_decode`: 25 of 25, card 0
  (`1795278299`).

## W3 P1: the bound on the products' `A` re-reads at batch 32 (2026-11-21, card 0)

At `m` > 1, a one-tile-row product shares nothing:
- every unit reads all of `A` (`Schedule::Blocks`) once;
- `down`'s units (`KBlocks`) read it a `K` chunk at a time.

P0's probe paid the same reads, so its 9.34 ms was not an `A`-free bound.

The bound, every product's `A` gathers skipped (`tensor::probe_skip_a_reads`; timing only, the products wrong), tree
`2d657ac` + W3 P1, release, card 0. The rule was fixed beforehand in
[batched-decode.md](../plans/batched-decode.md): build a pull of `A` only if the bound saves >= 3% of the batch-32
step.

**Per product** (`silicon_probe_performance_contract::decode_products`, `TT_CONTRACT_DECODE_SKIP_A=1`, run
`1795227172`). HiFi4, us; in brackets the GDDR reads, MB of `A` + `B`, from a trace of one:

| `m` = 32 | units | BF16 `A` x BFP8 | without `A` | FP32 `A` x BFP8 | without `A` |
|---|--:|--:|--:|--:|--:|
| qkv `[2048, 6144]` | 96 | 63.8 (13.0 + 14.2) | 38.1 | 94.3 (25.6 + 14.2) | 38.2 |
| o `[2048, 2048]` | 64 | 35.0 (8.7 + 4.7) | 23.4 | 46.9 (17.0 + 4.7) | 24.1 |
| gate\|up `[2048, 16384]` | 96 | 136.9 (13.0 + 37.7) | 109.4 | 175.1 (25.6 + 37.7) | 109.3 |
| down `[8192, 2048]` | 64 | 140.1 (34.6 + 18.9) | 96.2 | 210.9 (68.2 + 18.9) | 97.1 |
| head `[2048, 49152]` | 96 | 313.7 (13.0 + 113.2) | 289.8 | 348.2 (25.6 + 113.2) | 289.5 |
| **a step (24 layers + head), ms** | | **9.33** | **6.70** | 13.00 | 6.74 |

Context:
- At `m` = 1 the step's products are 6.95 ms, 6.21 without `A`: the packed row's reads, now its smaller share.
- The reference contract's operands at `m` = 32 (FP32 `A` x BF16) are 16.64 ms, 9.65 without `A`.

**The batch-32 step** (`traced_batched_generation`, `TT_GEN_BATCH=32`, performance contract, 512 positions, host-timed
medians of 567 steps):

| prompts | as it is (`1795227266`) | `A`'s gathers skipped (`1795227763`) | `A`'s share |
|---|--:|--:|--:|
| 32 | 24.06 | 19.30 | 4.76 ms (19.8%) |
| 128 | 28.10 | 23.35 | 4.75 |
| 256 | 37.20 | 32.15 | 5.06 |

Findings:
- **`A` is two-thirds of the products' extra cost at 32 rows,** and more in the model step (4.8 ms) than in the probe
  (2.6). Without `A`, a product at 32 rows costs about what it does at one: 6.70 against 6.95 ms of products.
- **The rule's verdict: build.** 4.76 ms is 19.8% of the step, against the 3% asked.
- **The prediction was low** (2.5-4.5 ms of the step; ~7.0 ms of products without `A`, measured 6.70).
- **The model-step bound overstates what sharing `A` can save.**
  - **The profile** (`--profile`, `TT_GEN_NEW=16`, run `1795230246`, `--timeout-secs 2400`: a profiled run of 64
    tokens times out at 900 s) shows the products' `A` MB at 0 and `attention/rows` unchanged (5,776 against
    5,772 us).
  - **The artifact:** a product that reads no `A` no longer depends on its producer. The barrier pruning then merges
    it with the op before (`rms_norm + rms_norm + float_matmul`, `tt_silu_mul + float_matmul + float_add`). A real
    sharing of `A` keeps that dependency.
  - **The bound that holds** is the per-op sum with the model's operands (`o` from an F32 context): 24 x (25.7 +
    22.8 + 27.5 + 43.9) + 45.6 us = **~2.9 ms a step** (12%), still past the 3% rule.

**`A` pulled from holders, built and measured: slower at every holder count.**
- **What was built:** `tile_op::reuse::pull` reaches one-tile-row products of several rows (`tensor::thin_share`).
  - **The gates hold:** `step244`'s new cases (ttsim: bit for bit, each row its one-row product, a misroute changes
    it) and the pass's model test (`a_thin_product_s_copies_land_what_its_gathers_read`).
- **The sweep:** `decode_products`, `TT_CONTRACT_ROWS=32`, `TT_OPERAND_REUSE=pull:h`, HiFi4. Runs `1795230106`
  (pull:4), `1795230131` (8), `1795230155` (16), `1795230179` (32), `1795230203` (48), against `1795227172`. Products
  a step, ms:

| `A` x `B` | unshared | pull:4 | pull:8 | pull:16 | pull:32 | pull:48 | `A` skipped |
|---|--:|--:|--:|--:|--:|--:|--:|
| BF16 x BFP8 | **9.33** | 17.96 | 14.43 | 13.09 | 12.16 | 12.77 | 6.70 |
| FP32 x BFP8 | **13.00** | 24.49 | 17.85 | 15.41 | 13.70 | 14.27 | 6.74 |

Every product is slower pulled, with the fewest holders worst. At pull:32, BF16 x BFP8:
- qkv 63.8 -> 83.6 us; o 35.0 -> 58.0; gate|up 136.9 -> 180.7; down 140.1 -> 169.2; the head 313.7 -> 361.0.

**Why, from the pass's entries (not metered):** a reader's chain is serial.
- **The holder** credits a reader only after its whole `GATHER` (`A` and `B`) has landed, because `op::CREDIT` waits
  for the gather's reads.
- **The reader** waits for that credit, copies `A`, and only then gathers its own `B`.

So a reader takes about the holder's gather, then the copy, then its own `B`: more than its unshared gather of both.
Fewer holders add their fan-out on top.

**Metered** (`TT_CONTRACT_PIPELINE=1`, `--profile`; runs `1795247986` unshared, `1795248003` pull:32), qkv BF16 x
BFP8, the mean unit:
- unshared, it issues its reads for 40 us;
- pulled, it issues them for 62 us, 26 of it waiting for its holder's credit (39 on the slowest).
- `down` waits 33 us a unit.

**`A` early** (`Share::early`, only for one-tile-row products):
- **The holder** gathers `A` alone, credits its readers, then gathers `B` alone.
- **The reader** gathers its `B` first, then waits, copies `A` and credits it free, in the same list. The push to the
  kernel waits for the copy's read as for the gather's.

Runs `1795248515` (8), `1795248539` (16), `1795248563` (32), `1795248587` (48), products a step, ms:

| `A` x BFP8 | unshared | early pull:8 | pull:16 | pull:32 | pull:48 |
|---|--:|--:|--:|--:|--:|
| BF16 | **9.33** | 11.65 | 10.51 | 9.92 | 11.10 |
| FP32 | 13.00 | 14.59 | 12.26 | **11.26** | 12.38 |

Per product at pull:32, BF16 x BFP8, us: qkv 63.8 -> 69.9, o 35.0 -> 40.2, gate|up 136.9 -> 135.3, down 140.1 ->
153.7, head 313.7 -> 340.3. FP32 x BFP8: qkv 94.3 -> 82.5, o 46.9 -> 48.0, gate|up 175.1 -> 150.9, down 210.9 ->
172.9, head 348.2 -> 352.5.

Metered at pull:32 (`1795248653`):
- **The credit wait is gone:** qkv's mean unit waits 0 us for its holder's credit; `down`'s 14 us.
- **The issue time barely moves:** qkv's mean unit issues its reads for 36 us, against 40 us unshared.
- **So a unit takes in `A`'s bytes at about the same rate from a holder's L1 as from GDDR.** What bounds a unit at 32
  rows is its own reads, not GDDR's re-reads of `A`. A pull moves the source of the bytes, not their number into
  each unit.

**Measured per product, kept.**
- **The measurement:** `Session::measure_thin` times each one-tile-row product with more than one row in its
  capture, unshared and with 8, 16 and 32 holders, and keeps the fastest (`Reuse::Auto`; the runs print the choices).
- **What the 1.7B chose at batch 32:**
  - qkv: pull:32, 71.2 -> 70.4 us;
  - `o`: pull:32, 52.8 -> 50.4;
  - gate|up: pull:32, 139.1 -> 134.7;
  - the head: pull:8, 570.3 -> 549.3;
  - `down`: unshared (141.6 against 154.0 at 32 holders).
- **At 8 and 16 rows** the choices differ for `o` and the head.

`traced_batched_generation`, the performance contract, each batch checked bit for bit against each sequence's batch-1
run. Runs `1795248834` (batch 1 and 32) and `1795250143` (all), step in ms:

| batch | 32-token prompts | 128 | 256 | before (`1795227266` / `1795215641`) |
|--:|--:|--:|--:|--:|
| 1 | 7.836 (alone 7.838) | 8.227 (8.253) | 8.723 (8.718) | 7.855 / 8.239 / 8.721 |
| 8 | 17.03 | 18.41 | 20.75 | 18.11 / 19.48 / 21.82 |
| 16 | 18.93 | 21.02 | 24.90 | 20.01 / 22.08 / 25.94 |
| 32 | **22.52** (`1795248834`: 22.52) | 26.51 (26.53) | 35.63 (35.63) | 24.06 / 28.10 / 37.20 |

- **Kept:** batch 32 -1.54 ms (6.4%, against 3%), 1,421 tokens/s. It captures 53% of the ~2.9 ms bound.
- **The profile** (`--profile`, `TT_GEN_NEW=16`, run `1795251130`):
  - 23.24 ms a replay on the card, against 24.38;
  - `float_matmul` 6.81 ms, `A` 406 MB (was 7.49, 635);
  - `float_matmul + float_add` 5.49 ms, `A` 971 MB (was 5.95, 1,239);
  - `A` a step 1.39 GB, against 1.89.

Gates:
- `step244_operand_reuse` 18 of 18 (card 0);
- `step277_batched_decode` 4 of 4, also with every product pulling (`TT_OPERAND_REUSE=pull:4`; `1795249485`,
  `1795249530`);
- `step12_mnist` 8 of 8 (`1795249499`);
- conformance 3,025 run, no unexpected result.

## W3 P1: RoPE and the greedy pick at `B` rows (2026-11-20, card 0)

`TT_GEN_MODEL=smollm2-1.7b-instruct cargo xtask bench --device 0 --filter
silicon_bench_models::traced_batched_generation`, run `1795215641` (tree `2d657ac` + W3 P1, release, card 0), the
conditions of the first measurement below (performance contract, 512-position cache, one shared position, host-timed
medians of 567 steps, each batch first checked token for token against each sequence's batch-1 run).

| batch | step ms, 32-token prompts | 128 | 256 | tokens/s at 32 | prefill of the batch, 32 tokens |
|--:|--:|--:|--:|--:|--:|
| 1 | 7.855 | 8.239 | 8.721 | 127 | 0.14 s |
| 8 | 18.11 | 19.48 | 21.82 | 442 | 1.33 s |
| 16 | 20.01 | 22.08 | 25.94 | 800 | 2.88 s |
| 32 | **24.03** | 28.07 | 37.20 | **1,332** | 6.83 s |

Batch 1 alone (`TracedGenerator`, same process): 7.805 / 8.238 / 8.722 ms (the first measurement's 7.778 / 8.220 /
8.675). The batch-1 trace is unchanged by construction (`Rope::at` and the one-row pick programs as before).

**The first profile's causes, corrected** (run `1795129853`'s per-op `what`):
- the cache write's 389 us a layer was `FixedWrite::write`'s reshape of the keys to rows, a "BF16 bit repack" (one
  copy a halfword, `bf16::repack_tiles`) of the keys the composed RoPE had made head-major. The row scatter itself was
  never the cost;
- the head's 8.9 ms ("matmul gather + resident metadata") was the composed pick's `[32, 49152]` column-index table,
  built by `tensor::metadata` one word a `COPY_WORDS` (44 MB written, seven writes a tile) every step. The product
  itself reads batch 1's 207 MB, ~585 us at 32 rows by P0's probe (FP32 `A`, BF16 `B`, run `1795119556`).

**The batch-32 step after the change** (`--profile`, `TT_GEN_BATCH=32`, run `1795216613`; 24.38 ms a replay on the
card; 36.20 ms with RoPE alone changed, run `1795214534`):

| label | ops | ms | GB/s in span | note |
|---|--:|--:|--:|---|
| `float_matmul` (the head among them) | 72 | 7.49 | 286 | `A` 635 MB, `B` 1,439 MB |
| `float_matmul + float_add` | 48 | 5.95 | 316 | `A` 1,239 MB, `B` 566 MB |
| `attention/rows` | 48 | 5.77 | 85 | 24 `q` repacks ("native repack", 38 us each) and 24 fused attentions (201 us) |
| `rope/native + rope/native + float_cast + float_scatter_nd + float_scatter_nd` | 24 | 1.73 | | 72 us a layer |
| `rms_norm`, `rms_norm + rms_norm` | 96 | 2.56 | 8-44 | one job a tile row |
| `tt_silu_mul` | 24 | 0.49 | | |
| `argmax/row` | 2 | 0.085 | | was 11.4 ms composed |

Findings:
- **The products are now the largest item, by their `A` traffic:** 1.87 GB of `A` against 2.0 GB of weights a step;
  P0's probe summed 9.34 ms for them where the step spends 13.45.
- **Attention's `q` is repacked:** with RoPE native, `q` is a view of RoPE's `[32, 2048]` rows, and
  `attention_rows` takes an item's `q` only as a tile-aligned block (0.92 ms a step).
- **At 256-token prompts the step is 37.2 ms:** attention over the longer bucket.

## W3 P1: the 1.7B at batch 1, 8, 16 and 32 through today's ops (2026-11-19, card 0)

`TT_GEN_MODEL=smollm2-1.7b-instruct cargo xtask bench --device 0 --filter
silicon_bench_models::traced_batched_generation`, run `1795128679` (tree `2d657ac` + the W3 P1 change, release, card
0). The performance contract (BFP8 weights, BF16 activations into the products, a BF16 KV cache, HiFi4), a 512-position
cache, 64 tokens a pass, all sequences at one position, host-timed medians of 567 steps (2 warm-up and 9 timed passes of
63 steps). Each batch is first checked token for token against each sequence's batch-1 run (4 tokens), and every
timed pass's tokens against the first's.

| batch | step ms, 32-token prompts | 128 | 256 | tokens/s at 32 | prefill of the batch, 32 tokens | build |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 7.785 | 8.251 | 8.700 | 128 | 0.14 s | 288 s |
| 8 | 32.42 | 33.77 | 35.94 | 247 | 1.35 s | 106 s |
| 16 | 37.06 | 39.25 | 42.25 | 432 | 2.90 s | 136 s |
| 32 | 46.90 | 49.78 | 58.48 | 682 | 7.02 s | 189 s |

Batch 1 alone (`TracedGenerator`, same process): 7.778 / 8.220 / 8.675 ms. The build is the batch-1 generator's
captures plus the batched steps' (the first build pays the program cache).

**The batch-32 step by Burn op** (`--profile`, `TT_GEN_BATCH=32`, `TT_GEN_NEW=16`, run `1795129853`): 49.18 ms a replay
on unit 0, 48.23 ms in the spans of 397 of 398 ops (one fused `float_argmax` overflowed its stamps), 4,966 MB read and 297
MB written a step, 107 GB/s card-wide. The batch-1 step in the same run: 7.52 ms.

| label | ops | ms | GB/s in span | note |
|---|--:|--:|--:|---|
| `float_reshape + float_scatter_nd + float_scatter_nd` (K and V writes) | 24 | 9.34 | 18 | 389 us a layer, 101 MB written a step |
| `float_matmul + float_argmax` (the head) | 1 | 8.89 | 36 | 265 MB |
| `float_matmul` | 72 | 6.97 | 277 | `A` 623 MB, `B` 1,246 MB |
| `float_matmul + float_add` | 48 | 5.95 | 310 | `A` 1,239 MB, `B` 566 MB |
| `attention/rows` | 24 | 4.84 | 93 | 19% control |
| RoPE: `rope + float_cast` and three mul/add/cat compositions | 23-24 each | 6.35 | 4-64 | `rope + float_cast` 69% barrier |
| `rms_norm`, `rms_norm + rms_norm` | 96 | 2.56 | 8-44 | one job a tile row |
| the pick's other `float_argmax` ops | 4 | 2.48 | 6-348 | |
| `tt_silu_mul` and the rest | | 0.83 | | |

Findings:
- **The step at `m` > 1 pays a fixed cost:** 1 -> 8 rows +24.6 ms, 8 -> 32 rows +14.5. It is the paths that fall
  back from the one-row fast paths, not the rows.
- **The cache write is the largest item.** At batch 1 it is fused with RoPE (33 us a layer); at 32 rows each
  sequence's row is in its own tile (rows `b * max_len + position`), so the row scatter reads and writes a tile a row.
  *Corrected 2026-11-20 (above): the cost was the keys' reshape, a BF16 halfword repack, not the scatter.*
- **The head runs at 36 GB/s with the pick fused in;** the other products stream at ~300. *Corrected 2026-11-20
  (above): the cost was the composed pick's index table built every step, not the product.*
- **The products read `A` as much as `B`** (1.86 GB of `A` a step): every unit re-reads the 32 rows. P0's probe summed
  9.34 ms for all products with the head; here they take 21.8.
- **The prefill's join:** `Session::copy_into_bf16` (the shared state's write-back) built a halfword list a datum,
  ~2.4 s a 16 MB cache tensor; it now copies whole tiles and only ragged edge tiles halfword by halfword
  (`bf16::copy_into`; ttsim and card 0, `step90_matrix_eltwise::bf16_copy_into_moves_whole_tiles_and_ragged_edges`,
  which fails with a tile written to its neighbour's slot). A 2-layer 1.7B-shaped model's batch-8 prefill 77.1 s ->
  0.47 s; the 1.7B's at batch 8, 889 s (run `1795123444`) -> 1.35 s. The join writes the state back once a prefill.
  The BF16 `slice_assign` of whole rows has the same cost and is on the roadmap.

## W3 P0: the 1.7B's products at 1, 8, 16 and 32 rows (2026-11-19, card 0)

P0 of [batched-decode.md](../plans/batched-decode.md): before any batched build, what the 1.7B's products cost at the
rows a batch of 8, 16 or 32 sequences gives them. `silicon_probe_performance_contract::decode_products`, card 0,
release, every unit, each op the slope of a trace of 8 copies against one, summed as a step's (24 layers and the head);
`A` BF16, `B` BFP8 (the performance contract's operands); run `1795119556`, tree `2d657ac`
(`TT_CONTRACT_ROWS=1,8,16,32`):

| products a step, ms | HiFi4 | HiFi2 | LoFi |
|---|--:|--:|--:|
| `m` = 1 | 6.93 | 6.93 | 6.89 |
| `m` = 8 | 9.30 | 9.33 | 9.26 |
| `m` = 16 | 9.35 | 9.40 | 9.38 |
| `m` = 32 | **9.34** | 9.34 | 9.34 |
| `m` = 32, the reference contract's operands (FP32 `A`, BF16 `B`, HiFi4) | 16.63 | | |

| a layer's product at HiFi4, us | `m` = 1 | `m` = 8 | `m` = 32 |
|---|--:|--:|--:|
| qkv `[2048, 6144]` | 58.8 | 65.5 | 63.9 |
| o `[2048, 2048]` | 31.4 | 34.7 | 34.5 |
| gate\|up `[2048, 16384]` | 114.1 | 138.0 | 137.3 |
| down `[8192, 2048]` | 71.5 | 136.7 | 140.2 |
| head `[2048, 49152]` (once) | 312.1 | 301.1 | 312.2 |

- **Fidelity moves nothing at 32 rows either** (within 0.1%; on 2026-11-10's tree it was 15.3 -> 14.3 -> 14.1 ms).
  The products are bound by the weights' stream, not the Matrix Unit, at every batch up to 32. Under the plan's rule
  2 the contract's products stay at HiFi4, and batch 1's bits are not touched.
- **32 rows cost what 8 do.** All of the +2.4 ms is the step from one row to more than one. A one-row `A` is packed
  (`tensor::pack_row`), and only then do the weight prefetch and the streamed `K` apply. At `m` > 1, `A` is whole
  tiles and a long `K` is blocked, with partials through GDDR. `down` (`K` = 8,192) doubles, 71 -> 136 us a layer
  (1.6 ms of the 2.4).
- **Against the plan's bound:** the products at batch 32 are 1.35x batch 1's, not 1.53x (10.67 ms, card 1,
  `1794332034`, an older tree). The batch-32 prediction moves to ~11-13 ms a step (9.3 ms of products, ~0.7 ms of
  other ops, attention 1-3 ms), against the 15.4 ms kill.
- **A lever for later** (below the kill, so not built now): a streamed `K` / prefetch for a multi-row `A` would be worth
  up to ~2.4 ms of a batched step (~20%).

## W2: `A` laid by row killed: the card's products no faster, its elementwise ops slower (2026-11-19, card 0)

P4 of [a-by-row.md](../completed-plans/a-by-row.md) (the roadmap box "`A` laid by row"): activations of at least 8 tile
rows and two tile columns laid by row (`TT_ACT_ROWS=1`), so a product reads its `A` a row a request. P0-P3 had passed
(the strip probe 239.1 -> 57.9 cycles a tile at a model's row length; ttsim gates in all three read modes, `step276`
and `step12_mnist` on card 0, conformance under `TT_ACT_ROWS=all` with no unexpected failure). Performance contract,
host-timed, ABBA by process (A interleaved, B by row; runs A `1795091055` / `1795092308`, B `1795093980` /
`1795095799`, B `1795097586` / `1795099405`, A `1795101175` / `1795102430`):

| bench, ms | A | B | B against A |
|---|---|---|--:|
| 1.7B prefill, 32 tokens (512 positions) | 18.55, 18.62 | 18.75, 18.68 | +0.7% |
| 1.7B prefill, 128 tokens (its `A` stays interleaved) | 27.42, 26.51 | 26.76, 26.90 | -0.5% (not apart) |
| 1.7B prefill, 256 tokens (512 positions) | 43.25, 44.30 | 45.69, 46.01 | **+4.8%** |
| 1.7B prefill, 256 / 512 / 1,024 / 2,000 tokens (2,048 positions, chunks to 1,024) | 43.27 / 85.80 / 192.79 / 493.01, 43.16 / 85.22 / 192.28 / 492.45 | 45.14 / 89.60 / 199.20 / 524.58, 45.65 / 87.16 / 198.93 / 524.15 | **+5.0 / +3.4 / +3.4 / +6.4%** |
| 1.7B decode step after 32 / 128 / 256 tokens | 7.82 / 8.28 / 8.77 | 7.88 / 8.37 / 8.80 | +0.8 / +1.0 / +0.4% |
| ViT-Tiny forward | 7.27, 7.30 | 11.82, 11.85 | **+62%** |
| ResNet-18 forward | 10.94, 10.96 | 15.51, 15.74 | **+43%** |
| Qwen3.5-4B prefill, 32 / 128 / 256 tokens (16-row chunks: nothing laid by row) | 405.1 / 1,620.7 / 3,241.6 | 404.3 / 1,616.7 / 3,232.7 | -0.2% |

**Where it went** (profile mode, one process an arm):
- **The 1.7B, on the card** (`1795104226` / `1795104936`): a 256-token chunk's replay 40.36 -> 42.11 ms. The products'
  read requests fell 2.6x (192,000 -> 75,072) and their `A` bytes 297.7 -> 167.9 MB, and they ran 2,412 -> 2,461 us
  (+2%): `A`'s request cost, which the strip probe and P0's "576 -> 336 us a layer with `A` free" bounded, was not what
  bound them in the model. The elementwise ops over tensors laid by row lost 25-27% (`tt_silu_mul` 361 -> 460 us, rope
  + cast 286 -> 360, the `q|k|v` product with its ropes 169 -> 212): a unit's tiles of one row sit on one channel
  instead of eight.
- **ViT-Tiny, on the host** (`1795104160` / `1795104182`): the card's replay is the same (6,942 / 6,917 us). A tensor
  laid by row skips the DMA transfer path (`dma_upload` / `dma_download` take interleaved tensors only) and goes
  tile by tile through its slots; the image is tall enough to be laid by row.

Killed (the plan's rule: any default slower by more than 0.5%). `TT_ACT_ROWS`, `REF_BY_ROW`, `BSpan::of_rows`, the
by-row cursor and walks, `Layout::ByRow`, `probe_row_shift`, the strip probe's by-row case and `step276` deleted; the
B mover's room back to 3,964 bytes at its tightest image (profile + `encoded-guard`). Kept: the wedge fix that shipped
beside P2 (`Session::place_linked`). Row in [failed-approaches](failed-approaches.md).

## W2: default prefill chunks for a cache's length (2026-11-19, card 0)

The roadmap box "prefill buckets of 512 and 1,024" (item 3 of the short-chunk follow-ups): a generator had no default
chunks, and every caller passed its own (the benches `64,128,256`, or 64). Now `generate::Shapes::for_cache(max_len)`:
powers of two from 64 up to the largest dividing the cache that is no more than 256 rows below 2,048 positions
(`LONG_CACHE`), 1,024 from there (`LARGEST_DEFAULT_CHUNK`), the scores' cap (`generate::score_cap`, step224's
`512 * 8192 / max_len`, at least 64, moved beside it) and half the cache. The benches' defaults are it (`TT_GEN_BUCKETS`,
`TT_GEN_CHUNKS` override). Performance contract, the 1.7B, `traced_generation_stream_ceiling`, host-timed, 16 new
tokens, at the capture clear's commit (`1eb4519`).

**The table, one process a cell** (prefill ms, medians of 9 samples, 5 at 4,096 and 8,192 positions):

| cache | chunks | 128 | 256 | 512 | 1,000-1,024 | 2,000 | 4,000 | 8,000 | GDDR free | run |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 512 | 64-256 | 25.72 | 44.00 | 93.51 (496) | | | | | 30.58 GB | `1795048651` |
| 512 | 64-512 | 26.36 | 43.98 | 81.95 (496) | | | | | 30.35 | `1795049053` |
| 1,024 | 64-256 | 28.39 | 42.90 | 92.94 | 215.70 | | | | 29.91 | `1795049594` |
| 1,024 | 64-512 | 27.39 | 42.80 | 82.59 | 189.97 | | | | 29.28 | `1795050105` |
| 1,024 | 64-1,024 | 27.32 | 43.42 | 81.80 | 193.99 | | | | 28.67 | `1795050884` |
| 2,048 | 64-256 | 28.08 | 43.36 | 93.32 | 217.63 | 574.03 | | | 28.44 | `1795051928` |
| 2,048 | 64-512 | 27.85 | 43.36 | 85.82 | 194.41 | 512.73 | | | 27.33 | `1795052630` |
| 2,048 | 64-1,024 | 28.01 | 43.40 | 85.97 | 192.35 | 492.84 | | | 25.70 | `1795053724` |
| 2,048 | 64, 256, 1,024 | **42.76** | 43.15 | 190.93 | 191.58 | 492.52 | | | 27.43 | `1795055401` |
| 4,096 | 64-256 | | 43.89 | | 217.66 | 575.60 | 1,728.5 | | 26.01 | `1795056486` |
| 4,096 | 64-512 | | 43.90 | | 194.07 | 511.24 | 1,601.4 | | 24.04 | `1795057474` |
| 4,096 | 64-1,024 | | 43.73 | | 192.57 | 493.24 | 1,522.7 | | 20.78 | `1795059079` |
| 8,192 | 64-256 | | 44.42 | | 225.01 | | 1,736.2 | 5,278.5 | 21.51 | `1795061945` |
| 8,192 | 64-512 | | 44.44 | | 192.77 | | 1,599.3 | 5,008.0 | 18.00 | `1795063242` |
| 8,192 | 64-1,024 | | 44.77 | | 194.41 | | 1,525.4 | 4,736.4 | 11.82 | `1795065388` |

Decode was unchanged by the chunks in every cell (8.2-8.3 ms after a 128-token prompt, 18.2-18.4 after 1,024, 23.0-23.2
after 4,000). Every build with a 1,024 chunk was clean (the 1,024-row wedge of `1794944223` did not recur, 9 builds).
Dropping 128 (`64,256,1,024`) costs a 128-token prompt 1.5x: out. The program bytes a generation restores moved
with the trace count (0.7-4.4 MB), the cost the roadmap box "the programs a generation restores" is about.

**The close calls, ABBA by process** (prefill ms, A / B / B / A):

| cache | A against B | 128 | 256 | 512 | 1,000-1,024 | 2,000 | runs |
|---|---|--:|--:|--:|--:|--:|---|
| 512 | 64-256 / +512 | 26.93, 26.95 / 26.55, 26.71 | 43.54, 43.52 / **44.04, 43.78** | 93.24, 93.23 / 81.26, 81.74 (496) | | | `1795069347`, `1795069751`, `1795070294`, `1795070848` |
| 1,024 | 64-512 / +1,024 | 27.07, 27.07 / **27.39, 27.65** | 43.23, 42.99 / 42.91, 43.03 | 82.66, 82.58 / 83.05, 82.19 | 189.88, 189.95 / **194.04, 193.51** | | `1795071248`, `1795072025`, `1795073072`, `1795074123` |
| 2,048 | 64-512 / +1,024 | 28.04, 28.08 / 28.06, 28.02 | 43.54, 43.55 / 43.42, 43.55 | 85.59, 84.85 / 86.08, 85.02 | 194.19, 192.67 / 192.37, 192.04 | 512.25, 509.79 / 492.92, 492.09 | `1795074898`, `1795076003`, `1795077669`, `1795079294` |
| 1,024 | 64-256 / 64-512 | 27.35, 27.93 / 27.31, 27.26 | 42.97, 42.76 / **43.30, 43.40** | 93.08, 93.04 / 82.33, 82.52 | 216.10, 216.29 / 189.78, 189.86 | | `1795080456`, `1795080967`, `1795081743`, `1795082520` |
| 2,048 | 64-256 / 64-1,024 | 28.30, 27.42 / 28.20, 28.16 | 43.18, 43.79 / 43.64, 43.59 | 93.18, 93.86 / 85.05, 85.08 | 217.02, 218.35 / 193.01, 192.39 | 573.28, 574.99 / 493.37, 492.59 | `1795083035`, `1795083731`, `1795085391`, `1795087057` |

- **A chunk the cache's length loses** where shorter ones do not: +0.9% at 256 tokens (512 positions), +1.7% / +2.0%
  at 128 / 1,000 tokens (1,024 positions), for nothing at 1,024. The default stops at half the cache.
- **Under 2,048 positions a chunk past 256 costs a 256-token prompt ~1%** (+0.9% at 512 positions, +1.1% at 1,024:
  both B runs above both A), with more programs restored (0.95 -> 1.2 MB at 1,024): over the 0.5% kill line, so those
  caches keep `64,128,256`, giving up 11-13% at 496-1,000 tokens (a caller with long prompts passes its chunks; the
  restores' box is what would let them have both).
- **From 2,048 positions buckets to 1,024 pass:** 128 and 256 tokens within the processes' spread (A brackets B), and
  512 / 1,024 / 2,000 tokens **-9.0 / -11.5 / -14.1%** (93.5 -> 85.1, 217.7 -> 192.7, 574.1 -> 493.0 ms). At 4,096 the
  table gives 1,024-4,000 tokens -11.5 / -14.3 / -11.9% with 256 unchanged; at 8,192 the scores' cap stops at 512
  (-14.3 / -7.9 / -5.1% at 1,024 / 4,000 / 8,000 tokens). The 1,024 chunk costs GDDR (1.6 GB at 2,048 positions, 3.3
  at 4,096, 6.2 at 8,192 where the cap refuses it).
- **Not for every decoder:** Qwen3.5-4B's DeltaNets step a chunk's recurrence a row at a time (`qwen35.rs`, ops in
  proportion to a chunk's rows), so its bench keeps its 16-row chunks and the planned Qwen check at 2,048 was not run;
  the default is documented as an attention decoder's.

Gates: `generate::tests::the_default_chunks_fit_every_cache` (every power-of-two cache to 32,768 and odd ones accepted
by `checked`, the measured sets pinned); step224's long-context gates (card 0, the shared `score_cap`).

## W2: a capture's programs in the program cache: the capture clear kept, packing killed (2026-11-19, card 0)

The roadmap box "a capture's programs packed, not first fit" (item 2 of the short-chunk follow-ups). Performance
contract, the 1.7B, `traced_generation_stream_ceiling`, host-timed, 16 new tokens. Two meters were added first: a
program-cache log (`TT_GEN_PROGRAM_LOG=<file>`, every unit's placements, restores, holds and evictions, written
also when a build fails) and the program bytes a generation restores (now reported a prompt by the bench).

**The offline replay could only check itself.** `program_cache::replay` ran a recorded log again under another
placement policy (1,024-position cache, buckets to 512, 291M events on 120 units). Under the recording's own policy
it reproduced the recording (every placement at its address, 147.64 MB restored as recorded; its leftover
"unmapped" events were releases of addresses the recording had already evicted, no-ops there too). Under any other
policy it diverged: a refusal makes the session clear the cache and retry, or take another candidate, and that
reaction is not in the log. It predicted `Packed` would restore 133.26 MB; live, `Packed` restored 153.60.

**`Packed` live (killed).** A capture's programs packed below the region's end or below a protected program,
evicting the fewest held bytes. It placed the candidates first fit refused, and cost the traces' restores:

| prompt, ms | first fit (`1795038151`) | `Packed` (`1795039043`) |
|---|--:|--:|
| 128 | 27.86 | 31.17 (+11.9%) |
| 256 | 44.49 | 46.21 (+3.9%) |
| 512 | 85.53 | 84.06 (-1.7%) |
| 1,000 | 195.28 | 201.50 (+3.2%) |

**A refusal in the bench's second build, and the fix: a capture begins in a cache cleared of what no trace
holds.** The bucket table's 1,024-cache cell with chunks to 512 failed once (`1795037344`; it passed twice on
rerun). The bench builds a generator twice; the second build reuses the first's measured blocks and kept the
dropped first build's program addresses (they were hits wherever they lay, and the capture protected them there).
Its programs spread over the cache, 122 KB free in runs of at most 7 KB, and a product's 24 KB list was refused.
`Session::begin_capture` now calls `clear_unheld` on every unit (the queue is synced there, so nothing in flight
names an unheld program). ttsim gate `step22::a_capture_leaves_its_free_space_in_one_run` (watched failing without
it). A/B, ABBA by process, 4 runs a side, medians:

| host ms | without (`1795042295`, `1795043781`, `1795044261`, `1795045718`) | with (`1795042808`, `1795043294`, `1795044742`, `1795045230`) |
|---|--:|--:|
| 1.7B prefill, 32 tokens | 18.48 | 18.50 (+0.1%) |
| 1.7B prefill, 128 tokens | 27.71 (27.58-28.71) | **26.49** (26.46-26.76; -4.4%, every run apart) |
| 1.7B prefill, 256 tokens | 44.04 | 44.03 |
| decode step, 32 / 128 / 256 | 7.81 / 8.28 / 8.77 | 7.82 / 8.26 / 8.75 |
| ViT-Tiny, traced | 7.260 | 7.248 |
| ResNet-18, traced | 10.970 | 10.945 |

The blocks chosen differ from process to process in both arms alike, so the gain is not a block. **It is restores:**
with the restore meter, one run a side (`1795046288` without, `1795046694` with), a 128-token generation restores
0.99 MB of programs against 1.85, and a 256-token one 2.13 against 1.98 (its prefill unchanged). Kept: the
default.

**BestFit and TopDown live (killed)**, on top of the capture clear, one run each:

| policy | 32 | 128 | 256 tokens, ms | restored MB at 128 / 256 |
|---|--:|--:|--:|--:|
| first fit (the A/B's "with") | 18.50 | 26.49 | 44.03 | 0.99 / 2.13 |
| BestFit (`1795047111`) | 18.55 | 26.96 (+1.8%) | 43.11 (-2.1%) | 1.44 / 1.39 |
| TopDown (`1795047509`) | 18.67 (+1.0%) | 26.48 | 44.25 (+0.5%) | 0.79 / 2.37 |

Each wins one prompt and loses another, as its restores move. **A replay pays ~1.25 ms a MB of programs restored**
(~0.8 GB/s; the capture clear at 128 tokens -0.85 MB / -1.07 ms, BestFit at 256 -0.74 MB / -0.92 ms): a generation
restores 0.8-2.4 MB, 1-3 ms of a 26-44 ms prefill, and which traces' programs overlap decides it, not a placement
rule. That is the lever left (a roadmap box), not packing: `[4,8,12]` at 128 rows would save ~0.8 ms and a policy
that admits it costs more in restores.

Deleted with this: `program_cache::Policy` (`BestFit`, `TopDown`, `Packed`), the bench's `TT_GEN_PROGRAM_POLICY`,
`burn_tt::set_program_policy`, the replay and its probe. Kept: the log, and the restore meter. Rows in
[failed-approaches.md](failed-approaches.md).

## W2: short-chunk follow-ups: `gate|up`'s choice, `A`'s request bound, and 512 / 1,024-token chunks (2026-11-17, card 0)

The next items after P0 (below), and the owner's question whether larger prefill chunks fit. Performance contract,
the 1.7B, `traced_generation_stream_ceiling`, host-timed. A new meter: `tensor::measured_trials`, every candidate
a measurement timed and every one refused. `TT_GEN_MEASURED_TRIALS=1` prints them beside each measured choice, and
every refused candidate is now named with its cause, not only the first.

**Why the model runs `gate|up` on a slower block: two causes.**
- **At 128 rows, the program cache's fragmentation.** The model's capture refuses `[4,8,12]` (`1794942089`,
  `1794943173`): "the list needs 41,232 bytes in 7 programs; the capture in progress holds 64,864 of its 245,760
  bytes, and the largest run it leaves is 14,960". Three quarters of the cache are free, but the capture's own
  programs are spread through it, placed first-fit into gaps that other traces' programs left and then lost, so no
  run is long enough for the block's largest program. A fresh process has the room. `down`'s `[3,16,4]` /
  `[3,16,5]` meet the same refusal (35,264 bytes). What it costs: `[4,8,12]` 165.5 against `[4,12,9]` 200.6 us
  (P0's spans), ~35 us a layer, **~0.8 ms of a 128-token chunk (~3%)**. Not built: packing a capture's programs
  (rather than first fit) trades against the restores other traces pay at replay, so it needs its own bound.
- **At 256 rows, the candidate list.** Even a fresh process's climb never reaches `[4,8,9]` pulled: `[4,4,9]`
  pulled is listed, and its `K` steps 5 and 6 gain nothing, so the climb stops before 8. **Fixed:** `([4, 8, 9],
  true)` joins `tensor::SHORT_MEASURED_BLOCKS`. The model now chooses it, 249 us against `[8,4,7]`'s 309 (measured).

| host ms, A/B by process | old list (`1794949741`, `1794951131`) | with `[4,8,9]` pulled (`1794948335`, `1794949023`, `1794950438`) |
|---|---|---|
| 1.7B prefill, 256 tokens | 45.47, 46.03 | 44.22, 44.03, 44.19: **1.036x** (5,795 tokens/s) |
| 1.7B prefill, 128 tokens | 27.81, 27.95 | 27.28, 27.53, 27.96 (the same choice) |
| decode step, 128 / 256 | 8.28 / 8.75, 8.23 / 8.71 | 8.24 / 8.72, 8.22 / 8.73, 8.22 / 8.68 |
| ViT-Tiny, traced | 7.241, 7.236 | 7.253, 7.292, 7.227 (+0.25%) |
| ResNet-18, traced | 10.657, 10.632, 10.838 | 10.817, 10.860, 10.822, 10.864 |

ResNet-18 cannot be moved by it. No ResNet question times `[4,8,9]` in either arm (trials, `1794952049` /
`1794952318`): its short products are 2 tile rows, or 8 tile columns, and the block folds to the listed `[4,4,9]`.
Its 10.63-10.86 ms is the measurement's own spread between processes (near ties choose differently: the two A runs
differ in `[2,144,16]`'s block), worth knowing beside any ResNet-18 A/B. `step245_measured_block` checks the
trials kept (ttsim; card 0 4 of 4, `1794952416`).

**`A` read a row a request, bounded** (`silicon_bench_memory::mover_gather_rate`, `--profile`, `1794941983`): an
`A`-only interleaved strip costs **304 cycles a 2,112-byte tile**. A strip whose weight is read a column a request
costs 191 a tile overall, ~92 for the weight's share, the rate an `A` laid by row would read at. With each product's
`A` tiles a unit and P0's `A`-skip savings, the bound at 128 rows on the model's blocks is `qkv` ~27, `o` ~16,
`gate|up` ~52 (~6 on `[4,8,12]`), `down` ~54 us: **~100-150 us a layer, 2.5-3.6 ms of a 25.9 ms chunk (10-14%)**.
It needs every activation writer to lay `A` by row, the large build the backlog box names. Not started: the owner's
call.

**512- and 1,024-token chunks fit, and pay.** A 2,048-position cache, 16 new tokens, prefill in ms:

| prompt | chunks up to 256 (`1794942490`) | up to 512 (`1794943173`) | up to 1,024 (`1794946718`) | 1,024 only (`1794946004`) |
|---|--:|--:|--:|--:|
| 128 | 28.35 | 28.31 | 27.38 | |
| 256 | 46.01 | 46.20 | 45.03 | |
| 512 | 97.68 | **85.49** (1.14x) | 87.65 | |
| 1,024 | 224.6 | **193.9** (1.16x) | 194.7 | **185.0** (1.21x) |
| 2,000 | 588.0 | 513.3 (1.15x) | **495.5** (1.19x) | |

Decode steps are the same in every column (8.2-8.8 ms to 256 positions, 9.9 at 512, 18.2 at 1,024+). A prompt is fed
as today: chunks of the largest bucket, then the smallest that covers the rest (`generate::schedule`). The
bench's default buckets stay 64 / 128 / 256 over a 512-position cache. The 1,024 chunk is 185.0 ms as the only trace
and 194.7 beside every other bucket's traces: more traces, more programs restored a replay.

**A defect met, not yet reproduced.** The first run with every bucket to 1,024 (`1794944223`) failed its build. A
candidate's run during the 1,024-row measurement failed. Its recovery reset four tiles of one row, found wedged in
`Src` and fed, and a reset makes every trace captured before it stale, the 1,024 chunk's capture included. The
same configuration passed twice since (`1794946004`, `1794946718`). The failing candidate was not named then; every
refusal now is. Recovering in place would need a reattach (an attachment's error is sticky).

## W2: short-chunk products mapped before building: spreading refuted, `A`'s cost the lever (2026-11-17, card 0)

Roadmap W2's box "Short-chunk products", P0: measurement only, because earlier attempts to spread the work lost. The
probe `silicon_probe_performance_contract::prefill_map` (`--profile` build, performance contract: BF16 `A`, BFP8 `B`,
HiFi2) takes the 1.7B's four products at 128 and 256 rows, one process a shape (`1794928260`, `1794928577`,
`1794929427`, `1794931467`, `1794931867`, `1794932716`, `1794935246`, `1794938195`, at `ca5de20` plus the probe). For
each shape it times:
- every block a measured choice can reach, as the measurement times it: 814-1,560 blocks a shape, none refused;
- a shortlist (the process's own choice, the best reachable, the best three on 88+ units, and the model's own block),
  each with nothing skipped, `A`'s gathers skipped, and every gather skipped.

**Which number to trust.** The measurement chooses blocks by a slope: copies back to back, less one copy. Barrier
pruning merges copies that do not depend on each other into one op of the trace, so the slope never pays a barrier.
A product in a chunk does. On the model's own blocks the slope is **12-26% under the chunk's span** (`1794886832`).
The probe also times each copy after the first in a trace with pruning off (`later`), each behind a barrier as in a
chunk. That is within 0-9% of the chunk for `qkv`, `gate|up` and `down` at both sizes. `o` is 16-18% under: in the
chunk its `A` is attention's output. Every number below is `later`, us. The skips do what they claim (`A`'s bytes ->
0 with `B`'s unchanged, then both -> 0).

| a layer, us (sum of the four products) | 128 rows | 256 rows |
|---|--:|--:|
| the model's own blocks (the chunk's spans) | 576 (615) | 840 (868) |
| the best block of all, every gather | **535** | **762** |
| the best on 88+ units, every gather | 668 | 811 |
| the best on 88+ units, `A`'s gathers skipped | 498 | 564 |
| today's narrow blocks (26-64 units), `A`'s gathers skipped | **336** | 592 |
| narrow, no gathers | 274 | 550 |
| 88+ units, no gathers | 172 | 312 |

| 128 rows, `later` us (units) | today | 88+ units | today, no `A` | 88+, no `A` | today, no gathers |
|---|--:|--:|--:|--:|--:|
| `qkv` [128,2048]@[2048,6144] | 102.8 (32) | 125.3 (96, pulled) | 64.1 | 83.6 | 60.4 |
| `o` [128,2048]@[2048,2048] | 61.9 (32) | 77.8 (88) | 38.8 | 48.8 | 24.0 |
| `gate\|up` [128,2048]@[2048,16384] | 165.5 (43); the model's [4,12,9] 200.6 | 213.3 (114, pulled) | 125.8 | 197.1 | 113.3 |
| `down` [128,8192]@[8192,2048] | 204.6 (44) | 252.0 (88, pulled) | 107.6 | 168.3 | 75.8 |

**What it says** (the plan's decision gate; 3% of today's 25.9 ms chunk is ~32 us a layer):
- **Spreading the work loses again.** At 128 rows the best blocks on 88+ units are slower than today's with every
  gather (668 against 576) and with `A`'s gathers skipped (498 against 336). A narrower row block re-reads the
  weight (`o` at 88 units reads `B` twice), and the pulled ones pay for `A`'s handoff even when `A`'s bytes are 6x
  fewer (`down` pulled: 6.5 MB of `A`, yet 78 us comes back without it). At 256 rows only `gate|up` gains from more
  units (below). An "every unit" build is not supported. The gather-free kernel (172 / 312 on 88+ units) is the only
  place the grid pays, and it is not reachable while the operands still have to be read.
- **`A`'s reads on today's blocks are the lever:** 576 -> 336 us a layer at 128 rows with them free (bound -5.8 ms, a
  22% chunk), 840 -> 592 at 256 (-6.0 ms, 14%). The gather-free kernel is well below both (274 / 550), so the kernel
  is not the bound. These products already read GDDR at 250-420 GB/s, `A` and `B` together (`down`: 85 MB in 205
  us). How much of `A`'s cost is per-request and how much is bytes is not known yet: `mover_gather_rate` bounds
  the first (the backlog box "`A` laid by row, read a row a request").
- **The model's `gate|up` runs a slower block than the best.** A fresh process measures `[4,8,12]` (151.8 us slope,
  165.5 later); the model's capture measures and keeps `[4,12,9]` (171.4 slope there, 200.6 later), with no candidate
  refused. At 256 rows the best is `[4,8,10]` pulled on 104 units (253.1), the model's `[8,4,7]` (323.5). The best
  block of all over the model's: 41.7 / 77.7 us a layer (**~1.0 / 1.9 ms, 3.9 / 4.4% of the chunk**), nearly all
  `gate|up`'s. Not yet known: whether the model's arena leaves those blocks out, or its context times them slower.
- **Today's multicast does not engage** at these shapes (`TT_OPERAND_REUSE=mcast TT_CONTRACT_GRID=10x12`,
  `prefill_products`, `1794939310`): the measured choice keeps the same unicast blocks, `A`'s bytes unchanged.

**Decision (recorded before any build):** P1b ("`A` once over every unit") is not built: the occupancy half of it
loses at 128 rows with or without `A`. Two cheaper items clear 3%, both probes before code:
1. why the model's capture chooses `gate|up`'s slower block (its arena or its timing), then fix the choice;
2. `A`'s per-request cost, bounded with `mover_gather_rate`, before the "`A` read a row a request" build.

## W2: the KV cache's chunk write as whole tiles (2026-11-17, card 0)

Roadmap W2's box from the 1.7B's profile (below): a prefill chunk's keys and values went through `SCATTER_ROWS` as
32-byte face-row writes, 192 / 377 us a layer at 128 / 256 tokens. **The change** is in the record's write expansion
alone (`record::expand_for`, shared by NC's firmware): a 32-index batch that is one whole tile row (32 consecutive
indices from a multiple of 32, each written by this record) goes as one `op::WRITE` of the tile's data per column,
from the staged value tile (already the destination's bytes in face order) to the cache tile. Anything else (decode's
one index, 16-token buckets, a misaligned start, a gap, a repeat) takes the row path as before. The decision is made
on the card from the indices in L1, because a replay's start position is a trace input. There is no new record and
no host change.

**Gates:** the record test `scatter_rows_writes_a_whole_tile_row_as_tiles` applies the writes to a byte model of
GDDR. It covers aligned starts 0-96 in F32 and BF16, with and without a range; row-path cases at starts 36 and 48,
31 indices, a gap, a swapped pair and a split batch; and, as a negative control, tile writes forced at start 36 that
fail the byte check. A 16-aligned bug got past the first version, and start 48 was added to catch it. `step189`'s
`a_chunk_s_rows_land_whole_at_any_start_a_replay_finds` replays one trace at every aligned and 16-misaligned start,
for F32 and BF16 caches of 1 and 4 tile columns, bit for bit, on ttsim and card 0. Silicon `1794879638`: 43 of 43
(`step189`, `step199`, `step273`, `step187`, the `step269` smoke, `step12_mnist`). `dm_nc` has 1,652 bytes free in
the tightest build.

**Prediction (stated before building):** a layer's write 192 / 377 -> at most 40 / 70 us, and the prefill at least
1.12x / 1.15x at 128 / 256 tokens. Kill if a layer's write is not under 100 us or the gain is under 3%.

**ABBA, end to end** (`traced_generation_stream_ceiling`, `TT_GEN_PROMPTS=32,128,256 TT_GEN_CHUNKS=64,128,256`,
performance contract, card 0). The firmware was swapped with `TT_FIRMWARE_OVERRIDE` from two worktrees at paths of
equal length (the embedded source path moves the images' layout otherwise):

| ms, host-timed | 32 tokens | 128 | 256 | decode step 32 / 128 / 256 |
|---|--:|--:|--:|---|
| parent (A) `1794880224` / `1794881482` | 20.49 / 20.38 | 31.68 / 32.67 | 53.51 / 53.42 | 7.87 / 8.30 / 8.75; 7.79 / 8.23 / 8.71 |
| tile write, host and firmware `1794882068` | **18.48** | **27.99** | **45.31** | 7.81 / 8.26 / 8.72 |
| speedup | 1.11x | 1.15x | 1.18x | unchanged |

That is **4,573 tokens/s at 128 tokens** (3,978 on the parent), 1,732 at 32 and 5,650 at 256. The two firmware-only
B arms (`1794880649`, `1794881055`) agree on every cell whose products were fully measured: 18.46 / 18.50 at 32,
27.76 at 128, 45.94 at 256. Their other cells ran some products on `Auto`'s block (below).

**Profiled** (`1794886832`, the 2026-11-16 command): a layer's write **192.6 -> 29.3 us** at 128 tokens and
**377.3 -> 48.8** at 256 (6.6x / 7.7x; 36 / 43 GB/s for 1 / 2 MB, still on 64 units). Its control time went 2,108 ->
165 us a chunk and the writer's wait 2,063 -> 109. The chunk on the card is **29.6 -> 25.9 ms** and **50.0 -> 42.1**.
The whole difference is the write's; nothing else moved. The prediction is met and the kill does not fire. Qwen3.5's
16-token chunks and every decode step never qualify: they test the batch and take the row path unchanged. The
Qwen3.5 A/B was not run.

**A measured choice no longer ends at a candidate that does not capture.** Two of the B arms' cells were slow
because `Session::measure_product` returned at the first candidate whose timing trace failed to capture ("a
measured candidate did not capture"), leaving the whole product on `Auto`'s block for that process. In those cells
that was `down` at 128 and 256 rows and `gate|up` at 128: `down` at 128 rows ran `[2,2,3]` for `[2,12,3]`. The same
line is in earlier runs (`1794639138`, `1794641348`, `1794755772`, `1794757160`), so some past prefill numbers carry
it. The measurement now skips such a candidate, says which and why on stderr, and fails only if no candidate
captures. The probe `silicon_probe_performance_contract::prefill_blocks_capture` timed every block a climb can reach
alone (`1794882561`): all 3,310 blocks of `down` at 128 / 256 rows and `gate|up` at 128 captured. A refusal
therefore depends on what the model holds while it measures, not on the block. `step245_measured_block` passes on
ttsim (5 of 5) and card 0 (4 of 4, `1794887658`).

## Qwen3.5-4B's prefill and decode by op class (2026-11-16, card 0)

The 1.7B's breakdown (below), for the next model up. `TT_GEN_PROMPTS=128 TT_GEN_NEW=4 TT_GEN_SAMPLES=30 cargo
xtask bench --profile --device 0 --filter silicon_bench_models::qwen35_traced_generation` (run `1794870651`; safe
image, performance contract: BFP8 weights, the tied head the BF16 table, BF16 KV cache; chunks of 16, 512-position
cache, at `3e43e4a`). Every op covered: the chunk trace's 5,688 in 266 replays, the decode step's 1,074. A first run
with 12 samples (`1794869643`) covered only 3,368 of the chunk's ops; a 16-token chunk needs ~210 replays. Host
times under the profile image are not comparable; the card's spans are.

**Prefill: a 16-token chunk is 216.0 ms on the card**, so a 128-token prompt is ~1.72 s (~74 tokens/s; the 1.7B
prefills 4,025). Its trace has 5,688 ops, against the 1.7B's 522 for a 128-token chunk, because the DeltaNet
recurrence runs a token at a time (`qwen35.rs`, module documentation).

| class | ops | ms | % | barriers, ms | read, MB |
|---|--:|--:|--:|--:|--:|
| **the recurrence's small products** (`B` under 4 MB) | 3,457 | **125.6** | 58 | 27.2 | 5,434 |
| other element-wise | 1,201 | 26.9 | 12 | 3.3 | 1,990 |
| weight products (`B` over 4 MB) | 129 | 24.5 | 11 | 0.7 | 8,585 (`B` 5,326) |
| broadcast / expand / repeat | 356 | 14.8 | 7 | 4.3 | 193 |
| `cat` (96, ~142 us each) | 96 | 13.6 | 6 | 6.3 | 87 |
| norms | 393 | 9.5 | 4 | 1.0 | 212 |
| attention (`qk`, `pv`, softmax; 8 layers) | 56 | 1.1 | 1 | 0.2 | 115 |
| a chunk | 5,688 | **216.0** | | **43.1** | 16,615 |

- **The recurrence is the prefill.** About 9 small products a token a DeltaNet layer, each ~36 us, a fifth of it
  barriers. The chunk's bytes take 39 ms at 512 GB/s; it runs 5.5x longer.
- **Bound for a chunked (WY / chunkwise gated delta rule) recurrence:** the 126 ms gone entirely leaves ~90 ms a
  chunk (2.4x at chunks of 16). A chunkwise form also frees the chunk size, which the token-at-a-time trace holds at
  16 (5,688 ops already); at 64-128 tokens a chunk the weight products' 24.5 ms is shared by 4-8x the tokens.
- tt-metal's prefill for this model on the card is not measured.

**Decode: a step is 35.5 ms on the card** (`Step(256)`, 1,074 ops; host-timed unprofiled 34.8 ms, tt-metal 38.0 on
the card):

| class | ops | ms | barriers, ms |
|---|--:|--:|--:|
| weight products (5.3 GB at 404 GB/s; the head 2.9 ms of it, 1.31 GB at 457) | 129 | **13.2** | 2.6 |
| small products (the recurrence's) | 240 | 7.5 | 1.9 |
| norms | 306 | 6.2 | 0.5 |
| other element-wise | 224 | 5.0 | 0.6 |
| broadcast / expand / repeat, `cat`, attention, the pick | 175 | 3.6 | 0.3 |

- The weights take 10.4 ms at 512 GB/s; the step is 3.4x that. **The 945 ops around the weight products are 22.3 ms**
  (63%): the DeltaNet chain, ~25 ops a layer (roadmap, Models). Fusing it is the lever toward the bandwidth target,
  not the products.

## The 1.7B's prefill by op class, at today's contract (2026-11-16, card 0)

The last breakdown of a prefill chunk by op class (2026-10-31, below) predates the performance contract and every W2
change. Profiled whole: `TT_GEN_MODEL=smollm2-1.7b-instruct TT_GEN_PROMPTS=128,256 TT_GEN_CHUNKS=64,128,256
TT_GEN_SAMPLES=150 TT_GEN_NEW=2 cargo xtask bench --profile --device 0 --filter
silicon_bench_models::traced_generation_stream_ceiling` (run `1794868686`, safe image, performance contract: BFP8
weights, BF16 activations, a BF16 KV cache; 512-position cache, at `3e43e4a`). Every op covered (152 replays a trace,
none overflowed). The card's spans sum to the host's prefill: `Chunk { c: 128 }` **29.6 ms** a replay against
31.8 ms host-timed unprofiled (4,025 tokens/s, the scoreboard row); `Chunk { c: 256 }` **50.0 ms** (53.7 ms).

| class (ms, % of the chunk) | 128 tokens | 256 tokens | what binds |
|---|--:|--:|---|
| weight products (96 + the head) | 15.1 (51%) | 21.4 (43%) | few units, `A` re-read (below) |
| attention's products (`qk`, `pv`) | 1.3 (5%) | 2.8 (6%) | |
| **the KV cache's row scatter** (24, `scatter_nd` x2) | **4.6 (16%)** | **9.1 (18%)** | 192 / 377 us a layer for its keys and values (1 / 2 MB) on 64 units: ~5 GB/s, control 46-70% of it, B waiting for its writer the rest |
| softmax and its scale | 2.2 (7%) | 7.0 (14%) | 74-284 GB/s; grows with the chunk's scores |
| norms (`rms_norm`, 97) | 3.1 (11%) | 3.6 (7%) | one `rms_norm` a layer reads at 33 GB/s (44% kernels) |
| `silu * mul` | 1.2 (4%) | 2.9 (6%) | kernels 60-68% |
| rope, adds, reshapes, the rest | 2.1 (7%) | 3.3 (7%) | |
| of which barriers, over all ops | 2.9 (10%) | 3.0 (6%) | 522 ops a chunk |

**The products, a layer at 128 tokens** (`ops.tsv`; BFP8 weight bytes in brackets):

| product | units of 120 | us | `B` read, MB | `A` read, MB |
|---|--:|--:|--:|--:|
| `qkv` (13.4) | 48 | 112 | 14.2 | 26.0 (the 0.5 MB `A`, 50x) |
| `o` (4.5) | 32 | 75 | 9.4 (2.1x) | 17.0 (34x) |
| `gate\|up` (35.7) | 57 | 210 | 37.7 | 30.8 (59x) |
| `down` (17.8) | 44 | 210 | 37.7 (2.1x) | 47.6 (the 2.1 MB `A`, 23x) |
| a layer | | **607** | 99 | 121 |

A layer's weights take 139 us at 512 GB/s, so the products run 4.4x off their bandwidth floor. At 256 tokens they
use 32-74 units, read `o`'s weight 4.2x and the others' 2.1x, and take 868 us a layer. The head (the BF16 table, the
last row only) is 0.5 ms at ~417 GB/s.

**What it says:**
- **The KV cache's write is the cheapest large item.** It writes 1-2 MB a layer through `SCATTER_ROWS` in 32-byte
  face-rows, a row at a time (`FixedWrite::write`, position-major). A chunk's rows are consecutive positions,
  tile-aligned when the chunk starts at a multiple of 32, so the same bytes could go as whole tiles: at even 200 GB/s
  ~10 us a layer. Bound: up to **-4.4 / -8.8 ms**, a 128-token prefill 29.6 -> ~25 ms (1.18x), 256 -> ~41 ms (1.21x).
- **The products are bound by occupancy and `A`'s re-reads, not by the GEMM kernel.** At `m` = 128-256 a product's
  blocks fill 32-74 of 120 units, and each column block re-reads the whole `A` (2.9 GB of `A` a 128-token chunk for
  ~87 MB of activations). Holding `A` once (multicast along rows, or an `A` resident in L1, as W2 does for H1) and
  spreading the blocks over the grid (split `K`, or narrower column blocks) approach the weights' 139 us a layer:
  up to -11 ms at 128 tokens.
- **Together they reach tt-metal's ~18 ms TTFT at 128 tokens** (29.6 - 4.4 - ~7 for products at 2x). The norms,
  softmax and barriers (~8 ms) are next.

## W2: `A`'s reads inline beside a weight read by column (2026-11-15, card 0)

Roadmap W2, "`A`'s reads inline beside a `B` read by column". The owner chose this, the cheaper route to the senders'
ceiling, over the gather-ahead (W2 (2), deferred with its prerequisites in the roadmap). Performance contract,
release, safe image, card 0, against the parent `376d4ad` in the same session.

**Changed** (`record.rs`, `expand_for`'s `GATHER` arm): a record whose `B` is read and marked `REF_L1_BY_COLUMN`,
beside an interleaved or resident `A` with no mark, no longer goes out of line. Its span is checked first
(`gather_span`, before any read), `A`'s tiles take the inline loop (`Sink::read`, the planned request), and the
span's pieces are read after them out of line (`gather_span_reads`). The same entries in the same order: the record
test `an_a_beside_a_b_laid_by_column_is_read_inline` compares them with `gather_by_column`'s and counts `A`'s reads
in `Sink::read` (watched failing with the old condition). `dm_b`'s `run_record` grows 264 bytes; its room at the tightest (profile + encoded-guard) is 3,964 bytes, from 4,440. Gates: `step172` / `step173` in all three read modes, `step229` / `step274` on ttsim and card 0, `step12_mnist`, smoke 1,312 / 1,312.

A first version checked the span and then built it again after `A`'s reads (two `BSpan::of_columns` a record): the
strip got slower, 197.7 -> 206.0 cycles a tile (`1794754413` against `1794754722`). Building it once and holding
it across `A`'s loop fixed that.

**Measured:**
- **`mover_gather_rate`** (profile image; strips of 7 x 4 `A` tiles beside 4 x 8 `B` tiles, cycles a tile's bytes):
  `B` by column read a column a request 197.7 -> **191.3** (`1794754722` -> `1794755732`). The untouched cases
  moved +0.5% (interleaved 258.8 -> 260.2, resident 302.5 -> 304.3): code placement.
- **H1 `[2048,2048]@[2048,16384]`, BF16-HiFi2 / BF16 x BFP8 LoFi**, at `[8,4,9]` both:
  - default (pull, 120 units): 70.4 / 98.5 and 70.5 / 98.1 on the parent (`1794758100`, `1794754743`) -> **70.2 /
    99.2** (`1794757820`): flat / +0.7-1.1%;
  - multicast (`TT_OPERAND_REUSE=mcast`, 10x12): 78.9 / 94.8 and 79.1 / 95.2 (`1794758231`, `1794754870`) ->
    **79.7 / 96.2** (`1794757949`): +0.7-1.0% / +1.1-1.5%. The "every sender's reads skipped" row is 85.6 / 100.7,
    so 7% / 4% remain.
- **The 1.7B, BAB** (new `1794755772` / `1794757160`, parent `1794755008` / `1794756462`): decode 7.827 / 8.249 /
  8.751 -> 7.842 / 8.254 / 8.727 ms (within 0.2%); prefill 1,560 / 3,962 / 4,758 -> 1,566 / 3,960 / 4,767 tokens/s
  (one new run's 3,098 at 128 tokens, a one-off, left out).

**Against the bound:** predicted ~7% of `A`'s gather, a product's ~2%; measured 0-1.5%. Below the 3% that Parts 2
and 3 of the plan were held to, but a default with no regression and the owner's chosen route, so it stays.

**What is left of the senders' reads is `A`'s per-tile cost:** without `A`'s gathers the default LoFi runs 125.4
against 99.2. Reading `A` a row a request, as `B` now is a column, needs `A` laid by row: every activation writer
changes (backlog).

## W2: block gathers read a weight a column a request (2026-11-14, card 0)

Roadmap W2's "the gather's remaining ~160 cycles a tile". Performance contract, release, safe image, card 0.

**Bound first** (`silicon_bench_memory::mover_gather_rate`, profile image, `1794637454`; strips of 7 x 4 `A` tiles
and 4 x 8 `B` tiles, cycles a tile's worth of bytes):

| case | cycles |
|---|---|
| both interleaved, inline (the plain product's) | 259.9 |
| `B` by column, a tile a read (block products on a weight, out of line) | 283.9 |
| `B` by column, a column a request (`BSpan`) | 197.6 |
| `B` resident and by column (an `A` sender beside a weight; out of line) | 325.5 |
| `B` resident and interleaved (inline) | 304.4 |

Less `A`'s share, `B` costs ~248 cycles a tile read a tile at a time, ~221 interleaved inline, and **~86** by
column. `B` needed no new layout: weights are already stored by column (`TT_WEIGHT_COLUMNS`); only one-row products
read them so.

**Built:**
- **Block products take a by-column weight into L1 by column.** `Microkernel::by_column` (new) tells the lowering
  which operand the body takes so, and the lowering marks only those gathers `REF_L1_BY_COLUMN`, so the kernels and
  the mover cannot disagree. `Mma` says so for a one-row product (as before) and now for `Schedule::BlockStream`.
- **The block kernels step `B` by column** (`BlockStreamLayout::b_by_column`, `b_index`; `chunk` names the pairs):
  - unrolled: through `chunk`;
  - looped: its two strides swapped;
  - subblocked: a `K` row's first column in GPR 49, so each `K` step is two independent adds and none negative.
    `SUBDMAREG` would be one add, but ttsim refuses it, and `ADDDMAREG`'s wraparound is unverified.
- **A record reads its operands' layouts only where it reads them** (`record.rs`): a resident by-column operand no
  longer sends the record out of line (a multicast `A` sender beside a weight reads `A` inline), and a resident `B`
  may carry the mark, which names the order its slots hold.
- **Gates:**
  - `matmul::order`: the subblocked and looped kernels pack the by-column chunk's canonical order under the
    adversarial interpreter, and row-stepping kernels miss it;
  - `step229`'s and `step274`'s new by-column tests, bit for bit against the unblocked path, on ttsim and card 0.
    Each was watched failing with the kernels stepping by row; step274 first did not fail, because it compared
    two blocked products, so it now compares against the unblocked path too;
  - a record test that a resident by-column `B` keeps `A`'s reads in `Sink::read` (watched failing on the old
    condition);
  - `step172` / `step173` in safe, `fast-reads` and `encoded-guard`;
  - `step12_mnist`, 8/8;
  - `dm_b`'s room at its tightest (profile + encoded-guard) is 4,440 bytes.

**H1 `[2048,2048]@[2048,16384]`**, against the parent `231aaf2` in the same session, BF16-HiFi2 / BF16 x BFP8 LoFi:
- **Default (pull, 120 units):** 69.3 / 92.0 (`1794638828`) -> **70.7 / 98.7 TFLOPS** (`1794638523`). Without `A`'s
  gathers 72.7 / 126.8: `A` is now the larger share of the gathers.
- **Multicast** (`TT_OPERAND_REUSE=mcast`, 10x12): 74.2 / 89.1 (`1794638976`) -> **79.3 / 95.3** (`1794638654`), at
  `[7,4,9]` / `[7,4,11]` both times. HiFi2 multicast is above the default for the first time. The 65.2 / 70.1
  quoted before were at the unstable block choice (the entry below). The "every sender's reads skipped" row is
  86.5 / 101.9 against 85.6 / 101.2: the product is now within 8% / 6% of it.

**The 1.7B, ABBA** (new `1794639138` / `1794641348`, parent `1794639831` / `1794640576`): prefill 1,377 / 3,757 /
4,451 -> **1,562 / 4,025 / 4,768 tokens/s** at 32 / 128 / 256 tokens (+13.4 / +7.1 / +7.1%); decode step 7.864 /
8.253 / 8.739 -> 7.833 / 8.253 / 8.737 ms (unchanged). The bench's captures are ~60 s faster (489 against 550 s).

**Next:** `A`'s reads. A gather that reads both operands still goes out of line for `B`'s mark, so `A` takes the
per-entry path (325 against 304 cycles a tile alone). Then `A` laid by row.

**The gather-ahead's bound, after this** (roadmap W2 (2); `TT_CONTRACT_PIPELINE=1`, `--profile`, multicast on 10x12,
`1794644501`; LoFi only, since HiFi2's log overflowed):
- The slowest sender, per batch of 64: its strip read 7.3 us (467 us), then its wait for the other operand's strips
  11.2 us (716 us), in series. The kernel takes 14.5 us (929 us) and T0 starves 9.0 us (577 us). Over all units:
  `pipe` 1,515 us against an `ideal` of 1,221.
- Hiding every sender's read behind its wait is worth at most the "every sender's reads skipped" row: 85.6 / 101.2
  against 79.3 / 95.3, so **+7.9% / +6.2%**.
- The meter cannot isolate T0's pop from T2's push (`kernel` spans both), so the consumed-to-packed tail the guard
  would recover is unmeasured. Reordering puts `push(c)` behind `gather(c + 1)`, which starts only once chunk
  `c - 1` is consumed, so T0 may wait a strip read a batch: the hazard that lost 53.1 / 56.2 under the packed guard.
- The same ceiling is also reachable without the reorder, by making the senders' reads cheaper: `A`'s reads
  inline beside a `B` span, then `A` laid by row.

## W2: a stable measured block choice (2026-11-14, card 0)

Roadmap W2's "the measured block choice is noisy". Performance contract, release, safe image, card 0.

**What was wrong.** It was not timing noise but path dependence. `Session::measure_product` timed the listed
candidates once each, climbed from the fastest of them over `tensor::block_stream_neighbours`, and kept the climb's
end. H1 `[2048,2048]@[2048,16384]` BF16 x BFP8 LoFi has two basins: `[8,4,9]` (~1,470 us) is reached only from the
second-fastest listed candidate. When one replay put a candidate of the other basin first, the climb ended at
`[6,4,12]` (1,673 us). Five processes before the change (`1794620093`-`1794620711`) chose `[8,4,9]` four times (92.7-93.8
TFLOPS) and the other basin once (79.6, `1794620384`).

**Changed** (`measure_product`, `session.rs`; constants beside `MEASURE_MOST`, which rises 40 -> 64):
- **Several starts** (`MEASURE_STARTS = 3`): a climb from each of the three fastest listed candidates, each stepping to
  the best of its own timed neighbours. Every candidate is timed at most once.
- **Near ties timed again** (`MEASURE_TIE = 3%`, `MEASURE_FINALISTS = 3`, `MEASURE_ROUNDS = 3`): the timed candidates
  within 3% of the best are timed twice more, and the median of the three decides.
- Host gates (`step245_measured_block`, ttsim 5/5): the climbs' order, timing each neighbour once; a choice reached
  only from the second listed candidate; and a near tie whose lucky first time loses on the median. Each new test was
  watched failing on the old code. On silicon: `step245` (`1794627226`) and `step12_mnist`, 8/8.

**H1 after, five processes** (`1794628263`, `1794628413`, `1794628555`, `1794628692`, `1794628816`; both probe tests,
so ten questions a fidelity):
- **LoFi:** `[8,4,9]` in 10 of 10 questions, **92.0-92.6 TFLOPS**.
- **HiFi2:** `[8,3,9]` 5, `[9,3,9]` 3, `[8,2,9]` 1, `[10,4,7]` 1, at 68.8-69.5 TFLOPS. These are a tie within 1%, so the
  choice among them does not move the product.

**The 1.7B, ABBA** (`TT_GEN_MODEL=smollm2-1.7b-instruct`, new `1794634380` / `1794636512`, parent `a55a6c4`
`1794635151` / `1794635818`): decode step 7.850 / 7.847 against 7.805 / 7.877 ms at 32 tokens, 8.767 against
8.743 (mean) at 256. Prefill 4,482 / 4,438 against 4,473 / 4,485 tokens/s at 256. Every difference is inside the
parent's own spread (its two decode runs differ by 0.9%). Decode's one-row products are not measured, so they
cannot move. The chunk products' choices still differ between runs; they are near ties, and prefill does not move.

**Its cost.** The bench's first capture takes ~65 s longer (`traced_generation` 554 against 487 s). The H1 probe
takes ~70 s against ~45 s. Build time is not a target; the cross-process cache of choices stays roadmap W8's box.

## The movers' per-chunk code placement, tried and reverted; what moved the plain product (2026-11-14, card 0)

**Reverted the same day:** the code below was removed (the images are again the entry below's, `dm_b` checked byte
for byte); the cache geometry probe, `TT_FIRMWARE_OVERRIDE` and the probe's printed block choice stay. The premise,
the entry below's "placement moves a product by 20%", was the measured block choice, and the decode step's 1.5-2.1%
did not pay for ~3.1 KiB of B's image and ~2 KiB of NC's ([failed-approaches](failed-approaches.md)).

The entry below's "next": place B's per-chunk code on purpose. Release, performance contract, safe images, card 0.
Old images in the same tree and host build through `TT_FIRMWARE_OVERRIDE` (new, development only: the ELFs in a
directory replace this tree's, through the same instruction gate; checked byte for byte), the old ones being
`target/fw-size/safe`, the image the entry below kept.

**The cache's geometry first** (`probe_icache::instruction_cache_geometry_by_aliasing`, `1794619199`): 2-way,
16-byte lines, 128 sets, a miss ~6.9 cycles a line, a sequential prefetcher ("Instruction caches" below). Code fits
when no set holds more than two of its hot lines.

**Which entries run every chunk** (B's unit 0 over the 1.7B's decode steps at 64 / 256 / 512 positions,
`TT_PROFILE_DETAIL=full`, `1794619430`): `CB` 4,436, `READ_L1` 2,079, `RELEASED` 1,101, `LAUNCH` and
`KERNEL_WAIT` 954 each, `BARRIER` 819, `GATHER` 738, `READ_RUN` 423, `WAIT` 247, `READ` 171, `KERNEL` 150; the rest
under 30 (`POKE_RUN`, `SELECT_ROWS`, `FILL`).

**Built (and reverted):**
- **`exec` split** (mover.rs): the entries above (and NC's `WRITE`, `WRITE_L1`, `WRITE_L1_MCAST`, `CREDIT`) decode
  through per-op decoders (`Entry::decode_buffer`, `decode_kernel`, ...; `Entry::decode` delegates to the same ones)
  and run inline; every other entry leaves through one out-of-line call, `exec_cold`. B's `exec` 7,232 -> 2,552
  bytes, NC's 5,184 -> 1,980. Host test `the_per_op_decoders_make_what_the_general_decoder_makes` (each pairing
  against the general decoder over ~40,000 entries, a wrong pairing watched to disagree).
- **Record arms out of line** (`record::expand_for`): `SELECT_ROWS`, `SCATTER_ROWS`, `POKE_RUN`, and on B
  `READ_RUN`/`WRITE_RUN` and the pads, each its own function; each arm guarded to its direction, so B carries no
  write arm. B's `run_record` (now the `GATHER` arm) 10,524 -> 6,544 bytes.
- **`.text.chunk`** (`sections.x`): after the per-entry stretch, by subsection: the `dataflow` polls; a kernel's
  launch and wait, a pair's start and end, barriers and releases; the pump; then `run_record`, last. On the roles,
  `run_stream` and the pusher, so a streamed batch's code is the slot's first ~3.1 KiB (`role_t0` 3,164 bytes),
  checked at build time against the cache (`tt-firmware-images/build.rs`, watched failing at a 2,048-byte limit).
  `cargo xtask fw-size` printed every image's window and its fullest set.

**The plain product does not move** (`[2048,2048]@[2048,16384]`, every unit, TFLOPS, old A / new B):

| run | block chosen (HiFi2 / LoFi) | HiFi2 | LoFi | no gathers HiFi2 | no gathers LoFi |
|---|---|--:|--:|--:|--:|
| A `1794620093` | | 68.96 | 92.32 | 102.13 | 141.86 |
| B `1794620198` | | 68.79 | 93.43 | 113.47 | 143.96 |
| B `1794620287` | | 68.45 | 80.88 | 102.37 | 152.45 |
| A `1794620384` | | 68.88 | 82.30 | 102.28 | 152.61 |
| B `1794620526` | `[8,3,9]` / `[8,4,9]` | 69.09 | 93.46 | 113.32 | 145.65 |
| B `1794620611` | `[8,3,9]` / `[8,4,9]` | 68.42 | 93.25 | 113.41 | 145.54 |
| A `1794620711` | `[9,3,9]` / `[6,4,12]` | 69.11 | 80.94 | 102.40 | 152.54 |
| B `1794620812` | `[8,2,9]` / `[8,4,9]` | 67.80 | 93.35 | 92.35 | 146.58 |

The same image gives either of two values a column, and the value follows the block the process measured and chose
(the probe now prints it), not the image: LoFi `[8,4,9]` ~93, `[6,4,12]` ~81; no gathers HiFi2 `[8,3,9]` ~113,
`[9,3,9]` ~102, `[8,2,9]` ~92. Like for like, old and new are within 1%. **So the entry below's "B's code placement
moves products by up to 20%" was this choice, not placement.** And the choice itself is noisy: `1794620711` timed
`[6,4,12]` at 1,673 us and kept it, where `[8,4,9]` runs ~1,470 (roadmap W2).

**The 1.7B decode step is faster** (`traced_generation`, ms a step at 32 / 128 / 256-token prompts, ABBA, each its
own process; prefill tokens/s at 32 / 128 / 256):

| run | decode | prefill |
|---|--:|--:|
| A `1794620981` | 7.802 / 8.254 / 8.735 | 1,380 / 3,836 / 4,487 |
| B `1794621759` | 7.694 / 8.140 / 8.629 | |
| B `1794622467` | 7.615 / 8.112 / 8.598 | 1,410 / 3,895 / 4,515 |
| A `1794622987` | 7.842 / 8.277 / 8.758 | 1,392 / 3,841 / 4,491 |
| mean change | **-2.1% / -1.7% / -1.5%** | +1-2% |
| final tree, with the roles' batch code placed (`1794623768`) | 7.686 / 8.137 / 8.618 | 1,410 / 3,886 / 4,548 |

Every new run is below every old one. The roles' placement (the last row, built after the ABBA) moves decode by no more than the new runs differ from each other: it holds their batch code to the cache from now on rather than speeding today's. The decode step runs thousands of small entries a step on each unit (the count
above), and those are what the split shortened. Kill rule (under 2% on the plain product and under 0.5% on decode):
did not fire; reverted on its cost instead (below). `step12_mnist` 8 of 8 (card 0); `step172`, `step173` in both read modes and with `encoded-guard`
(ttsim).

**Image budget** (`cargo xtask fw-size`): `dm_b` safe 43,140 -> 46,260 bytes, the tightest (`profile` +
`encoded-guard`) 47,800 -> 50,980 (room 1,244); `dm_nc` `profile` 22,492 -> 23,812 (room 764); the roles
`profile` <= 6,480 (room 688). The out-of-line arms each carry their own copies of the helpers they share. Judged not worth
1.5-2.1% of the decode step, and reverted.

## W2: a cheaper gather, the send-ahead kept, and B's code placement (2026-11-14, card 0)

The entry below's "next", built. Performance contract, release, safe image unless named, card 0.

**Built:**
- **`dm::ReadPlan`** (tt-isa): a plain read of one request made into its NoC request in one step, with
  `Descriptor::decode`'s and `DramMove::new`'s checks, from what a record's reads share (the chip's channels, the
  tile, the ID). A host test holds it to that general path entry for entry, request for request and refusal for
  refusal (`a_read_plan_makes_what_the_general_path_makes`; the L1-end check removed, it fails).
- **`record::Sink`** (`expand_reads_into`): a `GATHER`'s whole-tile reads reach the sink as their words
  (`Sink::read`), not as entries; the default makes the same entries, so the host's expansion is unchanged
  (`tt-kernels`' tensor tests, entry for entry).
- **B's `PlannedReads`** (mover.rs `run_record`): each such read straight to the NoC; on the fast read path a run of
  them is one `noc::ReadBatch`, ended before any other entry and at the record's end. `Sink::entry` is out of line
  (below).
- **`silicon_bench_memory::mover_gather_rate`**: one tile, four records of a sender's strip pair (BF16 `A` 7 x 4 and
  `B` 4 x 8, every channel), against the same reads as plain entries, `LISTS` tracing, B's cap swept 8-64.
- **The send-ahead** (`multicast::writer_list`, the interleaving model on it): kept, now that the gather is cheaper.
- **The meter's cross-core allowance** (`profile_mode::CROSS_CORE_SLACK`) 64 -> 128 cycles: with the new read path a
  pair's first input push stamps its end 65-70 cycles after T0 saw it (`1794613736`), which dropped the batch as
  disordered (`silicon_profile_mode`); a join off by a batch is ~5,000 cycles off.

**A gather's tile read on one tile** (cycles a 2,112-byte tile; cap 8, the cap changes it by < 3%):

| Path | safe | `fast-reads` |
|---|--:|--:|
| before (`1794609313`, `1794609316`) | 386 | 374 |
| `ReadPlan` per entry | 298 | 279 |
| + `ReadBatch` (fast path) | | 272 |
| + `Sink::read` (no entry between) (`1794613522`, `1794613541`) | **260** | **241** |
| host-encoded plain reads, tight loop (for scale) | | 99 |

Taken apart on the fast image: making the requests without issuing them costs 136-220 cycles a tile, issuing ~50-100.
A row of a tensor's tiles as one tight loop of its own (`Sink::row`) measured 253-264 (no better: an `A` row is four
tiles, and the loop's call and cursor cost it back) and was reverted. What is left is per tile; fewer, larger reads
(a strip's tiles contiguous on a channel) are the next order of magnitude, a layout change.

**The multicast product** (10x12, `[7,4,8]`, H1 `[2048,2048]@[2048,16384]`, TFLOPS):

| | HiFi2 | LoFi |
|---|--:|--:|
| before (`1794581327`) | 61.9 | 67.7 |
| cheaper gather alone (`1794610158`) | 62.5 | 69.1 |
| cheaper gather + send-ahead (`1794614637`) | **65.2** | **70.1** |
| the same, every sender's reads skipped | 79.6 | 87.2 |
| no gathers | 114.7 | 127.2 |
| `B` alone (no `A` traffic): before -> now | 90.4 -> 85.0 | 97.8 -> 90.9 |

The meter (`[2048,8192]`, `1794610456`, with the gather at 260 and the send-ahead): the slowest sender's gather 487 ->
371 us, NC waiting on its own B 580 us, its B waiting for the other operand's strips 571. The sender's B list (its own
read, then its wait for the other operand's strip) is still the path. With `B` alone the sender's scatter of chunk `c`
now waits for its readers' frees of `c + 1` (the send-ahead), which costs that shape 6-7%.

**The 1.7B** (`traced_generation`, every unit, performance contract; the same build with the old record path, `1794617319`,
against the new, `1794616637`): prefill at 32 / 128 / 256 tokens 1,240 / 3,441 / 4,147 -> **1,379 / 3,799 / 4,437
tokens/s (+11% / +10% / +7%)**; the decode step 7.843 / 8.343 / 8.879 -> 7.866 / 8.300 / 8.788 ms (+0.3% / -0.5% /
-1.0%).

**Corrected 2026-11-14 (the entry above): what follows was the measured block choice, which differs from one
process to the next, not B's code placement.** As first written:

**B's code placement moves products by up to 20%.** The plain product (every unit, the measured block, same GDDR
bytes) on three B images that differ only in the record code's size, not in what the product runs:

| B image | HiFi2 | LoFi | no gathers HiFi2 | no gathers LoFi |
|---|--:|--:|--:|--:|
| the old record path (`1794614097`) | 70.3 | 76.5 | **132.4** | 152.9 |
| `PlannedReads`, `Sink::entry` inlined: `run_record` +5 KiB (`1794614207`) | 69.4 | **92.6** | 113.6 | 145.7 |
| `Sink::entry` out of line: `run_record` +1.5 KiB (`1794614376`) | 69.4 | 81.4 | 113.1 | 152.9 |

With every gather skipped the record code does not run at all (each gather is a `WAIT`), yet that variant moves 14%:
growing `run_record` moves every function linked after it, among them what B runs and polls each chunk (`kernel`,
`launch`, `release`, `pair_shared`, `finish_pair`, `await_roles`, and `dataflow::buffer`, where B waits on its
credits). B's instruction cache is ~4 KiB (`sections.x`); only the per-entry stretch is placed on purpose. The kept
image is the third row. **Next:** place B's per-chunk and polling code on purpose (a section of its own beside
`.text.hot`), measured against these rows; then the remaining gather cost (contiguous strips), and roadmap W2's (2).

## W2: what a sender's read costs, and what it is worth (2026-11-13, card 0)

The roadmap's W2 item (1) after the send-ahead (the entry below): why a sender's strip read takes ~10 us. Performance
contract, release, 10x12, `[7,4,8]`, H1 BF16-HiFi2 (the 8192-wide product under the meter, `--feature profile`; the
16384-wide one for TFLOPS).

**What bounds the read: B's cost an entry.** A `GATHER` expands on the card into one 2,112-byte read a tile, and each
goes through the mover's safe decode and check (`record_entry`: `Descriptor::decode`, then `issue`), ~330 ns a read:
59 KB in ~10 us, ~5.9 GB/s, as F27 measured one tile reading 2,112-byte entries (~6.5 GB/s safe, ~359 cycles an entry).
Ruled out, each measured:
- **Not GDDR.** The multicast product reads ~51 GB/s card-wide. (A plain product at this block and grid reads 374 GB/s and
  runs at 41.2 TFLOPS, `1794608213`: its units read at the same ~5.2 GB/s each, GDDR-bound together.)
- **Not the in-flight cap.** `TT_IN_FLIGHT_CAP` 16 and 32 (B's cap, 8 by default): 61.9 / 68.0 and 62.0 / 67.8 TFLOPS
  (`1794608262`, `1794608282`); with 32 the slowest sender's gather is 480 us against 488 (`1794608311`).
- **Not helped by `fast-reads`.** That image encodes plain `READ` entries only. A `GATHER`'s reads still expand on the
  card (gather 453 us against 487, `1794608393`), so the earlier "not the mover's entries" (`1794545842`, the probe entry
  below) never tested the gather path.

**What it is worth: only with the sends ahead.** A new probe variant, `, without any sender's reads`
(`multicast::probe_skip_sender_reads` on both operands): every sender reads nothing and still multicasts. The meter
runs on a variant with `TT_CONTRACT_PIPELINE_SKIP`.

| 10x12 | HiFi2 | LoFi |
|---|--:|--:|
| `[2048,16384]` multicast (`1794608472`) | 61.9 | 67.7 |
| every sender's reads skipped (no GDDR read at all) | 64.1 | 71.1 |
| no gathers (the ceiling) | 115.1 | 126.9 |
| `[2048,8192]` multicast (`1794608525`) | 59.3 | |
| every sender's reads skipped | 62.1 | |
| every sender's reads skipped, NC sending ahead (an experiment, reverted; `1794608587`) | **81.2** | |
| no gathers | 113.7 | |

- Reads free alone: the slowest sender's gather falls from 487 us to 112, and its B's wait for the other operand's
  strips rises from 569 to 878 to match: work 1,214 us against 1,271. NC still sends strip `c + 1` only after its own
  kernel pushed chunk `c`.
- With NC also sending ahead, the slowest sender works 964 us (NC's output wait 98, its transfer wait 226, its wait for
  frees 217) and readers starve 244 us against 469.
- So the two bounds are coupled. A sender's NC waiting for its own kernel, and its B's per-entry reads, each hide the
  other: either alone gains 0-5%, both 37% at this shape.

**Next:** a gather whose reads cost less on B (the record's tensors checked once, its tile reads issued without a decode
each; `fast-reads`' encoded reads reach ~35 GB/s at this entry size), then the send-ahead again, on the meter.

## W2: sending ahead moves the wait to the sender's B (2026-11-13, card 0)

The sender-side meter's "next" (the entry below), built, measured and reverted. Performance contract, release, safe
image, 10x12, `[7,4,8]`, H1 `[2048,2048]@[2048,16384]`, TFLOPS; the meter on `[2048,2048]@[2048,8192]` HiFi2 with
`--feature profile`.

**Tried:**
1. **NC sends a chunk ahead.** `streaming_segments`' writer list for a region ran each sender's strip section for chunk
   `c + 1` before chunk `c`'s output wait (`lead 0, lead 1, wait 0, scatter 0, pop 0, lead 2, ...`). Correct: the
   multicast interleaving model (no stall, every kernel reads its strips, negative controls caught), `step274` and
   `step275` on ttsim and card 0 (`1794603860`, `1794603901`).
2. **B gathers a chunk ahead** (on top of 1). B's list ran chunk `c + 1`'s reserve and gather before chunk `c`'s ready
   wait and push. The interleaving model caught two hazards on the way, both fixed before silicon: a reader's frees
   moved ahead let a fast reader stand in for a slow one on the summed freed word (so they stay after the wait), and the
   input reserve counts only pushed batches, so with chunk `c` reserved it no longer waits for chunk `c - 1`'s half (the
   real lists' slot-reuse `RELEASED` covers it from the third chunk on; the model had to be given it, and each region's
   closing `KERNEL_WAIT`). `step274` 8 of 8 on card 0 (`1794604572`).

| Layout | BF16-HiFi2 | BF16 x BFP8 LoFi | no `A` traffic (HiFi2 / LoFi) | `A` senders' reads skipped |
|---|--:|--:|--:|--:|
| before (`1794581327`) | 61.9 | 67.7 | 90.4 / 97.8 | 62.7 / 68.8 |
| 1, NC sends ahead (`1794603914`) | 60.6 | 63.9 | 75.8 / 80.2 | 66.1 / 70.6 |
| 1 + 2, B gathers ahead too (`1794604602`) | 53.1 | 56.2 | 75.6 / 80.4 | 53.9 / 57.2 |

**The meter** (slowest sender, us; `1794581277` before, `1794603949` with 1):

| | work | B gather | B credit wait | NC output wait | NC transfer wait | NC credit wait (frees) |
|---|--:|--:|--:|--:|--:|--:|
| before | 1,271 | 488 | 558 | 688 | 89 | 94 |
| NC sends ahead | 1,313 | 487 | 569 | 96 | **699** | 106 |

**What it shows:**
- **NC's output wait was a symptom.** Sent ahead, NC waits instead for its own B's transfer push; the sender's B is
  unchanged: it reads its own strip (~10 us for 59 KB) and then waits ~12 us for the other operand's strip, in
  series, every chunk. That is the critical path, and every unit inherits it.
- Sending ahead also ties the sender's scatter of `c` to its readers' frees of `c + 1`, so a unit sending only `B` (no
  `A` traffic) loses most (90.4 -> 75.8).
- With the sends ahead the senders' reads do matter (skipped: 60.6 -> 66.1), so the read is now on the path.
- Gathering ahead cannot overlap them as the lists stand: chunk `c + 1` lands on chunk `c - 1`'s half, whose slot-reuse
  guard waits for that batch **packed** (`op::RELEASED`, T2: a half also holds its batch's outputs), so chunk `c`'s push
  waits for the batch before to pack and the kernel loses its overlap (with 1 + 2, `1794604645`: mean starve 554 ->
  649 us, sender NC waiting for frees 106 -> 260). The B-side join also miscounts that layout (`sent 6`), since a batch's
  reserve no longer follows the push before.

Both reverted ([failed-approaches](failed-approaches.md)). **Next:** why a sender's gather of one strip takes ~10 us
(a plain product's unit reads two strips a batch inside its kernel time), and a gather-ahead whose guard is chunk
`c - 1` *consumed*, with the batch's output footprint proved disjoint from the next gather's.

## W2: a sender-side meter, and what holds the multicast product back (2026-11-13, card 0)

The owner's call on the W2 probe below: measure why a strip is late, not guess. Plan:
[prefill-operand-reuse.md](../plans/prefill-operand-reuse.md) (P5); design reference
[dataflow-compiler.md](dataflow-compiler.md) (the meter's section).

**Built** (profiling only, compiled in with the firmware's `profile` feature, on with the profile mode's pipeline
detail; nothing in a default image):
- **B's credit stamps name their stream and action** (`tt_isa::dm::entry_detail`: a `CB`'s `stream << 2 | action`, a
  credit's word, in the stamp's detail bits 8..12). The pipeline meter joined every `CB` it saw, so a sender's four a
  batch (input and transfer) failed the join and every sender was dropped as "more credits". Now the input credits join
  as before and a sender's transfer reserve and push ride in its batch (`Batch::transfer`); in the pipeline detail B also
  stamps its `WAIT_CREDIT` and `CREDIT` entries (`trace_mode::CREDITS`), so a reader's wait for strips is timed.
- **NC's entry log** (`tt_isa::dm::nc_log`, `dm::nc::LOG`: NC's scratch slot, which NC never uses): B arms it per pair
  inside the window (`trace_mode::NC_LOG`, through NC's own trace word); NC records each entry's begin (one word: a tag and
  the counter's bits 2..26, an anchor a list), coalescing a multicast's or scatter's requests; the host splices it into
  the unit's stamps (`profile_mode::splice_nc_log`) and splits NC's time by what it waited for (`NcStats`). The window
  budget counts it (`session::nc_log_words`). Reports: `summary.md`'s senders-and-NC table, `nc.tsv`, the contract
  probe's `MEASURE pipeline ... sender / readers / NC` lines.
- **A sender-only skip** (`multicast::probe_skip_sender_reads`, the probe's `, without A senders' reads`): `A`'s senders
  gather their strips resident (no GDDR read) and still multicast them, credits and all.

**Gates:** `profile_mode` unit tests (a sender's four credits join, and with every `CB` stamped as its op alone the pair
is dropped as before; a missing transfer push is dropped as disordered; NC's records split by kind; the splice across a
2^32 and a field wrap); `step275_nc_entry_log` on ttsim and card 0 (every strip logged once in the multicast's order, the
ready words raised over every unit equal the strips multicast, nothing lost, disarmed logs stay empty; on card 0 the
pipeline detail tells every pair of a traced 2x3 multicast product and each sender's NC took the strips its B handed it,
`1794581208`); `silicon_profile_mode` 6 of 6 with NC's log checked (`1794581208`); `step274` 8 of 8 (`1794581057`);
`step172`/`step173` in the safe, `fast-reads` and `encoded-guard` images (ttsim).

**Measured** (10x12, `[7,4,8]`, H1 `[2048,2048]@[2048,16384]`, performance contract, release, safe image, TFLOPS;
default image `1794581327`, unchanged from `1794546268`'s 61.8 / 67.5):

| Variant | BF16-HiFi2 | BF16 x BFP8 LoFi |
|---|--:|--:|
| multicast | 61.9 | 67.7 |
| `A`'s senders read nothing, multicasts still sent | **62.7** | **68.8** |
| no `A` traffic (every gather `A`-resident: no `A` strip sent; the old "without `A`'s gathers") | 90.4 | 97.8 |
| no gathers | 114.6 | 126.8 |

So **the `A` senders' GDDR reads are not the bound** (item 3 of the entry below is corrected): making them free gains
1-2%; removing `A`'s multicasts with them gains 46%.

**The meter** (`TT_CONTRACT_PIPELINE=1`, `--feature profile`, `[2048,2048]@[2048,8192]` H1 HiFi2, `1794581277`; 120
units, 22 senders, nothing dropped or lost; the `16384`-wide product overflows a unit's 1,024-event buffer in one op,
`1794581242`), in us:

| | work | kernel | T0 starve | B gather | B credit wait | NC output wait | NC multicast + settle | NC ready (credit + copy) | NC credit wait (frees) | NC transfer wait |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| slowest unit (a sender, 48 strips) | 1,271 | 570 | 626 | 488 | 558 | **688** | 183 | 99 | 94 | 89 |
| mean sender (45 strips) | 1,159 | 502 | 530 | 464 | 432 | 503 | 201 | 103 | 88 | 98 |
| mean reader (98) | 1,085 | 455 | 512 | | **750** | | | | | |

**What binds:**
1. **A sender's NC sends strip `c + 1` only after its own kernel has pushed chunk `c`.** The writer list for a chunk is
   the strip's section (transfer wait, frees, multicast, ready word, transfer pop), then the chunk's output wait and pop
   (`session::streaming_segments`, `multicast::push`); NC runs it in order, so its output wait (503-688 us) sits between
   every two strips. ttsim's log shows the same order (`step275`, `TT_DUMP_NC_LOG=1`).
2. **Sending a strip costs about a kernel batch**: per strip the mean sender spends ~4.5 us multicasting and settling
   (a 59 KB strip into 2-3 rectangles, ~35 GB/s a sender), ~2.3 us raising and copying the ready word (the copy alone
   1.75 us: one lone multicast a rectangle), ~2 us waiting for frees and ~2 us for its B, ~11 us in all, against ~11 us
   of kernel a batch. Serialized with the kernel, they add.
3. **Every unit inherits it**: readers' B wait for strips 750 of 1,085 us, and a sender's B waits 432 us for the other
   operand's strips from senders held the same way; the grid moves in lockstep at the senders' send-plus-compute rate.
   That is the ~2x between the multicast product and its ceiling.

**Next** (built and reverted, [the entry above](#w2-sending-ahead-moves-the-wait-to-the-senders-b-2026-11-13-card-0)):
take the strip's sends off the output wait. It moved NC's wait to its own B: item 1 was a symptom of the sender's B
list.

## W2: the 2-D operand-multicast probe (2026-11-13, card 0)

Roadmap W2's first box ([tt-metal-parity.md](../plans/tt-metal-parity.md) §5 W2), after its ceiling (the entry below):
`A` multicast along grid rows and `B` down grid columns, one sender a strip, credit-gated. Performance contract, release,
safe image, slope-timed traced replays (`silicon_probe_performance_contract::prefill_products`, every plain product
checked bit for bit against exact integer sums).

**Built** (opt-in, `TT_OPERAND_REUSE=mcast|mcast:a|mcast:b`, `tensor::Reuse::Multicast`):
- `TileChoice::Rect { cols, rows }`: the session's units a rectangle of the grid (the probe's `TT_CONTRACT_GRID`).
- `tile_op::distribute::grid`: blocks dealt by grid row and column, uniform blocks, a unit one round fewer where they
  do not divide the grid; senders chosen with a block in every round of their readers, and no unit sending both
  operands where another choice exists.
- `tile_op::multicast::push`: a sender's B gathers each chunk inside a transfer-stream token
  (`dataflow::Stream::Transfer`, two deep); its NC, before waiting for the chunk's results, waits for the token and for
  its readers' frees, multicasts the strip into each rectangle of readers (`op::WRITE_L1_MCAST`, `MCAST_RUN_ACKS`), raises
  its own ready word and multicasts it into theirs. Readers free their half (two words, by the parity of the sender's
  block: a reader that sits a block out may free the next one early), gather only what they do not receive, and wait for
  the strip's rank. Words back to zero at the end.
- `tt_isa::dm`: a 16-byte `WRITE_L1_MCAST` from one op-level credit word to another (the ready word), on the card and
  in `L1Writes`.
- `session::streaming_segments` runs a writer prefix ending at a transfer pop before the output wait.

**Gates:** `tile_op::multicast::tests` (a model of every unit's B, kernel and NC interleaved at random; negative
controls: no freed waits, no transfer reserves, no ready waits, a misroute, an overwait; it caught two protocol bugs on
the way, below); `step274_operand_multicast` on ttsim and card 0, 8 of 8 at each stage (`1794541347` with credits, `1794542084` with
the ready word, `1794543015` with the senders placed): grids 2x3 and 3x3, ragged, transposed, `A`/`B`/both, sat-out
rounds, replays, both misroutes, a stalled product recovered, and H1 and `down` on 8x8, 8x12 and 10x12 bit for bit;
`step218`, `step242`, `step244`, `step229` on card 0, 35 of 35 (`1794542115`).

**Measured** (TFLOPS; "unshared" is the same grid and block with `off`; "ceiling" every gather skipped on that deal;
"today" the session's default, the measured block on 120 units, from `1794535991`):

| Grid, block | Product, config | Multicast | Unshared | Ceiling | Today | GDDR read (multicast / unshared), MB |
|---|---|--:|--:|--:|--:|---|
| 10x12, `[7,4,8]` | H1 BF16-HiFi2 | **61.9** | 40.6 | 114.3 | 70.5 | 121 / 1,246 |
| | H1 BF16 x BFP8 LoFi | **67.6** | 48.4 | 127.3 | 76.9 | 90 / 931 |
| 10x12 (80 units) | `down` BF16-HiFi2 | **52.6** | 50.8 | 86.8 | 56.3 | 69 / 623 |
| | `down` BF16 x BFP8 LoFi | **58.0** | 54.3 | 96.3 | 68.3 | 54 / 466 |
| 8x12, `[8,4,8]` | H1 BF16-HiFi2 | 57.2 | 42.6 | 101.8 | | 121 / 1,107 |
| 8x8, `[8,4,8]` | H1 BF16-HiFi2 | 45.2 | | 76.4 | | 138 / |

Runs: 10x12 multicast `1794543049`, unshared `1794542264`; 8x12 `1794543078`, `1794541520`; 8x8 `1794542210`; the
block sweep `1794541520`-`1794541580` (`[8,2,16]` does not fit; `kq` 4 blocks reach 101-110 on 8x12, `kq` 2 72).

**What binds, measured in turn:**
1. **Not the ready credits.** The first build credited each reader (`op::CREDIT`, ~1 us of the sender's NC each; 11 a
   strip along a row of 12): 61.1 TFLOPS on 8x12 (`1794541609`). One multicast ready word a rectangle instead: 59.9
   (`1794542184`). Replaced (no knob kept).
2. **Not the corner.** With unit (0, 0) sending both operands, it reads two strips a chunk; senders placed so that no unit
   sends both: 10x12 61.9-67.6 against 63.0-64.3, `down` 52.6-58.0 against 49.3-50.2 (`1794542236` -> `1794543049`).
3. **The `A` senders' reads** (**corrected** by the sender-side meter, [above](#w2-a-sender-side-meter-and-what-holds-the-multicast-product-back-2026-11-13-card-0):
   the probe hook below removed `A`'s multicasts along with its reads, `Skip::A` making every gather `A`-resident, so no
   `A` strip was sent at all; with only the senders' reads skipped the product runs 62.7 / 68.8). The pipeline meter (`TT_CONTRACT_PIPELINE=1`, `--profile`, `[2048,2048]@[2048,8192]`,
   `1794542478`, `1794542524`): a reader's kernels take 567 of 1,114 us, its T0 starves 432-467, and its B waits for
   the strips (issue 840-925 us, of which GDDR lands 17); unshared on the same deal it starves for its own reads (1,108
   of 1,708). With every gather `A`-resident (`without A's gathers`; first read as the senders' reads skipped with the multicasts still sent, which it is not), 10x12 runs
   **90.2 / 96.0** TFLOPS (H1) and 74.1 / 79.8 (`down`). Ten `A` senders read 51.9 MB in 2.2 ms, ~2.4 GB/s a sender on
   average (items 4-5 show a sender's read rate is not itself the bound). The NoC multicasts themselves (22 senders,
   overlapping row and column rectangles on NoC #1) do not bind.

**Then, at the owner's call, `A`'s reads split** (the bound above), each refuted (10x12, `[7,4,8]`, H1 BF16-HiFi2 /
BFP8 LoFi, `down` BF16-HiFi2):
4. **Two `A` senders a row by chunk parity** (each reads every other strip, one half each, a second ready word):
   57.3 / 62.5 / 46.8 (`1794544860`), and with `A`'s reads skipped 68.5 against 90.2: each sender also waits for the
   other's strips, which locks more units in step. Deleted.
5. **Two `A` senders a row, each half of every strip's rows** (each reads and multicasts its half; a sender's own
   gather reads only its rows, `a_at` and `i0` moved): 57.4 / 63.2 / 47.6 (`1794545439`), reads skipped 90.1: half
   the reads a sender is no faster, so one unit's read rate is not the bound. Deleted.
6. **Not `A`'s channels.** At `kq` 4 every row reads the same four `K` tiles at once, and a tile's channel follows its
   `K` index (`kt` 64): `[7,8,4]` spreads them over all eight; 56.4 / 58.4 (`1794545747`), its ceiling 151 / 170 (more
   rounds of `A`'s strips: 95 MB).
7. **Not the mover's entries.** The `fast-reads` image (91-175 cycles an entry against 359): 62.9 / 69.1 / 52.3
   (`1794545842`), unchanged.

With one sender a row and a column, placed apart, re-measured after the deletions: 61.8 / 67.5 / 52.2 / 58.1
(`1794546268`). What delays a strip between its sender's read and its readers' kernels is not found: the readers
starve ~45% of their time, and making `A`'s reads free (the probe hook) is the only change that moves it.

**Against the prediction and the kill:** the prediction (>= 85% of the ceiling, the headline shape >= 112 TFLOPS) is
missed: 54%. The roadmap's kill (below 60 TFLOPS with the operands delivered) does not fire on H1 (61.9-67.6) and does on
`down` at BF16-HiFi2 (52.6); the restated clause (reads drop and the product does not beat today's 120-unit rate) fires
on every row. Found on the way, by the model: (a) a reader that sits a block out frees the next block's half before
the sender has sent the block it skipped, so one summed freed count is unsound (two words by block parity); (b) a
sender's B must take the transfer token on every chunk, those without readers too, or it gathers into a half its NC is
still multicasting from.

## W2 bounded: the kernel's ceiling at the performance contract, before multicast (2026-11-13, card 0)

Roadmap W2's first box ([tt-metal-parity.md](../plans/tt-metal-parity.md) §5 W2): before any multicast is built, what
the products would run at with their operands delivered for free. `silicon_probe_performance_contract::prefill_products`
gained a third variant, every gather skipped (`tensor::probe_skip_block_gathers`), each product's GDDR reads and units
from a trace of one, and its time a K-tile pair a unit; `TT_CONTRACT_UNITS` caps a product's units (`Spread::Fixed`).
Release, safe image, slope-timed traced replays, every plain product checked bit for bit against exact integer sums.
Runs: every unit `1794535991`, 64 units `1794536268`.

TFLOPS; "today" with its gathers, "no A" with `A`'s skipped, "ceiling" with every gather skipped:

| Product | Config | Units | Today | No A | Ceiling | Headroom | GDDR read (A / B), MB | ns a pair a unit (today / ceiling) |
|---|---|--:|--:|--:|--:|--:|---|---|
| `[2048,2048]@[2048,16384]` | BF16 x BF16 HiFi2 | 120 | 70.5 | 69.6 | **131.8** | 1.87x | 683 (130 / 554) | 111.6 / 59.7 |
| | BF16 x BFP8 LoFi | 120 | 76.9 | 93.7 | **152.3** | 1.98x | 554 (139 / 415) | 102.3 / 51.6 |
| `[2048,8192]@[8192,2048]` | BF16 x BF16 HiFi2 | 104 | 56.3 | 110.4 | **118.3** | 2.10x | 415 (138 / 277) | 121.1 / 57.6 |
| | BF16 x BFP8 LoFi | 104 | 68.3 | 113.1 | **185.6** | 2.72x | 376 (130 / 245) | 99.8 / 36.7 |
| `[1024,8192]@[8192,2048]` | BF16 x BF16 HiFi2 | 104 | 41.1 | 47.0 | **129.9** | 3.17x | 346 (69 / 277) | 166.0 / 52.5 |
| | BF16 x BFP8 LoFi | 104 | 47.1 | 89.7 | **181.4** | 3.85x | 220 (69 / 151) | 144.6 / 37.6 |

On 64 units (`TT_CONTRACT_UNITS=64`; the third shape at BF16 x BF16 took 52), the same rows' ceilings are 81.3, 103.0,
76.8, 93.7, 74.2 and 114.0 TFLOPS (today 43.3, 53.3, 52.9, 55.4, 36.7, 39.7).

What it says:
- **The kernel is no longer the bound.** With its operands free it runs a K-tile pair in 37-60 ns a unit; tt-metal's
  BF16-HiFi2 122-204 TFLOPS on 64-110 cores is ~35 ns a pair a core. The roadmap's ceiling (`1793224072`, 28-30
  TFLOPS) was an FP32 `A` at HiFi4 before F5 and W1, and is retired.
- **Every shape is read-bound:** today's products read their operands 5-9 times (`[2048,2048]@[2048,16384]`: 683 MB
  for 75.5 MB of operands) at 230-350 GB/s, and run at 26-54% of their ceiling. W2's kill (below 60 TFLOPS with the
  operands delivered) does not fire on any shape.
- **Which operand binds depends on the shape:** `A` on `[2048,8192]@[8192,2048]` at BF16 x BF16 (skipping it alone
  gives 110 of 118); `B` on `[2048,2048]@[2048,16384]` (skipping `A` gives nothing at BF16 x BF16); both on the rest.
  Multicasting both is the scheme.
- **The grid must be whole.** An 8x8 rectangle's ceiling (64 units) is 81 TFLOPS on the headline shape, 1.15x today's
  120-unit product; on the whole grid it is 1.87x. So the multicast deal covers any `R x C` rectangle with uniform
  blocks, units running one job fewer where the blocks do not divide the grid (owner, 2026-11-13).

**W2's prediction, restated before the build:** with each operand out of GDDR about once per grid row or column,
a product reaches at least 85% of its own ceiling on the same units (the 120-unit rows above: 112 / 129 / 101 / 158 /
110 / 154 TFLOPS); the BF16-HiFi2 headline shape from 70.5 to >= 112. The kill stands as written (below 60 with the
operands delivered), and a scheme that reads less but does not beat today's 120-unit product is killed too.

## W1: a BF16 KV cache bounded before building (2026-11-12, card 1)

Roadmap W1, "A BF16 KV cache" (the big-bet rule: bound it first). The 1.7B, the performance contract (BFP8 weights,
BF16 activations into the products, one BF16 tied table), an F32 cache, card 1, at `8d3bc34`:
`traced_generation_stream_ceiling` with `TT_GEN_MAX_LEN=8192 TT_GEN_CHUNKS=512 TT_GEN_PROMPTS=32,2000,7992
TT_GEN_NEW=16 TT_GEN_SAMPLES=3`. The bound is the new probe `TT_PROBE_BATCHED_B=1`
(`tt_kernels::tensor::probe_skip_batched_b_reads`): every batched product's `B` gathered
`GATHER_B_RESIDENT`, so attention's keys (`q k^T`) and values (`P V`) past `attention_rows`' lengths are not read and
the products are wrong. It is what a zero-byte cache would save; a BF16 one moves half the bytes.

| ms | decode step, F32 cache (`1794492200`) | keys and values not read (`1794493259`) | their reads | a BF16 cache, predicted |
|---|--:|--:|--:|--:|
| 32-token prompt (attends to 64) | 7.80 | 7.68 | (`attention_rows`; not probed) | ~0 |
| 2,000-token prompt (2,048) | 19.54 | 17.72 | 1.82 (9.3%) | **~0.9 (4.7%)** |
| 7,992-token prompt (8,192) | 43.48 | 34.10 | 9.38 (21.6%) | **~4.7 (10.8%)** |
| 7,992-token prefill | 5,602 | 5,250 | 352 (6.3%) | ~175 (3%) |

- **The cache's reads are a fifth of attention's time at 8K.** A position costs 5.9 us at 2K and 4.4 us at 8K above
  short context; its keys and values (393 KB F32) take 1.1 us of it. The rest is the scores and `P`: one query row a
  head, each a padded tile row, written by `q k^T`, read three times by the softmax, written, read by `P V`. That is
  ~26 ms of the 8K step, the larger lever, which only an attention that keeps the scores in L1 removes (a split of
  `attention_rows` over positions).
- **`attention_rows` fits 960 positions at head_dim 64** (the 896 KB arena, 7 `nt` + 6 slots); BF16 keys and values
  at their own stride fit 1,344, so the 1,024-position step moves onto it.
- **Capacity:** a 2,048-position cache for 32 sequences (W3) is 25.8 GB in F32 and 12.9 in BF16.
- **Decision:** above the big-bet rule's 3% at 2K and past, and needed for W3's capacity: built. The kill stands:
  if 2K decode does not improve, or short-context decode slows by more than 0.5%, BF16 stays an option for capacity.
  (Amended after the results: the approved plan's kill reads "and", not "or": kill if 2K does not improve *and* short
  context slows by more than 0.5%. This line restated it wrongly. The result is judged against the plan's wording, in
  the [next section](#w1-a-bf16-kv-cache-the-performance-contracts-default-2026-11-12-cards-0-and-1).)
- Builds at 8,192 positions: 695 s first, 170 s second (each block choice measured; build time is not a target).
  The default 900 s silicon timeout cut the first attempt (`1794491283`): such runs take `--timeout-secs 3600`.

## W4: the wide-vocabulary greedy pick, one op for any vocabulary (2026-11-12, cards 0 and 1)

Roadmap W4's first two boxes. Qwen3.5-4B's greedy pick was ~21.4 ms of its step
([2026-11-08](#qwen35-4bs-step-on-the-card-a-third-of-it-is-the-greedy-pick-the-even-deals-04-is-the-head-2026-11-08-cards-0-and-1)):
`generate::greedy` cut a row past 65,536 columns into parts (248,320 = 8 x 31,040), because one `Session::argmax_row`
choice holds all of a row's partials in L1, and a 248,320-column row has at least 243 (1 MB; the arena is 896 KiB).

**Diagnosed before any change** (`silicon_probe_sampling::a_wide_vocabulary_s_greedy_pick`, card 0, every tile,
traced, each alone, host-timed replay, `1794519649`):

| trace | replay, us |
|---|--:|
| one 31,040-column part, on a row of its own | 401 |
| the same part sliced from the 248,320-column row, then `argmax` | 1,873 / 1,913 (first / last part) |
| the last part's slice alone (`x 1`) | 1,833 |
| `greedy` over the whole row (eight parts) | **22,556** |

The time was the split itself: each part's `slice` copies its ~4 MB of tiles (~1.5 ms a part), not the argmax.
The 2026-11-08 reading (each part on one unit) was the profile's: a part's stamps overflowed every window, so no
replay stamped it.

**Built:** a middle level (`tensor::argmax_fold`, `select::partial_out`) folds more partials than one choice takes
(`ARGMAX_FAN_IN` = 64, what a 65,536-column row has) in runs of 64, each run's best written as a partial again (its key
in row 0, its index, the row's own column, in row 4); `Session::argmax_row` folds until one choice remains. The order
is total and every index is the row's own column, so the levels choose what one choice over every partial would: the
first maximum, NaN above every number. A row of up to 65,536 columns runs the same programs as before (the 1.7B's
49,152). `generate::greedy` is `argmax(1)`; the parts, `GREEDY_WHOLE` and `GREEDY_PART` are gone.

**After** (`1794520063`, the probe again; profile `1794520100`, `TT_PROFILE_DETAIL=pipeline`): `greedy` over the
whole row **1,808 us** host-timed, **153 us on the card** (three ops: partials over 64 units, one level of 4 jobs, the
choice; 18 replays, none overflowed). The host-timed replay is mostly the probe's own 31.8 MB tilized input landing
(the one-part trace: 100 us on the card against 401 host-timed); in a model the logits are already on the card.
The kill (the pick above 1 ms) does not fire; the prediction (under 0.5 ms) is met.

| card 1, performance contract, tree at `b35fc7a` + this change | before | after | |
|---|--:|--:|--:|
| Qwen3.5-4B decode, 32 / 256-token prompt, ms (`qwen35_traced_generation`) | 54.71 / 55.40 (`1794508679`) | **34.10 / 34.78** (`1794520159`) | **-37.7% / -37.2%** |
| Qwen3.5-4B, tokens/s at 32 | 18.3 | **29.3** | |
| the 1.7B decode, 32 / 128 / 256-token prompt, ms (`traced_generation`, `TT_GEN_MODEL=smollm2-1.7b-instruct`) | 7.842 / 8.307 / 8.853 (`1794506197`) | 7.804 / 8.293 / 8.843 (`1794521323`) | -0.5% / -0.2% / -0.1% |

- Against tt-metal on the same card (§2.3, 2026-11-09): 38.0 ms a step on the card, 44-46 host-timed. Ours, host-timed,
  is now 0.90x its card time and 0.74-0.77x its host time.
- Qwen3.5's run checks its traced tokens against the eager schedule and against the logits path, bit for bit.
- Prefill is unchanged (Qwen3.5 407 ms at 32 tokens; the 1.7B 1,241 / 3,513 / 4,148 tokens/s).
- What is left of Qwen3.5's step is the DeltaNet layers' small ops, the head and the products (2026-11-08: head
  5.4-5.6 ms, weight products ~19.5).

Gates: `select::tests::the_programs_choose_the_host_s_index` (the interpreter, widths to 248,320 and fan-ins of 2-64,
equal maxima on both sides of a level's boundary; a `partial_out` writing its index to the wrong row fails it);
`step211_argmax_row` (ttsim and card 0, `1794520054`): rows of 49,152, 65,601, 151,936, 248,320 and 262,144 columns
(ttsim: 65,601, the narrowest that folds) against `select::host`, one native op, and a negative control (the larger
value on either side of a level's boundary, swapped, gives the other index).

## W1: a BF16 KV cache, the performance contract's default (2026-11-12, cards 0 and 1)

Roadmap W1, "A BF16 KV cache", built after its [bound](#w1-a-bf16-kv-cache-bounded-before-building-2026-11-12-card-1).
The performance contract's cache is BF16 (`Llama::for_inference`, `Qwen35::for_inference`; `WeightOptions::f32_kv_cache`,
`TT_KV_CACHE=f32` in the benches, keeps it F32); the reference contract's stays F32. Keys and values are rounded once,
where they are made, and attention reads them as they lie:

- **The cache's dtype is not the stream's** (`LlamaCache`/`hybrid_cache_as`): the stream and the rope table stay F32.
- **Keys:** RoPE rounds its own result (`burn_tt::rope_as`, `Rope::apply_as`; `rope_blocks` packs BF16), one job, no cast.
  Qwen3.5's partial rotary still casts after it.
- **Values:** a column block of the fused `qkv` row narrows that block alone (`Session::cast_block`, from
  `ops::cast_view_in_place`), dealt as the cache write that reads it. The first build cast the whole `qkv` buffer and
  dealt the value tiles to other units, so the barrier probe (`TT_PROBE_BARRIERS`) found the write depending on them and
  the write ran as its own op: 129 us a step (profile `1794505431`).
- **The cache write:** `SCATTER_ROWS_BF16` (32-byte face-rows, either parity; `record::SCATTER_ROWS`), NC +116 bytes.
- **Attention without widening:** `attention_rows` with BF16 keys and values at `BF16_TILE_SLOT` (`fits_as`: 1,344
  positions at head_dim 64 against 960); past it the composition's `q k^T` and `P V` read the BF16 cache as their `B`
  (`burn_tt::attention_wide`), a transposed BF16 `B` through the unpacker. The resident `A`'s placeholder reference is
  the query's (a BF16 one failed the record's slot check: code 2, `RANGE`).

Gates: `step273_bf16_kv_cache` (attention over BF16 keys and values bit for bit their widened values' at 64-2,048
positions, causal and not, on and off `attention_rows`, nothing widened, and unrounded values differing; a cache write
one job a head's row; a view and RoPE narrowing in one job each), `step187` (a performance-contract Llama generates as
eagerly), `step185`, `step199`, `step209`, `step189` (ttsim and card 0); `step269` (card 0, `1794506203`, the tree as built): **228 of 232
top-1, PCC 0.999762** (F32 cache 0.999765). Conformance: ttsim 2,973 passed, 52 expected; the BF16 suites on silicon
1,115 passed, 72 expected. `step12_mnist` on card 0 and, sharded, both cards.

The 1.7B, card 1, every run at the tree's tip (`8d3bc34+dirty`), the cache's dtype the only difference:

| ms | F32 cache | BF16 cache | |
|---|--:|--:|--:|
| decode, 32 / 128 / 256-token prompt (512-position cache) | 7.695 / 8.238 / 8.846 (`1794501712`) | 7.842 / 8.307 / 8.853 (`1794506197`) | +1.9% / +0.8% / +0.1% |
| prefill, the same, tokens/s | 1,246 / 3,428 / 4,219 | 1,234 / 3,415 / 4,125 | -1.0% / -0.4% / -2.2% |
| decode, 32 / 2,000 / 7,992-token prompt (8,192 positions) | 7.71 / 19.44 / 43.44 (`1794504384`) | 7.85 / **18.89** / **38.67** (`1794507634`) | +1.8% / **-2.8%** / **-11.0%** |
| prefill, 7,992 tokens | 5,605 | 5,481 | -2.2% |
| Qwen3.5-4B decode, 32 / 256-token prompt | 54.43 / 54.83 (`1794503679`) | 54.71 / 55.40 (`1794508679`) | +0.5% / +1.0% |

- **Against the bound:** 2K saved 0.55 ms (predicted ~0.9), 8K 4.77 (predicted ~4.7). 2K saves less than half the
  probe's reads because the probe also dropped `attention_rows`' reads up to 960 positions and the scores'
  composition is unchanged.
- **The short-context cost is the value cast,** one element-wise op a layer inside the rope-and-write run: 31.0 against
  27.0 us a layer, 7,396 against 7,267 us a step on the card (profiles `1794509472`, `1794509821`). Without it, a
  BF16 value from `qkv` itself (a product whose result is BF16 in some columns) would remove it; not built. Qwen3.5
  pays the same, plus its keys' cast (partial rotary), over 8 attention layers.
- **Decision:** the approved plan kills BF16 as the default only if 2K does not improve *and* short context slows by
  more than 0.5%. 2K improves 2.8% and 8K 11%, the cache's GDDR halves (a 2,048-position cache for 32 sequences
  12.9 GB against 25.8), and the owner's tied-table decision put the scaling rule before the 0.5% rule. So BF16 is
  the performance contract's cache. Short context pays +0.15 ms on the 1.7B (+1.9%), and `TT_KV_CACHE=f32` /
  `WeightOptions::f32_kv_cache` keeps the F32 cache.
- Earlier builds on the way: the cast of a view made plain first, then repacked by the write, 11.11 ms at 32 tokens
  (`1794495735`; four casts a layer, 88 us each, profile `1794497018`); the whole buffer cast in place, 8.07
  (`1794498272`); with `rope_as`, 7.96 (`1794499363`).

## W1: the BF16 defects fixed, the BF16 lookup, and one tied table (2026-11-12, cards 0 and 1)

Roadmap W1's leftovers, in the order the plan built them. Gates on card 0, benches on card 1, the performance
contract unless named.

**The defects** (`new-architectures.md`, items 1, 2, 4, 5):

- *A cast of a host-held BF16 tensor* widens it on the host by its bits and uploads it once, as F32
  (`TtTensor::widened_on_host`). Gate `step76::a_host_bf16_tensor_cast_to_f32_is_uploaded_once_widened` (ttsim and
  card 0, all 65,536 patterns): one upload of `4 n` bytes, where the card's cast made two (393,216 against 262,144
  bytes for `n` = 65,536). Gemma 4 keeps its lazy widening on the data: with a `cast`, every matrix went to the card in
  F32 at load and `step261_gemma4` was OOM-killed at 40 GB; lazily it passes (316 s).
- *`Precision::Bf16`'s unbounded host memory* was a BF16 `Linear` over a rank-3 input repacking its whole weight a
  call (`repack_shape`, a 16-byte host map an element). A retiling to the matrix a tensor lies in is now a view.
  With the next item, the whole BF16 Qwen3.5 through `forward` holds **4.3 GB flat** (loaded 4.05, prompt 4.28, four
  decode steps 4.29-4.30; `silicon_probe_qwen35_bf16_memory`, `1794457685`), where it passed 40 GB.
- *A transposed BF16 `B`*: `GATHER_B_UNPACK_TRANSPOSE` reads a BF16 tile whole from its slot as it lies and the
  unpacker transposes it (`SrcRoute::unpacks_transposed_b`). Gate `step272_transposed_bf16_b` (ttsim, card 0 in all
  three read modes; a mover reading the untransposed tile caught on ttsim); `step76::a_bf16_product_reads_a_transposed_b_as_it_lies`
  (one job, no plain copy). Qwen3.5's `table @ last^T` workaround retired.
- *`expand` past 2,097,152 rows* goes in chunks of 2^20 (`step271_wide_expand`, 3.1M rows in 10.2 s; one chunk gives
  the old "descriptor refused before submission (code 2)").

**The BF16 lookup**: `SELECT_ROWS_BF16` (32-byte face-rows; a row of the other parity read into an aside region and
moved by `COPY_HALFWORDS`, one wait a record). Gates `tt_isa` `select_rows_moves_bf16_rows_whole_through_the_aside_region`
(a byte model of the entries against `face_index`), `step171::a_bf16_table_selects_its_rows_bit_for_bit` (ttsim, card 0
`1794459860`; without the copies it fails), `step76::a_bf16_table_s_rows_are_selected_without_staging` (one job).
`step167`'s BF16 SmolLM2 **229 -> 6.3 s**. B's image +1,772 bytes with the `GATHER` arm (10,152 left, tightest build).

**One tied table** (the owner's decision, 2026-11-12: the scaling rule over the 0.5% rule). Both contracts store the
embedding table once, BF16 (`Plan::for_numerics`, exact for BF16 checkpoints); its rows are widened to the F32 stream
(`Llama::stream`, `Qwen35::stream`: the cache's dtype is the stream's, not the table's), and a tied head is
`last @ table^T` with an F32 result over the exact values (`burn_tt::matmul_wide`, the table read where it lies).
`WeightOptions::untied_head` (`TT_UNTIED_HEAD=1`) keeps a BFP8 head beside it, the old layout.

| | 1.7B decode, ms (32 / 128 / 256) | 1.7B prefill, tokens/s (32 / 128 / 256) | 1.7B table and head, GDDR |
|---|--:|--:|--:|
| one BF16 table, the default (`1794462559`) | 7.677 / 8.209 / 8.850 | 1,261 / 3,471 / 4,219 | 201 MB |
| untied BFP8 head, the option (`1794463218`) | 7.518 / 8.034 / 8.700 | 1,262 / 3,580 / 4,236 | 314 MB |
| before: F32 table and BFP8 head (2026-11-11, `1794435175`) | 7.520 / 8.006 / 8.641 | 1,257 / 3,552 / 4,266 | 513 MB |

The one table costs +0.15-0.18 ms a step (+2.1%), the BF16 head's extra 88 MB at ~550 GB/s; predicted +0.2. The
lookup's change costs nothing (the untied run is the old default's step). The 128-token prefill's -3% is one sample
each, not explained by the head (0.15 ms of ~37); re-measure before reading it.

Quality (`step269`, all 232 positions, `1794459860`): reference 100% / 100% / PCC 0.999998 as before; performance top-1
98.28% (the same 228), top-5 100%, PCC mean **0.999765** (least 0.999354), against the untied BFP8 head's 0.999669.

**Qwen3.5-4B** (`qwen35_traced_generation`, card 1, `1794463906`): **54.47 / 54.86 ms** at 32 / 256 tokens, against
56.93 / 57.29 with the F32 table (`1794293972`): the head reads 1.27 GB, not 2.54, and the card holds 1.27 GB less.
Its gates on card 0 (`1794457685`): `step260` both, `step263` both (traced equals eager, 1,368 s).

Conformance (ttsim, 3,025): no unexpected result. MNIST (`step12_mnist`), the mover gates in both read modes, and
`step187`/`step188`/`step240` pass on card 0.

## W1: BF16 activations into the products, the performance default (2026-11-11, cards 0 and 1)

Why the BF16 stream below lost, and what replaced it. A batch-1 decode step gains nothing from halving activation
bytes: its weights are BFP8 either way and a row is 8 KB. The stream lost on jobs: matching Burn's BF16 compositions op
for op made the norm five jobs and `silu * up` three where the FP32 stream runs one each, every BF16 element-wise op
paid the chunked widen, and the attention block was cast in and out. A product gains from a BF16 `A` alone (prefill:
1.13-1.32x on the chunk products, [bound](#w1-native-bf16-arithmetic-bounded-before-building-2026-11-11-card-0)).
So, as Tenstorrent's own stack computes, the arithmetic stays F32 and only the values a product reads are narrowed,
once, where they are made:

- `burn_tt::rms_norm_as(x, gamma, eps, BF16)`: the F32 norm, its last op rounded in `Dst` before a BF16 pack
  (`Session::rms_norm_as`; a decode row's one op, `tensor::rms_divide(.., out)`, writes a BF16 twin). Bit for bit
  `rms_norm(x, gamma).cast(BF16)`.
- `burn_tt::silu_mul_as(gate, up, BF16)`: `SILU_MUL` on F32 operands, rounded before its pack
  (`Session::eltwise3_as`, `eltwise_blocks_as`: a column block of the fused `gate|up` product). Bit for bit the
  composition then the cast.
- `burn_tt::matmul_as(x, w, F32)`: a BF16 `x` against a logical F32 weight stored BFP8, an F32 result, `x` read as it
  lies. Bit for bit `x.cast(F32) @ w` (Burn's own `matmul` gives the left operand's dtype).

Each is one custom operation in `Tt`'s fusion stream. The residual stream, the attention block and every op's
arithmetic stay F32; a product's output is not rounded (no quantize in the products, so no 6-9% on a short-K chunk).

Gates: `step270::an_f32_op_with_a_bf16_result_is_its_result_rounded` (ttsim with `Out::Bf16AsFp32`, card 0
`1794433576` with the BF16 pack: each result `bf16_from_f32` of the F32 op's and the host model's, a decode norm's
BF16 twin feeding a BFP8 product equal to the composition's and the widened row's; control: the unrounded pack
differs); `step76::ops_with_a_named_result_are_their_compositions_bit_for_bit` (card 0 `1794433646`, `TtBackend` and
`Tt`, 1 and 67 rows; 2 jobs against the compositions' 3-5); conformance (ttsim, 3,025, no unexpected result).

**The 1.7B** (`traced_generation`, card 1, back to back, nothing else on the host):

| run | decode, ms (32 / 128 / 256) | prefill, tokens/s (32 / 128 / 256) |
|---|--:|--:|
| BF16 activations (`1794435175`) | 7.520 / 8.006 / 8.641 | 1,257 / 3,552 / 4,266 |
| F32 activations, the default before (`1794435865`) | 7.487 / 7.993 / 8.668 | 1,190 / 3,258 / 4,007 |
| ratio | +0.44% / +0.16% / -0.31% | 1.057x / 1.090x / 1.065x |

A first run beside `step269`'s burn-flex reference (every core) and conformance gave 7.65 / 10.63 / 8.60 ms and
1,268 / 3,379 / 3,106 tokens/s (`1794433889`): host contention, not the change.

**Quality** (`step269`, card 0, all 232 positions, `1794434724`): top-1 98.28% (the same 228 of 232), top-5 100%, PCC
mean 0.999669 (least 0.999315), against F32 activations' 0.999678 (0.999352); the thresholds hold.

**Decision (the 0.5% rule):** no length is more than 0.5% slower and `step269` passes, so BF16 activations are the
performance contract's default (`Llama::for_inference`; `WeightOptions::f32_activations` and `TT_F32_ACTIVATIONS=1`
the baseline). The BF16 stream (`WeightOptions::bf16_stream`, `Format::Bf16Bfp8`, the model's stream code) is deleted,
with its row in [failed-approaches](failed-approaches.md). The burn-tt BF16 ops below stay: they are Burn's BF16,
bit for bit. A BF16 KV cache is not part of this: the attention block reads F32, and halving the cache's bytes is a
long-context lever to bound on its own.

## W1: burn-tt on BF16, and the 1.7B on a BF16 stream (an option) (2026-11-11, cards 0 and 1)

Native BF16 arithmetic's routing phase, then the 1.7B run on a BF16 activation stream to see what is left
(roadmap W1; [bound](#w1-native-bf16-arithmetic-bounded-before-building-2026-11-11-card-0)).

**burn-tt.** Twenty-one Burn ops that are one element-wise op on the card take BF16 operands as they lie
(`gen_burn.rs`'s `NATIVE_BF16`), bit for bit `op(x.cast(F32)).cast(BF16)`, one job each; a BF16 product's result is
BF16 from the card (`Engine::matmul_dram_bf16`); a logical BF16 weight may be stored BFP (`with_storage`), which a
BF16 activation multiplies with a BF16 result; the casts run over runs of tiles (`tile_op::cast`), a job a run where
they took a job a tile; RMSNorm on BF16 takes its F32 statistic in one op (Burn's module bit for bit, 5 jobs against 9
at a decode row); an element-wise op over blocks reads BF16 buffers; an untransposed block copy of a BF16 tensor moves
whole tiles (`Session::copy_blocks`), not datums. Gates: `step76` (12 ops and a product against their compositions, a
row broadcast widened; the BFP8 weight; the norm), `step270::casts_over_runs_are_the_casts_a_tile`, conformance (ttsim
3,025 and the BF16 suites on card 0, `1794409578`: 17 BF16 conv entries left the list, passing since before
`9f873b8`), `step12_mnist`, `step77`/`90`/`94`. tt-mnist BF16 5.32 -> 5.04 ms a traced step (burn-flex 3.49, F32 1.36).

**The 1.7B on a BF16 stream** (`WeightOptions::bf16_stream`, `TT_BF16_STREAM=1`): activations BF16 between ops, the
body's weights logical BF16 stored BFP8, the norms' scales BF16; the embedding table F32 (each looked-up row narrowed:
the BF16 lookup still stages), the head logical F32 (F32 logits), and the attention block F32 (the fused `q|k|v`
product widened whole before it is split, the context narrowed after its heads are laid back), since the cache write
has no BF16 form. Card 1, `traced_generation`, decode step at 32 / 128 / 256 tokens and prefill at 32 / 128 / 256:

| run | decode, ms | prefill, tokens/s |
|---|--:|--:|
| FP32 stream (the default, BFP8 weights; `1794373840`) | 7.51 / 8.03 / 8.67 | 1,188 / 3,263 / 4,004 |
| BF16 stream, first (`1794411034`) | 12.60 / 13.05 / 13.71 | 346 / 986 / 1,258 |
| the casts over runs (`1794412350`) | 12.64 / 13.10 / 13.74 | 349 / 995 / 1,267 |
| `q|k|v` widened whole, the context after its reshape (`1794417125`) | 9.21 / 9.69 / 10.37 | 703 / 2,142 / 2,928 |
| BF16 block copies by tile (`1794420851`) | 9.20 / 9.73 / 10.36 | 704 / 2,137 / 2,936 |

The profile (`--profile`, card 1, `1794414535`, then `1794418401`) said where the time went: first, casts of views
(`q`, `k`, `v` as column blocks of the fused product, the attention context) through the BF16 bit repack, a datum an
entry (570 us a cast, 1,279 us a reshape, in a 256-token chunk); the casts' own job a tile cost nothing measurable.
Now, of a decode replay's 8.95 ms on the card: products 4.10 ms, the norms 2.17 ms (the statistic, its cast, the
division and the scale, five jobs where the FP32 stream's norm is one), `silu(gate) * up` 0.71 ms (three jobs where
the FP32 stream's is one), attention's rows 0.63, rope and the cache writes 0.54, casts ~0.5.

**Quality** (`step269`, card 0, `1794418406`): top-1 97.84% (227 of 232), top-5 100%, mean PCC 0.999594, against
BFP8 weights' 98.28% / 100% / 0.999678 on the same set: it misses the gate's top-1 threshold (the reference's less two
points) by one position. Recorded, not held; the thresholds stand.

The defaults after all of it (card 1): the FP32 stream 7.52 / 8.03 / 8.64 ms, 1,187 / 3,241 / 4,019 tokens/s
(`1794422115`), within its run-to-run band; the reference contract 9.84 / 10.35 / 10.98 ms, 1,096 / 3,082 / 3,886 tokens/s (`1794423342`; before, 9.82 / 10.33 / 10.95), within its band.

**Decision (the 0.5% rule):** the default stays the FP32 stream; the BF16 stream is an option. What it needs to be
judged again, each a BF16 form of an op the FP32 stream runs as one: the norm with its three roundings in one kernel,
`silu(gate) * up` with its three, and the attention block on BF16 (rope, the cache write as a bit copy, attention's
reads) so nothing is cast.

## W1: products with a BF16 result, and a BF16 packed twin (2026-11-11, cards 0 and 1)

Native BF16 arithmetic's third phase (roadmap W1; [bound](#w1-native-bf16-arithmetic-bounded-before-building-2026-11-11-card-0)).
A BF16 stream needs its products to make BF16: a separate narrowing op after each would cost more than the BF16 `A`
saves (decode: seven ops a layer).

**What changed.** `Session::matmul_dram_as(.., Elem::BF16)`: once an output tile's `K` chain is done the math role
waits for the Matrix Unit, rounds the tile in `Dst` with the compress's own quantize (`bf16::quantize_items`, its row
loop handed to the loop planner as items so the role keeps its replayed loops) over the rows it computed (a decode
row's eight), and the packer writes it as BF16 (`Out_data_format` 5, which truncates the already-rounded word). Only
the run of an output's last `K` chunk does: every chunk before packs its FP32 partial for the next. The four kernel
families take it (`matmul_items_continuing` for `K` whole, the one-row packed path and streamed `K`; the block
stream's subblocked, looped and written-out kernels, each tile at its own `Dst` rows with the math offset at zero).
`K` blocked through the result in GDDR is refused a BF16 result by name (burn-tt narrows the F32 product there). A
one-row BF16 result keeps a BF16 packed twin (32-byte face rows in FP32-sized slots, as `pack_row` lays a BF16 row),
which a product reads as its packed `A`.

**Gates** (`step270_native_bf16`, ttsim and card 0, `1794408773`): every schedule, FP32 and BF16 `A`s, BF16, FP32 and
BFP8 `B`s, ragged and whole, 11 cases: unrounded, the F32 product bit for bit; rounded and packed as FP32 (ttsim's
form), the F32 product rounded by the host's model; on silicon `bf16_from_f32` of the F32 product, bit for bit, and
the truncating pack without the quantize differs. Mutations each fail it: rounding every chunk (the streamed case
first), the subblocked or looped kernel without its quantize. The twin holds its row (an element-wise result's, a
product's), and a product through it is the product of a copy without one; a twin written at FP32 strides fails
(2,015 of 2,048 datums).

**The quantize's cost** (card 1, `silicon_probe_performance_contract::prefill_products`, BF16 `A`, BFP8 `B`, slope-timed,
`1794408399`; FP32 result -> BF16 result, us):

| product | HiFi4 | HiFi2 |
|---|--:|--:|
| [256, 2048] @ [2048, 6144] | 178.7 -> 191.2 (+7.0%) | 172.4 -> 189.3 (+9.8%) |
| [256, 2048] @ [2048, 16384] | 341.3 -> 366.0 (+7.2%) | 335.0 -> 364.7 (+8.9%) |
| [256, 8192] @ [8192, 2048] | 388.5 -> 389.8 (+0.3%) | 386.6 -> 388.4 (+0.5%) |
| [512, 2048] @ [2048, 6144] | 268.0 -> 292.6 (+9.2%) | 264.4 -> 284.6 (+7.6%) |
| [512, 2048] @ [2048, 16384] | 547.5 -> 581.5 (+6.2%) | 532.3 -> 565.4 (+6.2%) |
| [512, 8192] @ [8192, 2048] | 582.1 -> 581.1 (0%) | 577.3 -> 583.5 (+1.1%) |

Per output tile the quantize is a fixed ~32 SFPU instructions a row group, so it shows on the short-`K` products and
vanishes into `down`'s. A 256-token chunk's products pay ~43 us a layer, ~1 ms a chunk, against the ~5 ms the BF16
`A` saves (the bound's 1.19-1.24x on the products): **the kill does not fire.** The SFPU pass runs between a
subblock's `MVMUL`s and its pack; overlapping it with the next subblock's `MVMUL`s (two math streams) is the lever if
it ever matters.

## W1: BF16 tensors in their own slots, named in the tensor reference (2026-11-11, cards 0 and 1)

Native BF16 arithmetic's first phase (roadmap W1; [bound](#w1-native-bf16-arithmetic-bounded-before-building-2026-11-11-card-0)).
A BF16 activation must be read by products (`GATHER`, which steps a packed operand by its format's slot, 2,112 bytes)
and by element-wise and movement ops (`READ_RUN`, which stepped every tensor by an FP32 tile's 4,160). A tensor's
slots were not part of its reference, so the two could not meet: `alloc_elem` gave a BF16 tensor FP32 slots, and a
BF16 tensor in its own slots was misread by any run.

**What changed.**
- **`TensorRef::slot`** (word 6 of the first entry; 0 for `TILE_SLOT`, so every existing encoding is unchanged, or
  `BF16_TILE_SLOT`; anything else, or BF16 laid by column, refused). `READ_RUN`/`WRITE_RUN` and `SCATTER` step GDDR by
  it, read a BF16 tile whole (2,112 bytes) and write its 2,048 bytes of data; L1 keeps its `TILE_SLOT` stride, so no
  kernel's slots move. Every other record refuses a BF16 slot (`RANGE`), as do the moves that work on FP32 datums
  (`READ_TRANSPOSED`, `READ_BROADCAST_COL`). A `GATHER` operand's slot must agree with its format flags.
- **`DramTensor::alloc_elem`** gives `Elem::BF16` 2,112-byte slots, and `Placement::tensor_ref` names them (interleaved
  only; a BF16 weight laid by column names none, its `GATHER` flags give it). The 32-bit datum transfers
  (`write_bits`, the downloads and the DMA download) refuse a tensor in non-FP32 slots by name.
- **The hot path is unchanged:** `GATHER` keeps its constant stride; only runs and scatters compute theirs, once a
  record. A first cut that took the stride from the reference on every tile (`Cursor::next`) slowed every 1.7B row by
  0.1-0.7% (`1794372262`, `1794372946`) and was redone. B's safe image grows 364 bytes (37,596 -> 37,960; room 14,264).

**Gates.**
- `step270_native_bf16::a_bf16_tensor_is_copied_in_its_own_slots` (ttsim, card 0): a `[67, 300]` BF16 tensor (30 tiles,
  ragged) copied through `READ_RUN`/`WRITE_RUN` into BF16 slots with every datum's bits; a bit download refused by name.
  Control `tensor::probe_unnamed_slot` (the source named with no slot, as before): the copy moves other tiles' bytes.
  The control's first form unnamed both ends and passed: a run stepping both at 4,160 with 4,160-byte reads is a byte
  copy of the region.
- `tt-isa` record tests: slots step and size runs and scatters, refusals by record and move.
- The pinned matmul jobs: 54 of 224 cases change, every one with a BF16 operand (its reference names its slot, and its
  bases move with the smaller slots); re-blessed.
- `step172`/`step173` in the safe, fast and guarded read modes; card 0: `step270`, `step76`/`77`, `step204`, `step216`,
  `step232`/`233`/`239`/`241`, `step12_mnist` (golden unchanged), 40 of 40 (and 51 of 51 with the first cut).

**The 1.7B** (card 1, `traced_generation`, one burn-flex sample; before `1794349089` / `1794349769`, after `1794373840` /
`1794374519`):

| contract | decode step at 32 / 128 / 256 tokens, ms | prefill 32 / 128 / 256, tokens/s |
|---|--:|--:|
| performance | 7.52 / 8.03 / 8.62 -> **7.51 / 8.03 / 8.67** | 1,191 / 3,241 / 4,019 -> 1,188 / 3,263 / 4,004 |
| reference | 9.82 / 10.32 / 10.95 -> **9.82 / 10.33 / 10.95** | 1,099 / 3,092 / 3,891 -> 1,096 / 3,084 / 3,888 |

The rows move both ways; the one past 0.5% (+0.6%, the performance step at 256) is within that row's band for unchanged
programs (8.62-8.68 ms, `1794349089` and `1794291915`). Found on the way: the bench at 9 burn-flex samples overruns the
runner's 900 s; `TT_GEN_FLEX_SAMPLES=1` as the baselines ran.

## W1: native BF16 arithmetic bounded before building (2026-11-11, card 0)

Roadmap W1's next box, native BF16 arithmetic ([tt-metal-parity.md](../plans/tt-metal-parity.md) §5 W1), taken through
the 1.7B on a BF16 activation stream. The big-bet rule asks for its end-to-end prediction first. Release, safe image,
every tile, `0fb93a4` plus this change.

**The design it bounds.** A native BF16 op computes what today's composition computes (widen each BF16 operand with
the expand, run the F32 op, narrow once with the SFPU ties-even quantize and a BF16 pack), so it is a schedule choice
under ADR 0005, legal under both contracts. Only the model's activation dtype depends on the contract.

**A BF16 edge is its widened FP32 edge** (`step270_native_bf16::a_bf16_edge_is_its_widened_fp32_edge`, ttsim and card 0,
`1794369081`). Each of the 65,536 BF16 patterns, as a row of `A` against `B = [[1.0]]`, gives the same product bits read as
a BF16 edge (`SrcRoute::Edges`) as read from the expand's FP32 result. On both, the expand widens every pattern to its
bits shifted left 16: signed zeros, subnormals, infinities and NaN payloads kept. The control (bit 13 set in every
widened datum, which survives the TF32 cut) changes the products.

**Prefill products** (`silicon_probe_performance_contract::prefill_products`, `TT_CONTRACT_PREFILL` the 1.7B's four
products at 256 and 512 rows, `TT_CONTRACT_PREFILL_CONFIGS=fp32:bfp8:hifi4,bf16:bfp8:hifi4`, the new knob; `1794368656`).
The performance contract's weights and today's fidelity, `A` FP32 (today's stream) against BF16:

| us (TFLOPS) | qkv | o | gate\|up | down | a layer | ratio |
|---|--:|--:|--:|--:|--:|--:|
| 256 rows, `A` FP32 | 214.9 (30.0) | 119.1 (18.0) | 399.4 (43.0) | 471.7 (18.2) | 1,205 | |
| 256 rows, `A` BF16 | 177.3 (36.3) | 101.4 (21.2) | 341.2 (50.4) | 389.2 (22.1) | 1,009 | **1.19x** |
| 512 rows, `A` FP32 | 331.1 (38.9) | 189.3 (22.7) | 692.9 (49.6) | 664.0 (25.9) | 1,877 | |
| 512 rows, `A` BF16 | 266.5 (48.4) | 146.2 (29.4) | 544.2 (63.1) | 557.3 (30.8) | 1,514 | **1.24x** |

- A 256-row chunk's products save 196 us a layer, **4.7 ms** a chunk; a 512-row chunk's 363 us, **8.7 ms**.
- `A`'s gathers still cost: skipping them takes the 256-row layer to 806 (BF16) against 846 us (FP32).

**Predictions.**
- **Prefill:** a 256-token prompt (63.7 ms at 4,019 tokens/s, `1794349089`) loses ~4.7 ms of products: **~1.08x**, less
  the quantize's cost on each result tile and plus whatever half bytes buy the other ops. Under the plan's 1.10-1.24x,
  which took products as 79% of a chunk (a 64-token chunk of 2026-10-31); they are ~45% of a 256-token prompt now.
- **Decode at short context: ~0.** At `m` = 1 the products are bound by `B`'s reads (6.99 against 7.00 ms, above), and
  the other ops by latency (2.98 ms for 47 MB, `1793023409`).
- **Decode at long context: at most ~5% at 2K.** The step grows 4.9 us a position (7.52 -> 8.62 ms from 32 to 256 tokens),
  and the F32 cache is 393 KB a position, 0.84 us at 470 GB/s: attention is not byte-bound, so a BF16 cache saves at most
  ~0.42 us a position, ~0.9 ms at 2,048.
- **The kill does not fire** (below 1.05x on prefill and no decode gain). The quantize's cost is measured with P3's
  products; if it eats the prefill gain, the box stops there.
- **What it unblocks:** W3's `m` = 32 products (BF16 x BFP8 HiFi2 11.9 against 17.4 ms), the derived fidelity (it moves
  products only once `A` is BF16), the BF16 KV cache, and Burn's own BF16 arithmetic without cast ops.

## W1: the one-row path for a BF16 `A`, its decode products at the FP32 `A`'s step (2026-11-10, cards 0 and 1)

Roadmap W1's next box ([tt-metal-parity.md](../plans/tt-metal-parity.md) §5 W1). A one-row product over a long `K`
packs an FP32 `A` `[K / 32, 32]` (`tensor::pack_row`), and only a packed row takes the weight prefetch, the busy
prefetch and the streamed `K`. A BF16 `A` took none of them and read its `K / 32` tiles whole on every unit: decode
products 1.4x the FP32 `A`'s ("W1 bounded", below). Release, safe image, every tile.

**What changed.**
- **`pack_row` packs a BF16 row in its own format**: one read a tile (face 0 and face 1's first row, 544 bytes), two
  32-byte writes. The packed row sits in FP32-sized slots whatever its format, because `READ_RUN` steps a `TILE_SLOT`
  a tile in GDDR and in L1. A BFP row is refused by name.
- **The pairs step by the format's face row** (`matmul::packed_a_pairs`, `SrcRoute::packed_row_bytes`): `K` tile `kk`
  unpacks from `(kk % 16) * 32` bytes into packed face `2 ((kk % 32) / 16)`. The K-block and stream layouts keep the
  ring in FP32 slots (`SrcRoute::packed_row_slots`); a BF16 `A`'s own slot (2,112 bytes) would have laid it at the
  wrong stride.
- **`Session::matmul_dram` packs an `A` of FP32 or BF16**; a packed twin is looked up for an F32 `A` only. The
  prefetch, busy prefetch and stream follow the packed row with no new knob. No mover or firmware change.
- **Found on the way:** `Session::download_bf16` read every slot as 2,112 bytes and refused any BF16 tensor in
  FP32-sized slots. It now reads each slot at its own length.

**Bit for bit.** Every gate on ttsim, then card 0:
- the probe, alone on one unit: `probe_pair_src_rows::srcb_packed_bf16_row` (`1794347716`), under the faces, `SrcB`
  whole and `Auto` orders;
- the product path: `step204` (the packing against the host's reshape; the products, whole, K-blocked and streamed,
  against the row read whole and against an FP32 `A` of the same values), `step205`'s `bf16_rows_prefetch_as_fp32_rows_do`,
  `step216`'s `a_bf16_rows_products_read_their_b_under_the_ops_before_it` (`1794348020`, 27 of 27 with `step241`);
- `step233`, `step239` and `step240` (`1794348366`), and `step12_mnist` (`1794348056`).

The control, `matmul::probe_fp32_row_strides` (the BF16 row relayed at 64-byte rows), changes 96 of 96 columns. The
pinned jobs only grew: 26 BF16-row cases, every existing job word for word the same.

**Decode products** (`silicon_probe_performance_contract::decode_products`, card 0, `TT_CONTRACT_A=fp32,bf16`,
`TT_CONTRACT_B=bf16,bfp8`; before `1794332034`, after `1794348097`). Products a 1.7B step (24 layers and the head) at
`m` = 1, ms. The probe packs `A` at every product and hides no prefetch, so its sums are not a step:

| `B`, fidelity | BF16 `A` before | BF16 `A` after | FP32 `A` (same run) | after / FP32 |
|---|--:|--:|--:|--:|
| BF16, HiFi4 | 14.33 | **10.34** | 10.19 | 1.015 |
| BF16, HiFi2 | 14.30 | **10.22** | 10.15 | 1.007 |
| BF16, LoFi | 14.31 | **10.17** | 10.20 | 0.997 |
| BFP8, HiFi4 | 10.84 | **7.03** | 7.01 | 1.002 |
| BFP8, HiFi2 (the contract) | 10.74 | **6.99** | 7.00 | 0.998 |
| BFP8, LoFi | 10.79 | **6.99** | 6.99 | 1.001 |

- **Per product** (`B` BFP8, HiFi2, us): qkv 63.4 -> 59.7 (FP32 `A` 59.2), o 43.2 -> 32.2 (32.6), gate|up 148.9 -> 115.1
  (115.8), down 176.9 -> **71.3** (71.2), head 366.6 -> 312.5 (312.1).
- **The prediction** (at least the FP32 row's step) **holds within -0.3% to +1.5%.** The kill (> 3% above) does not
  fire. Half of `A`'s bytes buy nothing measurable: the products are bound by `B`'s reads.
- **Unchanged:** the FP32-`A` rows (10.17 -> 10.19 ms with `B` BF16 at HiFi4; 7.03 -> 7.00 BFP8 HiFi2), and every
  `m` = 32 row within 1% (the packing is `m` = 1's).

**End to end** (the 1.7B, `traced_generation`, card 1, the cards of the baselines; activations FP32, so its programs
are word for word the same):

| contract | step at 32 / 128 / 256 tokens, ms | prefill 32 / 128 / 256, tokens/s | runs (before -> after) |
|---|--:|--:|---|
| performance | 7.52 / 8.02 / 8.68 -> **7.52 / 8.03 / 8.62** | 1,190 / 3,259 / 4,012 -> 1,191 / 3,241 / 4,019 | `1794291915` -> `1794349089` |
| reference | 9.81 / 10.31 / 10.93 -> **9.82 / 10.32 / 10.95** | 1,098 / 3,091 / 3,881 -> 1,099 / 3,092 / 3,891 | `1794292593` -> `1794349769` |

Every row within -0.7% to +0.2%. The one past 0.5%, the 128-token prefill under the performance contract (-0.55%), runs
the programs it ran before, so it is the run-to-run spread, not this change.

**What this changes.** A BF16 `A` is no slower than an FP32 one at any `m`. No model gains yet: none makes a BF16
activation, so native BF16 arithmetic is the box that turns this into a step. When it lands, a one-row BF16 result
should write a BF16 packed twin. Today a BF16 `A` is packed again at every product, as the probe's rows are.

## W1: a packed tile whole in `SrcB`, a BF16 `A` past the FP32 `A`'s rate (2026-11-10, card 0)

Roadmap W1's second box ([tt-metal-parity.md](../plans/tt-metal-parity.md) §5 W1). A BF16 or BFP `A` sits in `SrcB`, where
a packed tile was not measured whole, so `PairOrder::Auto` gave every packed-`A` product the faces order (twelve
unpacks a pair, not two): prefill at HiFi4 1.4-2.0x slower than an FP32 `A` ("W1 bounded", below). Release, safe image,
every tile, card 0 throughout (gates and benches).

**Measured, then licensed.**
- **Bit for bit on ttsim and card 0** (silicon-operating-notes, "A packed operand's tile in `Src`"): a BF16 (laid as a
  weight or interleaved as an activation), BFP8, BFP4 or BFP2 tile unpacked whole into `SrcB` -- the 512-datum unpack
  of a one-face-row tile included -- equals the faces order and the decoded FP32 product, beside every `B` format, at
  every fidelity and on every path (`probe_pair_src_rows::srcb_whole_packed_tile` `1794328961`,
  `both_whole_packed_tiles` `1794328968`, each run alone first; gate
  `step241::whole_tile_orders_give_every_packed_a_its_bits` `1794328978`; control
  `a_half_whole_srcb_unpack_is_another_product` `1794328972`, the hook `matmul::probe_half_whole_srcb`).
- **`TileFormat::whole_tile_unpack` now licenses BF16 and BFP in either `Src`,** so `Auto` holds both tiles whole for
  every pair of edge formats. No default path changes: the models' products have an FP32 `A`, and the pinned jobs
  (`tile_op/golden.rs`, `golden/jobs_matmul.txt`) changed for the 20 packed-`A` pairs only, every FP32-`A` program word
  for word the same.

**Prefill products** (`silicon_probe_performance_contract::prefill_products`, TFLOPS, slope-timed; `faces` is
`TT_PAIR_ORDER=faces`, every product in the faces order: `1794329246`; `auto` the new default: `1794330574`).
The prediction (a BF16 `A` at the FP32 `A`'s rate or better at every fidelity) holds on every shape:

| shape | FP32 x BF16 HiFi4 (auto) | BF16 x BF16 HiFi4 faces -> auto | ... HiFi2 | ... LoFi | BF16 x BFP8 HiFi2 | ... LoFi |
|---|--:|--:|--:|--:|--:|--:|
| `[2048,2048]@[2048,16384]` | 55.3 | 29.7 -> **69.7** | 48.3 -> 69.8 | 47.8 -> 69.4 | 50.4 -> **76.4** | 67.5 -> 77.1 |
| `[1024,8192]@[8192,2048]` | 35.4 | 25.3 -> **40.9** | 39.7 -> 40.7 | 40.5 -> 40.7 | 45.6 -> 47.0 | 46.2 -> 47.1 |
| `[2048,8192]@[8192,2048]` | 49.3 | 24.9 -> **55.9** | 46.9 -> 56.0 | 55.9 -> 55.8 | 52.8 -> 67.9 | 65.6 -> 68.0 |
| `[4096,4096]@[4096,4096]` | 45.3 | 27.9 -> **59.8** | 40.5 -> 62.1 | 52.6 -> 62.4 | 47.0 -> 69.9 | 64.1 -> 70.0 |
| 512-row qkv `[512,2048]@[2048,6144]` | 34.1 | 23.0 -> **44.9** | 34.8 -> 46.1 | 40.0 -> 45.8 | 39.2 -> 49.5 | 52.0 -> 49.2 |
| 512-row gate\|up `[512,2048]@[2048,16384]` | 47.8 | 26.7 -> **59.4** | 37.8 -> 58.5 | 43.2 -> 59.7 | 41.0 -> 63.6 | 49.5 -> 64.9 |
| 512-row down `[512,8192]@[8192,2048]` | 23.0 | 21.7 -> **29.1** | 25.4 -> 29.6 | 29.0 -> 29.4 | 31.0 -> 30.0 | 29.8 -> 30.2 |

- **A BF16 `A` at HiFi4 is now 1.13-1.32x the FP32 `A`** (it was 0.51-0.96x on card 1), and the faces order's HiFi4 1.34-2.35x.
- **Fidelity no longer moves a BF16-`A` product:** HiFi4, HiFi2 and LoFi are within 1-4% of each other on every shape.
  The kernel stopped binding; `A`'s gathers bind instead. Skipping them (`tensor::probe_skip_a_reads`) lifts BF16 x
  BF16 HiFi2 1.14-1.96x on six shapes (56.0 -> 109.7 on `[2048,8192]@[8192,2048]`, 46.1 -> 77.9 on the qkv chunk;
  nothing on `[2048,2048]@[2048,16384]`, 69.8 -> 70.1) and BF16 x BFP8 HiFi2 1.23-2.01x (49.5 -> 99.7 on the qkv
  chunk). Each operand out of GDDR once is W2's ground; this sizes it.
- **§5's >= 60 TFLOPS at BF16-HiFi2 before W2:** met on two of seven shapes (69.8, 62.1), 56-59 on two more, 30-46 on
  the rest. tt-metal's at the same shapes: 122-204 (BF16-HiFi2), 183-270 (BF16 x BFP8 LoFi).
- **Two rows lose:** the 512-row qkv BF16 x BFP8 LoFi 52.0 -> 49.2 (0.94x) and the 512-row down BF16 x BFP8 HiFi2 31.0
  -> 30.0 (0.97x), one run each. Neither is a default path; each is to be re-read when BF16 activations make it one.

**H13 re-measured** (its 512-row chunk, qkv + gate|up + down, from the rows above): reference 1,844 us; BF16 x BF16
HiFi2 1,956 (faces) -> **1,448 us, 1.27x**; with BFP8 weights 1,373 (1.34x) at HiFi2, 1,361 (1.36x) at LoFi. H13's
kill (< 1.15x) no longer fires; its prediction (>= 1.3x) is met with BFP8 weights, today's performance contract.

**Packer L1 accumulation's ceiling, re-read** (`prefill_products_without_the_reload`, `auto` `1794330574`): with
packed tiles whole the reload no longer shows. Skipping it saves at most 2.5% of a product (one row 4.5%; several rows
read slower without it, so noise is about that size), and nothing on the 512-row chunk (1,448 us with the reload,
1,523 without, under BF16 x BF16 HiFi2). Under the faces order it had been up to 24% (and 12% on the chunk here:
1,956 -> 1,726 us). Below the big-bet rule's 3%.

**Decode products** (`decode_products`, `TT_CONTRACT_A=fp32,bf16`, `TT_CONTRACT_B=bf16,bfp8`; `faces` `1794331893`,
`auto` `1794332034`): the one-row BF16 `A` now takes the 512-datum whole unpack; no step sum loses.
- `m` = 1, products a step: BF16 x BF16 14.40 -> 14.33 ms; BF16 x BFP8 HiFi2 10.91 -> 10.74. One product slower
  (qkv BF16 x BF16, 99.5 -> 103.4 us); the one-row path for a BF16 `A` (the next box) binds there, not the order.
- `m` = 32: BF16 x BFP8 HiFi2 11.89 -> **10.67 ms** (HiFi4 14.71 -> 10.99); BF16 x BF16 HiFi4 15.15 -> 14.01. The
  BF16 x BF16 head and qkv read 4-8% slower; the BFP8 rows 3-32% faster.
- The FP32-`A` rows are unchanged within noise (their programs are), as is the 1.7B's step.

## W1: BFP8 weights the inference default, behind the contract switch and a model gate (2026-11-10, cards 0 and 1)

Roadmap W1's first box ([tt-metal-parity.md](../plans/tt-metal-parity.md) §5 W1; ADR 0006). The box needed the contract
switch and a model gate, since BFP8 weights' tokens are not the reference's. Release, safe image, every tile. Gates on
card 0, benches on card 1 (the W0 parity card).

**What landed.**
- **The switch:** `burn_tt::Numerics { Reference, Performance }`.
  - `TtConfig::numerics` / `TT_NUMERICS` set it for an attachment, `Reference` by default; `with_numerics` scopes it on
    a thread.
  - A trace records its contract (`TracedInference::numerics`) and the residency-plan key includes it. A capture
    refuses a switch part way (`step40::a_trace_freezes_the_contract_it_was_captured_under`, ttsim, with its negative
    control).
- **The models ask for it:**
  - `tt_models::quant::Plan::for_numerics`: reference, BF16-stored weights; performance, BFP8, with BFP4 `gate|up` as
    `WeightOptions::mlp_bfp4`.
  - `Llama::for_inference` / `Qwen35::for_inference`; `TracedGenerator` captures under the model's contract.
  - The model benches run the performance contract unless `TT_NUMERICS=reference`. `TT_WEIGHT_STORAGE` is now a probe
    outside the contracts.
- **The model gate, `step269_performance_contract`:** SmolLM2-1.7B traced, teacher-forced over eight chat prompts
  (232 positions).
  - HuggingFace's continuations and top-5 come from `llama_reference.py --prompt-set`
    (`tt_models::prompt_sets::smollm2_1_7b`).
  - PCC is taken against burn-flex's F32 logits. burn-flex is held to HuggingFace over the same set:
    `llama_1_7b_host::flex_reproduces_the_prompt_set`, largest logit difference 1.07e-4.

**Agreement** (card 0, `1794287910`, then passing in `1794288568`):

| run | top-1 | top-5 | PCC mean (least) |
|---|--:|--:|--:|
| burn-flex F32 | 100% | 100% | 1 |
| reference contract (BF16 weights) | 100% | 100% | 0.999998 (0.999994) |
| performance contract (BFP8 weights) | **98.28%** | **100%** | **0.999678** (0.999352) |
| BFP4 `gate\|up` (named option) | 86.64% | 96.55% | 0.932528 (0.773370) |

- **The thresholds:** the reference run less the owner's margin, 2 points of top-1 and top-5 and 0.005 of PCC.
  BFP8 clears top-1 by one position (228 of 232). It is deterministic, so it moves only with the code.
- **BFP4 `gate|up` misses tt-metal's acceptance floors** (top-1 90%, PCC 0.95) on this model. It is bit for bit its
  emulation (`step240`), so this is the format's quality, not an error. The owner kept it as a recorded option, to be
  judged again on the 8B-class model (W5).

**Decode and prefill** (card 1, `traced_generation`, the 1.7B, chunks 64 / 128 / 256, 512-position cache):

| contract | step at 32 / 128 / 256 tokens, ms | tokens/s at 32 | prefill 32 / 128 / 256, tokens/s | run |
|---|--:|--:|--:|---|
| reference (BF16 weights) | 9.81 / 10.31 / 10.93 | 101.9 | 1,098 / 3,091 / 3,881 | `1794292593` |
| **performance (BFP8 weights)** | **7.52** / 8.02 / 8.68 | 133.0 | 1,190 / 3,259 / 4,012 | `1794291915` |
| performance, BFP4 `gate\|up` | 6.90 / 7.42 / 8.06 | 144.9 | 1,202 / 3,276 / 4,075 | `1794293267` |

- The bound's 7.51 ms (`1794261034`) holds through `for_inference`.
- Against tt-metal's 10.55 ms in its performance mode on the same card, the default inference step is 0.71x.
- **Qwen3.5-4B** (`qwen35_traced_generation`, chunks of 16, 512-position cache):
  - **56.93 / 57.29 ms** a step at 32 / 256 tokens under the performance contract (`1794293972`), against 62.49 /
    62.82 under the reference contract the same day (`1794295094`): -8.9%.
  - Its tied head stays the F32 table under both: an untied, stored head would be a second copy of the table.
  - The ~21 ms greedy pick is untouched (W4).
  - Its BFP8 tokens are checked only against its own eager schedule; its model gate is an open roadmap box.

**Found on the way: a fused, stored Llama held five of its matrices twice.**
- `Llama::fused` left `q`, `k`, `v`, `gate` and `up` as slice views of the fused matrices.
- A `quant` plan then stored each view as a copy of its own. Slicing a stored weight in burn-tt widens it first.
- `step240::a_fused_stored_model_holds_each_weight_once` measured SmolLM2-135M fused and stored BF16 at 543 MB of GDDR
  against 399 MB unfused (`1794286677`).
- Re-pointing the parts at views of the stored whole made it worse: 1,034 MB, each view an F32 widening.
- `fuse` now drops the parts (they were never read once fused, as Qwen3.5's `fuse` already did). Fused and stored:
  399.0 MB BF16, 272.7 MB BFP8, no more than unfused (`1794286904`). This affected the BF16 default since it landed.
- **Still two copies, by design until the BF16 lookup lands:** the 1.7B's tied head (the table F32 for the lookup, the
  head stored).

## W1 bounded: the performance contract on this stack, before any plumbing (2026-11-09, cards 0 and 1)

Roadmap W1's first box ([tt-metal-parity.md](../plans/tt-metal-parity.md) §5 W1; ADR 0006), which absorbs H13 (the
fast-prefill contract, [dataflow-compiler.md](dataflow-compiler.md)). Card 1 (the card of the 9.90 ms baseline and of
tt-metal's table), release, safe image, every tile, `b438b9a` plus this change.

**Two instruments.**
- **`silicon_probe_performance_contract`** (new): one product at a time through `Session::matmul_dram`, traced, timed as
  the slope between a trace of 8 copies (prefill: 3) and a trace of 1 (`tt_tests::bench::trace_slope_us`, now shared
  with `silicon_probe_decode_stream`). `A` FP32 or BF16 (interleaved, as an activation); `B` stored BF16, BFP8 or BFP4
  (laid by column, as a model's weights); HiFi4, HiFi2, LoFi. Every timed product is checked bit for bit against exact
  sums (integer operands); a reading on values in [-1, 1] gives each configuration's PCC against an f64 product of the
  source values. Runs `1794257871` (decode), `1794258133` (prefill and the reload hook).
- **The 1.7B end to end** (`silicon_bench_models::traced_generation`, `TT_TILES=all`, fusion on) with its weights stored
  BF16, BFP8 or BFP4 (`TT_WEIGHT_STORAGE`): F32 activations, HiFi4, the reference arithmetic otherwise. Runs
  `1794260351`, `1794261034`, `1794261722`. Each run's tokens are checked against the eager schedule; BFP weights are
  other values, so their tokens are not the reference's.

**The probe does not calibrate for decode, so decode's verdict is the end-to-end run.** Its reference row (`A` FP32,
`B` BF16, HiFi4) sums to 10.15 ms of products a step (24 layers and the head), more than the model's whole 9.90 ms
step: an isolated one-row product packs its `A` row every time (the model's producer packs it once, a twin) and has no
ops between copies for its weight prefetch to hide under. The probe's ratios between rows stand; its sums do not.

### Decode

| Weights (A F32, HiFi4) | step at 32 / 128 / 256 tokens, ms | tokens/s at 32 | prefill 32 / 128 / 256, tokens/s |
|---|--:|--:|--:|
| BF16 (the reference contract) | 9.83 / 10.35 / 10.98 | 101.8 | 1,098 / 3,084 / 3,890 |
| BFP8 | **7.51** / 8.02 / 8.66 | 133.1 | 1,192 / 3,245 / 4,018 |
| BFP4 | **6.34** / 6.86 / 7.49 | 157.8 | 1,218 / 3,380 / 4,117 |

- **W1's decode kill does not fire.** The weights' bytes alone take the step 9.83 -> 7.51 ms (-24%), under the 8.0 ms
  line, at batch 1 against tt-metal's 10.55 in its performance mode (BFP4/BFP8) on the same card. §5 predicted
  5.5-6.5 ms for the whole contract; BFP4 alone gives 6.34.
- **Fidelity moves nothing at `m` = 1:** every row within 1% across HiFi4, HiFi2 and LoFi (the probe, all 18
  configurations). The m=1 products are not bound by math, as the 2026-10-31 correction said; ADR 0006's "bound by
  unpack and math" was the stale reading.
- **A BF16 `A` is slower today: 10.15 -> 14.35 ms of products** (the probe, `B` BF16). A one-row product packs an FP32
  `A` row to `[K / 32, 32]` (`Session` `packed_thin_a`) and only a packed row takes the weight prefetch
  (`weight_prefetch` requires `packed_a`); a BF16 `A` (`route.packed_a()`) takes neither and reads its `K / 32` tiles an
  entry each on every unit. `down` (`K` = 8,192) shows it plainest: 184 us whatever `B` is (BF16, BFP8, BFP4), against
  106 / 72 / 52 us with an FP32 `A`.
- **At `m` = 32** (tt-metal's `decode_mm.py` rows; probe sums, no prefetch): the reference 17.4 ms; `A` BF16 x `B` BFP8
  HiFi2 11.9, LoFi 11.0. tt-metal's 6.41 / 4.22 for the same products. There fidelity does count once `A` is BF16
  (15.3 HiFi4 -> 14.3 HiFi2 -> 14.1 LoFi with a BF16 `B`).

| m=1, probe, us (B GB/s) | qkv | o | gate\|up | down | head |
|---|--:|--:|--:|--:|--:|
| A FP32, B BF16, HiFi4 | 79.8 (325) | 38.2 (226) | 177.5 (390) | 105.9 (327) | 513.3 (404) |
| A FP32, B BFP8, HiFi4 | 59.2 (239) | 33.1 (143) | 115.4 (327) | 72.3 (261) | 312.9 (362) |
| A BF16, B BF16, HiFi4 | 98.4 (264) | 45.9 (188) | 243.5 (284) | 183.9 (188) | 626.3 (332) |
| A BF16, B BFP8, HiFi2 | 64.8 (218) | 44.4 (106) | 152.7 (247) | 183.5 (103) | 394.6 (287) |

### Prefill

TFLOPS, the probe (each with `A`'s gathers skipped in brackets, `tensor::probe_skip_a_reads`):

| shape | A FP32, B BF16, HiFi4 | A FP32, B BF16, LoFi | A BF16, B BF16, HiFi4 | ... HiFi2 | ... LoFi | A BF16, B BFP8, HiFi2 | ... LoFi |
|---|--:|--:|--:|--:|--:|--:|--:|
| `[2048,2048]@[2048,16384]` | 55.6 (69.3) | 55.8 | 29.7 (30.0) | 48.4 | 48.2 | 50.4 | 67.6 (84.6) |
| `[1024,8192]@[8192,2048]` | 35.3 (47.7) | 36.0 | 25.4 (25.9) | 39.7 | 40.1 | 45.4 | 46.0 (86.7) |
| `[2048,8192]@[8192,2048]` | 49.2 (70.7) | 49.7 | 24.9 (25.2) | 46.9 | 56.1 | 53.2 | 65.6 (84.4) |
| `[4096,4096]@[4096,4096]` | 45.2 (66.3) | 46.1 | 27.9 (28.1) | 40.4 | 52.6 | 47.4 | 64.2 (72.0) |
| 512-row qkv `[512,2048]@[2048,6144]` | 33.8 | 34.4 | 23.0 | 34.7 | 40.1 | 39.1 | 51.8 |
| 512-row gate\|up `[512,2048]@[2048,16384]` | 47.7 | 48.7 | 26.3 | 37.6 | 43.1 | 41.4 | 49.6 |
| 512-row down `[512,8192]@[8192,2048]` | 22.6 | 23.2 | 21.7 | 24.6 | 24.9 | 30.6 | 30.2 |

- **Today's reference products are faster than the scoreboard's rows** (30.4 / 14.5 TFLOPS through Burn with an FP32
  `B`, `1793388902`): with a BF16 `B` and timed as a slope, 35-56 TFLOPS.
- **A BF16 `A` at HiFi4 is 1.4-2.0x slower than an FP32 `A`** on tt-metal's shapes (1.04-1.8x on the chunk's), and
  skipping its gathers saves nothing: the kernel binds.
  A packed tile is measured whole only in `SrcA` (`TileFormat::whole_tile_unpack`; silicon-operating-notes, "a BF16 or
  BFP tile in `SrcB` (a packed `A`) is not yet measured whole and takes faces"), so a packed `A` turns `PairOrder::Auto`
  into `Faces` for the whole product. Fewer phases hide it (HiFi2 recovers to about the FP32 rate), so at the
  contract's fidelity the BF16 `A` buys little: BF16 x BF16 HiFi2 0.79-1.12x the reference, BF16 x BFP8 HiFi2
  0.87-1.35x, BF16 x BFP8 LoFi 1.04-1.53x.
- **§5's prediction (>= 60 TFLOPS at BF16-HiFi2 before W2): not met,** 25-48 TFLOPS. tt-metal's at the same shapes:
  122-204 (BF16-HiFi2), 183-270 (BF16 x BFP8 LoFi).
- **H13, killed.** Its contract (BF16 activations, HiFi2, packer L1 accumulation) on the 1.7B's 512-row chunk
  (qkv + gate|up + down): 1,862 us at the reference -> 1,984 us at BF16 x BF16 HiFi2 (0.94x), 1,822 with the reload
  skipped (its accumulation's ceiling, 1.02x), against its 1.15x kill. With BFP8 weights: 1,721 (1.08x) at HiFi2,
  1,512 (1.23x) at LoFi.
- **Packer L1 accumulation's ceiling** (`prefill_products_without_the_reload`, `matmul::probe_skip_reload`: each
  continuing K chunk keeps its handshake but skips reloading its priors; the products are wrong, only time counts; the
  hook's control `step241::a_skipped_reload_completes_and_is_another_product`, ttsim and card 0): under the reference
  row 0-1.5% (an FP32 `A`'s reload hides); under a BF16 `A` at HiFi2/LoFi up to 24% of a product (0 on some shapes) (`[4096^3]` BF16 x BF16
  HiFi2 3,399 -> 2,653 us; the 512-row gate|up 831 -> 630 us at BF16 x BFP8 HiFi2), none at HiFi4 (the faces order
  binds). It pays only once a packed `A` runs whole tiles.
- **End to end, BFP8 weights lift the prefill 3-9%** (3,890 -> 4,018 tokens/s at 256; BFP4 4,117).

### Accuracy (a reading, not a gate)

PCC against an f64 product of the source values, the decode shapes `gate|up` and `down` at `m` = 1 (the prefill shapes
read the same to the fourth digit): BF16 `B` HiFi4 0.999999, HiFi2 0.999992-0.999995, LoFi 0.99991-0.99994; BFP8
HiFi2 0.999986-0.999989, LoFi 0.99991-0.99992; BFP4 0.9952-0.9964 at every fidelity (BFP4's three bits fit LoFi's
slice). tt-metal's on its own products: BF16-HiFi2 0.999994, BFP8 0.99997 / 0.99989 (HiFi2 / LoFi), BFP4 0.9937.

### Also settled: §6 issue 1, the "1.7B prefill regression"

There is none. The ~2,090 tokens/s at 256 tokens recorded since 2026-11-03 are `traced_generation_stream_ceiling`'s
rows (its prefill in chunks of 64), not `traced_generation`'s (chunks of 64, 128 and 256): both run under the same
filter, and in `1794260351` they read 2,102 and **3,890** tokens/s, against H15's 3,827. The 11-07 table's prefill
column is the ceiling probe's. Also found on the way: a model benchmark attached the gate tile alone unless `TT_TILES`
was set, and the 1.7B's capture then overflowed its program cache, which burn-fusion surfaced as 1,228 panics behind
the first error; `silicon_bench_models` now runs on every tile unless `TT_TILES` says otherwise.

### What this changes

1. **BFP8 weights are W1's decode lever today,** with no new kernel: 7.51 ms, 1.4x tt-metal's batch-1 step on the same
   card.
2. **A BF16 activation needs two pieces before it pays:** a packed tile whole in `SrcB` (measured on ttsim, then an
   isolated silicon gate), and the one-row packing and weight prefetch taking a BF16 row. Until then it is slower in
   both decode and prefill.
3. **Packer L1 accumulation comes after (2):** its ceiling, up to 24% of a product, shows only under a packed `A`.
4. **Fidelity is a prefill and batched-decode lever, not a batch-1 one.**

## Training on every tile, traced by default (2026-11-09, card 0)

Roadmap W6 and W8. The owner's call: every tile is the default and the faster mode is the default. Release, card 0,
`tt-mnist`, MNIST 784-512-256-10 at batch 64 and the `--model transformer` benchmark (50 steps), reference contract.
Times are a step after the first (`tt-mnist` now prints the first step apart, as the transformer already did).

| Workload | 1 tile, eager | every tile, eager (`work:64:4`) | every tile, traced | burn-flex, same runs |
|---|--:|--:|--:|--:|
| MNIST | 2.17 ms | 1.55-1.81 | **1.31-1.39** | 2.28-2.62 |
| MNIST `--hidden 128` | — | — | 1.06 | — |
| MNIST `--bf16` | — | 75.6 | **5.33** | — |
| MNIST `--model cnn` | 154.1 | 71.0 | **31.4** | — |
| transformer | 8.52 | 9.42 | **3.75** | 3.86-4.36 |

- **The spread sweep** (`TT_SPREAD`, every tile; MNIST over 300 steps with the first included, transformer after the
  first):

  | Spread | MNIST eager | MNIST traced | transformer eager | transformer traced |
  |---|--:|--:|--:|--:|
  | `all` | 8.3 | 12.4 | 12.37 | 3.77 |
  | 1 | 2.5 | 21.3 | 8.67 | 11.84 |
  | 2 | 2.4 | 14.6 | 7.82 | 6.95 |
  | 4 | 2.3 | 10.7 | 9.53 | 4.61 |
  | 8 | 2.7 | 10.4 | 11.57 | 3.76 |
  | 16 | 3.8 | 10.4 | 11.90 | 3.75 |
  | `work:16:2` | 4.4 | 13.4 | 7.73 | 6.87 |
  | `work:64:4` | 3.3 | 11.0 | 9.37 | 4.60 |

  An eager op pays the host ~5 us for each unit it runs on (2026-10-14), a replayed op nothing, so eager wants few units
  and a trace every one. So the two are now set apart: `Session::set_capture_spread` gives the ops queued in a capture
  their own spread, and burn-tt opens an eager op at `work:64:4` (ResNet-18 146 against 232 ms at `all`, ViT-Tiny 116
  against 223, 2026-10-27) and a captured one on every unit. `TT_SPREAD` still sets both. The bits are the same.
- **The traced MNIST column above was not a steady-state regression.** It looked like one (3.0-3.5 ms over 300 steps from
  `e594966` to `59e5c9a`, 11.9-12.5 from `9977ad8`; `git bisect`, first bad `9977ad8`, the measured block choice made the
  default). A replay on the card is the same either way (832 against 855 us, profile mode), and a fit over 100 / 300 / 900
  steps gives measured 3.24 s once then 1.86 ms a step, `TT_MATMUL_BLOCK=auto` 0.48 s then 1.58: the first step times
  each product's block candidates on the card. Build time is not a target; caching the choices is a roadmap item.
- **The defaults now:** `Topology::single(card)` and burn-tt's auto-attach open every surviving tile (was the gate tile
  and `TileChoice::First`); `tt-mnist` trains traced on one card without `--fusion` (`--eager` opts out).
- **Found:**
  - `tt-mnist --fusion` panics in burn-fusion (`Should have handle for tensor`, then `ordering.rs:65` index out of bounds)
    on one tile and eager too, at `3e4cefd`. Not caused here; roadmap W8.
  - One run of eager MNIST at `TT_SPREAD=work:32:4` failed reading the loss ("An error happened during execution");
    five reruns passed. Unexplained; recorded in case it recurs.
- **Gates:** `step177_op_spread` (new case: a capture spread applies to captured ops only, with no capture spread as the
  control) on ttsim and card 0; `--smoke` on card 0 790 of 791 (`1794236545`), the one failure the two-chip
  `step12_mnist` case, whose Ethernet link is down after tt-metal's runs on card 1 until both boards are reset; the
  single-card `step12_mnist` cases pass, the golden unchanged. After `tt-smi -r` of both boards: `step12_mnist` on
  `--device all` 16 of 16, the two-chip case included; `cargo xtask conformance --release` on card 0, now on every tile
  by default, 2,973 passed, 52 failed as expected, none unexpected (`1794254894`), as on one tile.

## tt-metal on the same card: Qwen3.5-4B (2026-11-09, card 1)

tt-metal v0.77 (`d53c2a71fb0`), `models/demos/blackhole/qwen36` (single-P150 path, written for Qwen3.5-9B; it read the
4B's config unchanged: 32 layers, 24 Gated DeltaNet and 8 full attention), our `vendor/weights/qwen3.5-4b` shards with
the pinned revision's config and tokenizer. `text_demo.py -k "traced_128 and not 128k"`, batch 1, 128-token prompt,
greedy. Card 1 reset before and after; `step12_mnist::the_mlp_trains_on_a_reduced_dataset` passed on it after
(`1794236081`). Logs: `crates/tt-tests/bench/ttnn_parity/results-2026-11-09/qwen35-4b-demo.summary.log`.

| | tt-metal | ours (2026-11-07, `1794027144`) |
|---|--:|--:|
| Decode step, on the card | **38.0 ms** (100 trace replays back to back) | 62.5 host-timed; ~21.4 of it the greedy pick, so ~41 without it |
| Decode step, host-timed | 44-46 ms (~22 tokens/s) with the host quiet; 61-83 while a Rust build ran | 62.5 |
| Greedy pick | on the host, over the 248,320 logits read back (in the ~7 ms host share) | on the card, 8 parts on one unit each (W4) |
| TTFT, 128 tokens | 0.34-0.43 s | — |
| Weights | MLP gate/up BFP4, down and attention/DeltaNet projections and head BFP8; LoFi, FP32 Dst, packer L1 accumulation; KV and SDPA BF16 | BF16-stored, F32 compute at HiFi4 (reference) |
| Batch 32 | not on one device (the demo's batched path is tensor-parallel only) | none |

- **Reading.** tt-metal's step moves roughly a third of our weight bytes and is still 38 ms, so it is not
  bandwidth-bound; its time is in the DeltaNet layers and small ops. Without our greedy pick we are at ~41 ms with BF16
  weights at HiFi4. W4 (a grid-wide argmax) puts our host-timed step below tt-metal's; W1 then cuts the products'
  ~19.5 ms by about half.
- The output is fluent; the prompt is the shared "condiment" paragraph, so it mostly copies (weak accuracy evidence).
- **For W5:** tt-metal runs Qwen3.5-9B on one P150 with this code; it is ungated (Llama-3.1-8B returns 403 here).

## tt-metal on the same card: SmolLM2-1.7B and its products (2026-11-09, card 1)

Roadmap W0; it closes F1 of [tt-metal-comparison.md](tt-metal-comparison.md). This is the first same-card, same-model
measurement of tt-metal against this stack.

**Conditions:**
- **Card:** card 1 (p150a, `0000:02:00.0`, firmware bundle 19.14.0), AICLK 1350 MHz read from sysfs before and after each script.
- **tt-metal:** `/home/carl/projects/tt-metal-v077` at `d53c2a71fb0` (ttnn `0.77.1.dev0`, its own SFPI 7.69), fenced with `TT_VISIBLE_DEVICES=1`.
- **Grids:** compute grid 11x10 (110 cores; fast dispatch takes a column), DRAM grid 8x1.
- **Card resets:** card 1 alone, before the runs (the first op hung silently without one) and after them.
- **Scripts and raw results:** `crates/tt-tests/bench/ttnn_parity/` (README there). Micro rows: `ttnn-1794195777`.
- **Our side** is the current scoreboard (BF16-stored weights, reference contract, card 1).

**The model, SmolLM2-1.7B-Instruct through `tt_transformers`' `simple_text_demo`:**
- the same `model.safetensors` as ours;
- trace on, paged attention;
- the demo's ~114-120-token prompts padded to 128;
- batch 1 greedy, batch 32 the demo's sampling.

| tt-metal precision | batch | TTFT ms | decode ms a step | tokens/s/user | tokens/s |
|---|--:|--:|--:|--:|--:|
| performance: FF1/FF3 BFP4-LoFi, FF2/QKV/O/KV BFP8-HiFi2 | 1 | 18.31 | **10.55** | 94.81 | 94.81 |
| accuracy: QKV/O/KV BF16-HiFi4, SDPA HiFi4, MLP BFP8-HiFi2 | 1 | 20.7 | 12.24 | 81.67 | 81.67 |
| all-BF16 weights and KV (MLP HiFi2 with a 16-bit `Dst`, attention HiFi2; LM head still BFP8) | 1 | 24.98 | 11.3 | 88.49 | 88.49 |
| performance | 32 | 5.25 a user | **24.82** | 40.29 | **1,289** |
| accuracy | 32 | 6.41 a user | 29.15 | 34.31 | 1,098 |
| all-BF16 | 32 | 6.52 a user | 28.23 | 35.42 | 1,133 |

- **Ours, batch 1:** 9.90 / 10.95 ms at 32 / 256 tokens, bit for bit the F32 model.
  - That is faster than every tt-metal mode at batch 1, including BFP4/BFP8 at a fraction of the bytes.
  - Ours has no batch 32.
- **Prefill.** tt-metal's 18.3 ms for ~120 tokens is ~6,600 tokens/s, against our 3,040 at 128 tokens (H15, `1793549551`), or ~2,150 in the runs since 2026-11-03 ([tt-metal-parity.md](../plans/tt-metal-parity.md) §6, issue 1).
- **All-BF16 with an FP32 `Dst` does not fit.** HiFi2 and HiFi4 with fp32 accumulation on the MLP overflow L1 in prefill warm-up: "circular buffers ... grow to 1618816 B which is beyond max L1 size of 1572864 B".

**Decode products, M = 32, SmolLM2-1.7B shapes.**

How they were run:
- DRAM-sharded weights over 8 banks; the activation and the output BF16 and L1 width-sharded;
- fp32 `Dst` on, packer L1 accumulation on;
- the best in0 grid and `in0_block_w` from a sweep.

How they are timed:
- us is the slope between a 1-op and a 21-op trace replay;
- GB/s is the weight bytes over that slope.

| shape | BF16-HiFi2 | BF16-HiFi4 | BFP8-HiFi2 | BFP8-LoFi | BFP4-LoFi |
|---|--:|--:|--:|--:|--:|
| `qkv` 2048 -> 6144 | 55.5 us, 454 GB/s | 86.9, 290 | 48.3, 277 | 31.4, 427 | 27.5, 257 |
| `o` 2048 -> 2048 | 20.7, 406 | 31.7, 265 | 18.5, 240 | 12.5, 358 | 11.6, 203 |
| `gate\|up` 2048 -> 16384 | 142.0, 473 | 225.2, 298 | 121.4, 294 | 82.5, 432 | 66.6, 283 |
| `down` 8192 -> 2048 | 70.0, 479 | 111.4, 301 | 61.0, 293 | 39.3, 454 | 33.1, 285 |
| head 2048 -> 49152 (6 splits; one overflows L1) | 428.4, 470 | 681.1, 296 | 380.1, 281 | 246.5, 434 | 208.4, 272 |
| **24 layers + head, derived** | **7.34 ms** | **11.61 ms** | 6.41 ms | **4.22 ms** | 3.71 ms |

- **The DRAM-sharded factory computes on its 8 reader cores,** one a bank. HiFi4, and BFP8 at HiFi2, are compute-bound there at ~290-300 GB/s.
  - tt-metal's BF16-HiFi4 products alone (11.6 ms) take longer than our whole bit-exact step.
  - Ours spread a product's columns over 64-96 units.
- **Plain `ttnn.linear`** (DRAM-interleaved, auto config) holds ~390 GB/s in BF16 on wide `N`, and 230 on `down`.
- **PCC against float64:**
  - BF16-HiFi2 0.999994;
  - BF16-HiFi4 0.999999;
  - BFP8 0.99997 (HiFi2) / 0.99989 (LoFi);
  - BFP4 0.9937.
- **What W1 can expect.** BFP8-LoFi products are a 4.2 ms floor for this model on tt-metal's schedule, against 7.3 in BF16-HiFi2. This is the size of W1's prize at batch 1 ([tt-metal-parity.md](../plans/tt-metal-parity.md) W1).

**Prefill GEMMs** (DRAM-interleaved, BF16 out, packer L1 accumulation; TFLOPS from the slope between 1- and 6-op replays; the
best explicit 2-D multicast config of a sweep, ttnn's auto config in brackets):

| `M x K x N` | BF16-HiFi2, fp32 | BF16-HiFi4, fp32 | BF16 x BFP8-LoFi, fp32 | BFP8 x BFP8-LoFi | ours, TF32-HiFi4 through Burn (`1793396429`) |
|---|--:|--:|--:|--:|--:|
| 2048 x 2048 x 16384 | 122.1 (73.1) | 74.2 (73.8) | 182.9 (76.7) | 192.3 (174.5) | 30.6 |
| 1024 x 8192 x 2048 | 155.3 (96.9) | 100.5 (83.4) | 222.1 (98.0) | 252.7 (144.3) | 11.4 |
| 2048 x 8192 x 2048 | 204.3 (120.0) | 116.7 (103.0) | 270.4 (121.2) | 314.7 (196.5) | 14.3 |
| 4096 x 4096 x 4096 | 136.7 (143.2; 195.0 fp32 off) | 83.6 (111.8) | 222.9 (136.3) | 249.8 (219.0) | — |

- **At the same HiFi4,** tt-metal's BF16 products run 2.4-8.8x ours. Its operands are BF16, 2-D multicast, on 110 cores.
- **At its default fidelities** the gap is 4-22x.

This is W2's and W1's case ([tt-metal-parity.md](../plans/tt-metal-parity.md)).

**Microbenchmarks** (`ttnn_reference.py`, host-timed medians of 15; eager sync / eager batched a op / traced):

| case | us | check |
|---|---|---|
| add F32 64x64 | 109.4 / 61.9 / 33.8 | bit-exact |
| add F32 2048x2048 | 207.6 / 120.7 / 145.2 | bit-exact |
| matmul F32 256³ | 82.2 / 38.3 / 35.0 | max abs 0.083 |
| matmul BF16 1024³ | 96.7 / 45.9 / 72.6 | max abs 2.68 |
| embedding 49152 x 576, one token, BF16 | 82.2 / 36.4 / 33.4 | bit-exact |

F32 embedding is refused: `weights.dtype() == DataType::BFLOAT16`.

**Card health afterwards.** `cargo xtask silicon --release --device 1 --filter step12_mnist` passed 7 of 8 (`1794198015`). The
eighth, `the_mlp_trains_sharded_over_two_chips_matching_the_golden`, opens both cards whatever `--device` says, and failed
with "transfer 1 was not acknowledged". This is the known link state after tt-metal has run
([silicon-operating-notes.md](silicon-operating-notes.md#running-tt-metal-after-this-repos-gates-2026-10-13-card-1)). Reset
both boards before the next mesh gate.

## Qwen3.5-4B's step on the card: a third of it is the greedy pick; the even deal's 0.4% is the head (2026-11-08, cards 0 and 1)

Roadmap Track 2 item 3 ("a replay's own wall time on the card") and item 2b's last box (the even deal's 0.4%), in one
profiling pass. The rules were fixed before the runs.

**What the profile mode now reports (host only, no firmware change).** The mover stamps `LIST_BEGIN` / `LIST_END`
around every replay whatever the window (`mover.rs`'s `call`), so each replay's wall time on the card is unit 0's last
`LIST_BEGIN` to the `LIST_END` after it (`profile_mode::replay_wall`). `Profiler::drained` now keeps a
`ReplayRecord` for every replay, overflowed ones too, with:
- its window, and the units that overflowed;
- its wall on unit 0 and on the longest unit;
- the lists queued before it;
- its ops' summed spans;
- the program bytes put back for it, by the B movers and by the host;
- its host time, and the part of that spent reading the stamps back.

The trace's summary gains a line, "On the card, a replay … is in no covered span", and names the ops no replay
stamped. `replays.tsv` holds one row per replay. burn-tt's Replays table gains "on the card ms" and "stamps read back
ms". Gate `silicon_profile_mode` (card 0, `--feature profile`, 6 of 6, `1794101761`) checks that each whole replay
has spans ≤ wall ≤ its host time. Its overflow test is the negative control: the uncovered time must show and the
lost ops must be named. `cargo xtask pipeline-report <a> --against <b>` diffs two profiles by label (ops.tsv) and by
product class (the slowest unit).

**Runs** (card 1, release, safe image, every tile, `51817f5` plus this change, each run its own process):
- profiled, `TT_GEN_PROMPTS=32 TT_GEN_NEW=96 TT_GEN_SAMPLES=1 TT_PROFILE_DETAIL=pipeline --profile`, in the order
  on `1794101823`, off `1794103109`, off `1794104384`, on `1794105660`;
- unprofiled at the default prompts, on `1794106945`, off `1794107760` (off is `TT_EVEN_DEAL=0`).

Every run passed its in-run checks: tokens and logits equal the eager schedule bit for bit, and every generation's
tokens equal the logits path's. (This bench prints no `TOKENS` digest.)

| run | deal | `Step(64)` on the card (unit 0), us | covered spans (1,071 ops), us | in no span, us | host, unprofiled, 32 / 256, ms |
|---|---|--:|--:|--:|--:|
| `1794101823` | on | 64,340.5 | 42,820.6 | 21,519.9 | |
| `1794103109` | off | 64,150.6 | 42,671.8 | 21,478.8 | |
| `1794104384` | off | 64,147.3 | 42,657.7 | 21,489.6 | |
| `1794105660` | on | 64,337.7 | 42,823.1 | 21,514.6 | |
| `1794106945` | on | | | | 62.522 / 62.863 |
| `1794107760` | off | | | | 62.260 / 62.593 |

**Item 3: the time is on the card.**
- The card wall, 64.34 ms, is 2.9% above the unprofiled host step (62.52), inside the 5% rule. The excess is the
  stamping's own cost on the card.
- The host adds nothing measurable around a replay. No program is put back on any replay (0 bytes by the movers, 0 by
  the host).
- Profiled, the host's 161-166 ms a replay is 92-97 ms of reading the stamps back, plus the step itself. Profiled
  host times are not comparable with unprofiled ones.
- Step(128) gives the same picture: 64.44 / 64.24 ms on the card.
- **The 21.5 ms in no span is the greedy pick.** Spans tile the list (barrier end to barrier end, the first from
  `LIST_BEGIN`), so the only time outside them is the ops never stamped: 1048-1056.
  - Ops 1048-1055 are `generate::greedy`'s eight parts (248,320 = 8 x 31,040 columns). Each holds its part's row on
    one unit, and its `argmax gather` is an estimated 6,084 stamps on unit 0, against a 928-stamp window: no window
    can hold one, so every replay that tries overflows.
  - Op 1056 is a state write-back, about 34 us like its 22 siblings.
  - The parts therefore take ~21.4 ms a step, ~2.7 ms each: a third of the step.
  - Eager, the same kernel measures 4.7 ms a part on average (90 ops in this run's eager validation), 98% of it
    waiting on data.
- Without them the step's ops are 42.8 ms: the head 5.4-5.6, the weight products ~19.5, the rest as on 2026-10-31.

**The even deal's 0.4% is the tied head.** Unprofiled, it costs +0.26 / +0.27 ms at 32 / 256 tokens, again. On the
card, +190 us of the wall in both pairs, +149 / +165 us of it in covered spans.

`pipeline-report --against`, on less off:

| pair | `float_matmul` spans (272 ops) | class `last` (the head, op 1046), slowest unit | next largest class |
|---|--:|--:|--:|
| `1794101823` - `1794103109` | +0.153 ms | **+0.182 ms** (5.440 -> 5.622) | -0.056 |
| `1794105660` - `1794104384` | +0.160 ms | **+0.215 ms** (5.404 -> 5.619) | -0.053 |

- One class carries it: ≥ 0.15 ms in both pairs, the same sign. Every other class is under 0.06 ms and changes sign
  between pairs. By the rule, it is located.
- **Why.** Without the even deal, the head's 2.58 GB are dealt over 64 units (40.4 MB each, the slowest 1.03x the
  mean). With it, they are dealt over 88 (29.3 MB each). The mean unit is faster (5.13 against 5.26 ms), but the
  spread is wider (1.09x) and the slowest unit slower.
- The head already reads at ~475 GB/s against the card's 512, so the 24 more readers add no bytes in flight that GDDR
  can serve. They only add channels' unfair service ("What holds card reads at ~430 GB/s" below).
- **The rule this suggests** (not built, roadmap item 2b):
  - deal a product evenly only where its uneven deal is not already at the card's read rate;
  - statically, for example: not where its bytes per unit exceed a bound that its rate makes GDDR-bound;
  - host only, bit for bit, the same for every model;
  - worth at most ~0.2 ms of Qwen3.5's step (0.3%);
  - before it changes the default, bracket it on the 1.7B and on Qwen3.5 under the 0.5% rule.

## The even deal, the default: a 1.7B decode step 10.14 -> 9.90 ms (2026-11-07, cards 0 and 1)

Roadmap Track 2 item 2b ([plan](../plans/decode-bytes-in-flight.md#the-even-deal-the-default-2026-11-07-cards-0-and-1)).
X10's even form (below) was killed narrowly by its rule (`gate|up`'s slowest unit 1.094x against 1.10x). Run-time
column claims' ceiling with whole columns (105.4 us) matched the even deal's measured `gate|up` (106.5 us), so claims
are not built. The owner's call: the even deal becomes the default instead (`Session::set_even_deal`,
`TT_EVEN_DEAL=0` off). Each one-row product's in-span columns are dealt over its prefetching units too, and each
column's sum stays on one unit, so the result is bit for bit.

- **Card 0** (release, safe image): `step188` 3 of 3, `step187`, `step205`, `step216`, `step268` and `step12_mnist`'s
  goldens (`1794024322`); `--smoke` 1,274 of 1,274 (`1794026773`; its 11 two-card tests rerun once card 1 was free,
  `1794029886`).
- **Card 1** (release, every tile, each run its own process; medians; off is `TT_EVEN_DEAL=0`):

| run | deal | 1.7B decode 32 / 256, ms | 1.7B prefill 32 / 256, tokens/s | 135M decode 32 / 128 / 256, ms |
|---|---|--:|--:|--:|
| `1794024329` | off | 10.180 / 11.166 | 1,096 / 2,094 | |
| `1794024534` | on | 9.963 / 10.948 | 1,100 / 2,101 | |
| `1794024746` | off | 10.176 / 11.178 | 1,098 / 2,102 | 7.049 / 7.505 / 8.174 |
| `1794025139` | on | 9.957 / 10.952 | 1,099 / 2,102 | 7.031 / 7.506 / 8.170 |
| `1794025528` | on | 9.775 / 10.945 | 1,100 / 2,103 | 7.036 / 7.524 / 8.174 |
| `1794025917` | off | 10.049 / 11.193 | 1,099 / 2,102 | 6.978 / 7.518 / 8.203 |

| run | deal | Qwen3.5-4B decode 32 / 256, ms | prefill 32 / 256, ms | run | ResNet-18 / ViT-Tiny traced, ms |
|---|---|--:|--:|---|--:|
| `1794026313` | off | 62.231 / 62.584 | 460.9 / 3,685.5 | `1794029589` | 12.504 / 7.626 |
| `1794027144` | on | 62.467 / 62.813 | 461.2 / 3,687.2 | `1794029662` | 12.313 / 7.593 |
| `1794027958` | on | 62.496 / 62.858 | 461.0 / 3,688.6 | `1794029732` | 12.488 / 7.609 |
| `1794028778` | off | 62.224 / 62.592 | 460.6 / 3,684.9 | `1794029804` | 12.326 / 7.608 |

- **The 1.7B** (the mean of the runs' medians): 10.135 / 11.179 -> 9.898 / 10.948 ms (-0.24 / -0.23 ms, -2.3 / -2.1%), the same tokens in every run.
- **Qwen3.5-4B: 0.4% slower** (0.25 ms of 62.5), reproducibly, under the 0.5% rule fixed beforehand. Not located yet.
- The 135M, the 1.7B's prefill, ResNet-18 and ViT-Tiny within noise.

## X10, a deal sized to each unit's rate: bounded, killed (H18) (2026-11-07, cards 0 and 1)

Roadmap Track 2 item 2b, `gate|up`'s evenness ([plan](../plans/decode-bytes-in-flight.md#x10-evenness-opened-2026-11-07)).
Card 1, release, every tile, the 1.7B with BF16 weights; card 0 for `step205` (`1794016170`, 9 of 9).

- **The meter** (`cargo xtask pipeline-report`, `1794015328`): `gate|up`'s slowest unit 116.2 us, its mean 71.7. The
  24 prefetching units read nothing in span and wait ~100 us; units 0-79 read 3 columns in span, 80-95 read 2. Position
  second (unit 30 slowest in 24 of 24 layers), not chance.
- **Even** (`TT_PROBE_DEAL=even`, the in-span columns over the prefetching units too), decode step at 32 / 256 tokens:
  off 10.017 / 11.201 (`1794017941`), even 9.820 / 10.997 and 9.814 / 10.953 (`1794018143`, `1794018346`), off
  10.061 / 11.192 (`1794018549`); `gate|up`'s slowest unit 116.5 -> 106.5 us (`1794016196` against `1794016777`,
  `1794017355`). Same tokens in every run. Killed by its rule (1.094x against 1.10x), kept as a probe.
- **Position weights** (the even runs' measured rates as a table): `gate|up` 104.6 us (1.02x against even), the head
  2-3% slower, the step 9.890 / 11.018 and 9.876 / 11.044 against even's 9.826 / 10.989 and 9.762 / 10.968
  (`1794020364`-`1794022130`). Killed: a unit's rate follows the load the deal gives it.

## The firmware diet: B's room 180 -> 10,356 bytes at the same speed; H16 and H17 killed (2026-11-06, cards 0 and 1)

Roadmap Track 2 item 2b's next steps. Its third lever (atomic column claims or a dedicated prefetcher) needs new
firmware, and B's mover had 220 bytes left in its tightest build. So: make the budget visible, delete what the
defaults never run, then try the two remaining ideas with numbers fixed beforehand
(`docs/learnings/dataflow-compiler.md` §13, H16 and H17).

**Room** (`cargo xtask fw-size`, new; bytes to the end of the last L1 section, room to the slot's end):

| build | `dm_b` before | `dm_b` after | room before | room after |
|---|--:|--:|--:|--:|
| safe | 40,360 | 37,596 | 4,568 | 14,628 |
| `encoded-guard` | 42,532 | 39,792 | 2,396 | 12,432 |
| `profile` + `encoded-guard` | 44,748 | 41,868 | 180 | 10,356 |

- `fb2ec4b`: the production role images leave guarded runs out (only `tt_kernels::atomics` arms them; the probe
  images `guarded_t0..2` keep them): the largest role image 8,884 -> 6,496 bytes, the slots 9,600 -> 7,168, B's slot
  44,928 -> 52,224. B's code unchanged.
- `61604b9`: layer sub-traces retired (opt-in and slower since 2026-10-23): B -1,624, NC -704.
- `61a71b2`: X9's two-copy weight layout retired (opt-in since 2026-11-03; C1 holds its gain in one copy): B -1,140,
  the span block out of the `GATHER` arm.
- Card 0: `--smoke` 1,273 of 1,273 (`1793984685`, its eight two-card tests rerun once card 1 was free,
  `1793987899`); `step105`/`step106` from the guarded images (`1793983256`).

**Speed** (card 1, release, every tile, each run its own process; medians, ms):

| run | ResNet-18 traced | ViT-Tiny traced | 1.7B decode, 32 / 256 tokens | 1.7B prefill, 32 / 256, tokens/s |
|---|--:|--:|--:|--:|
| `41575d1` (`1793984806`) | 12.488 | 7.681 | 10.071 / 11.195 | 1,097 / 2,097 |
| diet `61a71b2` (`1793985175`) | 12.496 | 7.610 | 10.062 / 11.184 | 1,099 / 2,104 |
| diet (`1793985451`) | 12.468 | 7.628 | 10.038 / 11.167 | 1,104 / 2,105 |
| `41575d1` (`1793985728`) | 12.377 | 7.640 | 10.015 / 11.146 | 1,098 / 2,101 |
| diet (`1793986026`) | 12.317 | 7.624 | 9.990 / 11.158 | 1,106 / 2,107 |
| H16a (`1793986388`) | 12.177 | 7.628 | 10.052 / 11.162 | 1,095 / 2,096 |
| H16b, `opt-level = 2` (`1793986747`) | 12.611 | 7.544 | 10.043 / 11.217 | 1,089 / 2,079 |
| H16b (`1793987024`) | 12.592 | 7.771 | 10.040 / 11.215 | 1,083 / 2,072 |
| H16a (`1793987301`) | 12.431 | 7.593 | 10.047 / 11.205 | 1,100 / 2,100 |
| diet (`1793987580`) | 12.453 | 7.660 | 10.050 / 11.205 | 1,100 / 2,101 |

- **The diet costs nothing:** every model within the baseline's brackets.
- **H16a** (`SELECT_ROWS` and the padding fill out of `run_record`, which stays at `0x2794`, 1,276 bytes shorter):
  within noise, and 632 bytes larger whole. Reverted: past C1's form, B's per-tile code size no longer shows in model
  time.
- **H16b** (`opt-level = 2`, 4,260 bytes smaller): ResNet-18 1.9% slower, prefill 1.2%. October's "as fast as 3"
  (the image budget section below) no longer holds. Not adopted.

**H17, bank-affine placement at 16 KiB** (`silicon_bench_memory::gddr_readers_by_channel` with `BANK_BYTES`, new,
`--feature profile`, card 1, `1793988029`): each product's own bytes, "together" (first start to last end), best of
caps 2-3. `down`: C1's 64 units 485.2 GB/s, 2 a channel 504.0, 3 a channel 502.5 (1.04x). `o`: 457.0, 481.5, 485.6
(1.06x). Under 0.1 ms a 1.7B step before the larger kernel share fewer units carry, against a kill of 1.15x and
0.2 ms: not built.

## Weights laid by column, one copy: a 1.7B decode step 11.00 -> 10.06 ms, the default (2026-11-04, cards 0 and 1)

Roadmap 2b, Phase C1, "the scalable form"
([plan](../plans/decode-bytes-in-flight.md#c1-final-the-rules-on-the-code-as-built-2026-11-04-card-1)).

**The layout.** A stored weight's column `j` is contiguous in channel `j % 8` (`tensor::Layout::ByColumn`,
`record::REF_BY_COLUMN`). It is the same bytes as interleaved and the default for stored weights (`TT_WEIGHT_COLUMNS=0`
opts out).
- **A one-row product** takes `B` into L1 by column (`REF_L1_BY_COLUMN`) and reads each column in 16 KiB pieces, the
  columns' pieces in turn.
- **Blocks** read it a tile at a time, one `GATHER` a block.
- **Weights whose columns do not fill the channels stay interleaved** (`Layout::for_weight`): the 135M's 18-column
  weights.

**Conditions.** Card 1, release, safe image, every tile. Each run is a process of its own. The baseline is the
committed `1ff07dc`, built in its own worktree.

| | `1ff07dc` | layout off | **layout on (the default)** |
|---|--:|--:|--:|
| 1.7B decode, 32 / 128 / 256 tokens, ms (`1793807556`-`1793808695`) | 11.004 / 11.527 / 12.179; 10.947 / 11.476 / 12.151 | 11.054 / 11.605 / 12.247; 11.090 / 11.571 / 12.244 | **10.069 / 10.568 / 11.213; 10.056 / 10.549 / 11.207** |
| 1.7B prefill, 32 / 128 / 256 tokens, tokens/s | 1,094 / 2,152 / 2,092; 1,075 / 2,118 / 2,056 | 1,071 / 2,109 / 2,052; 1,087 / 2,139 / 2,082 | 1,096 / 2,155 / 2,095; 1,100 / 2,161 / 2,098 |
| 1.7B, 7,992-token prompt: prefill ms / decode step ms (`1793808930`-`1793811764`) | | 5,909.1 / 46.99; 5,908.8 / 47.08 | 5,897.3 / **45.85**; 5,898.2 / **45.94** |
| Qwen3.5-4B decode, 32 / 256 tokens, ms (`1793812735`-`1793815192`) | | 64.22 / 64.58; 64.20 / 64.59 | **62.88 / 63.24; 62.89 / 63.24** |
| SmolLM2-135M decode, 32 / 256 tokens, ms (`1793816020`-`1793816179`) | | 7.066 / 8.294; 7.060 / 8.254 | 7.032 / 8.250; 7.029 / 8.257 |
| ResNet-18 forward, traced, ms (`1793807243`-`1793807427`) | 12.516; 12.553 | | 12.577; 12.576 |
| ViT-Tiny forward, traced, ms (`1793807486`-`1793807528`) | 7.691; 7.663 | | 7.507; 7.704 |

- **Eager products** (`silicon_bench_columns`, `1793807545`, bit for bit):
  - one-row products are 2.9-6.1% faster;
  - blocks at `m` = 64 / 256 / 512 are within -2.5% to +1.4%.
- **GDDR:** each weight takes the interleaved bytes. The 1.7B's free GDDR is 26.760 GB with the layout on and
  26.75 GB off.
- **Builds** are 13-18% shorter, from shorter decode lists.
- **Two findings.**
  - **Lockstep units.** A span read column after column put lockstep units on the same channel. Reading the columns'
    pieces in turn fixed it.
  - **Code placement.** Any test in the movers' per-tile loops cost every model 1.5-3%, by placement against a ~4 KiB
    instruction cache. So the `GATHER` arm is the baseline's code with one cold dispatch, and the role slots gave the
    B image 1,920 bytes ([operating notes](silicon-operating-notes.md)).
- **The opt-out is ~0.5% slower than the baseline**, from that dispatch.
- **Correctness:** card 0 with the layout on passed the gate list, 71 of 71 (`1793801167`), and `--smoke`, 1,283 of
  1,283 (`1793805483`).

## X9's weight layout back to opt-in: a default must hold the weights once (2026-11-03, cards 0 and 1)

Roadmap Track 2 follow-ups, item 2b ([plan](../plans/decode-bytes-in-flight.md)), after Phase C0 closed one copy in
its first form (below).

**The decision (owner).** X9's two-copy layout is a speed-up only for the test model. The 1.7B leaves most of a card
free, but a model that fills a card, or is split across both, has no room for a second copy of its streamed weights.
`Session::set_weight_layout` is **off by default again**: `TT_WEIGHT_LAYOUT=1` at open, or `set_weight_layout(true)`
before the first capture, turns it on. Off, a read ahead's cap is the mover's 2 again. No code was removed: the
layout, its gates (`step267`, still in `--smoke`) and the C0 probes stay, for later uses such as prefill and decode on
different cards. The rule is now on the roadmap
([constraint](../plans/roadmap.md#standing-constraints)) and in the design
reference's §6: a default holds a weight's bytes once.

**Conditions.** Card 1, release, safe image, every tile (`TT_TILES=all`), `traced_generation_stream_ceiling`, the
1.7B with BF16 weights and a 512-position cache. 2 warmups, 9 samples, host-timed; the tree `244d705` with the default
flipped. Runs were default / on / default.

| run | `weight_layout` | decode step, ms (32 / 256 tokens) | prefill, tokens/s (32 / 256) |
|---|---|--:|--:|
| `1793723839` | off (default) | **10.961 / 12.142** | 1,090 / 2,087 |
| `1793724067` | on (`TT_WEIGHT_LAYOUT=1`) | 9.754 / 10.885 | 1,093 / 2,090 |
| `1793724273` | off (default) | **10.966 / 12.191** | 1,094 / 2,091 |

- **The default is back where it was before Phase B** (11.01 / 12.16, `1793665594` / `1793666028`). Opting in still
  gives -11% / -10%, matching Phase B's 9.89 / 10.90. Prefill does not move.
- **Gates at the new default, card 0:** `step267_weight_layout` 6 of 6 (`1793721589`, the opt-in path),
  `step12_mnist` 8 of 8 (`1793721606`), `step188_smollm2_1_7b` 3 of 3 (`1793721621`; its traced generation equals the
  eager one, bit for bit). On ttsim, `step267` passes 6 of 6. The host's `tt-kernels` suite passes 343 of 343.

## One copy of a relaid weight, bounded: the kill fires (2026-11-03, cards 0 and 1)

Roadmap Track 2 follow-ups, item 2b, Phase C0 ([plan](../plans/decode-bytes-in-flight.md#c0-the-bound-a-bit-exact-probe-timing-decides)).
The question was whether X9's layout can be a weight's only storage, giving back the ~3.4 GB the second copy takes on
the 1.7B. The bound: what every other reader of a relaid weight pays to read the regions instead of the weight as it
lies.

**The probe** (`tensor::probe_relaid_blocks`, `TT_PROBE_RELAID_BLOCKS=1`).
- **How it reads.** Each `B` gather of a product over a relaid weight (prefill, eager, a measurement) is split.
  The record keeps `A` (`GATHER_B_RESIDENT`), and each `K` row's runs become plain `READ`s from the regions, of at
  most 16 KiB.
- **Bit for bit**, while both copies exist: `step267` on ttsim in both read modes and on card 0, and `step188`'s
  traced generation on card 0 (`1793682326`).
- **Why plain reads and not a record a run.** A block's packet holds at most 512 entries, and a record a one-column
  run overflowed it (`LENGTH`, `step188`).

**Measured** (card 1, release, safe image, every tile, the 1.7B with BF16 weights). Full tables are in the plan.

| | read as it lies | from the regions |
|---|--:|--:|
| eager `down` `[m, 8192] @ [8192, 2048]`, m = 64 / 256 / 512, us (`1793682506`) | 13,325 / 13,097 / 6,620 | 18,265 / 22,036 / 22,383 |
| eager `qkv` `[m, 2048] @ [2048, 6144]`, us | 5,306 / 2,230 / 5,512 | 7,093 / 5,124 / 8,694 |
| prefill at 32 / 128 / 256 tokens, chunks of 64, tokens/s (ABBA `1793682568`, `1793682781`, `1793683019`, `1793683256`) | 1,093 / 2,148 / 2,089; 1,090 / 2,141 / 2,081 | 948 / 1,872 / 1,826; 1,046 / 2,062 / 2,008 |
| decode step at 32 / 256 tokens, ms | 9.73-9.80 / 10.90-10.94 | 9.80 / 10.94 |

- **Every eager product is slower**: 1.34x to 3.38x over the four weights and three row counts.
- **Prefill** is 4-13% slower, beyond both brackets.
- **The entries are the cost, not the bytes.** 2.3 M gathers became 48.7 M entries (~4x the list): a decode deal's
  runs are one or two columns wide (10,752 and 8,447 runs), so a prefill block becomes an entry for each row and run.
  The host builds and sends each one for an eager product, and B walks them in a replay.
- **The audit.**
  - One-column weights: every tile held once.
  - Column-run weights (`qkv`, `gate|up`, the head): 8.3% of their tiles held twice, since prefetch units' shares and
    different captures' thin runs overlap. So today's regions are not a partition, and ~0.2 GB of the second copy is
    a third.

**Verdict** (rules fixed beforehand, in the plan).
- Both classes are killed by the eager rule (> 5%), and the one-column class by the prefill rule too.
- The column-run class's prefill is void (rule 1: 91.7% held once).
- **One copy closes in this form.** Reopen only with a record that cuts a region's rows into a block (an L1 pitch, a
  new encoding) and one deal a weight. Next: regions that yield.

**Found and fixed on the way** (`66aef11`).
- **The bug.** `meet`'s padding fill in place called only `note_written`, so a relaid weight's regions (and a packed
  twin) kept the old padding.
- **Why it mattered.** It was unreachable through today's products, whose packed `A` leaves their padding undefined,
  but not through this probe.
- **The gate:** `step267`'s `a_padding_fill_in_place_reaches_the_regions`, watched failing first.

## X9's weight layout, bit for bit: a 1.7B decode step 11.08 -> 9.90 ms (2026-11-03, cards 0 and 1)

Roadmap Track 2 follow-ups, item 2b, Phase B ([plan](../plans/decode-bytes-in-flight.md)), after [Phase
A](#h11s-then-step-contiguous-weights-in-16-kib-reads-2026-11-02-card-1)'s kill did not fire.
`Session::set_weight_layout`; on by default for part of 2026-11-03, **opt-in since** (`TT_WEIGHT_LAYOUT=1`; [the
revert](#x9s-weight-layout-back-to-opt-in-a-default-must-hold-the-weights-once-2026-11-03-cards-0-and-1): a second copy does not scale).

**What it is.**
- **The format.** A `B` in one channel, marked `REF_LAID_FOR_READER` in an unused word of its reference, is X9's
  layout. The card reads it in pieces of one 16 KiB request (`tt_isa::dm::record::BSpan`, in `expand_reads` and the
  read-ahead pump alike); any other `B` is read a tile at a time, a one-channel chip's tensors included.
- **The relayout.** A capture copies each unit's share of a weight it neither made nor writes into a region in the
  order the unit reads it, and points the product's records at it. A paused copy job fills it, using the record
  itself into staging.
- **Lifetime.** The regions are shared by every trace, freed with the weight and refilled after an in-place write;
  a capture that writes a relaid weight is refused.
- **Bit for bit.** The same bytes land in the same slots: `step267` (ttsim, card 0 `1793657310`/`1793665424`) and
  `step188`'s traced test with it on (`1793665445`).

**Measured** (card 1, release, safe image, SmolLM2-1.7B-Instruct, BF16 weights, `TT_TILES=all`, 512-position cache).
- **Profiled** (`Step(64)`, slowest unit, us; the step's ops summed):
  - default `1793658870`: `o` 16.9, `gate|up` 124.9, `down` 119.0, `qkv` 35.2; 10,759 us.
  - Layout at the default read-ahead cap of 2 (`1793659575`): 12.3 / 110.6 / 89.4 / 18.1; 10,042 us. The products
    gain more than Phase A's probe, because their reads ahead are large too. But the ops those reads run under slow
    down: `rope` with the cache's scatter 586 -> 1,102 us, `rms_norm` 821 -> 969 (T8, GDDR is one queue).
  - Read-ahead cap 1 (`1793660329`): 12.1 / 106.8 / 88.2 / 18.1; **9,504 us**.
  - Reads ahead a slot a piece (`1793661072`): the small ops recover, but the products lose half their gain;
    10,054 us.
- **Unprofiled, the default against the layout** (ms, 32 / 256 tokens):
  - the default, read-ahead cap 1 alone: 11.52 / 12.79 (`1793662104`), worse;
  - layout, read-ahead cap 2: 11.14 / 12.17 (`1793662331`);
  - layout, read-ahead cap 1: 10.62 / 11.63 (`1793662552`), with prefill 4-5% slower.
- **The host scanned every region** (~11,500) at each free and in-place write. Prefill's chunks took the same
  device time (15,672 against 15,630 us), so the loss was host-side. With the relaid weights indexed by source:

| run | decode step, ms | prefill, tokens/s |
|---|--:|--:|
| default (`1793663597`) | 11.072 / 12.264 | 1,085 / 2,076 |
| **layout** (`1793663823`) | **9.886 / 10.932** | 1,072 / 2,048 |
| **layout again** (`1793664027`) | **9.913 / 10.940** | 1,087 / 2,078 |
| default again (`1793664232`) | 11.087 / 12.268 | 1,069 / 2,045 |
| default, the marker's build (`1793665594`) | 11.008 / 12.175 | 1,071 / 2,053 |
| **layout, the marker's build** (`1793665823`) | **9.894 / 10.897** | 1,094 / 2,094 |
| default again (`1793666028`) | 11.006 / 12.156 | 1,091 / 2,089 |

- **Decode is 10.7-10.8% faster, 101 tokens/s at a 32-token prompt.**
- **Prefill is unchanged within one-sample noise.**
- **Cost:** 0.49 GB more of the fullest channel (3.34 -> 2.85 GB free).
- **The other models with it on** (card 1):
  - **Qwen3.5-4B decode** 64.11 / 64.45 -> 62.85 / 63.26 ms (`1793670805`, `1793671626`); prefill unchanged.
  - **The 135M** 7.03 / 8.26 -> 6.99 / 8.22 ms.
  - **ResNet-18 and ViT-Tiny** traced forward unchanged within ±0.3 ms.
  - **Bit for bit on card 0** (`1793666474`, `1793668937`), Qwen3.5's traced generation included.
  - **Found on the way:** the relayout's pause left redundant setup runs in the capture that made the regions, which
    `step216`'s structural tests caught. It is now a movers-only pause.
- **Made the default (2026-11-03, the owner's call; [reverted](#x9s-weight-layout-back-to-opt-in-a-default-must-hold-the-weights-once-2026-11-03-cards-0-and-1) the same day).**
  - **The price:** each streamed weight is held twice, ~3.4 GB more GDDR on the 1.7B's BF16 weights (an F32 model
    pays its streamed bytes again). `TT_WEIGHT_LAYOUT=0` at open, or `set_weight_layout(false)` before the first
    capture, keeps it. The benches' conditions line now records `weight_layout`.
  - **A region leaves its channel 64 MiB free** (`RELAID_HEADROOM`), else the record reads its weight as it lies,
    with the same bits. Found by `step267`'s new full-GDDR test on card 0 (`1793679359`): with every tile, the small
    regions fit the last room on channel 0, and the capture's own stored streams (`store_stream`, a unit's trace
    kept in its channel) were then refused. With the headroom it passes on ttsim and card 0 (`1793679476` and after).
- **Left** ([roadmap](../plans/roadmap.md) item 2b's next steps): one copy instead of two (bound prefill on the relaid
  layout first); relaying only `down` and `qkv` if that stalls; regions that yield to a refused allocation; regions
  made at load time; `gate|up`'s evenness.

## H11's then step: contiguous weights in 16 KiB reads (2026-11-02, card 1)

Roadmap Track 2 follow-ups, item 2b, Phase A ([plan](../plans/decode-bytes-in-flight.md), rules fixed before any
measurement). The [entry below](#a-decode-products-pipeline-metered-from-inside-read-bound-by-its-reads-in-flight-2026-11-02-cards-0-and-1)
found the decode products bound by each unit's bytes in flight.

**The probe** (`tt_kernels::tensor::probe_contiguous_b`, `TT_PROBE_CONTIGUOUS_B=<bytes>` in
`traced_generation_stream_ceiling`). Timing only.
- **What it changes.** Each one-row product's weight stream (a `GATHER_STREAM` record) becomes plain `READ`s of a
  scratch region the size of the record's `B`. The region is contiguous in channel `u % 8` for unit `u`, and the reads
  land in the same slots.
- **What it leaves.** Reads ahead keep today's records.
- **The cap.** The reads run under B's own cap (`TT_IN_FLIGHT_CAP`), so each probe run is paired with a baseline at
  that cap.
- **Gates.** Host tests of the rewrite, and the ttsim spike `probe_contiguous_b`.

**Conditions.** Release, safe image, SmolLM2-1.7B-Instruct with BF16 weights, `TT_TILES=all`, a 512-position cache,
card 1. The spans use `--profile` with the pipeline detail and are each product's slowest unit in `Step(64)`, median
over layers. The steps are unprofiled: 9 samples, 32 / 256-token prompts.

**A0: more requests at tile-sized entries** (`TT_STREAM_CAP_BF16`, `1793645082` / `1793645792` / `1793646497` /
`1793647203` for caps 3 / 4 / 6 / 8):
- `down` 116.7 -> 110.7 us at cap 8;
- `gate|up` 123.8 -> 138.7, and the head 446 -> 547 (past the ~32-requests-a-channel knee);
- `qkv` and `o` flat.

So the request count is not the lever.

**Phase A: matched pairs** (baseline -> contiguous 16 KiB entries, slowest unit, us):

| product | units | cap 1 | cap 2 | cap 3 |
|---|--:|---|---|---|
| `down` | 64 | 116.2 -> 81.5 | 115.6 -> 83.5 | 116.3 -> 86.8 |
| `qkv` | 120 | 46.0 -> 39.6 | 46.8 -> 32.7 | 39.6 -> 28.4 |
| `gate\|up` | 120 | 129.5 -> 124.1 | 131.7 -> 133.6 | 127.2 -> 135.4 |
| `o` | 64 | 17.8 -> 17.9 | 17.2 -> 17.7 | 16.8 -> 17.0 |

Runs: cap 1 `1793650022` / `1793649323`; cap 2 `1793647913` / `1793648628`, repeated `1793652866`; cap 3 `1793650741`
/ `1793651451`.
- **`gate|up`'s mean unit is 12-14% faster**, but large entries serve its 120 units unevenly, so its slowest unit is
  not.
- **The control:** contiguous at 2,112-byte entries, cap 3 (`1793652146`), gives `down` 122.7, `qkv` 39.2,
  `gate|up` 130.3 and `o` 17.1 us. The layout alone buys nothing; the entry size does.
- **B's own cap moves the baseline.** `qkv` is 34.3 us at the default cap of 8.

**The stream's own time `S`** (`gddr_readers_by_channel`, `DECODE_BYTES` added, `1793653566`):
- 64 units at 16 KiB entries read `down`'s 541 KB a unit at 496 / 483 / 476 GB/s at caps 1 / 2 / 3.
- 120 units at 16 KiB entries read 454-470 GB/s.
- Today's deal at tile-sized entries reads 319-399 GB/s on 64 units.
- **`down`'s gap ratio** (span less `S`, today over probe) is 3.1-4.0 with `S` from its full 34.6 MB, and 2.1-2.4 from
  the 28.1 MB not queued ahead. The kill was < 1.2.
- **For the other three products `S` is not computable as the rule fixed it.** Part of their `B` is read ahead of the
  span, so a full-weight `S` exceeds the span (`qkv`: ~56 us against 28-47).

**The step** (host-timed medians, ms, 32 / 256 tokens):

| configuration | run | step |
|---|---|--:|
| default | `1793653745` | 10.937 / 12.140 |
| contiguous 16 KiB, cap 1 | `1793653969` | **10.545 / 11.954** |
| baseline, cap 1 | `1793654187` | 11.577 / 12.915 |
| contiguous 16 KiB, cap 3 | `1793654412` | 10.743 / 12.000 |
| baseline, cap 3 | `1793654630` | 11.177 / 12.415 |
| default again | `1793654854` | 10.957 / 12.125 |

- **0.40 / 0.18 ms faster than today, measured,** with every other B read held to cap 1, which alone costs 0.64 /
  0.78 ms.
- **~1 ms against its own cap.**
- 28.4% of the weight bytes stay in today's tile-sized reads ahead.

**Verdict.** The kill does not fire. Phase B, the bit-exact layout (X9's first piece) with a stream cap of its own, is
next. `gate|up`'s evenness is a deal question for X10.

**Correction to the entry below.** Its `qkv` row (51.5 us, 119 units, 1.3 batches, issue 75%) does not come out of
its own `pipeline.tsv` when the products are classed by their order in a layer. Read that way, `qkv` is 34.2 / 34.6 us
on 120 units, 1 batch, issue 68%, starve 69% (`1793637811` / `1793638678`). Rule 2 still holds for it. The other
three rows reproduce exactly.

## A decode product's pipeline metered from inside: read-bound by its reads in flight (2026-11-02, cards 0 and 1)

Roadmap Track 2 follow-ups, item 2; plan and decision rules in [decode-product-meter.md](../completed-plans/decode-product-meter.md),
fixed before the measurement. The design reference's H11 had shown the deal's reads alone reach ~499 GB/s on 96 units, so
the products' 233-306 GB/s in their spans (F27) is lost inside the product. Until now no meter showed a unit's reads
and kernel over time.

**The meter: `Detail::Pipeline`** (`TT_PROFILE_DETAIL=pipeline`, `b1cb441`, `40ee1c9`).
- B's input credits, which `OPS` already stamps, time each batch's wait for a slot (*ring*), its gather (*issue*:
  reads issued under the stream's in-flight cap, so most of their flight is here) and its last reads landing (*land*).
- T0 and T2 keep a batch table in a `profile` image: T0's wait, sight and pop of each batch; T2's wait, slot and push.
  B copies them into an L1 log after the kernel, and the host splices them in, exact to the cycle.
- `summary.md` splits each label's slowest unit, and `pipeline.tsv` keeps every batch of every unit for one replay.
- Its gates: the credit protocol's own order shows in every batch on card 0, and a ring of two is told from a ring of
  one (192 of 256 batches granted ahead, against 0). The detail costs a product's span 0.3% on card 0.
- Found while building it: the timestamper repeats and drops events in a burst ([operating
  notes](silicon-operating-notes.md#the-timestamper-repeats-and-drops-events-in-a-burst-2026-11-02-cards-0-and-1)), so
  the tables go through L1, not stamps.

**The runs.** SmolLM2-1.7B-Instruct, BF16 weights, every tile, 512-position cache, release, card 1,
`traced_generation_stream_ceiling` under `--profile`; every op of every trace covered, none overflowed.
- Safe image: `1793637811` and `1793638678`, which agree within 0.5 us a product.
- `fast-reads`: `1793639446`.
- `Step(64)`: 330,836 pairs told and 1,800 dropped (0.5%, zero-batch tables); 15,980 repeated stamps skipped.
- Unprofiled, on the default image after the change: 10.980 / 12.167 ms a step at 32 / 256 tokens (`1793640316`),
  against 10.983 / 12.179 at F6.0's baseline. The meter is compiled only into `profile` images.

**`Step(64)`'s products, each a share of the slowest unit's work** (B's columns and the roles' run at once):

| product | units | batches | slowest unit, us | ring | issue | land | T0 starves | kernel | tail | what-if saves |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `qkv` | 120 | 1.0 | 34.6 (was given as 51.5 on 119 units, 1.3 batches, 75% / 76%; corrected 2026-11-02, [above](#h11s-then-step-contiguous-weights-in-16-kib-reads-2026-11-02-card-1)) | 1% | 68% | 1% | 69% | 15% | | |
| `o` | 64 | 1.0 | 16.4 | 2% | 49% | 2% | 52% | 18% | 21% | 0% |
| `gate\|up` | 120 | 3.0 | 123.0 | 1% | 83% | 1% | 86% | 11% | 1% | 11% |
| `down` | 64 | 4.0 | 117.1 | 1% | 88% | 1% | 82% | 11% | 3% | 1% |

- `Step(512)` gives the same shares. In `fast-reads` (entries 3-5x cheaper to issue) the split is unchanged within a
  point, and the slowest units take 113.8 / 121.3 us (`down` / `gate|up`) against 117.1 / 123.0.
- A unit reads 3.9-4.9 GB/s in its span (median; 241-306 GB/s card-wide) in both images.
- At the BF16 stream's cap of three 2,112-byte entries in flight, that is ~1.3 us a read under the card's load,
  against ~0.3 us alone (6.5 GB/s, F27).
- `down`'s continuation batches' kernels are 3.2 us against 2.9 for its first: its reloads are ~1% of its span.

**The verdict, by the rules fixed beforehand.**
- **Ring-bound** (rule 1): no. The ring wait is 1-2% on every product, and perfect overlap of each unit's batches would
  save 0-11% (`gate|up`'s 11% is the most).
- **Read-bound** (rule 2): yes, on all four products. T0 waits for data 52-86% of the slowest unit's work, with the
  ring wait under 10%. B's gather is 49-88% and the kernel 11-18%.
- Since cheaper issue changes nothing, what binds is each unit's bytes in flight against the reads' latency under the
  card's load. That is H11's claim (T8), now seen from inside the product.
- Rules 3 and 4 are not reached: `down`'s reloads are ~1%, and the tail is above 15% only on `o`.
- So the next decode lever is more bytes in flight a unit: larger entries, the reads-in-flight half of X10, which needs
  X9's layout. The reserve of roadmap item 5 is released.
- A deeper ring (X10's ring depth) is ruled out as a lever by this meter.

## Program restores on the card: paged programs copied back by the B movers (2026-11-01, cards 0 and 1)

Roadmap Track 2 follow-ups item 1a, H15 in the [design reference](dataflow-compiler.md) §13. The
[entry below](#the-128--256-token-prefill-drift-located-f5s-programs-paged-through-the-cache-2026-11-01-card-1)
found that F5's subblocked programs page through the units' 240 KB caches beside the generator's other traces.
Each replay's `Session::restore_programs` put the evicted programs back from the host, unit by unit, with the
card idle. Every run below: `silicon_bench_models::traced_generation`, card 1, release, safe image,
`TT_TILES=all`, the 1.7B with BF16 weights, default buckets (chunks 64 / 128 / 256, steps 64-512), 64 new
tokens, 2 warmups, 9 samples, tokens checked against the logits path and the logits against eager.

**The change.**
- At a capture's end each unit keeps its trace's programs in GDDR, once each. Each sits at an offset with its
  L1 address's 64-byte residue, so one plain `READ` moves it (`UnitTrace::program_store`).
- A replay queues those `READ`s on the unit's B mover, ahead of its `CALL`, for the programs the cache
  bookkeeping says must go back.
- The host's check admits a `READ` into `PROGRAM_CACHE` only through that one list
  (`dm::check_program_restore`), and never encodes it.
- Nothing changed in the firmware: `KERNEL` and `LAUNCH` wait for B's reads before posting the generation,
  and T1 invalidates its instruction cache at each run that calls fused code.
- On by default; `TT_MOVER_RESTORE=0` (`Session::set_mover_restore`) restores from the host as before.

**The bound first (H15).** New host stages `Restore`, `RestoreDrain` and `RestoreQueue`, reported a
generation by the bench:

| run | restored a generation, 128 / 256 tokens | host restore, ms | prefill, tokens/s (32 / 128 / 256) |
|---|--:|--:|--:|
| subblocks off, host restores (`1793503737`) | 52 / 93 KB | (not metered) | 1,065 / 3,061 / 3,875 |
| the default, host restores (`1793546264`) | 550 KB / 1.84 MB | 12.9 / **49.1** (drains 0.03 / 0.06) | 1,072 / 2,584 / 2,754 |
| mover restores (`1793547848`) | 367 KB / 1.36 MB by the movers, 0 by the host | 8.1 / **34.7** | 1,091 / 2,747 / 3,017 |
| the same, split (`1793548662`) | 485 KB / 1.66 MB, 60 / 96 unit restores | 9.9 / 39.3, queueing 0.09 / 0.22 | 1,093 / 2,671 / 2,911 |
| **bookkeeping mended** (`1793549551`) | 638 KB / 1.75 MB, 70 / 100 unit restores | **2.2 / 5.5** | **1,075 / 3,040 / 3,827** |

- **The kill did not fire.** The host spent 49 ms a 256-token generation restoring, against the first token's
  27 ms gap.
- **But the PCIe writes were not most of it.** With the movers doing the copies, the host still spent about
  410 us a unit restore, and queueing the copies took 0.2 ms of that.
- **The rest was `ProgramCache` bookkeeping.** Every eviction rebuilt the hash index (a `Vec` a resident),
  and a hit scanned every resident and compared its words. A host model of three ~100 KB traces taking
  turns (`program_cache::restore_cost`, ignored) restored a trace in **611 us; 43 us** with the index mended
  in place and hits looked up through it, the same 15,276 evictions. So the "8 ms a MB" of the entry below
  was mostly host bookkeeping, and the movers alone would have bought only a third of the gap.
- **Against the gate** (roadmap item 1a):
  - restored host bytes are 0;
  - prefill at 128 / 256 tokens is 1.19x / 1.39x the old default, **0.7% / 1.2% below subblocks off**
    (within two runs' spread at 32 tokens, 1,065-1,093). H15's prediction (at or above subblocks off) is
    met within noise, not shown above it;
  - the decode step is unchanged at every length (10.99 / 11.50 / 12.18 ms against 10.97 / 11.47 / 12.17
    with subblocks off; the length is the cache, not the restores).
- **What is left:** 2.2 / 5.5 ms of host restore a generation, about 55 us a unit restore. That is mostly
  walking the trace's resident programs once its cache changed.

**The long prompt.** `traced_generation_stream_ceiling`, `TT_GEN_MAX_LEN=8192 TT_GEN_CHUNKS=512
TT_GEN_PROMPTS=7992 TT_GEN_NEW=4 TT_GEN_SAMPLES=3`. The 7,992-token prefill takes **5,896 ms** with mover
restores (`1793550488`) against 5,887 with the host's (`1793551470`). The decode step is 46.91 ms in both.
One chunk size pages little. H1 is a single product and does not page.

**Found and fixed on the way: a measurement unprotected the capture it paused.** The first mover run failed in
the 1.7B's build (`1793547269`, "a capture's programs stay until it ends").
- A measured block choice pauses the capture in progress (`Session::paused`) and captures its candidates.
- Each candidate's `end_trace` ran `ProgramCache::unprotect_all`, which unprotected the paused capture's
  programs as well. A later placement in the measurement could then evict them.
- Nothing in this mechanism depends on how restores are done. It surfaced in this run, with block choices
  that are timed and so vary from run to run.
- Fixed: a paused capture's protected addresses are kept (`Session::paused_protected`) and protected again
  after any capture ends inside it. The next three builds passed.

**Gates.**
- ttsim:
  - `step226` passes in all three mover modes (safe, `fast-reads`, `encoded-guard`): mover restores by
    default (host bytes 0), the host path with `TT_MOVER_RESTORE=0`, and two negative controls. Without
    restoring, the replays are wrong or refused. With the GDDR copies zeroed, the run fails at the first
    kernel of the restored program (mover code 8).
  - Unit tests: the host check's refusals, and the cache's hash index whole under random placements and
    restores.
  - Passing: `step39`, `step174`, `step222`, `step223`, `step228`, `step231`, `step245`.
- Card 0:
  - Passing: `step226`, `step245`, `step187` (11 of 11), `step231`, `step222`, `step228`, and both `step224`
    long-context gates.
  - `step224_long_context::traced_generation_equals_the_eager_one_at_long_context` takes 383 s, so it had
    always timed out at the default 120 s. It is now in xtask's `LONG`.
  - That timeout's forked child still held the card when the next gate attached. xtask now waits for the
    test's whole process group to go after a timeout.
  - `--smoke` (`1793552462`): 1,270 of 1,272, `step12_mnist` among them with its goldens unchanged. The two
    failures were `step174`'s bound on a trace's GDDR bytes, which the first version broke by counting the
    program store in `gddr_bytes`. It is now its own footprint field, `UnitFootprint::program_store_bytes`,
    which `step174` bounds too. All three `step174` gates pass on card 0 (`1793554245`), and `step226` with them.

## The 128 / 256-token prefill drift located: F5's programs paged through the cache (2026-11-01, card 1)

H14 found the 1.7B's prefill at 128 / 256 tokens 15-21% below F4b.2's 2,778 / 3,335 tokens/s, with 32 tokens
unchanged. Every run below: `silicon_bench_models::traced_generation`, card 1, release, every tile, default buckets
(chunks 64 / 128 / 256, steps 64-512), 64 new tokens, 2 warmups, 9 samples, tokens and logits checked against eager.

**Where it landed.** The bench outputs since F4b.2 put it between `9977ad8` and `3613d8f` (`1793422516`: 2,372 /
2,747). Chunks of 64 held at ~137 ms for a 256-token prompt in every run, so only the 128- and 256-row chunks lost.

**Which change.** With blocks fixed (`TT_MATMUL_BLOCK=auto TT_OPERAND_REUSE=off`, F4b.2's "A"), first token, ms:

| run | 32 | 128 | 256 tokens |
|---|--:|--:|--:|
| F4b.2's A (`1793299689`, `1793302179`) | 43.94 | 53.31 | 79.54 |
| today (`1793498111`) | 43.71 | 52.91 | **95.48** |
| today, `TT_READ_AHEAD_EARLY=0` (F4a.2 off, `1793498826`) | 43.70 | 52.94 | 95.52 |
| today, `TT_DST_SUBBLOCKS=0` (F5 off, `1793499471`) | 44.14 | 53.53 | **79.76** |

The capture's bytes are the same with and without (within 0.7%). F5's subblocked kernel (`c11adfb`) is the change.
It is not slower: one 256-token chunk alone (`stream_ceiling`, `TT_GEN_CHUNKS=256`) takes **77.93 ms** subblocked and
79.80 without (`1793501129`, `1793501331`), and profiled its ops sum to 78.24 against 80.01 ms (`1793500187`,
`1793500637`). It loses only beside the generator's other ten traces.

**The mechanism: program paging.** A unit's program cache (240 KB, `program_cache.rs`) need only hold each trace's
programs alone; a replay puts back what another trace evicted (`ProgramCache::restore`), on the host, unit by unit,
before the replay's `CALL`s are queued. The subblocked kernel's programs are larger and specific to a chunk's shape,
so the generator's traces no longer fit together. New dev-facing counter `burn_tt::probe_restored_bytes`
(`Session::restored_bytes`), reported a generation:

| blocks | subblocks | restored / first token at 128 | at 256 tokens | run |
|---|---|--:|--:|---|
| `Auto` | on | 21,908 B / 52.96 ms | **1,066,016 B / 95.29 ms** | `1793501642` |
| `Auto` | off | 0 / 53.54 ms | 0 / 79.76 ms | `1793502322` |
| measured (the default, H14's list) | on | 642,840 B / 50.28 ms | **1,964,548 B / 93.30 ms** | `1793503011` |
| measured | off | 52,304 B / **41.81 ms** | 92,872 B / **66.06 ms** | `1793503737` |

About 8 ms a MB restored, the card idle meanwhile. The 128-token half of the drift is the same cause under the
measured blocks: they add programs, and the subblocked ones page. With subblocks off, today's default prefills at
**3,061 / 3,875 tokens/s** at 128 / 256 tokens (F4b.2: 2,778 / 3,335); 32 tokens and the decode step are unchanged
(29.79 / 30.05 ms; 10.97 / 10.98 ms). F5's own tables timed single products and one trace, where nothing pages.

**Open:** the fix. Fewer or smaller subblocked programs (a chunk's shape in registers, not in the words), restores
that do not stall the card (the mover copying programs from GDDR, or uploads batched and overlapped), or a measured
choice that counts the programs it adds. Until then the default pays 8-27 ms a prefill of 128-256 tokens.

## H14: short chunks' products, and the profile mode's measured blocks (2026-10-31, cards 0 and 1)

Roadmap Track 2 follow-ups item 1 ([design reference](dataflow-compiler.md) §13, H14). The
[64-token chunk's profile](#a-64-token-prefill-chunk-its-products-on-8-47-units-2026-10-31-card-1) put its
products on 8-47 units. Its first check, whether those products ran a measured winner or `Auto`'s
block, found that **the profile mode was measuring a different schedule from the one the default
build runs**.

**The profile mode chose its own blocks.** `print_measured` in the generation benches reports each
product question's choice. The 1.7B (BF16 weights, chunks of 64, 120 units, card 1):

| product | tiles | unprofiled (`1793472869`) | under `--profile` (`1793473164`) |
|---|---|---|---|
| `o` | [2, 64, 64] | `[1,4,2]`, 64 blocks; `Auto` 155.0, chosen 98.1 us | `[2,4,8]`, **8 blocks**; `Auto` 20,694, chosen 2,326 us |
| `qkv` | [2, 64, 192] | `[2,4,3]`, 64; 191.0 / 144.0 us | `[2,4,12]`, **16**; 24,134 / 4,491 us |
| `gate\|up` | [2, 64, 512] | `[2,4,8]`, 64; 310.6 / 232.0 us | `[2,4,11]`, **47**; 19,784 / 11,615 us |
| `down` | [2, 256, 64] | `[1,5,2]`, 64; 614.2 / 371.6 us | `[2,2,2]`, **32**; 0.0 / 0.0 us |

- A measurement (`Session::measure_product`) times replays. Under the profile mode each replay also
  paid its stamps, drains and attribution, so the times were the profiler's (`down`'s difference of
  two traces came out negative and clamped to zero). They chose exactly the 8 / 16 / 47 / 32 units
  the profile reported.
- So **the chunk profile `1793466727` measured blocks the default build never runs**: its 36.2 ms of
  products and 167 GB/s are the profile's, not the model's. Unprofiled, the 64-token prefill is
  32.97 ms host-timed, and a layer's four products 846 us (20.3 ms a chunk).
- Affected: any profile, since F4b.2 made measured blocks the default (2026-10-29), of a capture
  holding products of two tile rows or more (prefill chunks, ViT-Tiny, ResNet-18). Decode
  products are one row and ask no question, so the decode profiles (H11, F6.0, Qwen3.5's step)
  stand.
- **Fixed:** `Session::unprofiled` suspends the profile mode (or a bare profile) around a
  measurement: what was stamped is drained first, nothing the measurement runs is stamped, synced
  op by op or attributed, and every unit stamps again after it. A measurement that fails now says
  so and names the product, where it fell back to `Auto`'s block silently. Gate
  `silicon_profile_mode::a_measured_block_choice_times_what_an_unprofiled_build_runs` (card 0,
  `--feature profile`, `1793473921`, 5 of 5 in the file): `Auto`'s block of a 64-row product 159.5
  us unprofiled, 159.2 profiled, the same choice `[1,4,2]`; its control
  (`session::probe_profiled_measurement`, stamped as before) 16,190 us and `[2,4,8]`.

**H14: the kill does not fire; the prediction, set against the profile's numbers, is missed.**
- *Why the measured choice stopped short:* every `MEASURED_BLOCKS` entry is four rows or more and
  `block_stream_fits` refuses a block taller than the product, so a 64-row product timed only
  `Auto`'s block (pulled and not) and a climb from it. The climb stops at `K` chunks of 4-5.
- *The sweep* (`silicon_probe_block_sweep`, card 1, BF16 `B`, its grid widened to one-row blocks,
  one- and two-column ones and `kq = 5`): the 1.7B's four products at 64, 128 and 256 rows
  (`1793473918`, `1793474596`; the latter cut by the bench limit in Qwen3.5's `down`) and Qwen3.5-4B's
  `gate|up` and `down` at 64 and 128 (`1793475537`, `1793475578`, `1793475681`). Short products
  stream `K` 8-16 tiles a chunk; `A` pulled never wins at 64 rows (`o`'s best, `[1,16,2]`, takes
  110.8 us pulled against 68.7). Within the 64-row sweep, today's choices against the best:

  | product | today's choice | best | gain |
  |---|---|---|--:|
  | `o` | `[1,4,2]` 98.9 us | `[1,16,2]` 68.7 | 1.44x |
  | `qkv` | `[2,4,3]` 134.7 | `[2,8,3]` 119.7 | 1.13x |
  | `gate\|up` | `[2,4,8]` 225.5 | `[2,8,8]` 220.8 | 1.02x |
  | `down` | `[1,5,2]` 376.1 | `[1,16,2]` 281.6 | 1.34x |
  | a layer | 835.2 | 690.8 | **1.21x** (kill < 1.1x) |

- *Built:* `tensor::SHORT_MEASURED_BLOCKS`, eleven blocks timed after `MEASURED_BLOCKS` for products
  of at most eight tile rows (`SHORT_ROWS`), chosen as F5 chose the list: the fewest that, with
  `Auto`'s own, come within 4% of every sweep's best (all 16 within 1.4%). Products of more rows
  time what they timed before. Gate `step245_measured_block` (a 64-row shape; ttsim, its control
  the list emptied: only `Auto`'s `[2,2,2]` is offered).
- *End to end* (card 1, `TT_TILES=all`, BF16 weights, chunks of 64, 512-position cache; `1793472869`
  before, `1793477637` after, the trees differing by the list and the profile fix):

  | | before | after | |
  |---|--:|--:|--:|
  | `o` | 98.1 us | 73.5 `[1,16,2]` | 1.33x |
  | `qkv` | 144.0 | 123.3 `[2,12,4]` | 1.17x |
  | `gate\|up` | 232.0 | 222.8 `[2,12,9]` | 1.04x |
  | `down` | 371.6 | 291.6 `[1,16,2]` | 1.27x |
  | 64-token prefill | 32.97 ms | **29.63** | 1.11x |
  | 256-token prefill | 137.31 | **124.03** | 1.11x |
  | decode step at 64 / 256 | 11.08 / 12.16 | 11.05 / 12.14 | unchanged |

- *A/B/A on the default buckets* (card 1, `silicon_bench_models::traced_generation`, chunks of 64,
  128 and 256, tokens checked against the eager schedule and the logits path every run; `B` this
  tree with the short list emptied): `1793477910` / `1793479849` / `1793480541`.

  | prefill | list | no list | list again | |
  |---|--:|--:|--:|--:|
  | 32 tokens (a 64-row chunk) | 1,077 tokens/s | 973 | 1,074 | 1.10x |
  | 128 tokens | 2,590 | 2,370 | 2,533 | 1.08x |
  | 256 tokens | 2,733 | 2,629 | 2,725 | 1.04x |
  | 64 / 256 tokens in chunks of 64 | 29.1 / 122.0 ms | 33.0 / 137.0 | 29.2 / 122.7 | 1.13x / 1.12x |
  | decode step at 32 / 128 / 256 | 10.84 / 11.38 / 12.14 ms | 10.88 / 11.51 / 12.19 | 10.96 / 11.46 / 12.14 | unchanged |

- *Found, located the next day:* without the list, prefill at 128 / 256 tokens is 2,370 / 2,629 tokens/s against
  2,778 / 3,335 on 2026-10-29 (F4b.2, `1793299689`-`1793302179`); 32 tokens is unchanged (973 against
  972). It is F5's subblocked programs paging through the program cache
  ([below](#the-128--256-token-prefill-drift-located-f5s-programs-paged-through-the-cache-2026-11-01-card-1)).
- Closing checks: `--smoke` on card 0, 1,272 of 1,272 (`1793478095`); `step245`, `step229`, `step187`,
  `step12_mnist` 28 of 28 (`1793477869`).
- *Against the prediction:* it was written against the profile's 36.2 ms of products on 8-47
  units (≥ 1.5x on them, ≥ 1.35x on the chunk). Against the real 20.3 ms on 64 units, products
  gain 1.19x and prefill 1.11x (the prediction's 1.15x at 256 tokens is missed too).
- *What is left:* the products still read 134 MB of weights a layer at ~190 GB/s, on 64 of 120
  units (each product's blocks are 64, a power of two the grid does not divide), and `down`
  re-reads its FP32 `A` row once a block. BF16 activations (H13) halve that `A`.

## F4b's leftovers: the batched pull bounded, the eager slowdown located (2026-10-31, card 0)

The roadmap's "F4b's leftovers", bounded before any build ([plan record](../plans/roadmap.md), Track 2). Card 0 only,
release, safe image, `TT_TILES=all`, the tree `3014245` plus the probes (committed as `e97bc0e`).

**1. The pull in attention's batched products.** `matmul_dram_batched_limited` gives each item its jobs from unit 0
and never shares `A`. First the host's view of what each batched product runs as
(`cargo test -p tt-kernels batched_attention_questions -- --ignored --nocapture`, `Auto`'s block on 120 units):

| product | items | `[m, k, n]` | units an item | block `[mb, kq, nb]` | `A` read |
|---|--:|---|--:|---|--:|
| 1.7B `qk`, prefix 512 / 8,192 | 32 | `[512, 64, prefix]` | 4 | `[8,1,8]` / `[8,1,10]` | 2x / 26x |
| 1.7B `pv`, any prefix | 32 | `[512, prefix, 64]` | 4 | `[4,2,2]` | once |
| Qwen3.5 `qk`, chunk 512, prefix 8,192 | 4 | `[2048, 256, 8192]` | 30 | `[5,4,8]` | 32x |
| Qwen3.5 `pv`, chunk 512 | 4 | `[2048, prefix, 256]` | 30 | `[5,4,4]` | 2x |

Then the bound on the card: `traced_generation_stream_ceiling` with `TT_GEN_MAX_LEN=8192 TT_GEN_CHUNKS=512
TT_GEN_PROMPTS=256,1000,7992 TT_GEN_NEW=4 TT_GEN_SAMPLES=3`, BF16 weights, the 1.7B. `TT_PROBE_BATCHED_A=1` skips every
`A` gather of a batched product, `rereads` those past each row strip's first column block (what a pull at best
saves, its copies made free); both give wrong products, timed only.

| prompt | baseline (`1793463500`) | every `A` read free (`1793464507`) | re-reads free (`1793465553`) |
|--:|--:|--:|--:|
| 256 | 123.66 ms | 119.48 (-3.4%) | 123.21 (-0.4%) |
| 1,000 | 275.18 | 261.76 (-4.9%) | 273.14 (-0.7%) |
| 7,992 | 5,893.7 | 5,314.1 (-9.8%) | 5,773.2 (**-2.0%**) |

- **The kill (< 3% at 7,992 and at 256) fires: the batched pull is not built.** What is left is `P`'s one read in
  `pv` (0.46 s of the 7,992-token prefill), which only an attention that keeps the scores out of GDDR removes.
- The decode step at 7,992 positions also moves with every `A` read free (46.85 -> 41.73 ms): a long cache's decode
  attention runs as the batched composition.
- The 7,992-token prefill on this tree, card 0: 5.89 s (5.98 on card 1 at `1793039593`).

**2. The eager product after its own shape's measured, pulled capture.** `matmul_throughput` with
`TT_MATMUL_SHAPES=1024,2048,8192 TT_MATMUL_EAGER_AFTER=<rounds>`: as many eager rounds before the capture as after it,
each round 7 samples after 2 warmups, checked bit for bit, with the session's host stages and the process's RSS.

| run | eager before, each round | eager after, each round | RSS after the capture | host build before / after |
|---|--:|--:|--:|--:|
| default, the measured block and pull (`1793466602`, `1793467085`) | 19.48-19.84 ms | 20.39-21.30 | +85 MB | 10.74-10.79 / 12.07-12.15 ms |
| the first trace dropped (`1793466620`) | 19.49-20.08 | 20.38-20.67 | | |
| `TT_OPERAND_REUSE=off` (`1793466638`, `1793466916`) | 19.57-19.91 | 19.80-20.14 | +50 MB | |
| `TT_MATMUL_BLOCK=auto`, nothing measured (`1793467205`) | 19.55-19.73 | 19.69-19.82 | +41 MB | 10.66-10.78 / 10.86-10.88 |
| `TT_MATMUL_TRIM=1`, `malloc_trim` after the capture (`1793466972`) | 19.51-19.66 | 20.11-20.22 | +64-68 MB | |

- **It is the host's build of the eager product's jobs.** The card's span is the same (7,971 us on unit 0, profile
  `1793466701`); the session's queueing grows ~0.2 ms (`Place`, `Segments`); the new `HostStage::Build` (a product's
  plan and jobs, before it queues) grows ~1.3 ms, and inside it all of it is `lower::jobs` (temporary timers, removed),
  emitting the same jobs.
- **It follows what the measurement leaves live**, not the capture: a capture not measured leaves the trace's 41 MB
  and no slowdown; a measured one with pulled candidates (twice the candidates) the most. Neither the trace (dropped)
  nor freed heap (`malloc_trim` returns ~20 MB of the 85, the slowdown stays) explains it. Likely the locality of the
  build's allocations among the candidates' process-wide memos; not shown (`perf` is locked on this host,
  `perf_event_paranoid` 4).
- Traced products and the model workloads do not pay it (F4b.2). **The larger fact:** at this shape the eager
  product's host build is 10.8 of its 19.7 ms.

## A 64-token prefill chunk: its products on 8-47 units (2026-10-31, card 1)

The [design reference](dataflow-compiler.md)'s review (§15) found no breakdown of a prefill chunk by op class; the
F6.0 profile stamped only 84 of the chunk trace's 472 ops. Profiled whole: `TT_TILES=all TT_GEN_PROMPTS=64
TT_GEN_SAMPLES=130 TT_GEN_NEW=2 cargo xtask bench --profile --device 1 --filter
silicon_bench_models::traced_generation_stream_ceiling` (run `1793466727`, safe image, BF16 weights, chunks of 64,
512-position cache). `Chunk { c: 64, len: 64 }`: all 472 ops covered in 132 replays, **45.86 ms on the card**.

- **Products are 79% of the chunk:** 96 ops, 36.16 ms, 6.04 GB read at 167 GB/s. 2.53 GB of that is `A`, re-read
  by every column block. Norms, scatters, attention and the rest are the other 9.7 ms.
- **They run on few units.** Each product's blocks for `m = 64` (two tile rows) give only as many jobs as:

  | product (a layer) | units | us | `A` MB read | `B` MB |
  |---|--:|--:|--:|--:|
  | `o` | 8 | 239 | 4.3 | 8.7 |
  | `qkv` | 16 | 299 | 8.5 | 26.0 |
  | `down` | 32 | 667 | 68.2 | 34.6 |
  | `gate\|up` | 47 | 292 | 25.0 | 69.2 |
  | the head (once) | 96 | 500 | 0 | 207.6 |

  A layer's products take ~1.50 ms. At 512 GB/s their weights take 0.27 ms, and at the reads' ~5 GB/s a unit,
  8-47 units read 40-240 GB/s. `down` re-reads its 2 MB FP32 `A` 34 times.
- **What it says:**
  - A short chunk's products are bound by how few units their blocks occupy: neither by compute (~5.7 TFLOPS) nor
    by GDDR.
  - Narrower blocks, or `A` pulled from a few holders (D5), spread them over the grid at the same `K` order, so bit
    for bit.
  - H9's `MEASURED_BLOCKS` came from sweeps at `m` ≥ 512. Not yet checked: whether these captured `m = 64`
    products ran a measured winner (`tensor::measured_choice`) or `Auto`'s block. Either way, the choice did not
    weigh the units it leaves idle against the GDDR rate they give up.
- The host-timed prefill under the profile image is not comparable (143 ms, the image's stamps).
- **Corrected the same day:** these products ran the blocks the profile mode's own measurement chose, not the default build's ([H14](#h14-short-chunks-products-and-the-profile-modes-measured-blocks-2026-10-31-cards-0-and-1)); unprofiled, they ran on 64 units, a layer's products 846 us.

## Qwen3.5-4B's decode step profiled whole, but for nine ops (2026-10-31, card 1)

The [design reference](dataflow-compiler.md)'s review (§15) found a fifth of Qwen3.5's step unattributed. The
2026-10-30 profile (`1793343574`) covered 950 of 1,007 ops (41.0 ms) against 68.5 ms host-timed, and missed the
head and the greedy pick. Profiled again with enough replays for every window:

`TT_TILES=all TT_GEN_PROMPTS=32 TT_GEN_NEW=96 TT_GEN_SAMPLES=1 cargo xtask bench --profile --device 1 --filter
silicon_bench_models::qwen35_traced_generation`, runs `1793463976` and `1793465388`, safe image, 512-position cache,
chunks of 16, at `3014245` with this review's docs and uncommitted dev-only probes (off). Both runs agree to 0.1 us a replay.

`Step(64)`: 1,071 of 1,080 ops covered in 98 replays (9 overflowed), **43.97 ms on the card** against **64.28 ms**
host-timed unprofiled on the same tree (`1793409872`).

| part | ops | ms | notes |
|---|--:|--:|---|
| the head (op 1046, the tied table read as F32) | 1 | **5.37** | 2.58 GB at **481 GB/s**, at GDDR's rate already |
| weight products | 199 | 19.52 | 7.42 GB at 380 GB/s in their spans |
| the recurrence's small products | 72 | 1.54 | |
| the states' write-back (`copy_into` + repack) | 23 | 0.78 | ~34 us each, 3.5 MB |
| everything else | 776 | 16.77 | the DeltaNet chain (83 us a layer), norms (177 `rms_norm`, 2.48 ms), `float_mul + float_matmul` (48, 1.96 ms), broadcasts (98, 0.98 ms) |

- **The head is not the 5 ms the estimate gave back.** It already reads at 481 GB/s, so a BF16 copy of the table saves
  ~2.7 ms (1.29 GB), not ~5.
- **~20.3 ms of the host-timed step is in no op's span.**
  - A replay is one `CALL` a unit (`Session::replay`), with no host rounds.
  - On the 1.7B the spans sum to the host time (10.54 against 10.93 ms), so the gap is not the profile mode's
    usual loss.
  - Ops 1048-1056, right after the greedy pick (op 1047), were never stamped in either run. They sit before 23 state
    write-backs of ~34 us, and if they are the same kind they hold ~0.3 ms, not 20.
  - So where the 20 ms goes is still open: in those nine ops, between ops on the card, or host-side around a replay.
  - A trial in the profile mode (an overflowed window split and stamped again) changed neither the overflow count nor
    the coverage, and was reverted. The overflow is not where those ops are lost.
- **Next:** a replay's own wall time on the card (unit 0's first stamp to its last) beside the summed spans, in the
  profile mode. That tells card from host before anything is built for Qwen3.5.
  *Answered 2026-11-08* ([above](#qwen35-4bs-step-on-the-card-a-third-of-it-is-the-greedy-pick-the-even-deals-04-is-the-head-2026-11-08-cards-0-and-1)):
  on the card. The nine ops are the greedy pick's eight single-unit argmax parts (~21.4 ms) and a write-back.

## H11's bound: a decode product's reads at large entries (2026-10-31, card 1)

The [design reference](dataflow-compiler.md)'s review (§15) asked whether the decode products' reads are held by
their structure. A unit's rate is its bytes in flight over their latency, and every product reads tile-sized entries
at ~2-3 in flight. F27 tested only the entries' issue cost (`fast-reads`, 0.22 ms a step), never their size.

`silicon_bench_memory::gddr_readers_by_channel` gained `Mix::DecodeContiguous`. It uses today's deal's units, in the
grid's order, with each unit's share of a weight contiguous in channel `t % 8` (as a load-time layout would store
it), read front to back in `DECODE_LENS`-byte entries, the port rotating as `GATHER`'s. Every unit reads the deal's
1.08 MB (510 BF16 slots).

Run `1793463838`: card 1, the `profile` image (the bench's spans need it), safe reads, `DECODE_UNITS=64,96
BANK_CAPS=1,2,3 BANK_READERS=none`, medians of 9. GB/s is every byte over the first start to the last end; "ends" is
the spread of the units' list ends.

| units, entries | cap 1 | cap 2 | cap 3 |
|---|---|---|---|
| 64, the deal (2 columns a unit, 2,112 B) | 320 GB/s, ends 10.8 us | 377, 4.9 | **395**, 0.9 |
| 64, contiguous, 2,112 B | 322, 16.4 | 374, 6.1 | 393, 5.1 |
| 64, contiguous, 16 KiB | **499**, 28.2 | 486, 73.6 | 476, 90.4 |
| 64, contiguous, 64 KiB | 483, 41.7 | 472, 75.9 | 470, 86.7 |
| 96, the deal | 454, 13.8 | **499**, 12.5 | 451, 52.4 |
| 96, contiguous, 2,112 B | 454, 24.1 | 500, 21.1 | 448, 54.7 |
| 96, contiguous, 16 KiB | 496, 95.6 | 465, 153.6 | 464, 160.0 |
| 96, contiguous, 64 KiB | 491, 101.9 | 466, 150.0 | 457, 161.1 |

- **The layout alone changes nothing** at tile-sized entries.
- **Large entries lift 64 units to ~499 GB/s** (+26% over the deal's best there), but serve them unevenly. At 16 KiB
  and cap 3 a unit's 1.08 MB takes 80-141 us (p10-p90), against 173 us for every unit of the deal at cap 3.
- **On 96 units the deal already reads ~499 GB/s** at cap 2, every list ending within ~12 us.
- **H11's prediction is missed** (≥ 490 GB/s and ends within 10% at 16 KiB, cap 2: 486 / 465 GB/s, ends over 55-77% of
  the run). Its rate clause does not fire, and its evenness clause does.

So the products' 233-306 GB/s in their spans (F27) is not the read stream's structure. The deal reads 395-499 GB/s
with nothing else running. What binds is inside the product: its reads and kernel together on each unit. The
review's next decode step is a meter of that from inside the product (H11 in the design reference §13), not a layout
pass (X9, parked).

## F6.0: register fusion and spatial pipelining bounded on the card (2026-10-31, card 1)

Stage F6 of [the dataflow-compiler plan](../completed-plans/dataflow-compiler.md) opened at `3613d8f`; its two hypotheses (H10,
register fusion; H5, spatial pipelining) bounded before any build, as F4a.0 bounded H4. Release, safe image, card 1,
every tile, SmolLM2-1.7B-Instruct with BF16-stored weights, 512-position cache, chunks of 64, 2 warmups and 9 samples,
host-timed medians.

**Baselines.** `traced_generation`: decode 10.939 / 11.471 / 12.145 ms at 32 / 128 / 256 tokens (`1793422516`).
`bench_training`: MNIST 784-128-10 1.430 ms/step (burn-flex 0.474), 784-512-256-10 2.935 (2.647), the transformer
8.440 (3.850) (`1793425995`).

**H10's bound: the consumers made free.** `traced_generation_stream_ceiling` with `TT_PROBE_FREE`
(`tt_models::llama::probe_free_consumers`: a residual add returns the projection alone, the MLP's hidden state is `up`
alone; the graph is otherwise whole, so captures, residency plans and prefetches see a consistent model; timing only).
An earlier form dropped the ops' lists from the capture and broke the residency plan's ownership rules; not kept.

| free | decode step ms, 32 / 256 | run ID |
|---|---|---|
| nothing | 10.983 / 12.179 | `1793422516` |
| the 48 residual adds | 10.845 / 12.074 | `1793423943` |
| nothing | 10.973 / 12.142 | `1793423541` |
| adds and the 24 `silu_mul`s | 10.807 / 12.053 | `1793424958` |
| the 24 `silu_mul`s | 10.937 / 12.203 | `1793425206` |
| the 48 residual adds | 10.821 / 12.053 | `1793425458` |
| nothing | 10.985 / 12.184 | `1793425709` |

- Every candidate consumer of a decode product, removed outright, is worth **0.10-0.16 ms** a step (1-1.5%): the adds
  ~0.14 / 0.10, `silu_mul` ~0.02 more. An epilogue costs its product's slowest unit something, so a built one gains less.
  H10's decode kill (< 0.3 ms) fires; F6.3's condition ((b) - (a) ≥ 0.15 ms) is not met.
- Why so little: in the profile below an add spans 8.0 us and `silu_mul` 11.7, and the weight stream runs under both
  (the card reads 260 / 278 GB/s in their spans, the prefetch's), so removing them mostly moves the stream's reads.

**Eager training** (profile `1793426049`, device spans): the forward ops an epilogue would remove, a step:

| workload | removed a step | device us | of a step |
|---|---|--:|--:|
| MNIST 784-128-10 | 2 bias adds (7.9 us), 1 relu (9.0) | 24.8 | 1.7% |
| MNIST 784-512-256-10 | 3 bias adds (17.6), 2 relus (20.9) | 94.5 | 3.2% |
| transformer | 8 bias adds (11.1), 1 GELU (169.2) | 257.7 | 3.0% |

Their host cost unprofiled is not measured (the profile mode syncs every op), so these are lower bounds. The training
bench runs `TtBackend` without fusion, so a burn-fusion epilogue fuser (B13c) would not reach it.

**H5's bound** (profile `1793426212`, `Step(64)`, 10,538.5 us a replay, 341 GB/s on the card): the products read 433
GB/s over their spans; the card reads 493 381 359 365 370 349 336 296 GB/s by eighth of a product's span, under 90% of
the 469 our movers reach after the first eighth, so the tails are not GDDR-queue-bound. Tail slack 1,167 us a replay
over the 96 products; `gate|up`'s 465, `down`'s 395. `own units at work by eighth` 92.0 -> 19.7. H5's kill does not
fire on either clause; `gate|up`'s 465 us is the overlap `down` could take at most.

**F6.4's first probe: the overlap today's placement takes** (`tt_kernels::barriers::probe_unorder`,
`TT_PROBE_UNORDER=tt_silu_mul`: the barriers on both sides of each `silu_mul` dropped, so each unit runs from `gate|up`
into `silu_mul` and `down` as soon as its own work is done; timing only):

| barriers around `silu_mul` | decode step ms, 32 / 256 | run ID |
|---|---|---|
| dropped | 11.114 / 12.355 | `1793458026` |
| kept | 10.930 / 12.127 | `1793458285` |
| dropped | 11.098 / 12.326 | `1793458542` |

**0.17-0.23 ms slower.** Profile `1793458836`: the weights read ahead are unchanged (1,771 MB a step), so F4a.2's pump
is not what was lost; the merged `gate|up` + `silu_mul` + `down` run takes 262 us a layer against ~253 for the three
with their barriers, and the products' rate falls from 433 to 415 GB/s. The units that start `down` early put its reads
in the queue beside `gate|up`'s slowest units, which then take longer: T8's one-queue effect, as F4a.1's idle lists
moved early were 0.24 ms slower.

**Found and fixed on the way:** a planned capture (residency, on by default) of a product half of whose output no op
reads was refused, "captured `matmul gather` breaks the ownership rules: mover error 1". A resident output tile with no
reader is written nowhere, so a unit whose tiles were all in the unread half had every write of its scatter list
dropped, and `apply_plan`'s placeholder `WAIT` for such a list landed in NC's writer section, which only writes. The
writer's credits keep the batch's place, so `streaming_segments` leaves the placeholder out. Gate
`step219_residency_decode::a_product_half_never_read_is_bit_for_bit` (failing before on ttsim, 12 of 12 after on ttsim
and card 0, `1793424934`). A fused projection with a part nothing reads, or F6.3's `silu_mul` epilogue, makes that graph.

## The merged tree, and edge credits on Qwen3.5 (2026-10-31, card 1)

**The merged tree** (`traced-generation` with F4a, F5 and Qwen3.5's traced generation, `84f45fe` / `a12dc1e` /
`68a0463`): SmolLM2-1.7B-Instruct decode 10.934 / 12.143 ms at 32 / 256 tokens (card 1, `1793396168`; F4a's close
10.978 / 12.184), so F5's kernel adds nothing measurable to a decode step bound by its weights' reads; H1 through Burn
30.557 / 22.460 / 11.402 / 14.347 TFLOPS (card 1, `1793396429`; F5's close on card 0 30.4 / 24.7 / 10.9 / 14.5). Card
0: `--smoke` 1,265 of 1,265 (`1793397733`); `step260` (`1793399450`), `step261` (`1793400112`), `step262`
(`1793400458`) and `step263` (`1793400913`) pass by name with the figures they printed before.

**Edge credits on Qwen3.5** (F4a.1's `TT_EDGE_CREDITS=4`, opt-in): a model whose step has many small ops a barrier
each, where credits might pay where they did not on the 1.7B. `silicon_bench_models::qwen35_traced_generation`,
release, safe image, card 1, every tile, BF16-stored weights, chunks of 16, 512-position cache, 2 warmups and 9
samples, host-timed medians.

- The first credited run timed out at 2,400 s in the trace build (`1793410706`; 605 s without credits). The lowering's
  checks were quadratic: `channel::Graph::check` found each process by a linear search and scanned every edge for
  every process's rates and firings, and `barriers::credit`'s coverage check scanned every epoch for every
  dependency. Credits make a process of every unit's every run, hundreds of thousands for the 5,688-op prefill chunk.
  Now a hashed index, each process's own edges, a worklist (each edge has one producer and one consumer, so a firing
  disables nothing and the order cannot change the outcome), and only the epochs between a dependency's ops; unit
  test `a_traces_worth_of_runs_checks_in_linear_time` (120 units x 1,000 runs, 0.6 s in debug). `step265` and
  `step246` on card 0 (`1793413336`, 8 of 8).

| run | credits | build s | decode step ms, 32 / 256 | prefill ms, 32 / 256 | run ID |
|---|---|--:|---|---|---|
| 1 | off | 605 | 64.280 / 64.648 | 463.8 / 3,708.7 | `1793409872` |
| 2 | fan 4 | 665 | 64.192 / 64.689 | 456.7 / 3,655.1 | `1793413366` |
| 3 | off | 593 | 64.334 / 64.689 | 463.5 / 3,709.6 | `1793414260` |
| 4 | fan 4 | 666 | 64.241 / 64.713 | 457.0 / 3,656.7 | `1793415082` |

- **Decode: unchanged** (-0.09 / +0.03 ms), as on the 1.7B. Credits take a decode step's traces from 1,080 to 687 ops
  (lowered barriers let pruning merge runs), but each consumer of a product still waits for its slowest unit.
- **Prefill: 1.4% faster**, the same in both pairs (-6.8 / -53 ms; the chunk 5,688 -> 3,590 ops). Every run was bit
  for bit the eager schedule (the bench's own check). Still opt-in: the decode, the target, does not move, and the
  1.7B's was 0.03 / 0.06 ms slower; the trace build takes ~10% longer, which is not a target.

## F4a.1-F4a.3: the idle lists pumped, edge credits, and the three schedules (2026-10-30, card 1)

Lane A of the F4a/F5 split ([plan](../completed-plans/dataflow-compiler.md) F4a, H4 in the
[design reference](dataflow-compiler.md#13-hypotheses-register)), branch `f4a-channels` from `715ef1b`. SmolLM2-1.7B-Instruct,
BF16 weights, `TT_TILES=all`, release, safe image, card 1 (shared with two other agents; every model-scale run under
the host-memory lock), `silicon_bench_models::traced_generation_stream_ceiling` (2 warmups, 9 samples, medians);
host-timed decode step at 32 / 256 tokens. Each comparison is ABBA in one sitting; card 1 drifts ~0.1 ms between
sittings.

**A0, at `715ef1b`:** 11.013 / 12.162 ms (`1793332665`); profile `Step(64)` 10,544.6 us, 3,585 MB at 340 GB/s, tail
slack 1,281 us, 1,008 of it the products' (`1793332922`). `step260` / `step261` (card 1, `1793334889`, from a
pristine `715ef1b` tree): Qwen3.5 F32 and BF16 weights `max |flex - device| 8.8649e-2` against a largest logit of
33.1233, closest top-1 margin 2.4619; Gemma 4 7.8731e-2 against 29.9118, margin 13.7504.

| step | what | off | on | runs |
|---|---|---|---|---|
| A1 | idle units' lists pumped (`GATHER_PREFETCH`) and moved before their anchor's arrival (`TT_IDLE_AHEAD_EARLY`) | 10.932 / 12.110, 10.954 / 12.161 | 11.243 / 12.304, 11.127 / 12.315 | `1793338877`-`1793345003` |
| A2 | kept barriers lowered to edge credits, fan 4 (`TT_EDGE_CREDITS=4`) | 10.981 / 12.140, 11.013 / 12.143 | 11.042 / 12.195, 11.018 / 12.201 | `1793347800`-`1793349018` |
| A4 | K-chain handoff (`TT_STREAM_HANDOFF`) | 10.891 / 12.103, 10.938 / 12.140 | 10.900 / 12.164, 10.861 / 12.145 | `1793386897`-`1793390634` |
| A4 | second prefetched job (`TT_PREFETCH_SECOND`) | (as above) | 11.137 / 12.372, 11.144 / 12.380 | `1793388898`, `1793389659` |
| A4 | balanced deal (`TT_BALANCED_DEAL`) | (as above) | 11.060 / 12.298, 11.082 / 12.316 | `1793389154`, `1793389405` |

- **A1.** Pumped, an idle list no longer holds the barrier (the in-line version was 0.6 ms slower), but moved early it is
  still 0.24 / 0.17 ms slower: its reads leave the small ops' window, which had room (ahead 141-337 GB/s under the
  small ops in A0's tails), for the anchor's tail, which the product's own units and the busy lists already read in.
  Off by default; the pumped lists stay where they were, bit for bit and within noise of A0.
- **A2.** Built and correct (`barriers::credit`; unit tests interleave the lowered streams 300 ways and find the
  control's race; `step265` on card 1, `1793345620`, and a SmolLM2-135M traced decode with 711 barriers lowered equal
  to its eager one, `1793343055`). What a `Step(64)` admits (`TT_PROBE_BARRIERS`, `1793338608`): of 272 kept
  barriers, fan 1-4 lowers the 48 after products into their residual adds (64 credits each); fan 8 another 74 for
  21,366 credits a step; the rest fan in from a product's every unit. Not faster: the add's units still wait for
  their producing units, whose work is the product's slowest.
- **A3, not built.** One queued prefetch a unit (`mover.rs`) would bind only if a second job read ahead paid; the
  second prefetched job, which is exactly that in the trace arena's room, is 0.23 / 0.25 ms slower.
- **A4.** All three schedules retired (code, setters, knobs, golden cases, `step205` tests).
- An extra sample of the default schedule at `0148394` (the retired code still there, off): 10.955 / 12.190
  (`1793391356`).

**Close, at `8a354a0`:** 10.978 / 12.184 and 10.953 / 12.149 ms (`1793392717`, `1793394056`) against A0's 11.013 /
12.162; profile `Step(64)` 10,548.2 us at 341 GB/s, tail slack 1,414 us (`1793392975`), A0's 10,544.6 / 340 / 1,281.
**H4's kill fires**: the step moved < 0.3 ms (the prediction was ≤ 9.5 ms at ≥ 400 GB/s). Gates at the close, card 1:
`step205`, `step215`, `step216`, `step219`, `step242`, `step265` (sparse) 30 of 30 (`1793391769`); `step187`,
`step188` (traced = eager, device = Flex), `step265` (credited decode), `step12_mnist` 21 of 21, MNIST goldens
unchanged (`1793393729`); `step260` / `step261` 3 of 3 with A0's figures digit for digit (`1793394314`).

## F5: `Dst` subblocks and half-sync (2026-10-30, card 0)

[Plan](../completed-plans/dataflow-compiler.md) F5, H2. The blocked product's kernel holds up to four FP32 output tiles a half of
`Dst`, the math role in one half while the pack role drains the other, `A`'s tile held in `SrcB` across a subblock
(`tile_op::dst`, `matmul::block_stream_kernel_subblocked`, the default; `TT_DST_SUBBLOCKS=0` off), and the measured
blocks re-swept for it. Bit for bit the one-tile kernel (`step246`). All on card 0, release, every tile, HiFi4.
Before (B0) is `715ef1b` built from a source copy; after is the branch's last commit. `silicon_probe_pair_cost` is a
traced product's replay through the session, median of 7, every product checked against exact integer arithmetic;
`matmul_throughput` is the same through Burn with an FP32 `B`.

**H1's shapes at the measured default, every format** (`pair_cost` B0 `1793332760`; B1, the kernel with the old block
list, `1793344423`; B2, the re-swept list, `1793387665`), TFLOPS:

| Shape | `B` | B0 | B1 | B2 | B2 / B0 |
|---|---|--:|--:|--:|--:|
| `[2048,2048]@[2048,16384]` | FP32 | 32.32 | 33.94 | 34.35 | 1.06x |
| | BF16 | 43.54 | 49.32 | 49.41 | 1.13x |
| | BFP8 | 42.65 | 56.86 | 57.79 | 1.35x |
| | BFP4 | 54.54 | 56.95 | 61.41 | 1.13x |
| | BFP2 | 55.19 | 58.19 | 61.36 | 1.11x |
| `[1024,2048]@[2048,8192]` | FP32 | 22.68 | 29.16 | 29.22 | 1.29x |
| | BF16 | 26.58 | 33.97 | 34.20 | 1.29x |
| | BFP8 | 29.91 | 35.12 | 37.48 | 1.25x |
| | BFP4 | 30.28 | 35.60 | 39.31 | 1.30x |
| | BFP2 | 30.60 | 39.50 | 39.31 | 1.28x |
| `[1024,8192]@[8192,2048]` | FP32 | 21.33 | 22.32 | 20.41 | 0.96x |
| | BF16 | 26.61 | 27.34 | 27.33 | 1.03x |
| | BFP8 | 27.80 | 28.76 | 28.72 | 1.03x |
| | BFP4 | 27.93 | 27.54 | 28.98 | 1.04x |
| | BFP2 | 28.53 | 29.33 | 29.68 | 1.04x |
| `[2048,8192]@[8192,2048]` | FP32 | 32.09 | 33.67 | 33.13 | 1.03x |
| | BF16 | 37.32 | 41.25 | 40.81 | 1.09x |
| | BFP8 | 43.93 | 45.65 | 45.30 | 1.03x |
| | BFP4 | 46.02 | 47.42 | 47.39 | 1.03x |
| | BFP2 | 46.14 | 47.30 | 47.29 | 1.02x |

Geometric mean 1.12x (0.96-1.35x); an FP32 `B` 1.08x. Through Burn (`matmul_throughput`, B0 `1793332723`, after
`1793388902`): 29.02 / 18.35 / 11.06 / 13.79 -> 30.39 / 24.74 / 10.85 / 14.47 TFLOPS (1.05 / 1.35 / 0.98 / 1.05x).

- **Fixed blocks** (B0 `1793335272`, `1793335286`, `1793335298`; first cut `1793339158`,
  `1793339171`, `1793339184`): at `[8,2,9]` 1.02-1.86x, at `[8,4,6]` 0.92-1.41x, at `[6,4,12]` (packed formats; FP32
  and BF16 do not fit it) 0.97-2.03x.
- **The kernel alone** (`without_gathers`, every gather left out; one-tile kernel `1793339461`, subblocked
  `1793344646`): 1.05-1.46x, H1's shape 67.9 -> 80.1 TFLOPS with an FP32 `B` and 73.4 -> 89.0 with BFP8. What a chunk
  still waits on is its reload of the partials: the math role stops while the unpack role writes the subblock's priors
  into its half, and silicon refuses that beside running `MVMUL`s (below).
- **The reload switch** (`matmul::reload_switch`: only the `Config` words the reload changes, each way; no clear before
  a reload): 137 -> 88 unpack words a subblock at `[8,2,9]`; +0-3% (`1793338897` -> `1793344423`).
- **A direct reload, refuted on silicon:** the unpack role taking a half from the packer (`free`) and reloading it while
  the math role still accumulated the other half was wrong in every `step246` case on card 0 (`1793339454`), right in
  the host model and on ttsim; retired ([notes](silicon-operating-notes.md#dst-in-two-halves-math-pack-and-reloads-side-by-side-2026-10-30-card-0-and-ttsim)).
- **A missing settle:** stepping `B`'s base between a subblock's tiles without `gpr_settled` before its `WRCFG` made one
  tile a run read the tile before's `B` at the first `K` step after a reload (`step246::probe_wrong_tiles`,
  `1793338674`-`1793338787`; 0 in 60 with it, `1793338835`).

**B2, the measured blocks re-swept** (`silicon_probe_block_sweep`, `1793346207`-`1793351145`, each block timed as a
difference of traces): the best blocks are pulled, `kq` 2-12; ten blocks with `Auto`'s own reach 96% or more of all 18
cases' bests, where the list before reached 79-92% at four (Qwen3.5's gate BF16 79%, the DiT's down BF16 86%, its qkv
FP32 88%, H1 BFP8 90%). `MEASURED_BLOCKS` is now those ten, `[6,4,12]` and `[4,4,18]`.

**The model shape set** (B0 `1793335466`, after `1793389063`; 19 shapes x 5 formats): geometric mean 1.12x
(0.89-1.70x; 1.10x without a head's attention products). DiT qkv `[1024,3072]@[3072,9216]` 1.11-1.25x, its FFN up
`@[3072,8192]` 1.25-1.34x, its down `[1024,8192]@[8192,3072]` 1.07-1.61x, a head's `Q K^T` 1.29-1.70x; Qwen3.5 at 512
tokens 0.96-1.28x, Gemma 4 1.01-1.41x, the MOSS text encoder's up 1.02-1.32x and down 0.89-1.05x; the VAE's
patch products 1.00-1.27x. Through Burn (B0 `1793335314`, after `1793388948`): 0.93-1.82x (the DiT's qkv 14.98 ->
27.25 TFLOPS). The full tables are the runs' `.md`.

**Model gates** (bit-exact contract; figures recorded only): step262_moss_image B0 `1793343089`, after `1793390182`: identical, "at most 4.498e-3 / 3.118e-3 / 2.995e-2 / 2.234e-2 of the rms, rms 1.157e-3 / 7.287e-4 / 5.216e-3 / 6.784e-3" (1, 8, 42 blocks, the image). Its profile (B0 `1793387199`, after `1793390901`): 7,808.6 -> 7,791.7 ms of eager ops on the card; `float_matmul` 3,505.7 -> 3,502.6 us each, but only 36 of its 369 ops are attributed (333 outran a unit's stamp buffer), so the profile does not show the DiT's products; the eager step is 1.6% products. `step260_qwen35` (F32 and BF16 weights, B0 `1793387921`, after `1793391614`): identical, max |flex - device| 8.8649e-2 against 33.1233, the 8 tokens identical. `step261_gemma4`: identical, max |flex - device| 7.8731e-2 against 29.9118, the 8 tokens identical.

**Gates on the final tree** (card 0 `1793386989`, 33 of 34; `step12_mnist` 8 of 8, goldens unchanged, `1793389915`):
`step246` 6, `step229` 7, `step241` 4, `step238` 1, `step158` 7, `step68` 6, `step245` 2 of 3. The failure,
`step245::a_capture_paused_to_measure_is_the_capture_unpaused`, comes with the re-swept list (ttsim too, and with
`TT_DST_SUBBLOCKS=0`): its chain now chooses `[4,4,8]` pulled on 2 of 8 units, and the paused pass records one more
`KERNEL` entry on the six idle units for the next op than the unpaused one; replays are bit for bit. Open, in the
pause's bookkeeping.

**H2: neither the prediction (≥1.4x) nor the kill (<1.1x)** at H1 (1.12x; FP32 `B` 1.08x). B3 (roles across batches) not
built: a blocked product's batches are its chunks, and all but a job's first reload the chunk before's partials, so
the joins the brief keeps are all but one a job.

## Qwen3.5-4B traced: the first decode step, and where it goes (2026-10-30, card 1)

`docs/plans/new-architectures.md`, the performance item. Qwen3.5-4B (`qwen35`, 24 Gated DeltaNets and 8 gated
attention layers) with every matrix but the embedding table stored BF16 (F32 arithmetic; the tied head reads the F32
table, 2.54 GB), traced through `TracedGenerator` over `qwen35::HybridCache`. Release, safe image, every tile, card 1,
branch `qwen35-traced`. Gate `step263_qwen35_traced` (`1793339453`) checks the traced tokens and logits bit for bit
against the eager model and the top-1 against burn-flex.

| Run | What | Decode step, ms (32 / 256 tokens) | Notes |
|---|---|--:|---|
| `1793344290` | eager, one tile (`step260`, BF16 weights) | ~3,000 | ~4,000 before `Qwen35::prepared` |
| `1793339453` | eager, every tile (`step263`, `TtBackend`) | ~1,900 | |
| `1793339453` | traced, `TtBackend`, 128-position cache, chunks of 8 and 16 | 71.4 | build 1,487 s |
| `1793341445` | traced, `Tt`, 512-position cache, chunks of 16 (bench `qwen35_traced_generation`, `fa00aae`) | 68.5 / 68.9 | 14.6 tokens/s, 141 GB/s of the step's 9.7 GB; build 1,108 s; prefill 0.63 / 5.0 s |
| `1793345534` | eager / traced, every tile, `TtBackend` (`step263`, `0547fa4`) | ~1,600 / 67.0 | the decay a column of the state; build 938 s |
| `1793346925` | traced, `Tt`, as `1793341445` (`762e788`, the decay a column) | **64.2 / 64.6** | 15.6 tokens/s, 151 GB/s; 1,080 ops a step; build 644 s; prefill 0.46 / 3.7 s |

The step is 1,009 ops, each followed by a barrier (the 1.7B's: 283). The profile (`1793343574`: 64-position
cache, chunks of 4; `Step(64)`, 950 of 1,007 ops in its windows, 41.0 ms on the card) by part:

- **Products: 19.6 ms**, 202 ops, 7.4 GB at 379 GB/s (the 1.7B's at ~340): the weights stream at the rate the
  Llama's do. Not in the windows: the last layers, the head (2.54 GB of F32 table) and the greedy pick.
- **Everything else: 21.4 ms**, 748 ops at 28.6 us each. A DeltaNet layer's non-product ops are ~25 a step;
  its recurrence (ops 49-60 a layer) ~560 us, **~13 ms a step**: the per-head decay broadcast to the whole
  `[32, 128, 128]` state as a 4,096-row gather (76 us) and a 2 MB expand (124 us), then the product (70 us), three
  small batched matmuls (25-50 us each), the update and the output. The convolution and the decay's scalars, one
  merged op, 83 us; the gated norm 60 us; the q/k norms and their head repeats ~105 us.
- Host: 68.5 ms a step against 41.0 covered on the card (the profile image's replay is 195 ms, so the gap is not
  measured here); 0.15 ms to write a step's inputs, 0.06 to read its token.

Changed from what the profile showed: the decay multiplies the state as a column of its stored `[4096, 128]` matrix
(burn-tt broadcasts a column where it lies; a scalar a head was expanded to the whole state first), `0547fa4`:
**68.5 -> 64.2 ms** a step at 32 tokens (`1793346925`), bit for bit the same values (`step263`, `1793345534`).

The build is host-bound: one core at 100% for 1,108 s (four steps and a chunk of 16, 7,056 ops) to 1,487 s (two
steps, chunks of 8 and 16); the first four layers build in seconds, so the capture's host cost grows faster than
its op count (not located: ptrace and perf are not permitted on this host).

## F4a.0: what overlap can buy a decode step; the tails split by unit (2026-10-29, card 1)

H4 ([design reference §13](dataflow-compiler.md#13-hypotheses-register), [plan](../completed-plans/dataflow-compiler.md) F4a): with
per-edge credits and data-independent reads started as units free up, the 1.7B decode step reads ≥ 400 GB/s and takes
≤ 9.5 ms on the card (from 328 and 10.9). Sparse waits alone had been measured at 0.070 ms
([which barriers a decode step needs](#which-barriers-a-decode-step-needs-2026-10-26-card-0)), so F4a opened by
bounding the overlap before building anything. SmolLM2-1.7B-Instruct, BF16 weights, `TT_TILES=all`, 512-position
cache, release, safe image, card 1, `silicon_bench_models::traced_generation_stream_ceiling` (9 samples, medians).

**Baseline at `9977ad8`:** `Step(64)` 10.91 ms on the card, 3,567 MB at 327 GB/s (profile `1793309460`); host-timed
11.37 / 12.71 ms at 32 / 256 tokens (`1793310992`). The products' reads by eighth of their spans: 581 471 404 342 300 282
197 68 GB/s; the products' slowest units spend 6.8 of 7.5 ms pushing into a full FIFO.

**The tails split by unit** (the profile mode's new `tails.tsv` and summary table: each eighth's bytes by the op's own
units and by units reading ahead, and the op's own units still at work; profile `1793310239`):

| `float_matmul`, 96 ops | eighths 1-8 |
|---|---|
| own units' GB/s | 462 399 357 337 299 282 198 69 |
| units reading ahead, GB/s | 119 72 47 5 0 0 0 0 |
| own units at work (mean an op) | 92.0 91.8 83.0 72.6 61.8 55.2 45.5 20.0 |

In a product's last eighths ~70 of its units have arrived at its barrier and read nothing: each unit's next list
(`BUSY_PREFETCH`) sits after its arrival (`busy_start` places it at the stream length after the product, its arrival
included), and the idle units' read ahead is done by the fourth eighth. Capacity unused in tails (512 GB/s less what
was read, in the eighths after the first unit arrives): **2.45 ms a step**, 2.14 of it the products'.

**The bound:**
- With every weight read made free (`TT_PROBE_STREAM=skip`, products read no `B`, nothing prefetches) the step takes
  **5.33 / 6.44 ms** (`1793311234`): a decode product is bound by its weights' reads, not its math (the full FIFO waits
  on data). The weights' own floor is 3,567 MB at 469 GB/s, 7.61 ms.
- Reads under the small ops cost them ~3% today: RMSNorm 781.8 us with reads ahead under it against 755.8 with none
  (profile `1793311447`), not the 1.34-1.61x of 2026-10-20 (before the stream's cap and NC's drain were fixed).
- (c) ≈ 2.45 - 0.08 ≈ **2.4 ms**: H4's kill (< 0.3 ms) does not fire.

## F4a.2: a product's units read the next weights before their arrival (2026-10-29, cards 0 and 1)

B pumps a prefetch's reads in every barrier wait loop (`mover::barrier`, `pump(PUMP_TURN)`), and each pair ends with
NC done (`finish_pair`), so a `GATHER_PREFETCH` list placed just before a unit's arrival at a product's barrier reads
the next product's `B` in the product's tail, with the barrier kept and no firmware change
(`Session::set_read_ahead_early`, `TT_READ_AHEAD_EARLY`). It moves only where no other unit of the product touches the
L1 the list's reads land in (`barriers::landing`, `barriers::others_touch_l1`). Gates: `step216`
`a_products_units_read_their_b_before_the_product_befores_barrier` (ttsim and card 0, `1793314444`), and with it on
`step188_smollm2_1_7b::traced_generation_equals_the_eager_one` (`1793314453`), `step219` 11 of 11, `step187` 10 of 10.

| 1.7B decode step, host-timed, ms (32 / 256 tokens) | off | on |
|---|--:|--:|
| first check: refused wherever a peer touched L1 above the ring's base (744 of 5,568 lists moved) | 11.33 / 12.72, 11.35 / 12.62 | 11.22 / 12.45, 11.34 / 12.53 |
| the check on the lists' own extent (5,568 of 5,568 moved) | 11.31 / 12.66, 11.33 / 12.71 | **10.95 / 12.15, 10.95 / 12.16** |
| idle units' lists moved too | 11.34 / 12.65, 11.36 / 12.74 | 12.01 / 13.09, 11.96 / 13.08 |

Runs, ABBA: `1793312690`-`1793313425`; `1793314450`, `1793314684`, `1793314937`, `1793315189`; `1793316239`,
`1793316482`, `1793316742`, `1793317000`. The first check's refusals were the capture's residency region (the products'
outputs written into their readers' L1 above `DATA`), above the ring's base but not in the ring.

- **Busy lists early:** 0.37 / 0.53 ms a step, bit for bit. Profile (`1793315450`): `Step(64)` 10.91 -> **10.53 ms** on
  the card, 327 -> **340 GB/s**; the products' eighths 476 385 359 365 369 365 362 296 GB/s; tail slack 2.45 -> 1.27
  ms; the small ops 2.50 -> 2.28 ms (the reads that ran under them now run in the tails). **The default since
  2026-10-29** (owner: default where it gains at real model sizes).
- **Idle units' lists early: refuted, reverted.** A unit idle since its own anchor product had its `PREFETCH` list moved
  before its arrival there too: 0.6 ms slower. Those lists are plain `GATHER`s (`tile_op::matmul`, `take_reads(.., false)`)
  that B runs in line, so before an arrival they hold the product's barrier for every unit; after it, they run under
  the ops between.
- **SmolLM2-135M** (card 1, ABBA `1793317320`-`1793317484`): 6.99 / 8.16, 6.98 / 8.18 off; 7.00 / 8.20, 6.95 / 8.22 on:
  even at 32 tokens, ~0.04 ms slower at 256. Too little moves for its tails to pay.
- H4 is not met yet (10.53 ms on the card against ≤ 9.5, 340 GB/s against ≥ 400). What is left in the tails, 1.27 ms,
  is what F4a.1 (credits in place of barriers) and the idle units' reads (pumped, not in line) can still take.

## F4b.2: a block measured on the card, `A` pulled where it gains (2026-10-29, card 1)

H9 ([design reference §13](dataflow-compiler.md#13-hypotheses-register), [plan](../completed-plans/dataflow-compiler.md) F4b.2): D5 left the
block and the pull shape-dependent, and the re-weighed model refuted, so the block is chosen by timing candidates on the
card. **The default since (2026-10-29):** `TT_MATMUL_BLOCK` unset is `measured`, `TT_OPERAND_REUSE` unset is `auto`.

Before choosing candidates, the landscape: `silicon_probe_block_sweep::block_sweep` times every block of a grid (`mb`
1-16, `kq` 1-16, `nb` 2-24; from the second shape on `kq` >= 2 and sides >= 2) with and without `A` pulled (`pull:4`), on
every tile at HiFi4, the fastest and `Auto`'s checked against exact arithmetic (every run PASS). The sweeps timed each
block as a trace of the product alone (2 warm replays, the median of 5), which favours blocks that leave units out (see
"How a candidate is timed"): their ranks hold, their TFLOPS are below the per-product rates further down.

**The analytical models cannot propose the candidates.** At H1 the format-blind model ranks the measured winners 25th to
over 1,000th, and `BLOCK_SIDE_MAX = 16` excludes `[4,2,18]` outright; a reconstruction of the slot-weighed model ranks
BFP2's winner 222nd to 296th and puts `[2,16,20]` first. Off H1 every ranker puts the winners in the hundreds.

**The landscape at the four F4b shapes** (`1793285475`, `1793288866`, `1793289109`, `1793289486`, `1793289847`), TFLOPS:

| Shape | `B` | `Auto` | Best | Best with nothing pulled | Within 5% |
|---|---|--:|---|---|--:|
| `[2048,2048]@[2048,16384]` | FP32 | 20.12 | `[10,4,5]` pulled **32.39** | `[8,4,6]` 20.95 | 2 |
| | BF16 | 23.99 | `[8,4,6]` pulled **41.89** | `[5,4,12]` 28.06 | 4 |
| | BFP8 | 26.11 | `[7,8,5]` pulled **44.08** | `[4,4,18]` 37.44 | 9 |
| | BFP4 | 26.28 | `[6,8,8]` pulled **54.63** | `[4,4,18]` 43.22 | 2 |
| | BFP2 | 26.52 | `[6,8,8]` pulled **55.45** | `[3,8,20]` 48.57 | 3 |
| `[1024,2048]@[2048,8192]` | FP32 | 15.83 | `[7,4,6]` pulled 22.78 | `[8,4,6]` 17.42 | 6 |
| | BFP4 | 21.86 | `[4,8,9]` pulled 31.61 | `[4,4,20]` 30.78 | 10 |
| `[1024,8192]@[8192,2048]` | FP32 | 16.94 | `[6,5,6]` pulled 22.48 | `[8,4,5]` 19.81 | 3 |
| | BFP4 | 26.33 | `[4,8,8]` 29.30 | (the best) | 12 |
| `[2048,8192]@[8192,2048]` | FP32 | 18.43 | `[8,4,6]` pulled 32.08 | `[6,4,8]` 20.23 | 1 |
| | BFP8 | 29.11 | `[5,8,8]` pulled 44.05 | `[3,8,16]` 38.29 | 2 |

(the other rows in the runs' output files, `target/silicon/out/`.)
- The best block is 1.02-2.09x `Auto`'s, and in 17 of 20 it pulls `A`, so D5's "a packed `B` gains little from the
  pull" held only at the default block. The winners stream `K` 4-8 tiles a chunk (`Auto`'s 2-3) in blocks of 32-50
  outputs. FP32 at 32.4 is above F4b.0's 30.3 "reads-free ceiling", which was the default block's.
- Repeated (`block_confirm`, 5 interleaved rounds, `1793290511`-`1793290605`): the winners reproduce (H1 FP32 32.60, BF16
  42.34, BFP4 54.96, BFP2 55.61), every case's rounds within 4.2% (most within 2%).

**What `Measured` times** (`tensor::block_stream_candidates`, `MEASURED_BLOCKS`): `Auto`'s block, unpulled and pulled,
then 12 listed blocks (the 10 that with `Auto`'s reach 95% of the best at the four shapes, and the two a 512-row
prefill wanted), each `kq` the longest at most its own with even chunks, those that fit; then a climb from the fastest,
one grid step in `mb`, `kq` or `nb` or the pull toggled, while a step gains 1% (at most 40 timed). A list alone reached
82-90% of the best at the 512-row hold-out; climbing from `Auto` alone, 69% (offline, on the sweeps). Only in a capture,
paused for it (`Session::paused`); a planned capture uses what its plan pass measured.

**How a candidate is timed** (`Session::time_product`). First, as the sweeps: a trace of the product alone. Through the
models that chose wrong: a replay's fixed cost (starting every unit's stream) is most of a small product's time, so
blocks that leave units out timed "faster". ViT-Tiny's products chose blocks 2-5x "faster" that ran the model 11.6%
slower, ResNet-18's 9.7% (A/B with one setting at a time, `TT_TILES=all`, `1793296056`-`1793296547`). Now: traces of
`R` and of `2R` copies of the product back to back, each replayed (2 warm, the median of 5), the difference over `R` a
product, `R` such that `R` copies run ~2 ms (at most 16). The fixed cost cancels: ResNet-18 0.997x, ViT-Tiny 0.980x
(`1793298086`-`1793298439`).

**Two rules the models set.**
- **An eager product runs `Auto`'s block.** Measured blocks in eager products made eager training 1.48-2.88x slower
  (`1793298086`-`1793298439`): their planning and enqueue, paid by an eager product every call, is what a trace pays
  once and what the timing does not count.
- **Nothing is pulled unmeasured.** A first `Reuse::Auto` pulled `A` from 4 holders wherever `B` was FP32 and nothing
  was measured (D5's evidence). Through ResNet-18 that cost 9.7% (`1793296056`-`1793296547`), so `Auto` now shares
  only what a measurement chose (`tile_op::reuse::share`).

**The session's own choice** (`block_measured`: `Measured` with `Reuse::Auto` and real times, then the choice and
`Auto`'s block timed again in 5 interleaved rounds as `Measured` times them, `1793299232`). The four shapes, three
held-out shapes the list took from (`[512,2048]@[2048,16384]`, `[2048,2048]@[2048,2048]`, `[2048,576]@[576,1536]`) and
three fresh ones (`[256,2048]@[2048,8192]`, `[4096,2048]@[2048,2048]`, SmolLM2-360M's `[1024,960]@[960,2560]`), every
format, 50 cases, each checked against exact arithmetic:
- **Never below `Auto`: 1.02-2.25x, 1.47x on average.** The least gains are at 256 rows (FP32 1.04x, BF16 1.02x), where
  `Auto`'s block is near the best already.
- **2.7-13.9 s a question, 6.7 s on average** (11-27 timed): build time, which the owner does not count; H9's "≤ 1 s"
  is missed.
- `A` is pulled in 37 of 50 choices. Unpulled: all five at 256 rows, and BFP4/BFP2 at four shapes (`[4,4,18]`,
  `[4,5,8]`, `[4,8,8]`).

| Shape | `B` | `Auto` | Measured | Choice |
|---|---|--:|--:|---|
| `[2048,2048]@[2048,16384]` (H1) | FP32 | 22.32 | **35.47** | `[10,4,5]` pulled |
| | BF16 | 26.80 | **49.49** | `[8,4,7]` pulled |
| | BFP8 | 29.00 | **48.57** | `[8,4,5]` pulled |
| | BFP4 | 29.34 | **65.45** | `[6,8,8]` pulled |
| | BFP2 | 29.45 | **66.19** | `[6,8,8]` pulled |
| `[2048,8192]@[8192,2048]` | FP32 | 21.83 | 36.88 | `[8,4,6]` pulled |
| | BFP8 | 35.43 | 56.87 | `[5,8,8]` pulled |
| `[1024,8192]@[8192,2048]` | BFP8 | 34.52 | 40.63 | `[4,12,5]` pulled |
| `[4096,2048]@[2048,2048]` | FP32 | 21.39 | 29.34 | `[9,2,8]` pulled |
| `[256,2048]@[2048,8192]` | FP32 | 17.39 | 18.03 | `[4,3,9]` |

(TFLOPS per product with a replay's fixed cost cancelled; the other 40 rows in the run's output file.) The first
version (a trace of the product alone, `1793292568`) reached 99.2% of each sweep's best on average, in 1.4 s a question.

**End to end** (ABBA, card 1, `TT_TILES=all`, A: nothing set, B: `TT_MATMUL_BLOCK=measured TT_OPERAND_REUSE=auto`, the
defaults since; `1793299689` A, `1793300429` B, `1793301304` B, `1793302179` A; each the mean of its two runs):

| Workload | A | B | B against A |
|---|--:|--:|--:|
| Burn `matmul_throughput` H1 (FP32 `B`), traced replay | 19.19 | **29.17 TFLOPS** | **1.52x** |
| `[1024,2048]@[2048,8192]` | 14.44 | 18.57 | 1.29x |
| `[2048,8192]@[8192,2048]` | 10.80 | 14.16 | 1.31x |
| 1.7B prefill, 32 / 128 / 256-token prompt (`traced_generation`) | 728 / 2,402 / 3,218 | **972 / 2,778 / 3,335 tokens/s** | 1.34x / 1.16x / 1.04x |
| 1.7B prefill, 256 tokens (`stream_ceiling`) | 181 ms | 137 ms | 1.32x |
| 1.7B decode step, 32 / 256-token prompt | 11.34 / 12.71 ms | 11.36 / 12.74 ms | 1.00x |
| ResNet-18 / ViT-Tiny traced | 12.83 / 7.96 ms | 12.70 / 7.79 ms | 1.01x / 1.02x |
| MNIST 784-128-10 / transformer training (eager) | 1.398 / 8.34 ms | 1.398 / 8.27 ms | 1.00x / 1.01x |
| 1.7B traced build (chunks 64-256, steps 64-512) | 154 s | 233 s | build time |

Bit for bit throughout (every bench validates its outputs). A prefill chunk's stream is 8-20% smaller (fewer `A` reads).
**Open: eager after a pulled capture.** In `matmul_throughput`, an eager product run again after its own shape's
measured, pulled trace takes 3-10% more host time (19.4 -> ~20.7 ms at `[1024,2048]@[2048,8192]`, flat after the first
capture, `1793303108`, five rounds in a later run); A stays at 19.3. The device spans are identical (8,536 us; profiles
`1793303230`, `1793303264`); neither setting alone shows it (`1793302993`, `1793303005`); after other shapes' captures
it goes both ways (-3% to +6%, `1793303125`); and through the session alone (a probe: plain capture, measured or pulled,
then eager) eager does not slow. Not found; the model workloads above do not show it.

## D5 decided: `A` pulled from a few holders; a packed `B`'s block is the next lever (2026-10-29, card 1)

F4b.1's schemes side by side ([plan](../completed-plans/dataflow-compiler.md), "Decide D5"), through the session
(`silicon_probe_pair_cost::pair_cost`, HiFi4, traced replay, median of 7, every product checked against exact
integer arithmetic, every run PASS). `TT_OPERAND_REUSE` is read when the session opens, so each scheme runs every `B`
format. TFLOPS:

| Shape | `B` | off | `pull:4` | `pull:2,1` | `pull:2,4` | `[6,4,12]` | `pull:4` + `[6,4,12]` |
|---|---|--:|--:|--:|--:|--:|--:|
| `[2048,2048]@[2048,16384]` | FP32 | 20.22 / 20.29 | **28.38** | 16.07 | 28.37 | - | - |
| | BF16 | 24.37 / 24.98 | **26.47** | 24.86 | 26.31 | - | - |
| | BFP8 | 26.28 / 26.34 | 26.56 | 25.62 | 26.29 | 34.51 | **44.48** |
| | BFP4 | 26.44 / 26.45 | 26.66 | 25.67 | 26.30 | 41.06 | **45.32** |
| | BFP2 | 26.48 / 26.50 | 26.67 | 25.71 | 26.35 | 43.01 | **45.75** |
| `[1024,2048]@[2048,8192]` | FP32 | 15.86 / 15.83 | **22.80** | 19.80 | 22.36 | - | - |
| | BF16 | 22.53 / 22.33 | 21.91 | 21.46 | 21.77 | - | - |
| | BFP8 | 22.60 / 22.37 | 21.89 | 21.45 | 21.72 | **23.08** | 20.42 |
| | BFP2 | 22.47 / 22.27 | 22.00 | 21.49 | 21.62 | **27.44** | 20.49 |
| `[2048,8192]@[8192,2048]` | FP32 | 18.70 / 18.79 | **24.83** | 23.42 | 24.27 | - | - |
| | BF16 | 24.40 / 24.45 | **25.02** | 23.83 | 24.35 | - | - |
| | BFP8 | 29.37 / 29.58 | **31.63** | 26.47 | 30.90 | 25.31 | 24.60 |
| | BFP2 | 32.49 / 32.56 | 31.68 | 30.58 | 31.02 | 25.49 | 24.81 |

Runs: off `1793243755`, `1793244204` (first and last); `pull:4` `1793243824`; `pull:2,1` `1793243897`; `pull:2,4`
`1793243975`; `[6,4,12]` `1793244051`; `pull:4` + `[6,4,12]` `1793244127` ("-": the block does not fit that format and
the other paths run).

- **D5, decided by measurement: `A` pulled from a few holders.** With an FP32 `B` it is 1.40x, 1.44x and 1.33x at the
  three shapes (28.38 TFLOPS at H1, 94% of the 30.3 ceiling through the session; 25.2-26.0 through Burn, `matmul_throughput`).
- `B` pulled loses everywhere a `B` holder serves more than one reader (a holder's L1 fan-out); with one reader each
  (`pull:2,4`) it is `pull:4`'s rate, less.
- A packed `B` gains little from reuse at the default block (-3% to +8%): its lever is the block, and the best block is
  shape-dependent. At H1, `[6,4,12]` and `A` pulled reach 44.5-45.8 TFLOPS (1.69-1.73x); at `[1024,2048]@[2048,8192]`
  the block helps alone (1.03-1.23x) and `A`'s pull hurts with it; at `down` the default block is best.
- Multicast: deferred, not built (the plan records the geometric bound). Larger GDDR blocks: for FP32, the default
  block already reads least; for packed, see the block finding.
- Next: the winner as F3's reuse pass with a policy for when to pull (FP32 operands at prefill shapes), and a block
  chosen by measurement among the model's best candidates, which can also choose whether to pull.

## F4b.1: a holder's credits as one run, no gain (2026-10-29, cards 0 and 1)

A holder sends a ready credit to each reader after each gather, each `op::CREDIT` waiting for its atomic's response:
14 round trips a chunk at `pull:1`, seven for a `B` holder at `pull:2,1`. `dm::CREDIT_RUN` (word 5 of a credit, as
`MCAST_RUN_ACKS` is a multicast's) let a run's credits issue back to back and count their responses once. Correct on
card 0 (`step242`, a broadcast ring's credits as one run; `step244`; `step172`/`step173` on the safe and `fast-reads` +
`encoded-guard` images: `1793242140`, `1793242327`; H1 on every tile, `1793242347`).

**`[2048,2048]@[2048,16384]` on card 1**, `TT_CREDIT_RUNS` off / on, ABBA (`1793242358`-`1793242444`):

| `TT_OPERAND_REUSE` | Off | On |
|---|--:|--:|
| pull:1 | 25.07, 25.16 | 25.36, 25.05 |
| pull:4 | 26.01 | 25.64 |
| pull:2,1 | 15.20, 15.31 | 14.98, 14.85 |

No gain (the kill was under 1%): the round trips do not bind, so a `B` holder's cost at seven readers is its L1
serving seven copies of a 72 KiB strip a chunk. The flag was retired: firmware, entry, pass and gate case.

## F4b.1: larger GDDR blocks; the planner's block, not reads, binds a packed `B` (2026-10-29, card 1)

The third of D5's options ([plan](../completed-plans/dataflow-compiler.md) F4b.1): each operand re-read from GDDR fewer times
by a larger block, no code. `TT_MATMUL_BLOCK=mb,kq,nb` at H1's shape `[2048,2048]@[2048,16384]` (64 x 64 x 512 tiles).

**FP32 `B` through Burn** (`matmul_throughput`, `1793237539`-`1793237622`): the planner's `[8,2,9]` (19.10 TFLOPS, 2,062
MB) is the largest block that fits. Every larger one tried (`[16,2,9]`, `[8,2,18]`, `[16,2,16]`, `[16,1,16]`,
`[32,1,8]`, `[8,1,32]`, `[16,4,8]`, `[32,2,8]`, `[16,1,24]`) is refused by name ("no such blocked product ... fits")
and runs the unblocked paths (5.5 TFLOPS, 10,769 MB). A block keeps its `mb x nb` FP32 outputs twice over, so
`mb x nb <= 72` here, and over that bound the reads `16.8 MB x 512/nb + 134 MB x 64/mb` are least at `mb ≈ 8.5`: the
planner's block already reads least. **The prediction held for FP32 `B`**: no block that fits beats it on reads.

**Every format, through the session** (`silicon_probe_pair_cost::pair_cost`, HiFi4, traced, median of 7; every product
checked against exact integer arithmetic, every run PASS). TFLOPS by block; blank where the block does not fit that
format:

| Block | FP32 | BF16 | BFP8 | BFP4 | BFP2 | Run |
|---|--:|--:|--:|--:|--:|---|
| auto (`[8,2,9]`) | 20.13 | 24.69 | 26.32 | 26.47 | 26.46 | `1793238206` |
| `[6,2,12]` | 18.75 | 27.62 | 28.82 | 29.18 | 29.29 | `1793238299` |
| `[5,2,14]` | 17.78 | 26.09 | 27.44 | 27.98 | 28.12 | `1793238942` |
| `[4,2,18]` | | **27.96** | 29.36 | 29.88 | 30.11 | `1793238847` |
| `[3,2,24]` | | 22.51 | 26.83 | 27.28 | 27.37 | `1793238895` |
| `[6,4,8]` | 21.02 | 26.61 | 28.97 | 31.23 | 32.95 | `1793239513` |
| `[8,4,6]` | **21.09** | 24.75 | 26.68 | 27.76 | 28.44 | `1793239557` |
| `[4,4,12]` | | 26.66 | 31.57 | 38.99 | 41.55 | `1793239600` |
| `[6,4,10]` | | 27.72 | 30.89 | 36.76 | 39.20 | `1793239646` |
| `[8,4,8]` | | | 28.46 | 30.23 | 31.25 | `1793239691` |
| `[6,4,12]` | | | **34.44** | **41.06** | **43.11** | `1793238988` |
| `[4,8,8]` | | 23.99 | 29.58 | 32.07 | 33.49 | `1793239737` |

- **A packed `B` is bound by the planner's block, not by reads:** `[6,4,12]` runs BFP8 / BFP4 / BFP2 at 34.4 / 41.1 / 43.1
  TFLOPS against the default's 26.3-26.5 (1.31-1.63x), above F4b.0's "reads-free ceiling" of 28.0, which was measured at
  the default block. BF16 gains 1.13x (`[4,2,18]`), FP32 1.05x (`[8,4,6]`).
- **Why the planner misses it:** `tensor::block_stream_model` charges every tile of both operands FP32's 4 KiB. With an
  FP32 `A` and a packed `B`, the reads are mostly `A`'s, re-read `nt/nb` times, so a wider `nb` and longer chunks (fewer
  chunks, each reloading the outputs once) win; the model sees `B`'s bytes as `A`'s and keeps `[8,2,9]`.
- F4b.0's packed "ceiling" was the default block's, not the kernel's.

**The planner re-weighed, refuted (2026-10-29, card 1, reverted).** Two models were built and measured against the
default at four shapes (`pair_cost`, HiFi4; before `1793238206`, `1793240330`):

| `B` | Shape | Default | Slots (pair 0.2) | Slots, pair 0.15 |
|---|---|--:|--:|--:|
| FP32 | `[2048,2048]@[2048,16384]` | 20.13 | 20.24 | **15.69** |
| FP32 | `[1024,2048]@[2048,8192]` | 15.86 | 15.86 | **13.97** |
| FP32 | `[1024,8192]@[8192,2048]` | 16.84 | 16.71 | 18.81 |
| BF16 | `[2048,2048]@[2048,16384]` | 24.69 | 25.08 | 27.60 |
| BF16 | `[1024,2048]@[2048,8192]` | 22.47 | **19.36** | **20.07** |
| BFP8 | `[2048,2048]@[2048,16384]` | 26.32 | 34.65 | 34.54 |
| BFP8 | `[1024,2048]@[2048,8192]` | 22.56 | 25.19 | **20.72** |
| BFP8 | `[1024,8192]@[8192,2048]` | 28.88 | **24.96** | 27.06 |
| BFP2 | `[1024,8192]@[8192,2048]` | 26.95 | **23.92** | 26.57 |
| BFP2 | `[2048,8192]@[8192,2048]` | 32.51 | 41.50 | 42.01 |

(`1793240867`, `1793241117`; every product exact.) Weighing each operand's bytes by its slot fits H1's 60 points
eleven times closer, and with the pair at 0.15 the fit picks H1's best block for every packed format, but off H1's
shape each model loses up to 14% (slots) or 22% (pair 0.15, on FP32) somewhere. Neither is kept: the analytical model
cannot rank these blocks across shapes by its constants. The gains are real (fixed blocks, bit for bit); what takes them
is a block chosen by measurement: the model's few best candidates timed on the card the first time a shape is planned,
the winner cached, which costs build time, not step time.

## F4b.1: `B` pulled too, the reads clause met and the rate lost (2026-10-29, cards 0 and 1)

The second scheme of D5 ([plan](../completed-plans/dataflow-compiler.md) F4b.1): `A`'s pull, and `B` shared along the
other axis. The row groups are one size (the units past them run nothing), so member `m` of every group takes the
same column blocks in the same rounds; the members `m` are a column group, and its first members hold `B`'s strips
(`distribute::Shared::b_holder_of`). A gather that copies `B` is marked `record::GATHER_B_RESIDENT` (bit 2, the retired
packed BF16 reclaimed; one that copies both reads nothing), and the pass runs once an operand in credit words 3-5
(`tt_isa::dm::CREDIT_WORDS` 4 -> 8). `TT_OPERAND_REUSE=pull:<h>,<hb>`, off by default.

**Prediction (written before the build):** `pull:2,1` reads about 270 MB, inside H1's ≤ 302, at ≥ 25.98 TFLOPS, predicted
27-28. **Kill:** reads drop and TFLOPS fall below 25.98.

**Correct (card 0):** `step244_operand_reuse` 10 of 10 (`1793236301`): both operands shared, ragged, an idle remainder
with two holders of `B` a column group, a traced replay with every credit word back at zero, and a misrouted copy of
`B` alone changes the product. H1's product on every tile with `pull:2,1` is the unshared one bit for bit, 25,312
copies, no stall (`1793236763`). The pass's model test interleaves the units at random over both axes, and drops a
holder of `B`'s waits as its negative control.

**`[2048,2048]@[2048,16384]` on card 1** (`matmul_throughput`, traced replay, median of 7, each replay bit for bit the
eager product):

| `TT_OPERAND_REUSE` | Readers a `B` holder | TFLOPS | GDDR read (`A` / `B`) | Run |
|---|--:|--:|--:|---|
| off | - | 18.96 / 19.15 | 2,061.8 MB (971.2 / 1,090.5) | `1793236778`, `1793236844` |
| pull:4 | - | 25.19 | 1,346.1 MB (255.6 / 1,090.5) | `1793236786` |
| pull:1,1 | 7 | 13.97 | **204.5 MB** (68.2 / 136.3) | `1793236796` |
| pull:2,1 | 7 | 15.18 | **272.6 MB** (136.3 / 136.3) | `1793236805` |
| pull:4,1 | 7 | 14.48 | 391.9 MB (255.6 / 136.3) | `1793236815` |
| pull:2,2 | 3 | 22.19 | 408.9 MB (136.3 / 272.6) | `1793236825` |
| pull:4,2 | 3 | 23.69 | 528.2 MB (255.6 / 272.6) | `1793236834` |
| pull:4,4 | 1 | 25.25 | 800.8 MB (255.6 / 545.3) | `1793237433` |
| pull:2,4 | 1 | 25.73 | 681.6 MB (136.3 / 545.3) | `1793237442` |

- **The kill criterion fires for `B` pulled:** reads fall to 205-273 MB, inside H1's reads clause for the first time,
  and TFLOPS fall to 14-15. The prediction is refuted for this scheme.
- **The cost is a holder's fan-out:** with seven readers a `B` holder the product runs at 55-60% of `A` alone, with three
  at 88-94%, with one at 100-102%. A `B` strip (`[2, 9]` tiles, 72 KiB FP32) is copied from one holder's L1 seven times a
  chunk, and each copy is credited both ways, one NoC round trip a credit (the holder sends seven a chunk). Which of the
  two binds is what the credit runs (F4b.1, holders' credits without a round trip each) and multicast (one sender to a
  column rectangle) separate.
- `pull:4` itself reads 25.19 here against 25.98 on 2026-10-28 (`1793228872`); `off` is within its drift (18.96-19.15
  against 19.06-19.18).

## F4b.1: `A` pulled from a few holders, the first measured scheme of D5 (2026-10-28, cards 0 and 1)

The first of D5's schemes, prototyped inside the product, not in a synthetic probe (owner, 2026-10-28; F4b.0 showed
skipping `A`'s reads alone recovers 92-99% of the ceiling, and `GATHER_A_RESIDENT` already skips `A`). A shared deal
(`tile_op::distribute::Shared`) keeps the units that read the same strip of `A` in a group, each sub-group's first
member a holder. A pass over the lowered `GATHER` records (`tile_op::reuse::pull`) makes each reader wait for its
holder's credit, copy the strip from the holder's L1 (`op::READ_L1`, into the same slots), credit the holder free and
read only `B`; the credits count in the tile's fixed op-level credit words (`tt_isa::dm::CREDITS`), which each unit
returns to zero. `TT_OPERAND_REUSE=pull:<holders>`, off by default.

**`[2048,2048]@[2048,16384]` on card 1** (`matmul_throughput`, traced replay, median of 7; each replay bit for bit the
eager product, which equals exact integer arithmetic on a grid):

| `TT_OPERAND_REUSE` | TFLOPS | GDDR read (`A` / `B`) | Run |
|---|--:|--:|---|
| off | 19.18 / 19.06 | 2,061.8 MB (971.2 / 1,090.5) | `1793228844`, `1793228890` |
| pull:1 | 25.27 | 1,158.7 MB (68.2 / 1,090.5) | `1793228853` |
| pull:2 | 25.88 | 1,226.8 MB (136.3 / 1,090.5) | `1793228862` |
| pull:4 | **25.98** | 1,346.1 MB (255.6 / 1,090.5) | `1793228872` |
| pull:8 | 25.46 | 1,601.7 MB (511.2 / 1,090.5) | `1793228881` |

- **1.36x, 86% of the 30.3 ceiling.** H1's restated TFLOPS clause (≥ 25.8) holds at 2-4 holders a group of 15.
- **The reads clause (≤ 302 MB) does not yet:** only `A` is shared; `B` is still read 8 times (1,091 MB). Sharing `B`
  along the other axis needs a `GATHER` that skips `B`, which does not exist (a firmware flag).
- One holder serves 14 readers' copies and sends 14 credits a chunk, each a NoC round trip on its B; two to four
  holders spread that, eight read `A` too often again.

**What it took on silicon (card 0, gate `step244_operand_reuse`, `1793226376`; every-tile probe).** Small products
passed at once. H1's product on every tile stalled (a list timed out after 225 s): every reader waited on its holder's
next credit, and every holder had finished what it had been queued. The session cuts each unit's lists by entry count,
and a holder's chunk carries a credit for each reader, so its segments held fewer chunks than its readers'. The
readers ran ahead into segments that waited on a holder segment the host had yet to queue, while the host waited on
those readers. The session now cuts an op whose units credit each other at the same chunks on every unit, a hole as a
placeholder (`session::linked_groups`), and the deal keeps a reader's `t`-th block of a row in the same round as its
holder's. Then H1's product on every tile is the unshared one bit for bit (13,568 copies).

## F4b.0: what operand reuse can buy, the reads-free ceiling at prefill shapes (2026-10-28, card 1)

Stage F4b of [dataflow-compiler.md](../completed-plans/dataflow-compiler.md) opens with its baseline at `f60b228`. H1's prediction
(`[2048,2048]@[2048,16384]` from 18.2 to ≥ 35 TFLOPS) used a card-0 number from before P4, and the only reads-free
ceiling measured was at 1,024 rows. The owner chose to measure that ceiling at H1's own shape first, and to restate the
prediction against it before anything is built.

**Baseline, through Burn** (`matmul_throughput`, `TT_MATMUL_SHAPES`, F32 `B`, TF32/HiFi4, every tile, traced replay,
median of 7; `1793224018` and `1793224268`):

| Product | TFLOPS | Units | GDDR read (`A` / `B`) | Read rate |
|---|--:|--:|--:|--:|
| `[2048,2048]@[2048,16384]` | **19.36 / 19.17** | 120 | 2,061.8 MB (971.2 / 1,090.5) | 290 GB/s |
| `[2048,8192]@[8192,2048]` | 10.90 / 11.01 | 80 | 1,226.8 MB (545.3 / 681.6) | 195 GB/s |
| `[1024,2048]@[2048,8192]` | 14.15 / 14.13 | 116 | 519.7 MB (247.1 / 272.6) | 214 GB/s |

H1's shape reads 2,062 MB for 151 MB of operands (16.8 `A`, 134.2 `B`): `A` about 58 times and `B` about 8 times, the
`[8,2,9]` block's `nt/nb` and `mt/mb`.

**Today against the reads-free ceiling, by `B`'s format** (`silicon_probe_pair_cost::pair_cost` and `::without_gathers`,
`TT_PAIR_SHAPES`, the session's own `matmul_dram`, HiFi4, the default pair order; `1793224072`). The ceiling is the same
product with every gather left out (`tensor::probe_skip_block_gathers`), so it is what the kernel runs at when reads
cost nothing:

| Product | `B` | Today | `A` reads skipped | Ceiling | Headroom |
|---|---|--:|--:|--:|--:|
| `[2048,2048]@[2048,16384]` | FP32 | 20.10 | 29.22 | **30.32** | 1.51x |
| | BF16 | 24.72 | 27.41 | 27.98 | 1.13x |
| | BFP8 | 26.30 | 27.74 | 27.99 | 1.06x |
| | BFP4 | 26.44 | 27.83 | 27.97 | 1.06x |
| `[2048,8192]@[8192,2048]` | FP32 | 18.54 | 25.42 | 25.65 | 1.38x |
| | BF16 | 24.38 | 25.53 | 25.73 | 1.06x |
| | BFP8 | 29.47 | 32.51 | 32.91 | 1.12x |
| `[1024,2048]@[2048,8192]` | FP32 | 15.78 | 23.02 | 23.15 | 1.47x |
| | BF16 | 22.38 | 22.17 | 22.29 | 1.00x |

What it says:
- **35 TFLOPS is above the ceiling.** With every read free, H1's shape runs at 30.3 TFLOPS with an FP32 `B` and 28.0
  with a packed one. Operand reuse cannot reach 35 at this shape. Lifting the kernel's own ceiling is F5 (`Dst`
  subblocks, H2).
- **Reuse pays for FP32 operands, not for packed weights.** An FP32 `B` has 1.38-1.51x to gain. A BF16 or BFP `B`
  already runs at 88-100% of its ceiling, so at most 1.13x is left: `B`'s fewer bytes already cut the reads that bind.
  The FP32 x FP32 products are the activations' (attention's `Q K^T` and `P V` at long prompts) and training's.
- **`A`'s reads are most of the gap.** Skipping only `A`'s gathers recovers 92-99% of the ceiling. `A` is the operand a
  block row re-reads once a column block (`nt/nb` times).
- LoFi equals HiFi4 within 3% everywhere, as P4 found.

**Found, not followed here: the `down` shape loses 1.7x through Burn.** `[2048,8192]@[8192,2048]` runs at 10.9-11.0
TFLOPS through `matmul_throughput` (80 units), against 18.54 through the session's `matmul_dram` in the probe (FP32
`B`, the same session defaults). The budget burn-tt passes (400,000) is only a per-role timeout. H1's shape agrees
between the two paths (19.2-19.4 against 20.1), so H1 is measured on it. Open: which choice the Burn path makes
differently there.

**H1 restated** in the design reference §13, before any build:
- `[2048,2048]@[2048,16384]` with an FP32 `B` from 19.2-19.4 to **≥ 25.8 TFLOPS** (85% of the 30.3 ceiling) through
  `matmul_throughput`, its GDDR reads from 2,062 MB to **≤ 302 MB** (twice the operands);
- packed `B` (BF16, BFP8) at **≥ 95%** of the 28.0 ceiling (≥ 26.6; from 24.7 and 26.3) in `pair_cost`;
- kill unchanged: reads drop and TFLOPS do not.

## F3: the tile-generic op, pointwise and reduction ported, before and after (2026-10-28, cards 0 and 1)

Stage F3 of [dataflow-compiler.md](../completed-plans/dataflow-compiler.md). The pointwise SFPU family (`tile_op::eltwise`,
`33d3562`) and the reduction (`tile_op::reduce`, `0bfb79e`) are built through `TileOp`, and their old builders are
deleted. Both reproduce their job goldens word for word (`tile_op::golden`, `050cbbd`), so their device work is
unchanged by construction; what the port can change is the host's time to build the jobs.

**The matmul (F3.6-F3.8, `c6fd79b`).** Every `matmul_dram` and batched lowering is on `TileOp`, word for word against
the job goldens, so the product's device work is unchanged by construction. The owner dropped the 3% host-time cutoff
(2026-10-28): the check is eager step time. `bench_training` on card 1 (`1793218316`) gives 1.398 / 2.892 / 8.260
ms/step (MNIST 784-128-10, MNIST default, transformer), against Stage 0's 1.398 / 2.882 / 8.290 (`1793150926`) and
1.387 / 2.882 / 8.210 the run before (`1793128372`). That is within drift.

**Allocation and channels as passes, the H6 audit (F3.9, `d280c46`), and B1.** A body now declares its L1 and
`tile_op::allocate` places it, each op's channels pass `channel::Graph::check`, and a partial's reload has one form.
Every job is word for word but the reduction's chunked fallback (its reload moved after its reads, `2f9bc5d`).
B1 is `bench_training` on card 1, ABBA against F3.8's tree (`a984fa2`, a worktree), release, nothing else on the host:

| tree | runs | MNIST 784-128-10 | MNIST default | transformer |
|---|---|--:|--:|--:|
| `d280c46` | `1793222702`, `1793222744`, `1793223083` | 1.398 | 2.903 / 2.892 / 2.892 | 8.300 / 8.300 / 8.270 |
| `a984fa2` | `1793223007`, `1793223049` | 1.398 | 2.892 / 2.892 | 8.290 / 8.270 |

The two trees' runs overlap: within drift. `--smoke` on card 0 passed 1,241 of 1,241 (`1793221000`).

**Method.**
- B0 is a worktree at `050cbbd` (the goldens, before any port), the after side `0bfb79e`.
- Both ran back to back on card 1 (release, safe image) with nothing else on the host. A first B0 taken while the
  host compiled and ran ttsim gates read the 135M decode ~1% slow; it is not used.
- `cargo xtask bench-diff` judges a pair by the benches' own p10..p90. That spread is within one run: between runs
  the same tree moves more (below), so the claims rest on ABBA runs.

**Card 0:** the pointwise and reduction gates, 65 of 65
(`step19/29/31/45/46/55/67/69/121/145/192/200/206/207/231`).

**Host time per op** (`host_time_per_op`: 50 ops queued, `REPS` batches; `build` is the call less its enqueue).
- B0 (`1793206546`) against `0bfb79e` (`1793208008`): every pointwise and reduction `build` row was 20-50% slower:
  - an add on 8 tiles 4.39 -> 5.91 us;
  - a sum over columns on 8 tiles 2.17 -> 3.20 us;
  - up to 3.9% of the call (an add of 64x784 on 8 tiles 40.08 -> 41.64 us).
  The matmul rows, untouched, did not move.
- Cause: per run, the lowering allocated each operand's records and the result's writes, and the microkernel a vector
  of slots.
- `8011dc7` writes the records into the job's lists and makes the slots a fixed array. ABBA on card 1 (B0
  `1793209525`/`1793209540`, after `1793209530`/`1793209535`):

  | op (8 tiles) | B0 call | after call | B0 build | after build |
  |---|--:|--:|--:|--:|
  | add 64x784 | 39.93 | 40.27 | 4.43 | 4.65 |
  | add 512x512 | 48.70 | 48.65 | 4.46 | 4.60 |
  | `exp` 512x512 | 50.54 | 50.54 | 5.75 | 6.24 |
  | add a row 512x512 | 50.77 | 50.89 | 5.87 | 5.86 |
  | sum over columns 512x512 | 38.09 | 38.38 | 2.19 | 2.51 |
  | matmul 256^3 (not ported) | 81.51 | 81.33 | 14.88 | 14.53 |

  Every call is within 1.8% of B0 (the worst a sum over columns on 32 tiles, 73.4 -> 74.8 us), most within 0.5%; the
  build stage is 0.1-0.5 us an op over B0. B0 against itself moved up to 1.3% (call) and 5% (build). H6's 3% host
  bound holds.

**Device time, models and training** (B0 `1793206546`, `1793206621`, `1793206987`, `1793207799`; after `1793208008`,
`1793208083`, `1793208451`, `1793209262`).
- MNIST 1.398 / 2.882 / 8.290 -> 1.398 / 2.892 / 8.260 ms a step.
- ResNet-18 and ViT-Tiny traced: equal to 0.01%.
- The SFPU sweep (host-timed): 0-4% slower on some rows, the build above.
- Traced decode read 0.6-1.0% slower in that one pair, but its traces are word for word B0's. The decode ABBA on card 1
  settles it (B0 `1793209832`/`1793210741`, HEAD `db3081e` `1793210135`/`1793210439`, `TT_TILES=all`):

  | | B0 | after | B0 again |
  |---|--:|--:|--:|
  | 135M decode step, 32-token prompt | 6.995 | 6.956 / 7.006 | 7.011 |
  | 128-token prompt | 7.448 | 7.518 / 7.568 | 7.559 |
  | 256-token prompt | 8.206 | 8.190 / 8.216 | 8.172 |
  | 1.7B decode step (stream ceiling, off), 32 / 256 tokens | 11.354 / 12.744 | 11.337-11.346 / 12.673-12.739 | 11.310 / 12.697 |
  | 135M trace build, s | 56.67 | 56.61 / 56.76 | 56.51 |

  After against B0 is 0.997-1.005 on every row, inside B0's own 0.4-1.5% between runs.
- The untouched matmul's replay moved -14% to +2% between the two single runs (`[1024,2048]@[2048,2048]` 7.99 -> 6.89
  TFLOPS): one run a side does not resolve a few percent on the card.

**Found on the way:** `matmul_pipeline_sweep` failed on every tree, B0 included. With NC writing beside B, a matmul's
profile can come out unbalanced. The sweep now falls back to host time there, as the SFPU sweep does (`db3081e`).

## A cross-core credit against the barrier (H8) (2026-10-28, card 1)

F2 of [dataflow-compiler.md](../completed-plans/dataflow-compiler.md): what a channel's credit (`op::CREDIT`, a NoC atomic
increment after the mover's own requests have completed, and `op::WAIT_CREDIT`, a fenced local poll) costs against the
op barrier, on the same two units. `cargo xtask bench --device 1 --filter silicon_bench_channel_credit`, run
`1793200301` at `22bf51f` plus the bench (`2f29d9f`), release, AICLK 1,350 MHz, one warm-up and nine samples.

How it is timed: both tiles' lists open with a wait on a start word. Every list is queued before the host releases
both, so a sample runs from the release to the host seeing both done, over 100 iterations; the release and the final
poll are counted in it (an upper bound). A first version queued 2,000 iterations, more than a mover's 512-entry ring
holds. With the movers held at the start word, `enqueue` waited for room that could not come, and it timed out
(`1793200236`).

| measure (card 1) | median | p10 | p90 |
|---|--:|--:|--:|
| credited handoff, 64 B page, depth-1 ring, NC to B and back (half a round trip) | **1.808 us** | 1.804 | 1.821 |
| a 4 KiB page through a depth-2 ring, the consumer's B copying it out word by word | 9.394 us | 9.385 | 9.397 |
| barrier, two units, polling the coordinator's counter | 2.659 us | 2.658 | 2.659 |
| barrier, two units, the coordinator's release (a session's default) | 2.588 us | 2.586 | 2.589 |

- **H8:** a credit costs 0.70x a barrier. The prediction (<= 1.5 us) is missed by 0.3 us; the claim (cheaper than a
  barrier) holds, and the kill (as dear as a barrier or more) is not met.
- **The stream** is bound by the consumer's copy (1,024 words on B), not by its credits. It says nothing yet about what
  a page costs when the consumer is T0 reading the slot in place, which is what an op's channel will do.
- **For D6:** at ~1.8 us a handoff, a credit per tile would cost several K-tile pairs' math (0.14-0.23 us each), so
  credits stay per page of many tiles, or per batch, until H4 measures the overlap they buy.

## Why card-wide reads plateau at 469, and what it means for decode (2026-10-28, card 0)

The scoreboard's "GDDR6 reads, card, 120 tiles: 469 GB/s" against a 512 GB/s card our movers reach (511.2 one reader a
channel). All runs `fast-reads`, card 0. `gddr_aggregate_affinity` with `AGG_TRACE=full` (new: every read entry stamped,
which costs <2% at 64 KiB entries) now also reports the card's rate while every tile reads (last barrier release to first
list end) and in tenths of the run, by the read entries' ends (issue, not landing: at cap 8 the first tenth's ~600 GB/s
is each tile's first eight requests going out at once; at cap 1 issue follows landing).

| 120 tiles, 64 KiB entries | overall | while every tile reads | tenths 2-9 | last tenth |
|---|--:|--:|--:|--:|
| every tile through all 8 channels (the 469 row), cap 8 (`1793146618`) | 466 | 510 (the start's burst) | 436-479 | 419 |
| the same, cap 1 / 2 / 3 (`1793146392`, `1793146467`, `1793146542`) | 475 / 469 / 473 | 490 / 487 / 487 | 480-493 / 448-489 / 462-489 | 397 / 435 / 452 |
| each tile on its own half's 4 channels (`Column`), cap 2 (`1793146693`) | **495** | 503 | **499-509** | 439 |
| each tile on its nearest channel (`Nearest`), cap 2 | 381 | 483 | | 62-64 (uneven groups) |

The in-flight knee (`gddr_readers_by_channel`, `1793144632`): with 16 KiB entries, 8 readers a channel give 500 / 506 /
506 / 495 / 486 / 467 / 452 GB/s at caps 1 / 2 / 3 / 4 / 6 / 8 / 16 (8-128 requests a channel); 4 a channel 509 at 32 a
channel and 487 at 64; 2 a channel 510 at any cap. Today's decode deal at 2,112-byte entries: 64 units 317 / **500** /
477 / 483 / 487 / 489 / 481, 120 units **499** / 478 / 471 / 481 / 494 / 495 / 491.

- **Three losses make the 469:** ~30 GB/s of steady state to too many requests in flight a channel (past ~32 the rate
  falls, by count not bytes); ~15 to crossing the chip (a tile reading its own half's channels holds ~505, 99% of the
  peak); and an unfair finish (equal shares end between ~310 and ~1,000 us, the last tenth at ~400-450).
- **The card-wide read is not the decode step's limit.** Re-swept on the `fast-reads` 1.7B decode (`traced_generation_
  stream_ceiling`, `TT_TILES=all`), the step at 32 / 256 tokens:

| caps | ms | run |
|---|--:|---|
| defaults (B 8, BF16 stream 3, prefetch 2), twice | **11.06 / 12.39**, **11.05 / 12.42** | `1793147275`, `1793148842` |
| B's own (`TT_IN_FLIGHT_CAP`) 2 / 3 / 4 | 11.51 / 12.94, 11.26 / 12.62, 11.18 / 12.56 | `1793147476`, `1793147673`, `1793147868` |
| BF16 stream (`TT_STREAM_CAP_BF16`) 2 / 4 | 11.21 / 12.59, 11.14 / 12.52 | `1793148062`, `1793148258` |
| prefetch (`TT_PREFETCH_CAP`) 1 / 3 | 11.21 / 12.46, 11.05 / 12.38 | `1793148452`, `1793148647` |

  Every lower cap is slower, the more so the lower: a decode unit is bound by how soon its own reads come back (F27),
  so fewer in flight starves it before it relieves a channel. The defaults stay. With the reads at 2 KiB, reading the
  channels beside a unit buys nothing either (F27: 8 readers a channel at cap 3, 475 GB/s, against the deal's 477).
- **`fast-reads` decode:** 11.05-11.06 / 12.39-12.42 ms against the safe image's 11.38 / 12.55 (`1793138473`, the day
  before): 0.3 / 0.15 ms of a step.

## The GDDR write benches run again (2026-10-28, card 0)

`gddr_aggregate_nocs` and `gddr_aggregate` with `BENCH_MOVER=nc` had refused every list since the B/NC split (`3c7756b`):
`agg_list` starts each with a `BARRIER`, which only B runs, so NC's lists failed with `DIRECTION` before submission. They
now run NC's writes inside B's transfer packets (`op::PAIR`, as `copy_pipeline` does), behind B's barrier
(`agg_write_lists`, `write_packet`); a wait-only barrier after the packet ends B's last list once NC's last write has
landed, so the timing stays B's alone (NC untraced: concurrent B and NC stamps can be invalid). Card writes on NoC #1, 64
KiB entries, cap 8, GB/s:

| tiles | 4 | 16 | 64 | 120 |
|---|--:|--:|--:|--:|
| before the split (port option C, change log) | 299 | 421 | 382 | 378 |
| now (`1793149115`, `1793149203`; `1793149510` safe + `fast-reads` merged) | 235 | 403-408 | 396-397 | 385-388 |

From 16 tiles up the same within noise; at 4 tiles the packet's credit handoff and NC's start are a large share of a
~67 us run. One channel: 63.3-63.9 GB/s (99.8%) at every NoC setting.

## One matmul for every format pair, and BFP weights through the model (2026-10-28, cards 0 and 1)

F1 of [dataflow-compiler.md](../completed-plans/dataflow-compiler.md), closed: one matmul builder whose operand formats are edge
data (F1d), BFP weights routed from burn-tt (F1c), and whole tiles for packed formats (H7). Every gate ran on card 0. The
benches ran on card 1, the same set before (`aa04c20`) and after (`28ed325`; the BFP decode rows at `7daa887`), release,
validated output, warmups, medians.

| benchmark (card 1) | before | after | change |
|---|--:|--:|--:|
| 1.7B decode step, BF16 weights, 32 / 128 / 256 tokens | 11.36 / 11.78 / 12.56 ms | 11.25 / 11.89 / 12.64 | -1.0 / +0.9 / +0.6% |
| 1.7B first token, BF16, 32 / 128 / 256 | 43.31 / 52.59 / 79.04 ms | 43.63 / 52.94 / 79.26 | +0.3-0.7% |
| 1.7B decode step, BFP8 / BFP4 / BFP2 weights, 32 tokens | (widened at every call) | 10.53 / **10.31** / 10.31 ms | BFP4 1.09x BF16 |
| the same at 128 / 256 tokens, BFP4 | | 10.86 / 11.46 ms | 1.09 / 1.10x BF16 |
| 1.7B first token, BFP4, 32 / 128 / 256 | | 43.03 / 51.47 / 74.24 ms | 1.01 / 1.03 / 1.07x BF16 |
| 1.7B prefill, 1,000 / 7,992 tokens (chunks of 512) | 284.0 / 5,987 ms | 284.6 / 5,994 | +0.2 / +0.1% |
| decode step after them | 22.74 / 46.64 ms | 22.87 / 46.72 | +0.6 / +0.2% |
| 135M decode step, 32 / 128 / 256 | 6.93 / 7.49 / 8.06 ms | 6.94 / 7.52 / 8.22 | +0.1 / +0.4 / +2.0% |
| ResNet-18 / ViT-Tiny traced forward | 12.61 / 7.83 ms | 12.85 / 7.90 | +1.9 / +0.9% |
| MNIST 784-128-10 / 784-512-256-10 / transformer, ms a step | 1.398 / 2.924 / 9.25 | 1.398 / 2.882 / 8.09 | 0 / -1.5 / -12.5% |
| `matmul_throughput` `[1024,2048]@[2048,8192]` | 14.09 TFLOPS | 14.00 | -0.6% |
| pair cost HiFi4 `[1024,2048]@[2048,8192]`, BFP8 / BFP4 / BFP2 | 14.87 / 14.88 / 14.85 | 22.48 / 22.44 / 22.40 | **1.51x** |
| pair cost HiFi4 `[1024,8192]@[8192,2048]`, BFP8 / BFP4 / BFP2 | 11.69 / 11.70 / 11.72 | 29.09 / 26.63 / 27.03 | **2.3-2.5x** |
| pair cost HiFi4, BF16 / FP32 weights | 22.64 / 15.97 | 22.48 / 15.98 | within 0.7% |
| `step163` accurate matmul 1024^3 (explicit Lo, a named contract) | 193.9 ms | 189.2 | -2.4% |

Runs: before `1793159503` (1.7B), `1793160907` (135M), `1793161123` (prefill), `1793162109` (products, MNIST, `step163`),
`1793162369` (ResNet/ViT); after `1793165085`, `1793166504`, `1793166718`, `1793167801`, `1793167744`; BFP8 / BFP4 / BFP2
decode `1793175245` / `1793175898` / `1793176550`; BFP4 with derived fidelity `1793177229`. burn-flex's 1.7B decode
step was 296-329 ms in both sets.

- **The default path did not move.** BF16 decode, prefill, the 135M, the image models and the products are within
  run-to-run noise. The transformer's 12.5% and the small `step163` fast-mode products are noise, not the change:
  `step163` and `matmul_throughput` re-run back to back on card 0, before and after alternating
  (`1793170354`/`1793170517`, `1793170526`/`1793170535`), agree within ~4%, and `[1024,2048]@[2048,2048]` swings ±25%
  in both trees.
- **H7 holds** ([dataflow-compiler.md](dataflow-compiler.md) §13): BFP weights at HiFi4 now run at BF16's rate or above
  at prefill shapes, bit for bit.
- **F1's decode prediction is refuted**: BFP4 weights make a 1.7B decode step 1.09x faster than BF16, not ≥1.5x. A
  `--profile` run of each (`1793170516` BF16, `1793172384` BFP4; card 1) shows why. The products' card time falls
  7.64 -> 6.45 ms with a quarter of BF16's weight bytes, but they read only 145 GB/s, and on each product's slowest
  unit the math role spends 5.7 of 6.3 ms pushing into a full FIFO: a one-row product is bound by its unpacks and math
  over 32-row tiles, not by its bytes. Running fewer fidelity phases (`TT_DERIVED_FIDELITY=1`, HiFi3 for TF32 beside
  BFP4) changes nothing (10.30 / 10.81 / 11.44 ms), so the phases are not that bound either.
- **Found on the way:** a tied head stored BFP stayed a transposed view, which burn-tt's packed product refuses, so every
  step widened the 49,152 x 2,048 head to F32 (`with_storage` in the trace). The step took 37-39 ms with the card's own
  span at 9.65 ms. Fixed in `7daa887` (a packed transposed view is made plain first, as BF16's was); `step240` gained the
  checkpoint's path, which failed before the fix.

## Card-1 baselines for the dataflow compiler, and exact fidelity (2026-10-28, card 1)

Stage 0 of [dataflow-compiler.md](../completed-plans/dataflow-compiler.md): the numbers its stages are held to, on card 1 (the
owner's card for this work), release, at `4f545b2`-`b9ba4c2` (format plumbing that changes no product's bits, gated
bit-for-bit on ttsim and card 1 before the runs it shares).

- **Products at prefill shapes** (`matmul_throughput`, every tile, TF32/HiFi4, `1793149570`): `[256,2048]@[2048,2048]`
  4.65 TFLOPS, `@[2048,8192]` 10.84, `[1024,2048]@[2048,2048]` 8.45, `@[2048,8192]` **14.64** (card 1's 14.88 of
  `1793039140`), GDDR reads 175-250 GB/s.
- **ResNet-18 / ViT-Tiny traced** (`silicon_bench_models`, host timing through readback, `1793149570`): **38.45 / 26.77
  ms**, the same as `1793119700`'s 38.52 / 26.88 on that measure (burn-flex 154.9 / 106.0). The scoreboard's "traced
  12.90 / 7.89" for that run is a different measure from the bench's host time; which one is to be pinned before a stage
  quotes either.
- **SmolLM2 decode, traced, at the scoreboard's conditions** (`TT_TILES=all`, default spread): 135M **6.92 / 7.46 /
  8.13 ms** at 32 / 128 / 256 tokens (`1793150978`; card 0's 6.92 / 7.47 / 8.14), 1.7B **11.20 / 11.83 / 12.62**
  (`1793151302`; 11.32 / 11.84 / 12.64). With `TT_SPREAD=work:64:4` added (the untraced model rows' condition) decode is
  9.93 / 10.46 / 11.07 and 21.44 / 19.00 / 18.67 (`1793149821`, `1793150285`): that spread is not decode's condition.
- **tt-mnist training** (`bench_training`, `1793150926`): 1.398 / 2.882 / 8.290 ms/step (`1793128372`'s 1.387 / 2.882 /
  8.210).

**H3, exact fidelity** ([dataflow-compiler.md](dataflow-compiler.md) §13; gate `step238_exact_fidelity`, ttsim and card 1
`1793150259`): a product that runs only the fidelity phases its operand formats need
(`tt_isa::format::full_precision_phases`) equals HiFi4 bit for bit for same-format BFP: BFP8 at 2 phases, BFP4 and
BFP2 at 1. Its data put groups of eight terms over seven binades and zeros of both signs, at one K block and across
reloads. BFP8 at 1 phase differs (the control).

## Packed weights on the block-stream path: what bytes buy (2026-10-28, card 1)

F1c of [dataflow-compiler.md](../completed-plans/dataflow-compiler.md) puts a BFP8/4/2 weight on the product path a BF16 weight
takes (`SrcRoute::Tf32WithB`). Gate `step239_packed_weight_products` passes on ttsim and card 1 (`1793152118`): eight
product paths for each format, bit for bit the FP32 product of the decoded values, and TF32 beside BFP at the derived phase
count (three) equal to HiFi4. That is H3 for mixed pairs.

`silicon_probe_pair_cost::pair_cost` (`1793152122`, every tile, traced, the probe's own session) with the weight in each
format, in us:

| product | FP32 | BF16 | BFP8 | BFP4 | BFP2 |
|---|--:|--:|--:|--:|--:|
| `[1,2048]@[2048,8192]` HiFi4 | 403 | 426 | 414 | 411 | 413 |
| `[1,8192]@[8192,2048]` HiFi4 | 399 | 464 | 472 | 465 | 472 |
| `[1024,2048]@[2048,8192]` HiFi4 | 2,170 (15.8 TFLOPS) | 1,538 (22.3) | 2,323 (14.8) | 2,323 (14.8) | 2,331 (14.7) |
| the same at HiFi3 / LoFi | 2,179 / 2,173 | 1,534 / 1,541 | 1,979 / 1,705 | 1,982 / 1,703 | 1,979 / 1,705 |

- **The prediction "a BFP4 weight beats BF16 at decode shapes by at least 1.5x" is not borne out in this probe.** One-row
  products take the same time whatever the weight's bytes (0.09-1.0 of FP32's). In this session they read ~168 GB/s of
  FP32 weight, so they are bound by the mover's entries a tile, not the bytes (T8 of
  [dataflow-compiler.md](dataflow-compiler.md): a tile's read rate is set by its entry size). It is not the decode step's
  configuration, where products read ~430 GB/s. The prediction is to be judged through the model's own decode path,
  once burn-tt routes a BFP weight there (F1c, burn-tt).
- **At prefill shapes a BFP weight is slower than BF16** (14.8 against 22.3 TFLOPS at HiFi4). A packed BFP `B` takes
  the face order: `PairOrder::Auto` gives whole tiles to FP32/BF16 operands only, by name. That order is fidelity-bound
  (2,323 / 1,979 / 1,705 us at four / three / one phases), where BF16's whole-tile order is not. So the derived fidelity
  for TF32 beside BFP4/BFP2 (three phases, bit for bit, `step239`) is worth 1.17x free. The next lever is whole tiles
  for packed formats (hypothesis H7, [dataflow-compiler.md](dataflow-compiler.md) §13).

## The card's GDDR reads over a decode step (2026-10-27, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 10, A4: the meter F27 left wanting. A unit's read rate
does not bind a product, nor does compute alone; what does is the card's traffic over time, which nothing measured.

**The meter** (the profile mode, `profile` images only): B counts the GDDR bytes it issues (`tt_firmware::noc::read_bytes`)
and stamps what it issued since its last mark (`tt_isa::mailbox::trace::READ_BYTES`) at each barrier's arrival and
release, at a replay's start, and when a queued prefetch starts and when it has issued its last read; a barrier whose wait
stands for several meets the window if any of them does, so a unit waiting across a window's start still times its
prefetch. The host spreads each unit's bytes evenly between its marks, puts each unit's clock on unit 0's by the median
offset of the barrier releases they share, and sums the units into each op's span on unit 0 in eight parts
(`unit_reads`, `card_reads`; unit test `every_units_reads_land_in_the_ops_spans_on_unit_0s_clock`, watched failing with
the offset ignored). Out: a table in `summary.md`, `card_read_bytes`/`card_read_gbps` in `ops.tsv`, a `GDDR reads` counter
in `trace.json`. Bytes are counted at issue, so an op's first eighth can read above the card's rate (requests queue).

**Held against 512 GB/s, not 469.** The profile mode's `CARD_READ_GBPS` is now the card's peak, 512, which our movers
reach (511.2, one reader beside each channel with long entries; 509-511 with 2+ readers a channel at 16 KiB,
`gddr_readers_by_channel`). 469 is what every tile reading its own share gets: a limit of how we read, not of the card.

SmolLM2-1.7B-Instruct, BF16 weights, `TT_TILES=all`, release, safe image, profile `1793141447`. The step's total, 3,568 MB
over 273 of `Step(64)`'s ops, matches what the host counts for the step (3.57 GB), so nothing is lost or counted twice.

| `Step(64)` | ops | us | GB/s | GB/s by eighth of the span |
|---|--:|--:|--:|---|
| the step | 273 | 10,867 | **328 (64% of 512)** | at 90%+ of 512 for 1.9 ms; 75-90% 2.5; 50-75% 3.6; 25-50% 1.3; under 25% 1.6 |
| `gate\|up` (120 units) | 25 | 138 each | | 634 483 428 421 366 354 233 **89** |
| `down` (64 units, streamed) | 24 | 120 each | | 617 497 413 **311 303 302** 219 **68** |
| `qkv`, `o` (read ahead) | 47 | 27 each | | 396 390 324 206 98 **19 1 1** |
| everything but the products | | 3,277 | **319** | |

(Per-op shapes from `trace.json` of `1793136687`, the same meter a build earlier; `1793141447` agrees: products 332
GB/s, 582 -> 70 by eighths.) `Step(128)` and `Step(512)` agree (326 and 312 GB/s; at 512 the longer attention reads 268).

- **The step reads at 64% of the card's peak.** At 512 GB/s its 3.57 GB take 6.97 ms; it takes 10.9.
- **Every product ends in a tail.** The card reads near its peak at a product's start and falls away to its end: the
  last quarter of `gate|up` and `down` reads 70-230 GB/s, and `qkv` and `o` (their weights read ahead) read almost nothing
  in their last three eighths, which are their kernels and barrier. The likely reading, not yet split by unit: the
  prefetching units' reads come early, and the product's slowest units finish alone (their spread is the skew table's).
- **`down`'s middle half reads ~300 GB/s:** 64 units at ~5 GB/s each, well under the peak even with the prefetch beside
  it. `gate|up` on 120 units holds ~420.
- **The small ops' ~3.3 ms read at 319 GB/s**: the prefetch runs under them, but at 62% of the peak.

**What profiling costs the reads.** The raw read bench needs a `profile` image (it times with stamps), so its rows are
against HEAD's `profile` image, the same session (GB/s; 8 readers a channel, one tile alone, today's deal on 64 units):

| `gddr_readers_by_channel`, 2,112-byte entries, cap 3 / 8 | HEAD (`1793140610`) | marks in the list loop (`1793138241`) | final (`1793142271`) |
|---|--:|--:|--:|
| 8 readers a channel | 404.3 / 428.6 | 388.3 / 411.6 | 399.2 / 423.4 |
| 1 tile | 50.7 / 53.7 | 48.6 / 51.5 | 50.0 / 53.0 |
| decode deal, 64 units | 398.0 / 421.8 | 383.5 / 406.6 | 394.0 / 418.4 |
| 16 KiB and 128 KiB entries, any readers | 465-511 | the same | the same |

- **A check in the mover's list loop cost tile-sized plain reads ~4%,** even with nothing stamped: the marks moved into
  the barrier entry and a cold function (`barrier_mark`, `read_mark_now`). What is left, ~1% at 2 KiB entries, is the
  byte count on each request; long entries, which the channels bind, are unchanged.
- **The NIU's own read-data counter is not the GDDR's:** `NIU_MST_RD_DATA_WORD_RECEIVED` (free to read) gave the step
  3,847 MB against 3,568, the rest reads of other tiles' L1 (`rope` +55 MB, `tt_silu_mul` +47, products +121; profile
  `1793139793`). ttsim does not model it (divergence row 106). The marks count B's GDDR requests instead.
- **The decode step does not move:** with the `profile` image and the mode off, 11.36 / 12.73 ms at 32 / 256 tokens
  (`1793141252`) against HEAD's `profile` image 11.45 / 12.77 (`1793140686`); the default image 11.38 / 12.55
  (`1793138473`), so a `profile` image itself costs up to ~0.2 ms at 256 tokens, before this change. With the mode on,
  the marks add ~0.05 ms to the step's summed spans (10.82 in `1793130462`, 10.87 here), and no replay overflowed.

What a lever must do, then: fill the products' tails and `down`'s middle (more units reading `down`, or the next
product's prefetch starting where this one's units drop out), and read faster under the small ops. Which, is the next
step's decision.

## F27 probed: bank-local reads, and what does not bind a decode product (2026-10-27, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 10 (F27 of [tt-metal-comparison.md](tt-metal-comparison.md)).
The question: inside their own spans, a 1.7B BF16 decode step's products read only ~230-300 GB/s, while one tile
beside each channel reads 511 (the adjacent gate). Is that where the products' reads land, or how many read a channel?
SmolLM2-1.7B-Instruct, BF16 weights, `TT_TILES=all`, release, card 0.

**A0, the meter** (no behaviour change): `OpBytes::endpoint` counts each read by GDDR channel and the NoC #0 endpoint the
mover sends it to (`DramChannel::port_for` of its rotation), in its op's span and read ahead (`ahead_endpoint`); the
profile mode writes `channels.tsv` and a table of each product label's busiest channel and endpoint against an even share
(unit test `a_gathers_reads_are_counted_by_channel_and_endpoint`, watched failing with the channel map shifted). Profile
`1793130462` (safe image), `Step(64)` 10.82 ms:

| `Step(64)` products | ops | us | in-span MB | in-span GB/s | busiest channel | busiest endpoint |
|---|--:|--:|--:|--:|--:|--:|
| `gate\|up` (120 units) | 24 | 3,010 | 882 | 293 | | |
| `down` (64) | 24 | 2,900 | 675 | 233 | | |
| `qkv`, `o` (read wholly ahead) | 47 | 1,245 | 0 | | | |
| all `float_matmul` | 96 | 7,609 | 1,737 | 228 | **1.00** | 1.35 |

Each column lies in one channel (`t % 8` over widths that are multiples of 8), and the deal spreads the columns, so every
channel is read alike; one of NoC #0's two endpoints a channel takes two thirds of its reads (the port rotation maps NoC
#1's port to CMFW's).

**A1, the adjacent gate at more readers a channel** (`silicon_bench_memory::gddr_readers_by_channel`, new): `Mix::Banked(r)`,
`r` tiles a channel each reading its own share through its nearest NoC #0 endpoint; `Mix::Decode`, today's deal (each unit
2 consecutive columns of an interleaved weight, one 2,112-byte BF16 slot an entry, ports rotating as `GATHER`'s). Every
byte over the first start to the last end, GB/s, caps 3 / 8 (a BF16 stream's / the mover's):

| | safe image (`1793131300`) | `fast-reads` (`1793131553`) | one tile, safe / fast |
|---|--:|--:|--:|
| decode deal, 64 units | 400 / 424 | 429 / 466 | 6.3-6.7 / 8.0-9.0 |
| decode deal, 96 units | **449** / 364 | 456 / **491** | 5.4-6.5 / 5.5-7.4 |
| 1 a channel, 2,112 B | 51 / 54 | 89 / 140 | 6.5-6.8 / 19.8-35.3 |
| 2 a channel, 2,112 B | 101 / 107 | 178 / 274 | |
| 4 a channel, 2,112 B | 202 / 215 | 347 / 353 | |
| 8 a channel, 2,112 B | 401 / **425** | 420 / **466** | |
| 1 a channel, 16 KiB / 128 KiB | 390-414 / 507 | 419 / 419 | 49-52 and 63.7 / 63.7 and 63.7 |
| 2 a channel, 16 KiB / 128 KiB | **509 / 509** | 461 / 461 | 31.9 |
| 4 a channel, 16 KiB / 128 KiB | 509-511 / 509 | 485 / 485 | 16.0 |
| 8 a channel, 16 KiB / 128 KiB | 468-507 / 466-506 | 466-506 / 463-506 | 8.0 |

- **A tile is entry-bound at tile-sized entries:** ~6.5 GB/s in the safe image (~360 cycles an entry), ~20-35 with
  `fast-reads`, whatever the channel or how few share it.
- **Bank-local reads add nothing:** 8 readers a channel at 2,112 B equal the decode deal on as many units (425 against 424
  safe, 466 against 466 fast). The plan's A2 rule (8 a channel >= 465 GB/s *and* the deal <= 430) fails in both images.
- **Long entries reach the channels' 505-511 at 2 or more readers a channel.** One reader a channel in the fast image
  shows 419 together, each tile 63.7 alone: the metric is held down by the eight readers' start spread there.

**The check before A3** (a column's tiles contiguous, so a unit reads long entries): the same profile in the `fast-reads`
image, where a unit's 2,112-byte reads are ~5x cheaper (profile `1793131649`):

| `Step(64)` | safe | `fast-reads` |
|---|--:|--:|
| `down`, 24 ops | 2,900 us (120.8 an op), 233 GB/s in span | 2,757 (114.9), 245 |
| `gate\|up`, 24 ops | 3,010 (125.4), 293 | 2,882 (120.1), 306 |
| the step | 10.82 ms | 10.60 |

A `down` unit works 57-112 us an op (median 103) and moves its span's bytes at ~5.6 GB/s, against the 20-35 it reads at
alone with `fast-reads`. **A unit's read rate does not bind a product**, so long entries (A3) can buy at most what
`fast-reads` did (~0.2 ms a step). Nor does compute alone: with the weights free the step is 6.26 ms (`1793024167`). What is
left is the two together under the card's whole traffic (each unit's reads and its kernel through a one-block slot ring,
beside the prefetching units), which nothing meters over time yet. **F27 stopped by its rules; A2 and A3 not built.**

## The tt-mnist regression found, and RMSNorm's scale in its op (2026-10-27, cards 0 and 1)

**The scoreboard's tt-mnist rows were wrong twice over.** Its MNIST 1.4 and transformer 8.8 ms/step (burn-flex 0.5 and
4.35) were measured on 2026-10-03/04 (`3c7756b`, last re-measured at `3344db6`: 1.3 and 8.74) and carried into the
2026-10-10 layout (`7495436`) unmeasured. Since `d47cfab` (2026-10-04) `tt-mnist`'s default MNIST model is 784-512-256-10,
5.3x the parameters of the 784-128-10 those rows measured: that is burn-flex's 0.5 -> 1.9 ms. The earlier "old commit is
slow too" check ran `7495436` at every tile, not one.

**Like for like** (card 1, release, one tile, `tt-mnist --card 1`, three runs each):

| | `3344db6` (2026-10-04) | HEAD before | **HEAD after** | burn-flex |
|---|--:|--:|--:|--:|
| MNIST, `--hidden 128` (937 steps) | 1.4 ms/step | 1.9-2.0 | 2.0 (no embedding: unchanged) | 0.5 |
| MNIST, the default 512,256 | | 3.4-3.5 | | 1.8-1.9 |
| transformer (50 steps) | 9.1-9.2 | 92.5 | **10.88-10.94** (25.85-25.94 at three ops an index) | 3.7-3.8 |

The host is unchanged: `3344db6` built and run today gives its old numbers. MNIST at `--hidden 128` is still 1.4 -> 2.0
ms/step since `3344db6`, not bisected (it has no embedding; `c4255c7`'s step is the candidate).

**The bisect** (`3344db6..7f18dde`, the transformer under 20 ms/step good, card 1): two steps.
- **`c4255c7`** (2026-10-05, "More tests + work on BF16 typing"): 9.2 -> 22.6 ms/step with the same caller-side calls,
  the step's download wait 8.1 -> 21.1 ms. Not located: at HEAD it is not visible (the profile below).
- **`6d979e7`** (2026-10-06): -> 329 ms/step. `float_select_add` (`nn::Embedding`'s gradient) stopped downloading its
  indices (the `rows_add` route) and ran `scatter_add_native`'s mask loop: ~20 device ops an index, 128 indices a step.
  At HEAD (`TT_HOST_TIMES=1`): 57,187 ops queued in 20 steps, ~2,860 a step, ~23 us each to enqueue (~10 PCIe reads a
  list), 90% of them the gradient's; 60 ms a step of "outside calls" was the caller waiting on that queue.

**What `c4255c7` changed, and MNIST's 1.4 -> 2.0 ms/step** (bisected the same way, `--hidden 128`, card 1: `0d6ba52` 1.4,
`c4255c7` 2.3; today 1.9-2.0). Split by crate on `0d6ba52`: with `c4255c7`'s `tt-isa`, `tt-firmware` and `tt-kernels`
MNIST stays 1.4 and the transformer 9.3, so the cost is burn-tt's. The op calls are the same; the lists are not (a
temporary count of submitted lists by name, 200 MNIST steps): 12,048 lists and 184,057 entries on the fast build,
12,748 and **562,887** on `c4255c7`, of which `resident metadata` 1,110 lists and 381,700 entries, and 410 fewer host
uploads. `c4255c7` and `6d979e7` moved index operations off indices the host held (an uploaded label or token tensor
read back as host data) onto the card, as the backend's no-host-fallback rule asks, but as generic compositions:
geometry built by the mover from immediates (`Session::metadata`, ~344 entries a list) each call, and gathers and
scatter-adds as staged repacks and mask loops. At HEAD a 128-hidden MNIST step still runs 16 `native repack`, 5
`row gather`, 4 `resident indexed copies` and 2.5 `resident metadata` lists the fast build did not (588,488 entries
against 184,057 in 200 steps); by Burn op, cross-entropy's `float_gather` is 8 jobs a step, its gradient's
`float_scatter_add` 18 and their `broadcast/expand` 9, about 35 jobs where ~2 were. No benchmark row caught it: the
scoreboard's tt-mnist rows were carried forward unmeasured from 2026-10-04, and the decode and prefill work since runs
traced, where the host's per-op cost does not appear. The lever: a gather and a scatter-add of one index a row (the
cross-entropy shape) as one op each, and geometry kept per attachment rather than rebuilt a call.

**Fixed** (gate `step237`, ttsim and card 0 `1793128441`): a gather of one index a row along the last dimension is one
op, `Session::pick_columns` (the mover's `INDEX_PICK` over every tile row; `DOMAIN` for an index outside the row), 2 jobs
a call where 8; the matching scatter-add is `where(column == index, x + v, x)` over column numbers kept for the attachment
(`nhwc::cached_metadata`), after the pick as its domain check, 6 jobs where 18 and no broadcast copies. Bit for bit the
host's indexing, the indexed datum the element-wise `ADD`'s (subnormals flushed, as the old loop's add); watched failing
with the column numbers shifted and with the select's operands swapped. Card 1, `cargo xtask bench --filter
bench_training` (`1793128372`, three runs each, accuracy and losses checked): MNIST 784-128-10 **2.0 -> 1.387 ms/step**
(`3344db6`: 1.4; burn-flex 0.473), 784-512-256-10 **3.4 -> 2.882** (burn-flex 1.942), the transformer **10.9 -> 8.210**
(`3344db6`: 9.2; burn-flex 3.830). `tt-mnist`'s training is now in `cargo xtask bench`'s default selection
(`crates/tt-mnist/tests/bench_training.rs`).

**The other host rows** (card 1, `silicon_bench_models`, every tile): ViT-Tiny untraced at `work:64:4` 116.2 ms (the
scoreboard's 129.1 of 2026-10-15), traced 7.89 (8.32); ResNet-18 untraced at `work:64:4` **145.9 ms against 131.1** on
2026-10-14 (spread `all` 232.4 against 203.8), traced 12.90 (13.74); burn-flex 106.0-107.1 and 154.3-156.8 (`1793119700`,
`1793119618`). ResNet-18's untraced forward is ~11-14% slower than recorded, still under burn-flex; not bisected.

**The gradient at resident indices** (`Session::select_add_rows`, gate `step236`). First as three ops an index (a row
select of the sum so far, an `ADD`, a row scatter back; ttsim and card 0 `1793112997`): the transformer **92.5 -> 25.9
ms/step**, its losses unchanged (card 4.4355 -> 3.4883 both); profiled (`TT_PROFILE`, card 1), the gradient was still
~16.7 ms of the ~26 (390 ops a step at ~43 us, data-bound), everything else ~5.9 ms of device time. Then **as one op**
(`tensor::select_add_rows_jobs`, no firmware change): a job a group of tile columns (no two units touch one byte), and in
it a block an index: the index's tile read, `SELECT_ROWS` of the table's row and of the value's row (a metadata column of
positions), a one-row `ADD`, `SCATTER_ROWS` of the sum back. Neither record's L1 footprint is known to the region's
check, so each block's gather waits for the last block to be written out and released (`RELEASED`, `Written`: NC pops
its credit only after its writes are acknowledged), and across a region's groups B waits for NC's `DONE`: a repeated
row reads the sum the last block wrote. Bit for bit the host's sequential `+=` and `Session::rows_add` over specials;
100 indices naming one row on card 0 (the longest read-after-write chain); watched failing with the blocks reversed.
Card 0 `1793123374`. The transformer **25.9 -> 10.9 ms/step** (card 1, three runs 10.88-10.94; `3344db6` 9.2), the same
losses.

**RMSNorm's scale in the norm's op** (decode-to-bandwidth Phase 7; `burn_tt::rms_norm`, gates `step210`, `step195`).
Burn's `RmsNorm` multiplies by `gamma.unsqueeze()`, a `Reshape` burn-fusion puts in a block of its own, so the product by
the scale was an op after every norm. `Session::rms_norm` takes the scale: on a decode row `rms_divide` multiplies its
tiles by it (`kind::MUL`) inside the same job, bit for bit the two ops; tt-models' Llama calls it for every norm
(`TT_RMS_NORM_SCALED=0` declines it). A 1.7B step (card 0, BF16 weights, `traced_generation_stream_ceiling`):
**11.307 / 12.628 -> 11.183 / 12.576 ms** at 32 / 256 tokens (`1793114447` off, `1793114653` on).

**A residual sum and its norm as one op: bit for bit, slower, opt-in** (decode-to-bandwidth Phase 7;
`Session::add_rms_norm`, `tensor::add_rms_divide`; the fuser's `ADD_RMS_NORM` and `ADD_RMS_NORM_SCALED` chains, a chain's
kept second output, `burn_tt::set_add_rms_norm` / `TT_ADD_RMS_NORM=1`). Every unit needs the whole sum for the
statistic, so a one-row product now writes its output's packed twin too (`tensor::twin_one_row_scatters`, after each
`SCATTER` of the output's tile row, all or nothing), as element-wise results do; the merged job adds the two packed rows,
takes the statistic, then adds, divides and scales its own tiles. Gates `step210` (bit for bit the `ADD` and the norm at
`K` 1024-4096 with and without the scale, a product's twin as `b`, a capture replayed; watched failing with `b`'s
packed row read as `a`'s), `step195` (both chains on `Tt`, the sum kept and read after; watched failing with the norm
registered as the sum), `step193`; card 0 `1793121892` (86 of 86 with it on, the 1.7B's traced-equals-eager and Flex
agreement included). Found on the way: a product's `SCATTER` `out_at` is its datums, a slot's `TILE_DATA` in. Measured
(card 0, `traced_generation_stream_ceiling`): a 1.7B step **11.18 / 12.59 -> 11.26 / 12.73 ms** at 32 / 256 tokens
(`1793122290` off, `1793122494` on), the 135M **6.86 -> 6.94** (`1793122699`, `1793122749`). The merged job's five
kernels on the norm's 32 units cost more than the barrier between the `ADD` (64 units) and the norm. Off by default; the
products' twins stay (the "off" step equals the step before them, 11.18 ms). With RMSNorm's scale (removing 49 ops for
0.124 ms) this measures a removed small op at ~2.5 us inside the step: most of a small op's span is under the weight
stream, so fewer ops is not the lever the op count suggested.

**Found on the way, and fixed: a ragged RMS statistic hung.** `step188`'s eager growing-cache generation over a 62-token
prompt hung tile (1, 2) (a list that never finished, the mover's last op `SELECT_ROWS`) once the norm's fallback took
`float_rms_norm` for the prompt's rows. `Session::rms_norm` of `[62, 2048]` on every tile hung; 32 and 40 rows did not.
The statistic runs a ragged last tile row's programs over its row groups only, unrolled: at 2048 columns and 18 to 31
rows they outgrow a program slot (ttsim: `PROGRAM`, code 8). `tensor::sfpu_rms` now takes the whole tile row's programs
where the row-limited ones do not fit (each row computed the same way); `step196` covers 24, 62 and 63 rows (watched
failing on ttsim before), and a unit test holds attention's row-limited reductions (up to 32 tiles) inside a slot. Card 0
`1793118651`: `step188`'s traced-equals-eager, `step196`.

## The decode and prefill streams merged (2026-10-27, card 0)

`decode-fixed-cost` (S5 A0-A1: [which barriers a decode step needs](#which-barriers-a-decode-step-needs-2026-10-26-card-0),
card 0) and `prefill-pair` (P4: [a K-tile pair's order](#a-k-tile-pairs-order-each-tile-whole-in-its-src-2026-10-26-card-1),
card 1) merged into `traced-generation`, measured together on card 0 at `aa1a492`. Release, safe image, BF16 weights,
`TT_TILES=all`, 2 warmups and 9 samples, every replay checked bit for bit; burn-flex in the same run.

| | before both (card 0) | S5 alone (card 0) | P4 alone (card 1) | **merged (card 0)** | burn-flex |
|---|--:|--:|--:|--:|--:|
| 135M decode step, 32 / 128 / 256 tokens | 7.35 / 7.85 / 8.52 ms (`1793034872`) | 7.01 / 7.57 / 8.26 (`1793044749`) | not measured | **6.92 / 7.47 / 8.14** (`1793059270`) | 26.5 / 29.1 / 30.5 |
| 1.7B decode step | 11.76 / 12.23 / 12.95 (`1793035290`) | 11.61 / 12.11 / 12.92 (`1793044901`) | not measured | **11.32 / 11.84 / 12.64** (`1793059419`) | 298.3 / 318.4 / 335.7 |
| 1.7B prefill, 1,000 / 7,992 tokens, chunks of 512, 8,192 positions | not measured | not measured | 283.8 / 5,984 ms (`1793039593`; 346.8 / 6,386 before, `1793035166`) | **283.7 / 5,983** (`1793060076`) | |
| 1.7B decode step after 1,000 / 7,992 tokens | | | 19.58 / 47.11 | **19.38 / 46.74** | |
| traced build, 135M / 1.7B | 60.5 / 112 s | 54.7 / 134 | | 57.0 / 150 | |

- **The merge is a little faster than S5 alone:** 0.09-0.12 ms on the 135M and 0.27-0.29 ms on the 1.7B. P4's order
  changes every F32 / BF16-`B` product, decode's included; not profiled, so how much of the step's products it shortens is not
  split out. Prefill on card 0 equals card 1's to 0.1 ms.
- **tt-mnist, card 0, against the pre-merge commit `b6da451` in the same session:** MNIST 3.4 ms/step (b6da451: 3.6),
  92.90% test accuracy (burn-flex 1.9 ms/step, 92.96%); transformer 92.1 ms/step (b6da451: 92.6; burn-flex 3.70). The merge
  changes neither. Both are the order of magnitude slower than the scoreboard's 2026-10-10 rows that this log already records as
  unexplained (the closeout's run, "All of these runs are an order of magnitude slower than the scoreboard's"): the
  transformer's step is 59.6 ms of caller-side time outside any device call and a 32 ms wait for its download.
- **Gates on the merged tree, card 0:** 107 of 109 in `1793054933` (both streams' gates, `step229`, the matmul and decode
  steps, `step185`-`step188`, `step231`-`step233`, `step60`, `step121`, `step190`); the two left, then passed:
  `step10`'s timestamper gate with `--profile` (it needs the stamping firmware) and `step188::the_native_context_agrees_with_flex`
  in 2,190 s (`1793056743`, burn-flex's reference 1,501 s of it; the 900 s limit cut it off). `step12_mnist` (every test but
  the two-card one) and `probe_pair_src_rows` 11 of 11. ttsim: the workspace tests, `step12_mnist --features e2e` (8 of 8,
  goldens hold), conformance `1793054642` (2,973 of 3,025, the 52 listed failures and no other).
- **Tests that failed before either stream, fixed in the merge:** `step190` hung in parallel runs (a sibling's fork
  inherited `plan_floor`'s cache mid-initialisation: the parent's planning now goes through `outside_fork`); `essentials`
  (F16's capabilities since `cff6742`); `step121` (the hazard checker took the pack roles' `SFPNOP` separator for a
  take's consumer); `step21`, `step22` (blocked products, `5ae40a2`) and `step24` (thin reads, `dbe71bb`) each on the path
  it gates; `step60` (the ops now fit its 24 KiB program cache: 8 KiB); `step10`'s timestamper (stamping is the `profile`
  firmware's since `fcbc8bb`); `step188`'s native context (`cargo xtask silicon` gives it 3,600 s, `LONG`).

## Which barriers a decode step needs (2026-10-26, card 0)

[decode-small-ops.md](../completed-plans/decode-small-ops.md) S5. SmolLM2-135M and 1.7B-Instruct, BF16 weights, `TT_TILES=all`,
512-position cache, release, safe image, card 0, `Step(64)`. Before: 135M **7.35 / 7.85 / 8.52 ms** at 32 / 128 / 256
tokens (`1793034872`), 1.7B **11.76 / 12.23 / 12.95** (`1793035290`).

**A small op entry by entry** (unit 0, `TT_PROFILE_DETAIL=full`; the profile mode's new `entries.tsv`: each entry
kind's time and the gap before it, `profile_mode::attribute_entries`; profiles `1793036629`, `1793036849`), us an op:

| | 135M, 471 small ops | 1.7B, 307 |
|---|--:|--:|
| `BARRIER` + the gap before it (B waiting for NC's last writes) | 1.55 + 1.45 | 2.92 + 1.58 |
| `CB` (2.8 / 3.4 an op) | 0.94 + 0.14 | 1.18 + 0.16 |
| `LAUNCH` + the gap before it (the pair's start: handshake, reader section fetched) | 0.25 + 0.76 | 0.27 + 0.82 |
| `KERNEL_WAIT` | 0.93 | 1.08 |
| `RELEASED` | 0.57 | 0.93 |
| data entries | ~2.7 | ~2.4 |
| all | 9.84 | 11.64 |

Against the 2026-10-14 table above (chain8, 8 tiles): `LAUNCH` 0.25 us (~320 cycles then, ~340 now), the pair's start
and its section fetch ~1 us (~1,420 cycles then), `CB` ~0.33 us an entry (~345-560 cycles then). The `POKE` prologue is
gone from a decode op (0.02 records an op: descriptors are written once a trace). **The barrier is the largest fixed
cost:** a span less its slowest unit's work (`skew.tsv`) is 1.03 us median, 1.61 mean an op on the 135M, 0.96 of its
7.06 ms (3.2 us after a product, ~1 after an element-wise op).

**Which barriers the data needs** (`tt_kernels::barriers::analyse`, `TT_PROBE_BARRIERS=<dir>` writes one TSV a stored
trace; runs `1793037761`, `1793037822`). Every move of every captured op, records expanded as the movers expand them,
is a byte range of a GDDR channel or of another tile's L1 (`READ_L1`, `WRITE_L1`, `WRITE_L1_MCAST`); a row select or
scatter touches every row its index could name; anything else would depend on everything (none in these traces). A
barrier is unneeded when no unit of the next op depends on another unit's op since the last barrier kept:

| `Step(64)` barriers | 135M (591) | 1.7B (403) |
|---|--:|--:|
| unneeded | **194**: RMSNorm -> `x gamma` 61, a product -> its residual add 31, RoPE -> RoPE -> the two cache scatters 89 | **82**: RoPE and the scatters 72 |
| sparse (each unit of the next op on some of the units since) | 125 | 174 (RMSNorm on 32 units -> `x gamma` on 64: 49) |
| full | 272 | 147 |

**What-ifs** (each (op, unit) at its measured work, started when its own unit and the ops it depends on are done):
pruning the unneeded barriers overlaps ops by 0.03 / 0.035 ms beyond the barriers' own cost; sparse waits after every
product **0.029 / 0.070 ms**; after every barrier 0.076 / 0.139. The products' barrier time is not the barrier: the next
norm needs the whole row and the next product the whole activation, so a product's consumers wait for most of its
units, and the 2.1-2.5 ms is its slowest unit's work.

**Pruned** (`Session::set_barrier_prune`, on; `TT_BARRIER_PRUNE=0` off; gate `step235`):

| | before | pruned | runs |
|---|--:|--:|---|
| 135M decode step, 32 / 128 / 256 tokens | 7.35 / 7.85 / 8.52 | **6.97 / 7.54 / 8.27** | `1793034872`, `1793039044` (burn-flex 26.9 / 29.2 / 34.1) |
| 1.7B decode step | 11.76 / 12.23 / 12.95 | **11.59 / 12.17 / 12.95** | `1793035290`, `1793039248` |
| 135M `Step(64)` profile: ops, span, barrier | 592, 7.04 ms, 1.22 | 398, 6.73, 0.95 | `1793041760`, `1793041969` |
| 1.7B `Step(64)` profile | 404, 11.37, 2.14 | 322, 11.24, 1.97 | `1793043047`, `1793042220` |

The capture's own run keeps every barrier; a replay's ops between two kept barriers are one op of the trace (the
profile names it with all their labels). The 1.7B gains less: fewer barriers go, and at 256 tokens its weights bound
the step. **The analysis costs build time:** the traced generation's build 60.5 -> 54.7 s on the 135M and 112 -> 134 s
on the 1.7B (`1793044749`, `1793044901`; the decode steps 7.01 / 7.57 / 8.26 and 11.61 / 12.11 / 12.92 there). A first
version that expanded a row select or scatter for every row its index could name (49,152 for the embedding) took
the 1.7B's to 251 s; two rows a tile row give the same extents (unit test).

**Following an operand's runs** (`TT_FOLLOW_RUNS=1`, opt-in): `x gamma` on RMSNorm's 32 units makes 49 more of the
1.7B's barriers unneeded (131), and the step 11.63 / 12.11 / 12.93 ms (`1793040730`): the scale on half the units costs
what the barriers did.

**Negative control refuted:** with every barrier pruned (`barriers::probe_prune_every_barrier`), `step208`'s slow op on
unit 0 and its readers on eight units gave the right bits in every replay, on ttsim and on card 0 at `K` 8,192 and
65,536 (`1793038688`); ttsim's replays did not race even with the release broken. As replay-fixed-cost P1 found for
dropped waits, a replay's start orders its units: the gate's control is the streams, and the classifier's are unit
tests watched failing.

## Compact BF16 slots, and where a BF16 decode step goes (2026-10-26, cards 0 and 1)

[bf16-weight-storage.md](../completed-plans/bf16-weight-storage.md) A5b. Asked: why half the weight bytes did not halve a step
(16.80 -> 11.72 ms), and whether the `fast-reads` image helps now that small ops are a larger share. SmolLM2-1.7B-Instruct,
weights stored BF16, `TT_TILES=all`, 512-position cache, release.

**Where the step goes** (profile mode, `traced_generation_stream_ceiling`, card 0, `1793023409`, before this work):

| `Step(64)` replay | us | MB | GB/s |
|---|--:|--:|--:|
| products (121 ops) | 8,368 | 3,568 (1,771 of `B` read ahead) | 426 |
| everything else (283 ops) | 2,983 | 47 | 16 |
| all | 11,351 | 3,615 | 318 |

A layer: `qkv` 37.3 us (26.0 MB, all read ahead; 22.6 us barrier), `o` 18.0 (8.7, all ahead), `gate|up` 124.4 (69.2 MB,
**32.4 ahead**: one 2-column job a unit, 120 units), `down` 122.4 (34.6 MB, 6.5 ahead; 64 units at ~230 GB/s in its span,
with the next `qkv` read ahead beside it). With the weights free (`TT_PROBE_STREAM=skip`, `1793024167`) a step is
**6.26 / 7.34 ms** at 32 / 256 tokens; the weights alone at 469 GB/s take ~7.3. F32's step hid the small ops under a
weight stream twice as long; BF16's does not.

**Compact BF16 `B` slots** (`record::GATHER_B_BF16` puts a tile in a 2,112-byte L1 slot; every layout steps `B` by
`SrcRoute::b_slot`), bit for bit (card 0, 21 of 21 gates, `1793029808`). How a job uses the room is
`TT_BF16_PLANS`. Stream-ceiling bench, card 0, 7 samples, decode step at 32 / 256 tokens:

| | ms | Run |
|---|--:|---|
| the commit before (`22a265f`, a worktree) | 11.78 / 12.96 | `1793028095` |
| **compact, FP32 widths (`f32`, the default)** | **11.68 / 12.90** | `1793027730` |
| compact, 3 columns a job (`ring`: an FP32 ring's bytes) | 11.81 / 12.99 | `1793029006` |
| compact, 4 columns (`wide`) | 13.10 / 14.12 | `1793026815` |
| compact, second ring (`TT_TRACE_ARENA=1 TT_PREFETCH_SECOND=1`) | 11.88 / 13.08 | `1793027910` |

- **`wide`:** its 540 KB rings reach below the ops between products, so busy units stop reading them ahead: `qkv`
  26.0 -> 3.2 MB ahead, `gate|up` 32.4 -> 3.2 (profile `1793028276`).
- **`ring`:** `gate|up` reads 48.7 MB ahead (was 32.4), but its span stays 125.0 us (was 124.4) and its barrier grows
  10.9 -> 27.9 us (profile `1793029342`). A product's span is its units' own column work, not the bytes left to read:
  room for `B` does not bind under BF16 either (the F32 finding, decode-to-bandwidth "A product's longest unit").
- Traced generation with the default, tokens checked (card 0): 1.7B **11.73 / 12.23 / 12.95 ms** at 32 / 128 / 256
  tokens (`1793030086`; burn-flex 301.5 / 345.5 / 360.0), 135M 7.26 / 7.85 / 8.52 (`1793030687`).

**The `fast-reads` image** (host-encoded reads; card 1, same card both ways; gates 21 of 21 with it, `1793030396`):

| Traced generation | safe | `fast-reads` |
|---|--:|--:|
| 1.7B decode step, 32 / 128 / 256 tokens | 11.74 / 12.26 / 12.98 ms (`1793031435`) | **11.54 / 12.04 / 12.72** (`1793030673`) |
| 1.7B first token, 32 tokens | 37.06 ms | 36.59 |
| 135M decode step | 7.32 / 7.90 / 8.53 (`1793032023`) | 7.34 / 7.82 / 8.44 (`1793031282`) |

Profiled (card 0, `1793031058` against `1793023409`): the products 8.37 -> **8.13 ms** (439 GB/s; 1.68 M read entries a
step), everything else 2.98 -> 3.01. `fast-reads` buys the weight stream's per-entry cost (~0.2 ms a 1.7B step, 1.7-2%)
and nothing for the small ops: they move 47 MB in ~21,700 entries, and their time is barriers, kernels, control and
one-tile data latency (`rms_norm`, `add`, `mul`, `rope`, `attention/rows` within 1% in both images). The 135M, all
small ops, is unchanged.

## tt-metal's adjacent-core DRAM read gate on our mover (2026-10-26, card 1)

What the Blackhole CI of tt-metal asks of DRAM reads, built on our movers, and what card 1 gives. The gate is
`tests/tt_metal/tt_metal/perf_microbenchmark/8_dram_adjacent_core_read` (`test_dram_read_all_core` in
`tests/scripts/test_moreh_microbenchmark.py`, tt-metal `a11d86c19d3`): **8 readers, one on each DRAM bank**, each on the
worker tile beside the bank's NoC #0 endpoint (`get_optimal_dram_to_physical_worker_assignment`: the endpoint's row, never
above row 2, in the column right of the DRAM column, moved right past a harvested column), each streaming **its own
bank** in packets of the most whole tiles under 16 KiB. The metric is every byte over the kernel's device duration, in
decimal GB/s, required to lie in **490.0-512.0** on Blackhole. Its shapes: `k` = 524,288 with `n` = 1,024 (BFP8, 1,088-byte
tiles, 15 a packet), 1,024 (BF16, 2,048 B, 8 a packet) or 2,048 (BFP4, 576 B, 28 a packet), 8 banks, and the padded FF1
shape (`k` 2,048, `n` 3,840, BF16, under 2 MiB a bank).

**Ours:** `silicon_bench_memory::gddr_adjacent_banks` (`Mix::Adjacent`, `adjacent_tiles`, `ADJ_PORT`). The placement is
tt-metal's, derived from the same SOC descriptor (`blackhole_140_arch.yaml`: NoC #0's subchannel 2 on channels 0, 4, 5, 6,
7 and 0 on 1-3, each one an endpoint NoC #0 owns here, `DramChannel::owns`, so SYS-1419's one-NoC-per-endpoint rule
holds). On card 1 the readers are the tiles at raw (1,11), (1,2), (1,9), (1,5) for channels 0-3 and **(11,11), (11,3),
(11,8), (11,6)** for 4-7: column 10 is harvested on this card, so tt-metal's rule moves the east readers right to 11. The
metric is the gate's: all bytes over the first barrier release to the last list end on tile 0's clock (each tile's events
less its measured offset, at most 18 cycles uncertain), AICLK 1,350 MHz. Run it with
`cargo xtask bench --device 1 --feature profile [--feature fast-reads] --filter silicon_bench_memory::gddr_adjacent_banks`:
**the default image has no stamps** (`--feature profile`), and a run without them used to read empty traces
(`silicon_bench_memory`'s fleet now refuses by name).

| Format (entry) | safe image | `fast-reads` |
|---|--:|--:|
| BFP8, 16,320 B packet entries (tt-metal's packet) | 414.1 (cap 8), 423.8 (cap 128) | **508.2** (cap 8) |
| BF16, 16,384 B packet entries | 413.9, 423.4 | **507.7** |
| BFP4, 16,128 B packet entries | 409.2, 418.8 | **507.8** |
| FF1 (1.88 MiB a bank), 16,384 B entries | 405.7, 415.0 | **496.1** |
| BFP8 / BF16 / BFP4, 128 KiB entries (8 packets) | **511.1-511.2**, any cap | **511.2** |
| FF1, 128 KiB entries (15 of them) | 493.8 | 494.3 |

GB/s, medians of 9 runs, run `1793028275` (safe) and `1793028574` (`fast-reads`), card 1, `22a265f03c08+dirty`. Gate
verdict: with `fast-reads` **every format passes as shipped** (packet entries, the mover's default cap of 8); the safe image
fails with packet entries (**414 against 490**) and passes with long ones. The bytes of each reader's data are checked after
the timing (a distinct pattern at each channel's last entries, run alone, compared in L1; a reader on the wrong channel fails).
With the card-side semantic guard as well (`--feature fast-reads --feature encoded-guard`, run `1793029168`, card 1) the packet-entry rates are
**507.9 / 507.4 / 507.2** (BFP8 / BF16 / BFP4) and **495.7** (FF1), 0.1% under the unguarded 508.2 / 507.7 / 507.8 / 496.1: the guard's ~18 cycles
an entry (109 against 91) are hidden behind a 16 KiB packet's ~256 cycles of NoC time.
The BFP formats differ from BF16 in packet size only (the bank holds no tile format here), and cap 8, 32 and 128 give the
same rate once an entry is long.

**What it means.**
- **One safe-mode tile cannot feed a bank with single 16 KiB reads.** A safe entry costs ~359 device cycles, so one tile
  issues at most ~52 GB/s (the table's 51.9 each tile) where a bank supplies 64: eight of them reach 414. The host-encoded
  reads (~175 cycles an entry) give each tile 63.8 GB/s, the bank's rate. This is `docs/learnings/performance-scoreboard.md`'s
  one-tile row seen from the gate.
- **A DRAM channel read from one tile, through one endpoint, in long runs, gives 63.9 GB/s: 99.8% of 64** (16 Gbps x 32 pins,
  a reasoned peak). That is above the 487-489 GB/s the decode weight streams reach and the 496 the 120-tile aggregate does,
  so **those are not the channels' limit**: they are the many readers an endpoint serves, and the crossing traffic. tt-metal's
  DRAM-sharded matmul is this pattern (a bank's weights read by the core beside it); whether a bank-sharded weight layout is
  worth building for decode is open (comparison file, F27).
- **tt-metal's gate is met on the hardware**: 490 is 95.7% of 512, and this reaches 99.2% with its packets and 99.8% with long
  entries.

**Checks that the span is the data.**
- The host's time from the last list submitted to the last seen done exceeds the device span by 260.4-261.6 us at every
  rate and cap (510 entries a list, 8 MB to 532 MB moved), which is the host's posted upload of 511-entry lists reaching the
  card. A fraction of the bytes missing from the device span would grow with the bytes; this constant does not.
- The mover's `LIST_END` is "every move in it having landed" (`silicon_bench_memory` header), and `gddr_in_flight` asserts a
  channel's total stays under its ceiling (here every run is under 512 x 1.02).

**Differences from tt-metal's kernel, which the number is read with.**
- Theirs is a compiled reader keeping up to two 1 MiB blocks of packets in flight on three transaction IDs and a static
  virtual channel (`bank & 3`); ours is the mover with an in-flight cap (`ADJ_CAPS`, default 8, 32, 128) and the NoC's own
  virtual-channel choice.
- A list holds `dm::LIST_MAX` = 512 entries, so each reader streams 7.8-8.3 MiB with packet entries and 62.8-63.8 MiB with long
  entries, against the gate's 68-128 MiB (the 1.88 MiB FF1 shape is whole). The span is 0.13-1.05 ms and the barrier's release
  spread (0.4-0.5 us) is under 0.4% of it.
- tt-metal starts its eight through one dispatch command and reserves cores for fast dispatch (110 of 120 here); ours start
  from a barrier counter on tile 0.
- Card 1 was otherwise idle (the card lock); the host was busy compiling for part of the first run, which a device-timed
  span does not see.

Not run: tt-metal's own binary on this card (the v0.7.7 build in `crates/tt-tests/bench/tt_metal_dram_read/` is the other
comparison, above), and card 0.

## Re-tuned for BF16 weights (2026-10-26, card 0)

[bf16-weight-storage.md](../completed-plans/bf16-weight-storage.md) A5. With a stored weight's reads half the bytes, the decode
stream's unit count and in-flight cap were swept again (`traced_generation_stream_ceiling`, SmolLM2-1.7B-Instruct, its
weights stored BF16, `TT_TILES=all`, 512-position cache, release, card 0; decode step at 32 / 256-token prompts):

| Setting | ms | Run |
|---|--:|---|
| 64 stream units, cap 2 (as F32) | 12.89 / 14.09 | `1792998462` |
| `TT_THIN_STREAM_UNITS` 80 / 88 / **96** / 104 / 112 / 120 | 12.26 / 12.40 / **11.96** / 12.21 / 12.32 / 12.21 (at 32) | `1792999691`, `1792999865`, `1792998640`, `1793000037`, `1793000209`, `1792998812` |
| prefetch units 56 / 24 (40 the default) | 12.81 / 14.21 | `1792998983`, `1792999158` |
| prefetch cap 3 | 12.81 | `1792999332` |
| stream cap 3 (64 units) | 12.58 | `1792999507` |
| 96 units, stream cap 3 / 4 | **11.72 / 12.95**; 11.70 / 12.93 | `1793000381`, `1793000552` |
| F32 weights, stream cap 2 / 3 | 16.82 / 18.11; 17.15 / 18.47 | `1793001433`, `1793001606` |

- **96 units** a BF16 stream (`THIN_STREAM_UNITS_BF16`, `TT_THIN_STREAM_UNITS_BF16`; F32 keeps 64): `q|k|v`'s 96
  columns a unit each, and half-size reads need more readers to fill GDDR.
- **The traced generation with both** (`traced_generation`, card 0, burn-flex 1 sample, the run's tokens checked
  against the logits path at every prompt): SmolLM2-1.7B **11.76 / 12.24 / 12.95 ms** stored BF16 against 16.79 /
  17.19 / 18.09 in F32 (`1793002379`, `1793002966`; burn-flex 298.8 / 305.9 / 327.2), first token 37.0 / 48.4 / 83.5
  against 40.6 / 57.0 / 94.6 ms; SmolLM2-135M 7.30 / 7.88 / 8.55 against 7.64 / 8.20 / 8.89 (`1793003555`,
  `1793003695`; burn-flex 26.4-30.7).
- **A cap of 3 for a BF16 stream only** (`dm::STREAM_CAP`'s high half, `STREAM_CAP_BF16_DEFAULT`, `TT_STREAM_CAP_BF16`):
  it helps BF16 and costs F32 0.33 ms, so the mover takes the cap by the record's `GATHER_B_BF16`.

## A K-tile pair's order: each tile whole in its `Src` (2026-10-26, card 1)

[prefill-operand-reuse.md](../plans/prefill-operand-reuse.md) P4. `matmul::PairOrder` (`TT_PAIR_ORDER`): the faces
order (twelve face unpacks a pair, a block's phases back to back), the phases outer (the same unpacks, each `SrcB`
half's phases interleaved with the other's), and an operand's whole tile in its `Src` (1,024 datums, rows 0-63, the
`MVMUL`s' rows stepped by address modifiers): `B` in `SrcA` (five unpacks), `A` in `SrcB` (five), both (`Tiles`, two).
Every order is the faces order bit for bit (`matmul::order`'s checker; `step229` `pair_orders_are_the_faces_order_bit_for_bit`,
ttsim and card 1 `1793037349`; `probe_pair_src_rows`, exact). `silicon_probe_pair_cost` (traced on every tile, 2 warm
replays, median of 7, each product exact against integer sums), TFLOPS at HiFi4, `[1024,2048]@[2048,8192]` /
`[1024,8192]@[8192,2048]`, card 1:

| Order | `B` FP32 | `B` BF16 | `B` FP32, no gathers | `B` BF16, no gathers |
|---|--:|--:|--:|--:|
| Faces (before) | 15.27 / 14.92 (`1793035122`) | 17.63 / 15.32 | 15.94 / 15.41 (`1793037314`) | 17.75 / 15.46 |
| Phases outer | 13.72 / 13.22 (`1793038281`) | 18.06 / 18.92 | 19.92 / 21.34 (`1793038270`) | 23.41 / 21.72 |
| `B` whole in `SrcA` | 14.89 / 14.48 (`1793037452`) | 19.06 / 17.84 | | |
| `A` whole in `SrcB` | 14.93 / 14.26 (`1793037083`) | 18.59 / 17.35 | | |
| **Both whole (`Tiles`)** | **15.95 / 14.91** (`1793037452`) | **19.58 / 18.31** | **23.66 / 28.76** (`1793037314`) | **29.14 / 28.81** |

- **The unpacks did not bind the pair.** Two unpacks a pair instead of twelve hardly move a product that gathers its
  operands; with the gathers left out (`tensor::probe_skip_block_gathers`, the products wrong, `without_gathers`) the
  tiles kernel runs **1.5-1.9x** the faces kernel, at LoFi alike (23.7 / 29.8). So the faces kernel was the bound
  (~0.4 us a pair) and it no longer is: the tiles kernel runs a pair in ~0.14-0.23 us, and a blocked product is now bound
  by its gathers (`down` reads 906 MB at ~394 GB/s).
- **The phases outer** win in the kernel for both formats, and lose with an F32 `B` while gathering: not the fused
  form (every case fused; the same with `TT_TTINSN=0`, `1793038277`), and a faster kernel loses there in the faces order
  too (its LoFi and HiFi2 below its HiFi4); the kernel against its gathers
  ([notes](silicon-operating-notes.md#a-whole-tile-in-each-src-rows-reached-through-the-rwcs-2026-10-26-ttsim-and-card-1)).
- **The block model re-fitted** (`BLOCK_PAIR_US` 0.4 -> 0.2): blocks that read less now pay. `down` at 1,024 rows, tiles,
  HiFi4, F32 / BF16 `B` (`1793039350`-`1793039358`): `[4, 4, 6]` (the old model's) 15.06 / 18.48, `[6, 4, 6]` 16.96 /
  **22.23**, `[8, 4, 6]` 18.38 / 18.48, `[6, 4, 8]` 18.42 / 18.58. `gate|up`'s `[8, 2, 9]` is at L1's limit.
- `matmul_throughput` (F32 through Burn, every tile, card 1): `[512,2048]@[2048,2048]` 4.32 -> 4.61, `@[2048,8192]`
  11.34 -> 11.26, `[512,8192]@[8192,2048]` 7.59 -> 8.04, `[1024,2048]@[2048,8192]` 14.71 -> 14.88, `[1024,8192]@[8192,2048]`
  9.49 -> 9.31 TFLOPS (`1793035145` -> `1793039140`, tiles, the old block model): gather-bound, as above.

`traced_generation_stream_ceiling`, SmolLM2-1.7B-Instruct, BF16 weights (the default), `TT_TILES=all`,
`TT_GEN_MAX_LEN=8192`, `TT_GEN_PROMPTS=1000,7992`, `TT_GEN_NEW=4`, `TT_GEN_SAMPLES=3`, `TT_GEN_CHUNKS=512`, release, card 1:

| | Faces (`1793035166`) | Tiles (`1793037497`) | Tiles, model re-fitted (`1793039593`) |
|---|--:|--:|--:|
| Prefill, 1,000 tokens | 346.8 ms | 298.4 | **283.8** |
| Prefill, 7,992 tokens | 6,386 ms | 5,937 | 5,984 |
| Decode step after 1,000 / 7,992 | 19.90 / 47.60 ms | 19.64 / 47.09 | 19.58 / 47.11 |

- The tiles order takes 14% off 1,000 tokens and 7% off 7,992; the re-fitted model another 5% off 1,000 and 0.8% back
  on 7,992 (a fit of 0.3 lands between at 1,000 and worst at 7,992: 295.2 / 6,054 ms, `1793040522`): the long prompt's attention products are
  the open question for the model. Decode after a prompt is unchanged (its one-row products are weight-bound).
- Gates, card 1: the tiles default `1793038975` (69 of 70: the matmul steps, `step229`, `step231`-`step233`, ResNet-18,
  ViT-Tiny, `step187`), with the re-fit `1793041458` (43 of 43, `step188` against burn-flex at 8,192 positions included);
  ttsim: the same matmul steps, `probe_pair_src_rows` and `step12_mnist` (`e2e`, goldens hold).
- `step10_matmul_tile::the_timestamper_shows_the_roles_overlap` fails on card 1 in the faces order too, whose programs
  are word for word the ones before this work: not from it (thread 0's second timestamp event missing).

## Where a K-tile pair goes (2026-10-26, card 1)

[prefill-operand-reuse.md](../plans/prefill-operand-reuse.md) P4. `silicon_probe_pair_cost` (`cargo xtask bench --filter
silicon_probe_pair_cost`): a blocked product traced on every tile, 2 warm replays and the median of 7, each variant's
product checked against exact integer arithmetic (but the no-drain variant's). Runs `1792996556`, `1792996863`, card 1.
TFLOPS:

| Variant | `[1024,2048]@[2048,8192]` HiFi4 / LoFi | `[1024,8192]@[8192,2048]` HiFi4 / LoFi |
|---|--:|--:|
| `B` FP32 | 15.85 / 15.06 | 14.95 / 14.57 |
| `B` FP32, no drain (wrong results) | 15.83 / 14.96 | 14.98 / 14.83 |
| `B` FP32, unpacker 0 x4 (`Throttle_mode` 2) | 15.85 / 14.81 | 14.98 / 14.56 |
| `B` FP32, both x2 | 15.88 / 14.73 | 15.00 / 14.65 |
| `B` BF16 | 16.02 / **21.55** | 15.40 / **18.18** |
| `B` BF16, unpacker 0 x2 | 16.04 / 21.65 | 15.35 / -- |

- An F32 `B`'s pair costs the same at one phase as at four: the Matrix Unit is not what binds it. Neither is the
  drain before each pair's base write, nor the unpackers' fetch speed (the throttle field changes nothing here).
- What moves it is `B`'s unpacks: the same product with `B` stored BF16 (half the bytes; each pair unpacks `B`'s four
  faces twice) runs 3-7% faster at HiFi4 and 21-43% faster at LoFi.
- With `B` cheaper, HiFi4's 64 `MVMUL`s a pair show: ~10 cycles each, the four phases of a half back to back on the same
  `Dst` rows.
- So a prefill product with stored BF16 weights is ~1.07x at HiFi4 (bit for bit) and ~1.35x at LoFi (opt-in), and the
  structural fixes are each `B` face once a pair and phases interleaved over row groups (P4, not built).
- **Refuted the same day** ([above](#a-k-tile-pairs-order-each-tile-whole-in-its-src-2026-10-26-card-1)): the unpacks
  did not bind. Two unpacks a pair instead of twelve leave these products where they are; a BF16 `B` helps by halving
  what the gathers move. The faces kernel was ~half of a product's time, and its bound was not the unpacks' count.

## Attention's batched products as 2-D blocks (2026-10-26, card 0)

[prefill-operand-reuse.md](../plans/prefill-operand-reuse.md) P6. A batched product (`Session::matmul_dram_batched`:
attention's `P V` and `Q K^T`, a head an item) now takes the K-streamed 2-D blocks a head at a time where the model
beats its old plan on the units a head gets (`tensor::matmul_dram_batched_limited`, `TT_MATMUL_BLOCK` as for the 2-D
products). At a chunk of 512 over 8,192 positions a head's `P V` is `[512, 8192] @ [8192, 64]`: one output tile a job
before (`push_k_jobs`), `P` read once an output column and `V` once an output row (16 times), every partial through
GDDR; now a few blocks a head, each operand strip read once a block, the partials in L1. Bit for bit (`step229`
`batched_products_in_blocks_are_the_other_paths_bit_for_bit`, ttsim and card 0, with the chunks-reversed control).

`traced_generation_stream_ceiling`, SmolLM2-1.7B-Instruct, `TT_TILES=all`, `TT_GEN_MAX_LEN=8192`, `TT_GEN_PROMPTS=1000,7992`,
`TT_GEN_NEW=4`, `TT_GEN_SAMPLES=3`, `TT_GEN_CHUNKS=512`, F32 weights, release, card 0:

| | Before (`1792980549`) | Batched blocks (`1792992817`) |
|---|--:|--:|
| Prefill, 1,000 tokens | 386 ms | **375** (2,670 tokens/s) |
| Prefill, 7,992 tokens | 8.42 s | **6.62** (1,208 tokens/s) |
| Decode step after 7,992 | 52.6 ms | 52.5 |
| First build | 893 s | 569 |

## BF16 weight storage: half the bytes a decode step reads (2026-10-26, card 0)

[bf16-weight-storage.md](../completed-plans/bf16-weight-storage.md). Every 1.7B weight but the embedding table stored BF16
(`Llama::with_bf16_weights`, `TT_WEIGHT_STORAGE=bf16`), read by each product as its `B` from BF16 slots
(`record::GATHER_B_BF16`) and unpacked as BF16 (`SrcRoute::Tf32WithBf16B`): bit for bit the F32 step, since the
checkpoint is BF16 widened at load (gates `step232`-`step234`; SmolLM2-135M traced, all 30 layers, logits equal bit for
bit, `1792988204`).

`traced_generation`, `TT_GEN_MODEL=smollm2-1.7b-instruct`, `TT_TILES=all`, 512-position cache, release, card 0, 2 warmups
and 9 samples, the run's tokens checked against the logits path; burn-flex 1 sample (`TT_GEN_FLEX_SAMPLES=1`):

| | 32-token prompt | 128 | 256 | Run |
|---|--:|--:|--:|---|
| Decode step, F32 weights | 16.80 ms | 17.19 | (the check failed, below) | `1792990193` |
| Decode step, **BF16 weights** | **12.95 ms** | **13.35** | **14.13** | `1792989603` |
| First token, F32 / BF16 | 40.6 / **37.2** ms | 56.1 / **48.4** | -- / **83.4** | |
| Weight bandwidth, BF16 (3.43 GB a step) | 264 GB/s | 256 | 242 | |
| burn-flex decode step | 301 ms | 317 | 333 | `1792988644` |

- **23% off a decode step** (16.80 -> 12.95 ms at 32 tokens, 77 tokens/s), below F32's whole-step floor (~14.3 ms).
  Half the weight bytes did not halve the step: the weights now take ~7.3 ms at 469 GB/s, and the ~5.6 ms besides is
  the small ops and each op's fixed cost, which the weight stream used to hide. That is the next share (A5, and
  decode-to-bandwidth Phase 7).
- The stream-ceiling bench (BF16) agrees: 12.91 / 14.09 ms at 32 / 256 tokens.
- **Found and fixed, not from this work:** with F32 weights, the 256-token prompt's timed runs (`generate_tokens`)
  chose other tokens than its logits path (`generate`) from the second token on, every run (`1792990193`,
  `1792990624`), and the same on the committed `681a1fb` (`1792991297`, a worktree). `TT_COL_ONCE=0`,
  `TT_SOFTMAX_ROWS=0` and `TT_RESIDENCY=0` still failed (`1792991795`, `1792992204`, `1792993266`); `TT_BUSY_PREFETCH=0`
  passed (`1792992632`, card 1). Cause: decode attention's job (`attention::build_kernels`) laid its slots from `DATA`'s
  base but recorded only its inner products' and reductions' layouts as the op's L1 top, so a busy unit's weight
  prefetch, which lands above the tops the ops before its product recorded, read the next weights over attention's `K`
  and `V` slots at `Step(512)`. The job now records its slots' reach (gate `step209`
  `a_captured_job_records_the_l1_its_slots_reach`, watched failing: `0x28200` recorded against `0x34500` reached at 64
  positions). `681a1fb` with the fix passes, 16.77 / 17.15 / 18.04 ms (`1792993869`, card 1).

## The long-prompt softmax: a column read once a run, the statistics in the passes that make their input (2026-10-26, card 0)

Roadmap Track 1, "Next for long prompts: the data passes"; plan: [long-context.md](../plans/long-context.md), 1.H.
All runs: SmolLM2-1.7B-Instruct, `traced_generation_stream_ceiling`, `TT_TILES=all`, `TT_GEN_MAX_LEN=8192`,
`TT_GEN_PROMPTS=1000,7992`, `TT_GEN_NEW=4`, `TT_GEN_SAMPLES=3`, release, card 0.

**Where a long chunk's softmax went** (profile mode, `.ttinsn` on, before this work; a layer, unit 0's spans):

| Op | Chunk of 64 (`1792967661`) | Chunk of 512 (`1792968733`) | Kernel / data, chunk of 64 |
|---|--:|--:|--:|
| `SCALE_MASK_FILL` (block mask) | 475 us, 428 GB/s | 3,749 us, 434 GB/s | 12 / 417 us |
| `Max`, chunked (64 / 120 units) | 221 us, 346 GB/s | 1,764 us | |
| `CLAMP_MIN` | 10 us | 18 us | |
| `SUB_EXP` (column broadcast) | **673 us, 302 GB/s** | 5,128 us, 317 GB/s | 85 / 551 us |
| `Sum`, chunked | 208 us, 367 GB/s | 1,684 us | |
| `CLAMP_MIN` | 10 us | 17 us | |
| `DIV` (column broadcast) | **718 us, 283 GB/s** | 5,294 us, 307 GB/s | 103 / 583 us |

The scale and softmax were 55.4 of a 125.9 ms chunk-of-64 replay (44%) and 141 of 286 ms at 512 (49%; `attention/pv`
77 ms more).
- **`SUB_EXP` and `DIV` were data-bound, not compute-bound** (data 551 / 583 us against kernels 85 / 103). They moved
  `SCALE_MASK_FILL`'s bytes ~30% slower. Half their reads were the `[rows, 1]` column, read once an output tile
  (`READ_RUN_COL_AS_IT_LIES`): 64 small tiles read by 120 units.
- **The maximum and sum were full passes.** At 256 tiles a row is past one reduction run (219), so each streamed
  through GDDR in 16-tile continuations, one job a tile row (64 units at `c` = 64), with its clamp as an op of its own.

**What was built** (bit for bit; gates in [long-context.md](../plans/long-context.md) 1.H):
1. **A column read once a run** (`tensor::row_runs`, `TT_COL_ONCE=0` turns it off): a column broadcast's runs each
   keep to one tile row and read that row's one tile of `B` once into one slot (`kernel::Layout::b_once`). They are
   taken where a model of the busiest unit's transfers says they are cheaper than the runs they replace.
2. **The statistics in the passes that make their input** (`softmax::Mode::Written`, the default for
   `Session::softmax_rows`; burn-tt routes attention's softmax there on rows past one reduction run,
   `TT_SOFTMAX_ROWS=0` off, `1` on every row). One job a tile row in three passes:
   - pass 1: `SCALE_MASK_FILL` writing `s`, with the maximum;
   - pass 2: staged `SUB_EXP` writing `e` over `s`, with the sum;
   - pass 3: a staged `DIV` by the sum.
   The statistics are folded and clamped in L1, so no `CLAMP_MIN` op and no chunked reduction remain. The first
   `softmax_rows` (2026-10-25, slower) computed `SUB_EXP` twice and ran unstaged bodies (`Mode::Recompute`, kept).

**Measured** (medians, outputs validated by the bench):

| 1.7B prefill at 8,192 positions | Both off (`1792978171`, `1792978574`) | Column once, first rule (`1792976632`, `1792977031`) | Both, first rule (`1792975239`, `1792975910`) | **Both, costed rule** (`1792980190`, `1792980549`) |
|---|--:|--:|--:|--:|
| 1,000 tokens, chunks of 64 | 746.3 ms | 808.3 | 808.9 | **744.5** |
| 7,992 tokens, chunks of 64 | 12,062 ms | 11,584 | 11,407 | **10,925** (-9.4%) |
| 1,000 tokens, chunks of 512 | 399.4 ms | 394.1 | 393.9 | **386.2** (2,589 tokens/s) |
| 7,992 tokens, chunks of 512 | 9,840 ms | 9,197 | 8,464 | **8,421** (949 tokens/s, -14.4%) |
| Decode step after 7,992 tokens (64 / 512) | 53.32 / 53.25 ms | 55.91 / 55.94 | 55.93 / 55.88 | **52.56 / 52.59** |

- **The first rule cut every long-enough column op by rows at the fewest runs.** It ignored what the runs it replaced
  spread over: RMSNorm's division of a `[64, 2048]` chunk went from 120 units to 4, and a decode row's ops lost units
  the same way. That cost 8% at 1,000 tokens and 5% on the long-context decode step. Costing both run lists against
  the busiest unit (`row_runs`' `old`) keeps those spreads and recovers both.
- **Unchanged** (against the 2026-10-25 rows): the 512-position bench, prefill 40.62 / 166.64 ms and decode 16.80 /
  17.99 ms at 32 / 256 tokens (`1792981276`); ViT-Tiny traced 8.33 ms (`1792981450`); ResNet-18 traced 13.73 ms
  (`1792981455`).
- **Gates with the costed rule** (card 0): `--smoke` 1,213 of 1,213 (`1792981502`); `step188` (the native context:
  burn-flex's tokens, traced 12.31 s for the prompt and 8 tokens) and `step224` (`1792983113`).
- **Not done:** the mask is still read once a head (32 x 2 MB a layer at `c` = 64) in pass 1, and pass 2's in-order
  sum keeps one job a tile row, so a chunk of 64 runs the passes on 64 units (long-context.md 1.H, "left").

## Fused `.ttinsn` push from the host, the default (2026-10-25, card 0)

[ttinsn-push.md](../completed-plans/ttinsn-push.md). The math role's programs of 256 pushed words or more run as fused
`.ttinsn` code the host made, validated and ran against the program's expansion, placed in the program
cache; the runner invalidates its instruction cache once a run and calls it (`Session::set_ttinsn`, on by
default since this measurement, `TT_TTINSN=0` off). Bit for bit: gate `step231_ttinsn_push` (card 0,
`1792956507`), the model gates with it on (`1792958143`: `step188` at 8K against burn-flex and traced
against eager, `step165`, `step166`, `step209`, `step230`), `step12_mnist` and Burn's conformance on ttsim
(`target/conformance/1792958174`, the 52 listed and no other).

**What is push-bound, now measured.** The profile mode has the math role total each kernel's pushing, its
wait after pushing and the words it pushed (`ProfileOptions::push`); cycles a word near the runner's 3.3 is
push-bound, far more is a push stalled on a full FIFO. The 1.7B, 8,192 positions, a 1,000-token prompt in
chunks of 64 (profile `1792956684`; with fused code `1792957400`), the slowest unit's math role summed by label:

| Trace | Label | Push us | Words | Cycles a word |
|---|---|--:|--:|--:|
| `Step(1024)` | `float_matmul` | 7,193.7 | 19,712 | 493 |
| | `attention/softmax` | 796.2 | 76,160 | 14.1 |
| | `tt_rms_norm` | 217.4 | 40,320 | 7.3 |
| | `tt_silu_mul` | 136.4 | 32,640 | 5.6 |
| `Chunk { c: 64, len: 64 }` | `float_matmul` | 3,223.0 | 99,264 | 43.8 |
| | `tt_rms_norm` | 296.1 | 30,272 | 13.2 |
| | `attention/softmax` | 56.6 | 6,528 | 11.7 |

Nothing pushes at the runner's rate: staging `SUB_EXP` and `DIV` took what was push-bound. The products are
backend-bound. In profile-mode device time, fused code took a 64-token chunk's replay 5,388.8 -> 5,248.6 us
(-2.6%), at 512 positions 24,606 -> 23,956 (-2.6%), and the decode step 17,434.7 -> 17,351.0 (-0.5%), of it
RMSNorm 417.5 -> 375.6 us and `silu_mul` 283.8 -> 241.2.

**The model figures** (`per_kind_push_table`, all forms; `2.8 * pushed / backend`, 2.80 a body pushed word for
word): `SILU_MUL` same-shape 3,879 words a tile (2.80), decode row 487 (2.80); precise `GELU` 11,495 (2.80);
`SUB_EXP` and `DIV` by a column 0.36 and 0.38 (staged), by a row 1,827 and 1,990 (2.80, always unrolled); the
long transcendentals all at 2.80. The table had stopped at `BOOL_TO_I32` and left the fused kinds (`0x1f0`+)
out; it covers them now.

**Measured** (`cargo xtask bench --device 0 --release`, `TT_TILES=all`, medians, outputs validated by the
bench; off / on run IDs):

| Workload | Off | Fused | |
|---|--:|--:|--:|
| 1.7B prefill, 1,000 tokens, chunks of 64 (8,192 positions) | 765.7 ms | **746.4** | -2.5% |
| 1.7B prefill, 7,992 tokens, chunks of 64 | 12,268 ms | **12,055** | -1.7% |
| 1.7B prefill, 1,000 tokens, chunks of 512 | 415.8 ms | **399.8** (2,502 tokens/s) | -3.9% |
| 1.7B prefill, 7,992 tokens, chunks of 512 | 9,999 ms | **9,842** (812 tokens/s) | -1.6% |
| 1.7B decode step after 1,000 / 7,992 tokens (chunks of 512) | 25.73 / 53.55 ms | 25.53 / 53.23 | -0.8% / -0.6% |
| 1.7B prefill, 32 / 256 tokens (512 positions) | 41.83 / 171.72 ms | 40.61 / 166.81 | -2.9% |
| 1.7B decode step, 32 / 256-token prompt (512 positions) | 16.83 / 18.28 ms | **16.78 / 17.97** | -0.3% / -1.7% |
| ViT-Tiny 224x224 traced | 8.97 ms | **8.32** | -7.2% |
| ResNet-18 224x224 traced | 13.88 ms | **13.74** | -1.1% |

Runs: chunks of 64 `1792960668` / `1792961057`; chunks of 512 `1792961449` / `1792962530`; 512 positions
`1792963641` / `1792963811`; images `1792963983` / `1792963996` (burn-flex 106.0 / 105.5 ms ViT, 154.6 / 155.3
ResNet in the same runs). ViT gains most: its precise `GELU` is the most push-bound kernel in a model. Builds
take a little longer (the host fuses and checks each program once: chunks of 512 858 -> 878 s first build).
Nothing measured was slower, so the fused path is the default (`--smoke` with it, card 0: 1,210 of 1,210, `1792964273`).

## The long-context softmax: `SUB_EXP` and `DIV` push-bound, their row loops staged to replay (2026-10-25, card 0)

Roadmap Track 1, "Then the long-context softmax". All runs: SmolLM2-1.7B-Instruct, `traced_generation_stream_ceiling`,
`TT_TILES=all`, `TT_GEN_MAX_LEN=8192`, `TT_GEN_PROMPTS=1000,7992`, `TT_GEN_NEW=4`, 2 warmups and 3 samples, release,
after G2 (`ee1a078`).

**Where a long prompt's chunk goes now** (profile mode, `1792900837`, `Chunk { c: 64, len: 8192 }`, 161.9 ms a replay
under the profile's stamping): `attention/softmax` 78.2 ms (48%), `float_matmul` 30.9 (19%), `attention/pv` 20.5,
`attention/scale` 11.4 (7%), `attention/qk` 10.8. A layer's scale, mask and softmax, unit 0's spans:

| Op | us | Read / written | GB/s |
|---|--:|--:|--:|
| `SCALE_MASK_FILL` (block mask) | 475 | 136 / 67 MB | 428 |
| `Max`, chunked (`reduce_chunked`, `per` 256 > 219) | 221 | 72 / 4 MB | 346 |
| `CLAMP_MIN` | 10 | | |
| `SUB_EXP` (column broadcast) | **1,338** | 136 / 67 MB | 152 |
| `Sum`, chunked | 219 | 72 / 4 MB | 349 |
| `CLAMP_MIN` | 10 | | |
| `DIV` (column broadcast) | **1,447** | 136 / 67 MB | 141 |

- **`SUB_EXP` and `DIV` were push-bound, not GDDR-bound.** They move the bytes `SCALE_MASK_FILL` moves in under a third
  of the time. Their row bodies were 57 and 62 words, past the 32-entry replay buffer. So the role runner pushed every
  word of every row group: 1,939 and 2,102 words a tile, ~10 us a tile (`SCALE_MASK_FILL`'s 157 words replay).
  Together they were ~2.8 ms of a layer's 3.7 ms, ~42% of the replay: the `.ttinsn` trigger (push-bound SFPU above ~20%
  of device time, the model device-bound) fired.
- **The softmax as one op per tile row measured slower** (`tt_kernels::softmax`, `Session::softmax_rows`, gate `step230`,
  bit for bit on ttsim and card 0, `1792901932`). A job streams its row through L1 in three passes (scale and mask with
  the maximum, `SUB_EXP` with the sum, `SUB_EXP` again with `DIV`), the statistics kept in L1. That cuts traffic from
  ~11 score passes to 5 but computes `SUB_EXP` twice. At `c` = 64 it also has 64 jobs for 120 units, on kernels that are
  compute-bound. 7,992 tokens **15.24 -> 19.82 s** at chunks of 64 (`1792902315` -> `1792901944`), **12.58 -> 13.23 s**
  at 512 (`1792903237` -> `1792902720`); 1,000 tokens 841 -> 909 and 474 -> 488 ms. Kept opt-in (`TT_SOFTMAX_ROWS=1`).
- **The bodies staged to replay** (`sfpu::ops::staged`). `SUB_EXP` is three row loops: the subtraction and
  `exp`'s reduction; the polynomial; the range checks. `DIV` is four: the large-divisor scaling, the reciprocal's steps,
  its specials, the divide. Each stage is the same instructions in the same order on the same registers; what a later
  stage reads goes through free `Dst` rows raw (`Int32`). So it is bit for bit the one loop (unit gate
  `staged_programs_are_the_body_bit_for_bit` over the specials, a stage's row swapped watched failing). Every stage
  replays, and row-limited programs (decode's rows) keep the one loop, unrolled anyway. Card 0 gates: `step200`,
  `step206`, `step209`, `step230`, `step32` (`1792939846`); `step183`, `step185`, `step187`, `step188` against burn-flex
  (`1792941361`); `step12_mnist` goldens on ttsim.

| 1.7B prefill at 8,192 positions | Before (`1792902315`, `1792903237`) | Staged (`1792939867`, `1792940254`) |
|---|--:|--:|
| 1,000 tokens, chunks of 64 | 840.8 ms | **766.6** |
| 7,992 tokens, chunks of 64 | 15,244 ms | **12,281** (-19.4%) |
| 1,000 tokens, chunks of 512 | 473.9 ms | **415.4** (2,407 tokens/s) |
| 7,992 tokens, chunks of 512 | 12,582 ms | **9,998** (799 tokens/s, -20.5%) |
| Decode step after 1,000 / 7,992 tokens | 25.94 / 54.91 ms | 25.69 / 53.66 |

- **Decode unchanged:** the defaults (512-position cache, 32 / 256-token prompts, 9 samples) give **16.80 / 18.23 ms**
  (`1792946169`) against 16.76 / 18.17 (`1792711476`): a decode row's programs are row-limited, and keep the one loop.
- Gates after the row-limited exception, card 0 (`1792943736`): `step200`, `step209`, `step230`, `step224` (traced equal
  to eager at 32K), `step227`, and `step188::the_native_context_agrees_with_flex` (2,138 s; at 1,800 s it timed out in
  burn-flex's 1,472 s reference, `1792941361`).
- Burn's conformance on ttsim (`cargo xtask conformance --release`, `target/conformance/1792946421`): 2,973 of 3,025,
  the 52 listed failures and no other.

## Residency plans over reused GDDR (2026-10-24, card 0)

[long-context.md](../plans/long-context.md) 1.G G2. A capture that reuses its own tensors' GDDR is planned for L1
residency again: the planner charges each access to the tensor its address held at that op. Before, a chunk capture
that reused was not planned. `traced_generation_stream_ceiling`, 1.7B, `TT_TILES=all`, `TT_GEN_MAX_LEN=8192`,
`TT_GEN_PROMPTS=1000,7992`, `TT_GEN_NEW=4`, 2 warmups and 9 samples, release, after the blocked products (`5ae40a2`).
"Unplanned" is `TT_RESIDENCY=0`, which also leaves the decode steps unplanned; its prefill is the chunks as they ran
before G2.

| Chunks of 64 | G2 (`1792873151`) | Reuse, unplanned (`1792873658`) | Planned, no reuse (`TT_CHUNK_REUSE=0`, `1792874014`) |
|---|--:|--:|--:|
| Prefill, 1,000 / 7,992 tokens | **841.4 / 15,244 ms** | 853.3 / 15,432 | 841.4 / 15,243 |
| GDDR free after the build | **17.70 GB** | 17.68 | 2.00 |
| Build, first / second | 224.3 / 68.4 s | 91.8 / 47.7 | 230.0 / 70.9 |
| Decode step after 1,000 / 7,992 | 26.01 / 54.91 ms | 23.69 / 53.82 | 26.01 / 54.87 |

| Chunks of 512 | G2 (`1792875893`) | Reuse, unplanned (`1792875430`) |
|---|--:|--:|
| Prefill, 1,000 / 7,992 tokens | **474.0 / 12,580 ms** | 484.3 / 12,629 |
| GDDR free after the build | 15.07 GB | 15.10 |
| Build, first / second | 893.3 / 133.3 s | 135.2 / 91.6 |

- **The plan was the slowdown:** without it a chunk is 1.4% / 1.2% slower at 64 (p10-p90 under 0.1%), 2.1% / 0.4% at
  512. G2 matches the planned capture without reuse to 0.1% while it frees 15.7 GB more.
- **The first build pays:** a planned chunk trace is captured twice (a plan pass and the planned capture), and the host
  expands every move of its graph three times (the plan, each op's check, the verify). At 512 the first build took
  893 s, just under `cargo xtask bench`'s default 900 s limit (`1792874529` timed out at it); a second build applies
  the cached plans.
- **One planned capture is refused in every planned build,** with or without reuse ("op 34 is laid out unlike the plan
  pass's"), and captured plainly; it predates G2.
- **Decode is 1-2 ms faster with `TT_RESIDENCY=0`** at 8,192 positions (23.69 against 26.01 ms after 1,000 tokens).
  G2 does not touch the steps; not yet looked into.

## Prefill products that reuse their operands (2026-10-24, card 0)

[prefill-operand-reuse.md](../plans/prefill-operand-reuse.md) Step 1: a job owns an `mb x nb` block of output tiles and
streams `K` in chunks of `kq` tiles, its FP32 partials in L1 between chunks, each chunk's reads under the chunk before's
compute; each output's block of each role is stored once and repeated by the runner (P1b). Bit for bit the other
paths (`step229`, ttsim and card 0, `1792855491`, `1792857062`). All runs release, every tile, TF32/HiFi4.

**The products** (`matmul_throughput`, `TT_MATMUL_SHAPES`, traced replay, 2 warmups and 7 samples; each replay equal to
the eager product, which equals exact integer arithmetic on a grid). Off `1792857503`, `TT_MATMUL_BLOCK=auto`
`1792857489`, same build:

| Product | Off | Blocked | GDDR read, blocked |
|---|--:|--:|--:|
| `gate\|up` `[64,2048]@[2048,16384]` | 3.40 TFLOPS | **5.01** | 194 GB/s |
| `gate\|up` `[512,2048]@[2048,16384]` | 4.89 | **14.06** | 211 |
| `gate\|up` `[2048,2048]@[2048,16384]` | 5.21 | **18.23** | 339 |
| `down` `[64,8192]@[8192,2048]` | 1.57 | **2.23** | 142 |
| `down` `[512,8192]@[8192,2048]` | 2.73 | **7.07** | 225 |
| `down` `[2048,8192]@[8192,2048]` | 2.80 | **10.06** | 209 |
| `qkv` `[512,2048]@[2048,3072]` | 3.15 | **5.86** | 171 |
| `o` `[512,2048]@[2048,2048]` | 2.69 | **4.21** | 134 |

- **No longer GDDR-bound.** Fixed blocks on the `m` = 2048 products (`1792855574`-`1792855639`, unrolled;
  `1792857227`-`1792857286`, looped): blocks of 24-64 outputs read 120-340 GB/s and are compute-bound (8x8 `gate|up`
  15.48 TFLOPS); blocks of 8-12 read ~400-440 GB/s and are read-bound (`[2,16,4]` 9.20).
- **What a pair and a reload cost** (a `4 x 6` block of `down` at `m` = 2048, `kq` 1 / 2 / 4 / 8: 6.77 / 7.80 / 8.12 /
  8.66 TFLOPS, 5.07 / 4.40 / 4.23 / 3.97 ms a unit's two jobs): **~3-5 us a chunk** for 24 outputs' reloads and packs
  and its batch (~0.15 us an output), and **~0.4-0.6 us a K-tile pair** (540-810 cycles against HiFi4's 64). The pair
  is what binds now: ~16-20 TFLOPS on 120 units.
- **Looped and unrolled programs run alike** (`[6,5,6]` 14.55 against 14.47 TFLOPS); looped, a role is under 400 words
  whatever the block, unrolled the unpack role is ~130 words an output (8x8 does not fit `PROGRAM_MAX`).

**The 1.7B's prefill** (`traced_generation_stream_ceiling`, `TT_GEN_MAX_LEN=8192`, `TT_GEN_PROMPTS=1000,4000,7992`,
`TT_GEN_NEW=4`, 2 warmups and 3 samples, host time of the prompt's chunks and the first token):

| | Before (`1792809505`, chunks of 64) | Chunks of 512, off (`1792856587`) | Chunks of 64, blocked (`1792857529`) | Chunks of 512, blocked (`1792858000`) |
|---|--:|--:|--:|--:|
| 1,000 tokens | 1,236 ms | 1,012 | 853 | **477** (2,095 tokens/s) |
| 4,000 tokens | 6,812 | 5,845 | 5,289 | **3,702** (1,081) |
| 7,992 tokens | 18,327 | 16,879 | 15,290 | **12,588** (635) |
| Build, first / second | 213.5 / 69.3 s | 181.1 / 112.5 | 127.8 / 58.1 | 174.2 / 104.2 |

- **Chunks of 512 now pay:** a chunk's products reuse their operands, so a larger `m` buys rate (`m` 64 -> 512:
  `gate|up` 5.0 -> 14.1 TFLOPS) where before it bought only fewer chunks.
- **Chunks of 512 need the looped kernel:** unrolled, the capture was refused ("a list's programs do not fit the
  program cache ... the list needs 54176 bytes in 9 programs; the capture in progress holds 133712 of its 245760
  bytes", `1792856420`).
- **What is left at 7,992 tokens** is mostly attention over the prefix (the softmax's passes over the scores: 42% of a
  64-token chunk at 8,192 positions before, `1792815504`): the fused long-context softmax is the next lever.

## GDDR reused within a capture (2026-10-24, card 0)

[long-context.md](../plans/long-context.md) 1.G. `traced_generation_stream_ceiling`, 1.7B, `TT_TILES=all`,
`TT_GEN_MAX_LEN=8192`, `TT_GEN_PROMPTS=1000,7992`, `TT_GEN_NEW=4`, 2 warmups and 3 samples, release.

| | No reuse, chunks of 64 (`1792816593`) | Chunk captures reuse (`TT_CHUNK_REUSE=1`, the default since), 64 (`1792817025`) | Reuse, chunks of 512 (`1792817342`) |
|---|--:|--:|--:|
| GDDR free after the build, all / fullest channel | 2.10 / 0.26 GB | **17.78 / 2.22** | 14.79 / 1.85 |
| Build, first / second | 226.3 / 70.5 s | 126.9 / 56.0 | 182.5 / 112.9 |
| Prefill, 1,000 tokens | 1,236 ms | 1,255 | **1,011** |
| Prefill, 7,992 tokens | 18,323 ms | 18,438 | **16,877** |
| Decode step after 1,000 / 7,992 | 26.07 / 54.87 ms | 25.98 / 54.98 | 26.05 / 54.92 |

- The 1.7B's chunk traces held ~15.7 GB of intermediates (every layer's scores, a trace a length); reused, each holds
  about one layer's. Without it, a 512-token chunk's capture at 8,192 positions needs ~48 GB.
- `step188` (card 1, `1792815355`, no reuse): 0.34 GB free after its build, 26.85 GB once its traces are released.
- A 512-token chunk is only 1.09-1.22x faster: its products run at the same GDDR-bound rate as a 64-token chunk's
  ([below](#how-much-of-the-cards-compute-a-long-prefill-uses-2026-10-24-card-0)).

## How much of the card's compute a long prefill uses (2026-10-24, card 0)

Asked: with prefill chunks this large, is the card's compute saturated? No. Peak is the scoreboard's derived ~166 TFLOPS
(HiFi4 on 120 tiles; not measured). FLOPs from the 1.7B's shapes: a 64-token chunk's projections 206.4 GFLOP, its
`qk` and `pv` 51.5 GFLOP each at 8,192 positions (computed over the whole prefix, masked positions included).

- **A whole prefill** (`1792809505`, the D2+D3 bench, 8,192-position cache, chunks of 64):

  | Prompt | TFLOP issued (causal, useful) | Time | TFLOPS issued (useful) | Of ~166 |
  |---|--:|--:|--:|--:|
  | 1,000 tokens | 3.4 (3.3) | 1.236 s | 2.78 (2.69) | 1.7% |
  | 4,000 | 15.1 (14.5) | 6.812 s | 2.22 (2.12) | 1.3% |
  | 7,992 | 34.3 (32.0) | 18.327 s | 1.87 (1.75) | 1.1% |

- **Inside a chunk** (profile mode, `1792815504`; device spans, medians over replays):

  | `Chunk { c: 64, len }` | Replay | Projections | `qk` | `pv` | softmax (6 ops a layer) | scale and mask |
  |---|--:|--:|--:|--:|--:|--:|
  | `len` 1,024 | 82.1 ms | 59.7 ms (3.46 TFLOPS) | 1.5 ms | 2.8 ms | 11.7 ms | 1.1 ms |
  | `len` 8,192 | 186.5 ms | 55.3 ms (**3.73 TFLOPS**, 2.2%) | 10.9 ms (4.75, 2.9%) | 20.6 ms (2.51, 1.5%) | **78.3 ms** (42%) | 11.4 ms |

  The projections' span is 4% kernels and 91% data: they read 20.4 GB a chunk for 6.9 GB of weights (`B` 13.5 GB,
  read once a 32-row tile row; `A` 6.8 GB, once a column block) at 369 GB/s. The softmax's SFPU ops move the
  `[32 x 64, 8192]` scores (67 MB a tensor, six passes a layer) at 172 GB/s, 29% kernels.
- **The products at prefill shapes, by `m`** (`matmul_throughput`, `TT_MATMUL_SHAPES`, every tile, TF32/HiFi4, traced
  replay, 2 warmups and 7 samples, `1792816512`):

  | Product | `m` 64 | 256 | 512 | 1,024 | 2,048 |
  |---|--:|--:|--:|--:|--:|
  | `gate\|up` `[m,2048]@[2048,16384]` | 3.37 TFLOPS (264 GB/s) | 4.78 (374) | 4.97 (389) | 5.14 (403) | **5.22** (409) |
  | `down` `[m,8192]@[8192,2048]` | 1.56 (199) | | 2.76 (352) | | **2.82** (360) |

- **What it says:** a product's GDDR traffic grows with `m` as fast as its work (`B` re-read `m / 32` times), so the rate
  plateaus where GDDR does, at ~3% of the Matrix Unit's peak whatever the chunk size. Larger chunks (1.G) save the
  per-chunk fixed cost and GDDR, not compute; the lever is operand reuse in the product (each unit holding `A` and
  `B` strips and streaming `K`, then multicast along the grid: roadmap, "Prefill products that reuse their operands"),
  and for long prefixes the softmax's passes over the scores (a fused or flash prefill attention).

## A long prompt's prefill: chunks attend to a prefix, the GQA mask read as a block (2026-10-24, card 0)

[long-context.md](../plans/long-context.md) D2 and D3. `traced_generation_stream_ceiling`, 1.7B, `TT_TILES=all`,
`TT_GEN_MAX_LEN=8192`, chunks of 64, `TT_GEN_PROMPTS=1000,4000,7992`, `TT_GEN_NEW=4`, release, 2 warmups and 3 samples
(`TT_GEN_SAMPLES=3`; the conditions line prints the default 9), host time of `generate_tokens`' first token (the
prompt's chunks and the token read back).

| | Before (`1792808294`) | Mask as a block, D3 (`1792809099`, `TT_GEN_PREFIXES=none`) | And a prefix, D2 (`1792809505`) |
|---|--:|--:|--:|
| Prefill, 1,000 tokens (16 chunks) | 4,689 ms | 2,987 | **1,236** (809 tokens/s) |
| Prefill, 4,000 tokens (63 chunks) | 18,463 | 11,759 | **6,812** (587) |
| Prefill, 7,992 tokens (125 chunks) | 36,626 | 23,328 | **18,327** (436) |
| A chunk | ~293 ms at every start | ~187 | follows its prefix |
| Decode step after 1,000 / 4,000 / 7,992 tokens | 26.03 / 36.80 / 54.80 ms | 26.02 / 36.82 / 54.91 | 25.96 / 36.91 / 54.91 |
| Build, first / second | 179.3 / 61.8 s | 139.2 / 39.7 | 213.5 / 69.3 |

- **The mask's row gather was 36% of a chunk** (293 -> 187 ms): `expanded` built a `(0, row)` list of `kv_heads R` rows
  for the `[1, 1, 64, 8192]` mask against `[1, 32, 64, 8192]` scores in every layer, ~25 M read entries a chunk. Read as
  a block (`Broadcast::Block`: plain `READ_RUN`s over the mask's own grid, wrapping every 64 rows) it is a few records a
  run.
- **A prefix** (`Shapes::chunk_len`: the smallest step length holding the chunk's rows) cuts each chunk to its context:
  1,000 tokens 2.4x, 7,992 1.3x (half its chunks still attend to all 8,192). The build captures a chunk trace a length
  (8 at 8,192), +54% build time (accepted).
- Bit for bit throughout (gates `step187`, `step227`, `step224`, `step188`). Next for long prompts: larger chunks, which
  need a capture to reuse GDDR (it holds every layer's scores), and the attention composition's own cost at long
  prefixes.

## The 1.7B at 8,192 positions from a 7,992-token prompt (2026-10-24, card 0)

`step188_smollm2_1_7b::the_native_context_agrees_with_flex`, run `1792800061`, release, every tile, one run (a gate,
not a benchmark: no warmups). `Shapes::new(8192, &[64])`: 125 chunks of 64 tokens, each attending to all 8,192
positions, then 8 decode steps.

| | Prompt (7,992 tokens) and 8 tokens |
|---|--:|
| burn-flex, host (`generate_fixed`, one core busy) | 1,846.7 s |
| burn-tt, traced | **38.7 s** |

The tokens are the same; the largest logit difference 0.166 on 33.7. The prefill is ~0.3 s a chunk: every chunk attends to
the whole cache through the composition (D2 and flash prefill are open), which a timed benchmark should measure next.

## The 1.7B at its native 8,192 positions (2026-10-23, card 0)

[long-context.md](../plans/long-context.md): `traced_generation_stream_ceiling`, `TT_TILES=all`, `TT_GEN_MAX_LEN=8192`,
`TT_GEN_PROMPTS=32,1000`, `TT_GEN_NEW=16`, release, 2 warmups and 9 samples, run `1792793709` (before: refused at
2,048 and 8,192, `1792789393`, `1792789257`).

| | 512-position cache (`1792763914`) | 8,192-position cache |
|---|--:|--:|
| Build, first / second | | 234.7 s / 72.5 s |
| Decode step, 32-token prompt (`Step(64)`, the fused attention op) | 16.81 ms | **17.00 ms** |
| Decode step, 1,000-token prompt (`Step(1024)`, attention as the composition) | | **25.98 ms** |

- The first build's time is the eager warm-up of every bucket at 8,192 positions; the second build captures only.
- One trace's residency-planned capture was refused ("op 34 is laid out unlike the plan pass's") and captured plainly.
- Past the fused op's limit (512 positions at `head_dim` 64) attention costs ~9 ms more a step: flash-decode's case.

## Flash-decode's probe: a head's positions in two halves (2026-10-23, card 0)

[split-k-and-flash-decode.md](../proposals/split-k-and-flash-decode.md), P0 of its plan: before any exchange is built,
time each head's attention as two halves of its positions on two units, with nothing exchanged between them
(`tt_kernels::attention::probe_split`; the result is then wrong, its time is the point). Release, every tile
(`TT_TILES=all`), 2 warmups and 9 samples.

- **Isolated** (`silicon_probe_attention_rows::attention_rows_split_in_half`, 32 heads of `head_dim` 64, one query row,
  nothing else reading GDDR; `1792787552` and its rerun):

  | Positions | K and V | Today, 32 units | Halves, 64 units | One half a head, 32 units |
  |--:|--:|--:|--:|--:|
  | 128 | 2.10 MB | 33.2 us | 32.3 | 26.2 |
  | 256 | 4.19 MB | 47.6 | 39.1 | 33.0 |
  | 512 | 8.39 MB | 80.6 | 60.0 | 47.8 |
  | 1024 | 16.78 MB | does not fit L1 | 105.9 | 80.7 |
  | 2048 | 33.55 MB | does not fit | does not fit | does not fit |

  Today's op costs ~18 us fixed plus ~4.3 GB/s a unit. A half on 64 units is slower than the same half on 32 (60.0
  against 47.8 us): a unit reads slower as more read, as in the balanced deal.
- **In a 1.7B step** (`traced_generation_stream_ceiling`, `TT_PROBE_ATTENTION_SPLIT=1`, every length split):

  | | 32 / 256-token prompts | Run |
  |---|--:|---|
  | today | 16.81 / 18.19 ms | `1792788575` |
  | halves, no exchange | 17.08 / 17.71 | `1792788725` |

  At `Step(512)` (the 256-token prompt) the halves save 0.47 ms, **19.7 us a layer before any exchange**. At `Step(64)`
  / `Step(128)` they cost 0.27 ms.
- **What it says:** the bit-for-bit split (five exchanges: a run's pre-fold maximum and sum, the head's maximum and
  `l` back, the partial `pv` chain) and the proposal's variant A (three) both start from those 19.7 us, so neither
  clears the probe's stop rule (≥ 20 us a layer after the exchanges). A5 stays parked.
- **What it found besides:** today's job does not fit L1 past 512 positions (`attention::fits`), so a longer cache's
  decode runs attention as the composition. Halves fit to 1024. That, not the speed at 512, is what a split would buy
  (revisit with a context past 512).

## A product's units metered, and a balanced deal (2026-10-23, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8, "A product's longest unit". 1.7B, every tile
(`TT_TILES=all`), release, `traced_generation_stream_ceiling`, 2 warmups and 9 samples, validated.

- **The meter** (no behaviour change): `trace::OpRecord::unit_bytes` (each unit's `OpBytes`, its own entries and its
  lists read ahead; they sum to the op's, gate `step216`), joined in `skew.tsv` (`span_mb`, `ahead_mb`, `span_gbps`)
  and in `summary.md`'s "Units against each other" (the slowest unit's MB and GB/s in its span, and the span's bytes at
  469 GB/s).
- **What it shows** (`Step(64)`, profile `1792762439`, per layer, medians):

  | Product | Span us | Barrier us | In span / ahead MB | Span at 469 GB/s | Units |
  |---|--:|--:|--:|--:|---|
  | `qkv` | 54.3 | 33.6 | 0 / 51.1 | 0 | all read ahead |
  | `o` | 22.7 | 5.0 | 0 / 17.0 | 0 | all read ahead |
  | `gate\|up` | 231.9 | 13.4 | 80.9 / 55.4 | 172.6 | 0-47 1.33 MB each (5 columns) at ~6.0 GB/s, 48-63 1.07 MB; 64-103 none, done in 13 us |
  | `down` | 172.0 | 3.6 | 46.9 / 21.3 | 99.9 | 0-23 a whole column (1.07 MB) at 6.8 GB/s; 64-103 half a column, 79 us |
  | the head (once) | 830.5 | 68.4 | 359.9 / 55.4 | 767.3 | 0-63 5.4-5.7 MB at 7.2 GB/s; 64-103 none |

- **The balanced deal** (`Session::set_balanced_deal`, `TT_BALANCED_DEAL=1`; host only): where a `K`-whole product's
  own units would run more than a round, the columns left after the first round and the prefetching units' jobs are
  dealt over both, the remainder on the prefetching units. Bit for bit (`step205`
  `balanced_deals_replay_as_the_ops_run_fresh`, ttsim and card 0; card 0 with it on, 51 of 51, `1792763568`, `step188`
  bit for bit).

  | | Step, 32 / 256-token prompts | Run |
  |---|--:|---|
  | off | 16.81 / 18.21 ms | `1792763914` |
  | on | 16.86 / 18.21 | `1792764065` |

  Profile with it on (`1792764360`): `gate|up` 231.9 -> **229.4 us**, every one of its 104 units now reading 0.80 MB in
  the span, but at 4.2-5.1 GB/s, not 6.0 (units 0-23 190 us median, 212 at most; 64-103 155 / 171), and its barrier 13
  -> 86 us; the head **830 -> 925 us** (104 readers at 4.1-4.5 GB/s each, against 64 at 7.2).
- **What it says:** a unit's rate falls about as the readers grow, so the span's aggregate rate stays where it was
  (`gate|up` 349 -> 353 GB/s over its span, ~380 while its units read; the head 433 -> 389). The longest unit does not
  bind; the aggregate rate inside the span does, and more readers lower it. A column (266 KB, ~60 us at a unit's
  rate) is too coarse to even out the low-numbered units' slower service. Not the default.

## Layer sub-traces: stored bodies and calls (2026-10-23, card 0)

[layer-sub-traces.md](../completed-plans/layer-sub-traces.md). Every tile (`TT_TILES=all`), release, the defaults otherwise, 2
warmups and 9 samples, validated; off and on (`TT_SUB_TRACES=1`) in the same build.

| Workload | Off | On | Runs |
|---|--:|--:|---|
| 1.7B decode step, 32 / 256-token prompts (`traced_generation_stream_ceiling`) | 16.77 / 18.19 ms | **16.94 / 18.33** | `1792734860`, `1792735010` |
| 1.7B decode step, 32 / 128 / 256 (`traced_generation`) | 16.81 / 17.27 / 18.20 | 16.96 / 17.40 / 18.33 | `1792735170`, `1792735711` |
| 135M decode step, 32 / 256 | 7.71 / 9.14 | 7.76 / 9.23 | `1792736431`, `1792736481` |
| ResNet-18 traced forward | 14.18 | 14.22 | same |
| ViT-Tiny traced forward | 9.25 | 9.24 | same |
| 1.7B stream ceiling second build | 12.77 s | 12.04 s | `1792735170`, `1792735711` |

- **Trace streams in GDDR, 1.7B, 512-position cache** (`traced_generation`):

  | Trace | Off | On |
  |---|--:|--:|
  | `Step(64)` (each of 64-512 alike) | 19.3 MB | **4.9 MB** |
  | `Chunk(64)` | 107.4 MB | **20.6 MB** |
  | `Chunk(128)` | 174.8 MB | **27.7 MB** |
  | `Chunk(256)` | 315.6 MB | 315.6 MB |
  | All | 675.0 MB | **383.6 MB** |

  No unit made a body in `Chunk(256)`. Why is not reported by this bench; its tables are the likely cause (126
  entries at most; `Chunk(64)`'s reach 90).
- **What each unit stores** (the space report's `SUBTRACE` lines, the planned captures):
  - 1.7B decode: 104 of 120 units call 22-23 of 23 layers (the others run no repeated op), layers 528,218 entries ->
    bodies 22,966 + tables 52,888 + kept 18,846, **5.6x**.
  - 1.7B prefill `Chunk(64)`: **8.4x**.
  - 135M decode: 114 of 120 units, 28 repeats of 19 ops, 4.5x.
  - 135M `Chunk(64)`: 6.5x.

  A tensor reference costs two table entries, so the tables are most of what is left. Slots taking the same tensor
  in every layer share one argument (2.8x -> 5.6x on the 1.7B decode).
- **Why slower:** a body read from GDDR is fetched once a call, as often as the layer it replaces, and each call adds
  its table's read and a re-read of the rest of its chunk (the stream's own chunks, now shorter, are not fewer than a
  layer's body chunks saved). The fetches a resident body would take off the critical path were 0.23 ms a step
  (planned-l1-residency 5a), so residency could at best win back that, less the table reads.
- **Found by the first card run:** a unit that runs none of the repeated ops was given an empty body, which the mover
  refuses, and every unit then waited at a barrier for its arrival (now `NoBody::Empty`; the host's emulation of the
  stored layout refuses what the mover refuses). The operating notes say how it was read
  ([silicon-operating-notes.md](silicon-operating-notes.md#a-stalled-replay-what-to-read-2026-10-23-card-0)).

## Room for a second job's `B`: the trace arena and second jobs (2026-10-23, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8, P3 and R1-R2. 1.7B, every tile (`TT_TILES=all`),
release, `traced_generation_stream_ceiling`, 2 warmups and 9 samples, validated; decode step at 32 / 256-token prompts.

| Configuration | Step | Run |
|---|--:|---|
| defaults | 16.76 / 18.17 ms | `1792711476` |
| trace arena (`TT_TRACE_ARENA=1`) | 16.78 / 18.15 | `1792719606` (off in the same build: 16.78 / 18.16, `1792719760`) |
| trace arena, second jobs on every `Slots` product | 17.25 / 18.66 | `1792721521` (without: 16.76 / 18.17, `1792721671`) |
| trace arena, second jobs where the busy units run more than a round | 17.18 / 18.54 | `1792723098` (without: 16.77 / 18.14, `1792723249`) |

- **Profiles** (`Step(64)`, `--profile`): without second jobs `1792722444` (16.25 ms a replay: products 12.43 ms,
  barriers 2.27, 3,480 MB read ahead); with them on every `Slots` product `1792721989` (16.66: products 12.88, barriers
  3.27, 3,746 MB ahead; `qkv` 51 -> 80 us a layer, `o` 22 -> 33, `gate|up` ~flat, `down` 171 -> 159); with them only
  where the busy units run more than a round `1792723545` (16.66: `gate|up` 231 -> 245 us, 66.0 MB of its 136.3 ahead
  against 55.4).
- **Why it does not pay:** where a product's weights were already read ahead whole (`qkv`, `o`), a second job is only
  compute an idle unit adds to the span; where they were not (`gate|up`), the span is the busy units' longest deal (7
  columns of 432 over 64 units), which 40 columns more on idle units do not shorten (392 still leaves units at 7), and
  the extra reads ahead contend with theirs. More room for `B` a unit does not shorten the step now.

## The mailboxes packed: the L1 map before room for a second `B` (2026-10-22, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8, "Room for a second job's `B`", H0 and M2. Every tile
(`TT_TILES=all`), release, the defaults, 2 warmups and 9 samples, validated.

| Workload | Before (`1792702009`) | After (`1792711476`, `1792711624`, `1792711671`) |
|---|--:|--:|
| 1.7B decode step, 32 / 256-token prompts (`traced_generation_stream_ceiling`) | 16.79 / 18.20 ms | **16.76 / 18.17** |
| 135M decode step, 32 / 256 | 7.61 / 9.10 (`1792679220`) | 7.62 / 9.09 |
| ResNet-18 traced forward | 13.94-14.13 | 14.14 |
| ViT-Tiny traced forward | 9.21 | 9.20 |

- **The space report's baseline** (H0, `need` beside `top`, `1792702009`): a step's products reach the arena's top
  (819,200 of `DATA` with the 96 KiB region) and need 807,040 (their probe floor); `down` 578,240; the row scatter and
  select 208,000; RoPE's and the mask's block copies 532,480; RMSNorm's packed row 266,240; attention 33,280.
- **A first form gave `DATA` the 88 KiB** (`0x20000..0x116000`): bit for bit on card 0 (31 of 31 model gates,
  `1792706003`) and 16.73 / 18.15 ms (`1792708053`), but every choice sized from the arena moved: a `K` = 1024 product's
  block (6 columns, its residency cap 97,984 -> 50,816 bytes), an element-wise op's run lengths (36-37 tiles, whose
  layouts met in one half), `[512]^3`'s blocks, and on one tile a traced 135M's column sums, whose programs no longer fit
  beside its traces (`--smoke` `1792706348`, 2 failed). Kept instead: `DATA` unchanged, the room capture-only.

## Each unit's own prefetch anchor (2026-10-22, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8, "The GDDR idle before `o`". 1.7B, every tile
(`TT_TILES=all`), release, the defaults, `traced_generation_stream_ceiling`, 2 warmups and 9 samples, validated; decode
step at 32 / 256-token prompts.

- **What changed:** every prefetch was anchored at the last weight-streaming product, so `gate|up`'s reads waited for
  `o`'s barrier even on units that sat `o` out (24-63 take no `o` job; 104-119 run nothing). Now each unit is anchored
  at the last such product it took part in (`Session::set_prefetch_anchor`, `PrefetchAnchor::Own`):
  - an idle unit's `PREFETCH` list waits for its own anchor's barrier;
  - a busy unit's `BUSY_PREFETCH` list moves back as far as its anchor, but never across an op that planned into its
    ring or did not plan at all (`busy_start`).

  Two guards came with it. A `B` the capture allocated or wrote in place is never read ahead; that hole was latent
  under the old anchor too. Probe units are never taken.
- **Measured:**

  | Anchor (idle prefetch units) | ms | Run |
  |---|--:|---|
  | last (40), before | 16.86 / 18.33; 16.87 / 18.29 | `1792694419`, `1792695646` |
  | **own (40)** | **16.80 / 18.21; 16.79 / 18.20** | `1792694569`, `1792695341` |
  | own, the longest-idle units first (40) | 17.13 / 18.67 | `1792694718` |
  | own (48 / 56 / 32) | 17.15 / 18.54; 17.30 / 18.59; 16.84 / 18.24 | `1792694880`, `1792695030`, `1792695180` |

  The other traced workloads, own against last (`1792695341`, `1792695646`):
  - the 135M decode step is 7.62 / 8.31 / 9.10 against 7.61 / 8.28 / 9.07 ms (0.1-0.3% slower);
  - prefill is unchanged;
  - ResNet-18 is 14.12 against 14.14, and ViT-Tiny 9.18 against 9.21 (no packed products, so no anchors).
- **The profile** (`Step(64)`, `1792696105`, against `1792678073`): a layer is 661.6 -> 657.3 us.
  - `gate|up` 235.2 -> 231.7 and `down` 178.9 -> 172.8.
  - RoPE, the row scatter, `o` and `silu_mul` are each 0.5-1.4 us slower: they now run under `gate|up`'s reads.
  - The weights stream at 429 GB/s (426).
  - **The bytes read ahead are unchanged** (3,480 MB; `gate|up`'s 55.4 MB): the anchor moves the same reads earlier
    but cannot add reads.
- **What it says:**
  - A unit holds one job's `B` (one ring in its arena), so the window before `o` carries what units 24-63 already
    read after `o`, sooner. It cannot carry more.
  - Idle units added to fill it (48, 56, or the longest-idle first, which takes units 104-119 for `o`) cost the
    small ops more than they give.
  - The window is bound by L1, as the Phase 8 probe predicted ("~0.6 ms a step for every 100 KB a unit freed").
  - **On by default** (`TT_PREFETCH_ANCHOR=last` restores the old anchor): 0.08-0.11 ms on the 1.7B, against the
    135M's 0.01-0.03.

## A column's `K` chain handed between two units (2026-10-22, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8, "The stream's rate", the lever after `down` prefetched.
1.7B, every tile (`TT_TILES=all`), release, the defaults otherwise, `traced_generation_stream_ceiling`, 2 warmups and 9
samples, validated; decode step at 32 / 256-token prompts.

- **What changed** (`Session::set_stream_handoff`, off by default; `TT_STREAM_HANDOFF=1`, `TT_STREAM_HANDOFF_AT=<h>`):
  each of `down`'s columns its own units would read whole (24, on units 0-23) is handed to a unit with no job in the
  product (units 24-47): the column's unit computes chunks `0..h` and writes the FP32 partial; the spare unit reads the
  other chunks' `B` beside it as a prefetch, and after the product's barrier, in a second op, reloads the partial and
  computes the rest. The same chain, bit for bit (`step205`, `step188`; card 0 `1792685194`).
- **Timed:**

  | Setting | ms | Run |
  |---|--:|---|
  | off | **16.88 / 18.32** | `1792685519` |
  | handed at half (2 of 4 chunks) | 17.07 / 18.51 | `1792686180` |
  | handed at chunk 1 | 17.22 / 18.61 | `1792686332` |
  | handed at chunk 3 | 16.88 / 18.33 | `1792686483` |
  | at half, spare units from the top (104-119 first) | 17.33 / 18.74 | `1792687395` |

- **The profile** (`Step(64)`, handed at half, `--profile`, `1792686773`, against `1792678073`), a layer:

  | Op | Span us, before -> handed | Per unit |
  |---|--:|---|
  | `down`, first op | 179 -> **155** | columns' units 0-23 93-137 us (was 138-177), spare units 42-86, idle 75-100 |
  | `down`, second op | -> **17** | the spare units 15 us each; unit 0 (the coordinator) waits 17 |
  | the next `qkv` | 51 -> **72** | its prefetch wait 8 -> 35 us |

- **What it says:**
  - **`down`'s span is bound by GDDR's aggregate rate, not one unit's.** Half a column took a columns' unit up to 137 us,
    not the ~88 us half of 176, because the spare units read the other halves at the same time: `down`'s in-span bytes
    are unchanged and now come from more readers at once.
  - **The spare units cost `qkv`.** Units 24-47 had no `down` job, so their read ahead of the next `qkv` started under
    `down`; handed, it starts after the second op. Taking spare units from the top instead (units no product takes) was
    slower still.
  - **An in-op firmware signal is not worth it here:** it would save the second op's ~17 us a layer, not the contention
    or `qkv`'s later start. Left opt-in.

## `down` prefetched, and the unit counts re-swept (2026-10-22, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8, "The stream's rate", Step 2 levers 3, 3a and 4. 1.7B,
every tile (`TT_TILES=all`), release, the defaults (residency, busy prefetch cap 2, stream cap 2),
`traced_generation_stream_ceiling`, 2 warmups and 9 samples, validated; decode step at 32 / 256-token prompts.

- **What changed:** a product whose `K` is streamed (`down`) is prefetched too (`Session::set_stream_prefetch`, on):
  each idle unit takes a column and reads its first two chunks' `B` (the ring's two halves) as soon as the last
  product is done; the counts are settings (`TT_PREFETCH_UNITS`, `TT_THIN_STREAM_UNITS`, `TT_STREAM_PREFETCH_UNITS`).
- **The sweep** (whole-`K` prefetch units : weight-stream units : `down` prefetched : streamed prefetch units):

  | Setting | ms | Run |
  |---|--:|---|
  | 40 : 64 : off (before) | 17.27 / 18.74 | `1792674690` |
  | 48 : 64 : off | 17.43 / 18.87 | `1792674837` |
  | 56 : 64 : off | 17.68 / 19.07 | `1792674983` |
  | 32 : 64 : off | 17.03 / 18.45 | `1792675777` |
  | **40 : 64 : on : 40** | **16.88 / 18.33; 16.87 / 18.32** | `1792675628`, `1792677187` |
  | 32 : 64 : on : 40 | 16.88 / 18.29 | `1792676432` |
  | 24 : 64 : on : 40 | 17.81 / 19.21 | `1792676581` |
  | 16 : 64 : on : 40 | 17.79 / 19.12 | `1792676730` |
  | 32 : 64 : on : 32 | 17.04 / 18.42 | `1792677483` |
  | 40 : 64 : on : 32 | 17.10 / 18.53 | `1792677336` |
  | 32 : 64 : on : 48 | 16.98 / 18.45 | `1792676879` |
  | 32 : 64 : on : 56 | 17.21 / 18.61 | `1792677027` |
  | 56 : 64 : on : 56 | 17.32 / 18.70 | `1792676072` |
  | 40 : 56 : on : 40 | 17.30 / 18.67 | `1792677630` |
  | 40 : 80 : on : 40 | 16.99 / 18.48 | `1792677779` |
  | 40 : 64 : on : 40, `TT_STREAM_CAP` 3 / 4 | 17.09 / 18.50; 17.48 / 18.94 | `1792678560`, `1792678709` |

  The counts stay where they were; `down` prefetched is the gain. Repeats of one setting agree within ~0.02 ms.
- **The other traced workloads, on / off** (`1792679220` / `1792679522`): the 135M decode step 7.62 / 8.29 / 9.10
  against 7.61 / 8.30 / 9.10 ms (its products do not stream), prefill 1589 / 4644 / 5843 against 1589 / 4643 / 5844
  tokens/s; ResNet-18 traced 13.94 against 14.13 ms; ViT-Tiny 9.21 / 9.21. The 1.7B in the same runs 16.87 / 18.30
  against 17.29 / 18.72.
- **The profile** (`Step(64)`, `--profile`, `1792678073`, against `1792638075`): the step's weights at **426 GB/s**
  (416), 3.48 GB read ahead (2.97), the summed spans 16.36 ms (16.76). A layer's ops 647 -> 626 us:

  | Product | Span us, before -> now | Prefetch wait | Per-unit work now |
  |---|--:|--:|---|
  | `qkv` | 90.4 -> **50.8** | 43.9 -> 8.0 | units 0-23 16-45 us, 24-63 9-19, idle 64-103 13-14 |
  | `down` | 156.9 -> **179.1** | 0 | busy units 0-23 138-177 us, idle 64-103 81-94 |
  | `gate\|up`, `o` | unchanged (234, 22) | | |

- **What it says:**
  - **`qkv`'s wait was `down`'s.** With 40 of `down`'s 64 columns on idle units, units 24-63 run no `down` job, and
    their `qkv` prefetch, moved to just after `down`, starts while units 0-23 still read.
  - **What binds now is `down`'s busy units.** Each of units 0-23 reads a whole 1.06 MB column in the span at one
    unit's rate (~6 GB/s at the stream cap of 2), ~176 us, while the idle units, half of theirs read ahead, finish in
    ~90 us: `down` reads ~260 GB/s in its span. More idle units cannot remove the last whole column (56 slower), and
    a higher stream cap slows the rest (3, 4).
  - **The next levers:** a column's `K` chain handed between two units in order, each reading its half of `B` (the
    second ahead), the second reloading the first's FP32 partial (the chain unchanged, bit for bit); and the GDDR
    idle before `o` (~50 us a layer).

## The weight stream metered: what is read ahead, the prefetch's wait, and each unit's own time (2026-10-22, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8, "The stream's rate", Step 1. The profile mode now
charges what a product's units read ahead (an idle unit's `PREFETCH`, a busy unit's moved `BUSY_PREFETCH`) to the product
(`OpBytes::ahead`; before, a moved list was no op's), stamps B's prefetch `WAIT` (`trace_mode::PREFETCH_WAIT`, a
`prefetch` column), and times every unit at every op from its own stamps (`skew.tsv`: its work from its last barrier's
release to its arrival, and its wait there). 1.7B, `Step(64)`, `traced_generation_stream_ceiling`, every tile, release,
the defaults (residency, busy prefetch at cap 2), `--profile`, run `1792629809`.

- **The step's weight stream: 389 GB/s** (6,978 MB of `B` over 17.93 ms of spans), of which **2,969 MB is read ahead**
  of its product (the 391 GB/s of the entry below counted 5.26 GB in the products' spans only).
- **By product, a layer** (unit 0's span and phases; work by unit group, medians over the layer's ops):

  | Product | Span us | Barrier | Prefetch wait | Data | `B` MB | Ahead MB | Units 0-63 work, min / median / max us | Units 64-103 |
  |---|--:|--:|--:|--:|--:|--:|--:|--:|
  | `qkv` | 74.4 | 32.3 | 28.2 | 7.2 | 51.1 | 49.0 | 23.7 / 65.3 / 129.2 | 13-24 |
  | `o` | 24.1 | 7.1 | 7.2 | 3.4 | 17.0 | 17.0 | 8.7 / 14.7 / 26.7 | 9-17 |
  | `gate\|up` | 248.3 | 32.7 | 67.3 | 137.1 | 136.3 | 55.4 | 110.4 / 177.5 / 257.4 | 13-19 |
  | `down` | 175.6 | 18.7 | 0 | 138.1 | 68.2 | 0 | 99.4 / 137.3 / 175.2 | (not on it) |

- **What it says:**
  - **Unit 0 waits for its own prefetch** inside `qkv` (28 us) and `gate|up` (67 us): the first job's `B`, read ahead at
    the prefetch ID's cap of 2, has not landed when the product starts, and the prefetch `WAIT` issues the rest at that
    same cap while the kernel waits.
  - **The slow units are the low-numbered ones, every time.** In `down` every unit reads one 1.06 MB column, and
    units 0-31 take ~150 us against ~112 for units 48-63 (by unit modulo 8, i.e. by channel, it is flat: 132-139);
    unit 20 is the slowest in all 24 layers (175 us). `gate|up`: units 0-23 ~230 us, 48-63 ~115. The NoC serves tiles
    unevenly ("What holds card reads at ~430 GB/s: unfair service"), and the deal gives every unit equal bytes.
  - **Idle units finish and wait.** In `gate|up` units 64-103 have only their prefetched job: 13 us of work, then
    ~235 us at the barrier while units 0-63 read the other 81 MB.
  - **`down` is at the read ceiling on its median unit** (68.2 MB in 137 us, ~500 GB/s) and loses ~38 us a layer to
    its slowest; nothing reads ahead for it, and the window before it (`silu_mul`, ~16 us) is short.
- **The meter is consistent:** unit 0's work and wait at each op equal that op's span sample by sample
  (`silicon_profile_mode`), and no unit's stamps failed to line up with its stream (0 of 352 replays x 120 units).
- **Then: the prefetch `WAIT` drained at B's read cap** (ID 6's cap raised to `max(read cap, prefetch cap)` while the
  kernel waits, set back after): the step **18.28 / 19.84 ms** (`1792631901`, against 18.44 / 19.83); profile
  `1792632189`: products 13.46 -> 13.23 ms, `gate|up` 248 -> 242 us and `o` 24 -> 19 a layer, small ops 4.47 -> 4.57 ms;
  unit 0 still waits ~55 us a layer for `gate|up`'s prefetch. The units' order is unchanged to 0.1 us (`down`: units
  0-15 150.4, 16-31 154.1, 32-47 126.2, 48-63 113.4 us). Units are numbered row-major from the grid's top
  (`Tensix::tiles`), so the slow units are the top rows.
- **Card 1 is card 0** (profile `1792632927`): every product's phases and every unit group's work within ~0.1 us.
- **Not the rows themselves.** With the tiles opened in reverse order (a probe, since removed: units 0-63, which run the
  thin products, the bottom rows), the order reverses with them: `down`'s units 0-15 106.5 us, 48-63 155.0
  (`1792633435`); the step 18.40 / 19.53 ms (`1792633155`). A unit's service depends on where it sits among the units
  reading together, so a calibration of every unit alone or all together would not predict a product's.
- **B's in-flight cap, every read** (`TT_IN_FLIGHT_CAP`, a development knob; 1.7B step, 32 / 256-token prompts, ms):

  | Cap | 12 | 8 (the tile cap) | 6 | 4 | 3 | **2** | 1 |
  |---|--:|--:|--:|--:|--:|--:|--:|
  | Step | 18.60 / 20.04 | 18.28 / 19.84 | 18.15 / 19.61 | 17.83 / 19.26, 17.80 / 19.32 | 17.66 / 19.12 | **17.27 / 18.91** | 18.13 / 19.99 |
  | Run | `1792634385` | `1792631901` | `1792634238` | `1792634091`, `1792634834` | `1792634542` | `1792634688` | `1792634992` |

  The profile at 2 (`1792635269`): `down` 175.6 -> 156.4 us a layer with its units even (145-151 us by group, was
  113-154), `gate|up` 242 -> 235, the small ops 4.57 -> 3.80 ms (the idle units' prefetch reads no longer crowd
  theirs), but `qkv` 76 -> 89 and `o` 19 -> 25 (their prefetch drained at 2). **Every read at 2 is not a default:**
  the 135M's decode step 7.57 / 8.25 / 9.05 -> 7.76 / 8.50 / 9.32 ms and prefill 2-3% slower, ResNet-18 traced 14.05 ->
  14.51 (`1792635749` against `1792636067`); ViT-Tiny and the eager forwards even.
- **So a weight stream's reads alone at 2** (`record::GATHER_STREAM` on a packed-`A` product's gathers, idle units'
  prefetch lists included; `dm::STREAM_CAP`, `TT_STREAM_CAP`), every other read at 8, the prefetch drained at 8: the
  1.7B **17.27 / 18.71 ms**, the 135M 7.61 / 8.27 / 9.07 ms and prefill 1589 / 4646 / 5848 tokens/s, unchanged
  (`1792637346`). Stream cap 1: 18.00 / 19.41 (`1792637649`); 3: 17.59 / 19.00 (`1792637796`). The profile
  (`1792638075`): the step's weights at **416 GB/s** over 16.76 ms of spans (389 over 17.93); products 13.01 ms, small
  ops 3.75; `down` 156.6 us a layer, its units even; `qkv` still 94.5 (45 us waiting for its prefetch, 13.5 us of work
  on the idle units). The idle units' prefetch lists at 8 instead: 17.21 / 18.71 against 17.27 / 18.75 in the same
  build (`1792638681`, `1792638827`): no different, so they keep the flag.

## Phase 4 re-scoped and a trace's reader sections read ahead: the small ops shorter, the step not (2026-10-21, card 0)

[planned-l1-residency.md](../completed-plans/planned-l1-residency.md) Phases 4 and 5a. Conditions as the entry below (1.7B, every
tile, `TT_TILES=all`, release, residency and busy prefetch at cap 2 on, `traced_generation_stream_ceiling`, 2 warmups and
9 samples, validated). The bench needs `TT_TILES=all`: on one tile its traces hold 200 KB of programs and attention's
next list does not fit the 240 KB cache (`1792619251`, refused by name).

- **What changed:** the row scatter reads its indices' face, not the whole index tile (64 B a decode step's position, not
  4,160); the planner also tries leaving out first what spares the least GDDR a byte (it keeps the plan that spares
  more: on the 1.7B the plan is the same, the region 95,680 of 98,304 bytes, and the mask's 8,320 and RoPE's tables'
  4,160 do not fit what is left); B reads a replay's next `PAIR_CALL`'s first reader chunk ahead on a transaction ID of
  its own (`dm::TXN_FETCH`), while it waits for the pair before it.

  | 1.7B step, ms | 32 / 256-token prompt | Run |
  |---|--:|---|
  | before (the default) | 18.39 / 19.90 | `1792615740` |
  | the index read only | 18.32 / 19.78 | `1792619550` |
  | and the sections read ahead | 18.44 / 19.83 | `1792619858` |
  | the same, prefetch cap 3 / 4 | 18.25 / 20.02; 18.31 / 20.20 | `1792620617`, `1792620765` |
  | the same, busy prefetch off | **19.27 / 20.48** (19.51 / 20.76 before, `1792615881`) | `1792620919` |

- **The profile** (`Step(64)`, `--profile`, `1792620146`, against `1792609145`): the small ops **5.00 -> 4.47 ms** (fetch
  0.83 -> 0.23, control 0.57 -> 0.75, barrier 1.32 -> 1.14, writer 0.49 -> 0.32); RMSNorm 0.89 -> 0.67 ms (fetch 35%
  -> 6%), `gamma`'s multiply's fetch 31% -> 15%, the cache write 0.48 -> 0.28 ms. **But the products 12.92 -> 13.46
  ms**, and the summed spans are 17.93 against 17.92.
- **What it says:** under busy prefetch the step is bound by the weight stream the small ops' windows carry, not by the
  small ops. What they give up, the next product waits for (its data share is unchanged at 75%, its barriers 15% ->
  17%). Off, the same changes are worth 0.24 / 0.28 ms. The products take 5.26 GB in 13.46 ms, about 391 GB/s: the
  lever now is the rate the weights stream at, not the small ops' length.
- **135M** (no busy prefetch: its `K` is 576): **7.61 / 9.06 ms** against 7.74 / 9.16 (`1792621076`).

## Busy prefetch held back by a shared transaction count, and fixed (2026-10-21, card 0)

[planned-l1-residency.md](../completed-plans/planned-l1-residency.md) 3b; [operating
notes](silicon-operating-notes.md#a-transaction-ids-outstanding-count-is-the-tiles-not-the-cores-2026-10-21-card-0).
Conditions as the entry below (1.7B, every tile, release, residency on, `traced_generation_stream_ceiling`).

- **The add's 70.5 us under busy prefetch (cap 2), split** by the profile mode's new `fetch` and `writer` stamps
  (`1792605585`; off `1792605144`): writer 66%, barrier 25%, fetch 2%, data 5%; off, 8.1 us with writer 19%.
- **NC's own waits** (profile image, `TT_PROBE_NC_WAITS=1`, a step, units' mean / busiest; off then on): fetch 98 / 189
  then 88 / 177 us; credits 7.7 / 16.7 then 6.1 / 13.1 ms (the products' compute, shorter with the prefetch); drain 29
  / 65 then 30 / 68 us; L1 write issue 106 / 219 then 106 / 215 us; a `CALL` less its parts ~397 us both ways. B's pump:
  at most 7,488 issuing turns a step, the longest 0.4 us. None of it was the add's wait: NC's list-end drain of the
  prefetch ID (the NIU's count, B's reads) was.
- **After the fix** (only B drains the prefetch ID):

  | Busy prefetch | Off | Cap 1 | Cap 2 | Cap 4 | Cap 8 |
  |---|--:|--:|--:|--:|--:|
  | Step, ms | 19.51 / 20.75 | 19.71 / 20.46 | **18.40 / 19.92** | 18.73 / 20.54 | 19.08 / 20.74 |
  | Run | `1792608298` | `1792608441` | `1792608583` | `1792608724` | `1792608865` |

  Profile at cap 2 (`1792609145`): the add 12.8 us (70.5 before), products 12.92 ms (14.79 off), summed spans 17.92 ms
  (19.01 off); RMSNorm's and `gamma`'s multiply's largest share is now `fetch` (35%, 31%), the trace's own reads.
- **The other traced workloads, busy prefetch off / cap 2** (`1792612512` / `1792612811`): 135M decode step 7.74 / 8.37
  / 9.16 against 7.77 / 8.38 / 9.17 ms, prefill 1575 / 4651 / 5863 against 1572 / 4652 / 5862 tokens/s; ResNet-18
  traced 13.94 against 14.13 ms (between processes: 14.10, 14.11, 14.12, 13.94 alternating off and on,
  `1792613197`-`1792613224`); ViT-Tiny 9.31 against 9.32. No change: none has a one-row product with `K` of 1,024 or
  more, which busy prefetch needs. The 1.7B in the same runs 19.50 / 20.74 against 18.41 / 19.94.
- **On by default** (busy prefetch, prefetch cap 2), no settings: 1.7B **18.39 / 19.90 ms** (`1792615740`, builds 65.4
  / 11.4 s), `TT_BUSY_PREFETCH=0` 19.51 / 20.76 (`1792615881`).

## The products' outputs in their readers' L1 (2026-10-21, card 0)

[planned-l1-residency.md](../completed-plans/planned-l1-residency.md) Phase 3. A product's `SCATTER` now counts as a plain write,
so its output goes into the L1 of the units that read it (`WRITE_L1`, unicast to at most four readers), and a plan whose
period pinning loses tensors for room is planned unpinned too. Conditions: every tile, release, F32, 512-position cache,
`traced_generation_stream_ceiling`, decode-step medians at 32 / 256-token prompts, 2 warmups and 9 samples, validated.

| 1.7B configuration | ms | First / second build | Run |
|---|--:|--:|---|
| residency off | 21.02 / 22.21 | 54.4 / 8.72 s | `1792593062` |
| Phase 2 (2h, the default before) | 20.07 / 21.28 | 65.0 / 11.1 s | `1792554892` |
| `SCATTER` plain, pinned plan | 20.00 / 21.18 | 64.3 / 11.1 s | `1792592920` |
| **and the `Room` trigger (unpinned)** | **19.50 / 20.71** | 65.3 / 11.2 s | `1792595329` |
| the same, busy prefetch cap 1 | 19.74 / 20.66 | | `1792595603` |
| cap 2 | 19.75 / 21.37 | | `1792595746` |
| cap 4 | 20.36 / 22.20 | | `1792595888` |
| cap 8 | 20.63 / 22.31 | | `1792596032` |

- **Why the pinned plan gained only 0.07 ms.** The residency report (`TT_PROBE_RESIDENCY=1`, `1792594850`) left 143
  tensors out for room: the products' outputs (`qkv` 20,800 B a unit, `gate|up` and `silu_mul`'s output 33,280) and the
  residual stream's two adds (12,480), which the leave-out order drops first because their classes live longest. The
  layer before the period kept all of its own in a 79 KB region. Unpinned (`1792595172`): 393 of 548 tensors resident in
  95,680 of 98,304 bytes, 262 MB of reads and 122 MB of writes a step spared (pinned: 108 and 36).
- **The profile** (`Step(64)`, `--profile`, busy prefetch off, `1792596738`, against `1792538078`): products 14.75 ->
  14.79 ms, their writes 88.1 -> 6.3 MB; the adds 0.66 -> 0.39 ms (13.7 -> 8.0 us), RMSNorm 0.87 -> 0.67, RoPE 0.80 ->
  0.68, `silu_mul` 0.45 -> 0.37; the add, RMSNorm and `silu_mul` read no GDDR. Summed spans 19.58 -> 19.01 ms.
- **Busy prefetch** (cap 2, `1792597186`): the products 14.79 -> 11.25 ms, but the adds 0.39 -> 3.38 ms (70.5 us each)
  with no GDDR read left, RoPE 0.68 -> 1.18, RMSNorm 0.67 -> 1.14: the wait is not at the GDDR controllers (operating
  notes, "GDDR reads are one queue", the 2026-10-21 correction).
- **135M** (same bench): on **7.74 / 9.18 ms** (`1792597666`), off 8.17 / 9.58 (`1792597699`); Phase 2 was 8.12 / 9.57.
- **Gates:** card 0 `1792596373` (`step217`, `step219`, `step220`, `step188`, `step193`, `step209`, `step210`, 27 of 27); `--smoke` 1,180 of 1,180 (`1792597728`).

## Residency on by default, its region sized under the products' cliff (2026-10-21, card 0)

[planned-l1-residency.md](../completed-plans/planned-l1-residency.md) 2h.

**The cliff, probed** (`silicon_probe_region_cliff`, every tile, release, `1792546337`, `1792546573`): one-row products
under a region swept past each one's predicted limit, every point bit for bit against no region.

| Product | `K` | Limit (bytes of region) | At the limit | 64 bytes past it |
|---|--:|--:|--:|--:|
| 1.7B `qkv` `[2048, 6144]` | 2048 | 110,464 | 148.6 us | 162.0 us (`nc` 2 -> 1) |
| 1.7B `gate\|up` `[2048, 16384]` | 2048 | 110,464 | 342.3 | 376.6 |
| 1.7B head `[2048, 49152]` | 2048 | 110,464 | 991.6 | 1069.7 |
| Qwen2.5-1.5B `gate\|up` `[1536, 17920]` | 1536 | 106,304 | 319.1 | 293.4 at 128 KiB (`nc` 3 -> 2: faster) |
| 8B `qkv` `[4096, 6144]` (`K` blocked) | 4096 | 376,704 | 260.6 | 261.4 |
| 1.7B `down` `[8192, 2048]` | 8192 | 339,264 | 175.7 | 178.6 |
| Qwen2.5-1.5B `down` `[8960, 1536]` | 8960 | 285,184 | 151.1 | 148.6 |
| 8B `down` `[14336, 4096]` | 14,336 | 222,784 | 585.9 | 590.5 |

- **The `K`-whole limit** is `DATA.end` less `matmul::plan_in`'s widest block's *probe* (`A` unpacked:
  `4160 ((kt + 1)(nc + 1) - 1)` bytes over `DATA.base`).
- **The `K`-blocked limits** are their stream chunk layouts'. The plan's width does not bind them.
- **Below each limit,** time and layout are those of no region.

**The step** (1.7B, F32, every tile, `traced_generation_stream_ceiling`, decode step, 32 / 256-token prompts; builds
in the same runs, first then a second in one process):

| Configuration | ms | First / second build | Run |
|---|--:|--:|---|
| residency off | 21.00 / 22.25 | 54.4 / 8.68 s | `1792556241` |
| on, region sized by the plan (what each plan uses) | 20.04 / 21.29 | 64.2 / 11.3 s | `1792546841` |
| on, fixed 96 KiB in both passes | 20.03 / 21.28 | 64.0 / 11.4 s | `1792546985` |
| **on by default** (each plan's budget, `min(cap, 96 KiB)`; plans cached; each op checked before it is queued) | **20.07 / 21.28** | 65.0 / 11.1 s | `1792554892` |

- **The rest, on / off:**
  - 135M decode step 8.12 / 8.76 / 9.57 against 8.20 / 8.84 / 9.63 ms, and prefill 1521 / 4493 / 5717 against
    1517 / 4480 / 5703 tokens/s (`1792555165` / `1792556373`);
  - ResNet-18 traced 14.16 / 14.14 ms, ViT-Tiny 9.34 / 9.35 (`1792556228` / `1792557424`);
  - MNIST MLP traced training 300 steps 984-986 / 968-990 ms;
  - the 135M's build 22.4 / 13.0 s.
- **The builds are the cost,** accepted: a build's time is not an optimization target (2h-v).

## Rows held by a few of their readers, and never-read writes dropped (2026-10-20, card 0)

[planned-l1-residency.md](../completed-plans/planned-l1-residency.md) 2f and 2g. First a probe of three ways to deliver a row
many units read whole (`silicon_probe_row_delivery`, 120 tiles, `--profile`, `1792533708`; per-op span medians, 8
deliveries a trace, idle / under a GDDR stream on the idle units, us): through GDDR 9.0-17 / 23-80; Phase 2's
multicast from every producer 140-780, unchanged with a producer's acknowledgements counted once (2f (c),
`dm::MCAST_RUN_ACKS`); one gatherer's relay op 16-51 / 28-78; **held by 4 of the readers, 8.1-20 / 11-37** (2f (a);
1, 2 and 8 holders and every case in the plan's table). Then the winner in the plan (`Rows::Held`) and the drops
(`Plan::dropped`).

SmolLM2-1.7B-Instruct, F32, every tile (`TT_TILES=all`), `traced_generation_stream_ceiling`, decode step, 32 / 256-token
prompts, `TT_RESIDENCY=1` unless off; bit for bit (`step188` traced against eager with residency on, `1792535508`; no
planned capture refused in any run):

| Configuration | ms | Run |
|---|--:|---|
| residency off | 21.03 / 22.25 | `1792535978` |
| rows in GDDR (sharded only) | 20.88 / 22.18 | `1792536101` |
| rows held by 2 / 4 / 8 | 20.23 / 21.44, 20.40 / 21.58, 20.53 / 21.77 | `1792536365`, `1792536233`, `1792536496` |
| rows held by 4, drops | 20.18 / 21.43 | `1792536628` |
| **rows held by 2, drops** (the default now) | **20.06 / 21.28** | `1792537293` |
| held by 2, drops, busy prefetch cap 2 | 20.13 / 21.68 | `1792537424` |
| held by 4, drops, busy prefetch cap 2 / 8 | 19.99 / 21.56, 20.95 / 22.60 | `1792536759`, `1792536891` |
| off, busy prefetch cap 2 / 8 | 20.70 / 22.22, 21.64 / 23.27 | `1792537023`, `1792537145` |

The profile (`Step(64)`, off `1792537693`, held by 2 with drops `1792538078`): the summed op spans 20.52 -> 19.58 ms;
the products 15.22 -> 14.75 (their packed `A` from a holder, not GDDR: 7,058 -> 7,001 MB read), RMSNorm 1.24 -> 0.87,
`silu_mul` 0.49 -> 0.45 (26.0 -> 0.8 MB written), `gamma`'s multiply 0.69 -> 0.65; the residual add unchanged (0.66),
since it reads the product's output from GDDR (Phase 3). Busy prefetch still does not pay.

Note: the bench needs `TT_TILES=all` for the 1.7B; on one tile its attention's programs do not fit the program cache
(`1792535149`, at `59e78d1`).

## Planned residency applied: replicated rows by multicast, then sharded only (2026-10-20, card 0)

[planned-l1-residency.md](../completed-plans/planned-l1-residency.md) Phase 2: a planned capture's lists rewritten so its resident
tensors move between units' L1 (`TT_RESIDENCY=1`, a 96 KiB region). SmolLM2-1.7B-Instruct, F32, every tile,
`traced_generation_stream_ceiling` (`TT_PROBE_STREAM=off`), decode step, 32 / 256-token prompts; bit for bit throughout
(`step188` traced against eager with residency on, `1792526703`).

| Configuration | ms | Run |
|---|--:|---|
| residency off | 20.98 / 22.24 | `1792518158` |
| every plain use resident (204 tensors, 33 KB, 91.5 MB of reads spared a step) | **43.89 / 45.01** | `1792526939` |
| sharded tensors only (79 resident, 25 KB) | 20.92 / 22.14 | `1792528051` |
| busy prefetch, cap 8: residency off / sharded only | 21.66 / 23.26 vs **21.53 / 23.17** | `1792528455`, `1792528191` |
| busy prefetch, cap 2: sharded only | 20.67 / 22.18 | `1792528324` |

The profile (`Step(64)`, residency off `1792527261`, every plain use `1792527601`): the products 15.23 -> 15.57 ms;
`gamma`'s multiply 0.69 -> 12.37, the residual add 0.66 -> 6.77, attention 0.65 -> 4.33, `silu_mul` 0.49 -> 1.27: each an
op whose output is a row its readers take whole on many units (a product's packed `A`, RMSNorm's twin), delivered by its
64 producing units' multicasts into one rectangle at once, which serialize (~250 us a multiply). The reads that copied a
unit's region word by word on B (`COPY_WORDS`) showed too (RMSNorm's data time 0.53 -> 1.02 ms) and became NoC
loopback reads (`READ_L1`). With replicated rows left in GDDR the step is even, and under busy prefetch 0.1 ms
better: the residual add still reads the product's output (`SCATTER`) from GDDR behind the stream (Phase 3).

## What an empty persistent region costs the step (2026-10-20, card 0)

[planned-l1-residency.md](../completed-plans/planned-l1-residency.md) Phase 2a: the top `TT_L1_REGION` bytes of each unit's arena
kept from every captured op, nothing in them. SmolLM2-1.7B-Instruct, F32, every tile,
`traced_generation_stream_ceiling` (`TT_PROBE_STREAM=off`), decode step, 32 / 256-token prompts:

| Region a unit | ms | Products' gather entries a step | Run |
|---|--:|--:|---|
| none | 20.98 / 22.24 | 196,648 | `1792518158` |
| 64 KB | 21.03 / 22.23 | 196,648 | `1792523682` |
| 96 KB | 20.97 / 22.20 | 196,648 | `1792523958` |
| 128 KB | 22.59 / 23.80 | 307,576 | `1792523804` |
| 256 KB | 22.56 / 23.81 | 307,576 | `1792523535` |

Past ~96-128 KB the products take narrower `K`-whole blocks (`matmul::plan_in`, the widest that fits the arena):
+56% gather entries, +1.6 ms. Under it, a region is free.

## A decode step's L1 residency plan, reported (2026-10-20, card 0)

[planned-l1-residency.md](../completed-plans/planned-l1-residency.md) Phase 1: what a static plan could keep in L1 between ops,
with nothing made resident. SmolLM2-1.7B-Instruct, F32, every tile, `traced_generation_stream_ceiling` with
`TT_PROBE_RESIDENCY=1` (`1792517890`, `1792518158`). The step is unchanged: 20.98 / 22.24 ms (32 / 256-token prompt).

- **`Step(64)`:** 404 ops, 548 tensors made and used up inside the step. 401 are resident in 47 addresses, sparing **294
  MB of reads and 123 MB of writes a step** (of the 300 / 168 MB they move); the weights and the cache are 7.0 GB
  external. The layer is the period (16 ops x 23 from op 30), and a layer needs 112 KB a unit (171 KB at 512 attended
  positions) against a budget of 339 KB (896 KB less `down`'s 557 KB).
- **The whole step's region is 266 KB, the logits'**: the head's row read whole by the argmax's one unit.
- **147 tensors a step (38.7 MB) are written and never read**: rows written both as tiles and packed, only one read.
- **`Chunk(64)`:** 97 of 691 resident, a 110 KB budget beside the prefill products; `down`'s K-blocked product
  accumulates in GDDR.

## Busy-unit prefetch and the prefetch pump (2026-10-20, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8, Steps 3-5 and the pump. SmolLM2-1.7B-Instruct, F32,
every tile, `silicon_bench_models::traced_generation_stream_ceiling` with `TT_PROBE_STREAM=off`.

| Decode step, ms (32 / 256-token prompt), card 0 | |
|---|--:|
| before: the packed-`A` reclaim (`1792466481`) | 20.90 / 22.15 |
| `B`'s ring at the top of `DATA`, busy prefetch off (`1792469766`) | 20.94 / 22.21 |
| busy prefetch on, issued with its record (`1792469641`) | 21.93 / 23.78 |
| busy prefetch on, the pump, ID 6 cap 8 (`1792504143`) | 21.58 / 23.25 |
| cap 4 (`1792505352`) | 21.23 / 23.07 |
| cap 2 (`1792505230`) | **20.74** / 22.25 |
| cap 1 (`1792505109`) | 21.49 / **21.76** |
| off, the same build (`1792505474`) | 20.97 / 22.19 |

`Step(64)` profiles (card 1): off (`1792470407`) products 15.24 ms, the rest 4.63; on, issued with its record
(`1792470019`) products 11.66 (1.7 GB of `B` read ahead), the residual add 0.67 -> 5.15 ms (14 -> 107 us each), RoPE 0.81
-> 1.55; on, the pump (`1792504522`) products 11.59, the add 4.77 (99 us each). The add waits for its own reads behind
the prefetch at GDDR, not for the prefetch's issue: see the [operating notes](silicon-operating-notes.md#gddr-reads-are-one-queue-prefetch-traffic-is-paid-by-the-small-ops-2026-10-20-cards-0-and-1).

## The Phase 8 feasibility probe: the step without its weight stream, and under one (2026-10-20, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8. SmolLM2-1.7B-Instruct, F32, every tile (`TT_TILES=all`),
a 512-position cache, one 64-token chunk; `silicon_bench_models::traced_generation_stream_ceiling` with
`TT_PROBE_STREAM` (timing only: under the probe the products read no weights). Timed on card 0, profiled (`--profile`)
on card 1.

| Mode | Decode step, 32 / 256-token prompt (card 0) | `Step(64)` replay, profile (card 1) |
|---|--:|--:|
| `off`: today | 20.92 / 22.15 ms (`1792463041`) | 20.42 ms (`1792463722`): products 15.79, other ops 4.63 |
| `skip`: no `B` read, no prefetch | **7.85 / 9.10** (`1792463279`) | **7.46** (`1792464102`): products 3.45, other ops 4.02 |
| `skip-bg:24`: and 24 idle units reading 68 MB each | 8.62 / 10.01 (`1792465246`) | |
| `skip-bg:40` | 10.43 / 11.80 (`1792465141`) | 10.02 (`1792465817`) |
| `skip-bg:56` | 12.56 / 13.95 (`1792465032`) | 12.00 (`1792465464`) |

- **Timed `skip-bg` rows are the background's own length** (it outlasts the step): 68 MB a unit in 8.6 / 10.4 / 12.6
  ms is ~190 / ~260 / ~300 GB/s from 24 / 40 / 56 units while the step runs. Per unit that falls from ~7.9 to ~5.4
  GB/s as units are added.
- **The ops under a stream** (profile, `Step(64)`, `skip` against `skip-bg:56`): products' fixed part 3.45 -> 4.72 ms,
  RMSNorm 0.76 -> 1.24, RoPE 0.53 -> 1.06, attention 0.65 -> 1.02, the row scatter 0.46 -> 0.99, `silu_mul` 0.48 -> 0.86,
  `mul` and `add` 0.43 -> 0.84 and 0.80. `control` (the draining `LAUNCH`, `KERNEL`, `CB`, `POKE` entries) ~0.9 -> ~3.5
  ms: latency of the op's own reads, not bandwidth. The stream runs only on units that run no op, so this is GDDR
  queueing alone.
- **Today's prefetch already pays it:** the other ops take 5.28 ms with it (`off`, 20.42 - 15.14) against 4.02 without.
- **First run, for the record:** the background at the front of the streams held up the step's mask (`int_expand`, a
  row gather list on 103 units) behind 68 MB a unit (8.7 ms of barrier); the capture now moves it after each unit's
  last op (`1792462457`-`1792462904` were also one-tile sessions without `TT_TILES=all`, whose traces do not fit the
  program cache).
- **The space audit** (`session::probe_space_report`, the `off` run): the products plan up to 807 KB of `DATA` (the
  packed `A`'s ring planned with `kt` slots: 64 at `K` = 2048, of which `kt / 32 + 1` = 3 are used), the small ops
  12-50 KB, the row scatter and select 208 KB, block copies 532 KB; 404 ops are 32 distinct.

## The token on the card, RoPE as one op, and three copies gone (2026-10-19, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 7.

- **A row's argmax as one native op** (`Session::argmax_row`, `tt_kernels::sfpu::select`; burn-tt's `float_argmax` and
  `float_argmin` on one row). Two ops: each unit's run of tiles to a partial (canonical keys compared as sign-magnitude
  integers, an exact float index a lane), then one unit's choice. One looped body a tile, so a unit's program does not
  grow with its tiles (the first build, a program a tile, took ~11 KB a unit and the 1.7B's traces no longer fit the
  program cache together). `torch.argmax`'s rule (the first maximum, NaN first, `-0 == +0`), which is now the host's
  greedy rule too (`generate::argmax`; it was the last maximum under `total_cmp`).
  - **Cost** (`silicon_probe_sampling`, card 0, a `[1, 49152]` row, traced): the composition 8.95 ms a replay; the op
    about one element-wise op's time, and 10.5 us to read the token against 448 to read the logits.
- **The token on the card** (`TracedGenerator::generate_tokens`, `decode_token`, `prefill_token`): every step and chunk
  trace carries its greedy token as a second output (`TracedInference::run_outputs` reads only what is asked).
  **Sampling** (`generate::Sampler::Sample`: temperature, top-k, top-p, a host-seeded draw) runs on the card over the
  logits where the trace left them (`TracedInference::output_tensor`), eagerly: the device sort's programs, all held by a
  capture, do not fit the program cache beside a model's traces (a 256-wide sort alone nearly fills it; 512 does not
  capture). Top-k beyond one sort is found in rounds of 1,024-wide rows. **112 ms a token** for top-k 50 and top-p 0.9 on
  card 0: correct (`step212` against burn-flex), not yet fast; a native top-k is the follow-up.
- **RoPE as one op** (`burn_tt::rope`, `Session::rope`, `tensor::rope_blocks`; a burn-fusion custom operation on `Tt`):
  `x cos + rotate_half(x) sin` in one job a run of tiles, `MUL` then `MUL_ADD`, `rotate_half` read as `x`'s own tiles
  across each head's halves. Bit for bit the composition. It replaces a `cat` copy and two ops for each of `q` and `k`.
  The first build was 1 ms slower a step: its report bookkeeping asked the result view for its buffer, which copied it
  (35 us a call on 2 units).
- **Three copies gone:** a reshape to the same shape returns its input (`Llama`'s multi-head `q` fold copied a view);
  the cache's row scatter reads the value head's columns of the projection's row where they lie
  (`Session::scatter_rows_into_block`); attention writes its context as the `[1, heads dv]` row the `o` projection reads,
  with its packed twin (no repack, no packing op).

| Decode step, ms (32 / 128 / 256-token prompt), card 1 | 1.7B | 135M |
|---|---|---|
| before (RMSNorm as one op, `1792432143`) | 22.24 / 22.70 / 23.43 | 9.58 / 10.11 / 10.96 (`1792425715`) |
| the token on the card (`1792439035`) | 21.90 / 22.37 / 23.10 | |
| RoPE as one op (`1792443823`) | 21.31 / 21.78 / 22.53 | |
| the three copies (`1792444936`, `1792445319`) | **20.95 / 21.41 / 22.18** | **8.00 / 8.59 / 9.38** |

burn-flex in the last runs: 1.7B 296.5 / 307.7 / 326.4 ms, 135M 27.3 / 29.5 / 32.0. The 1.7B's traces hold 231.5 of
245.8 KB of program cache on the fullest unit.

- **Gates:** `step211_argmax_row` (the native op against the composition and the host rule: ties, NaN beside infinity,
  two NaNs, signed zeros, subnormal maxima, ragged widths, argmin, ranks one and two; unit gates on the specification
  model, watched failing with a later equal key winning); `step212_device_sampling` (greedy tokens equal the logits
  path's on three synthetic Llamas; 144 sampled draws equal burn-flex's, vocabularies 100 to 3,000; a traced sampled
  generation equals the same choices run eagerly); `step213_rope` (bit for bit on `TtBackend` and `Tt`, `head_dim` 64 and
  128 native, 32 composed, one position and four, the tables swapped differ); `step209` now checks the context's twin
  through a product (watched failing with the twin a row off); `step193` checks RoPE as one op on `Tt`. Card 0
  `1792444687` (39 of 39, `step188` among them); `--smoke` 1,152 of 1,152 (`1792447224`). Burn conformance plain 2,973
  passed, 52 as expected, `--fusion` 2,970 passed, 55 as expected; `step12_mnist`.

## RMSNorm as one op, and one region a job (2026-10-19, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phases 6b and 7.

- **One region a job** (`tensor::share_semaphore_init`). Consecutive blocks join one ownership region only when their
  semaphore initialisations are equal (`execution_groups`). The matmul's, SFPU's and reduction's plans number their
  semaphores from zero in the same order with the same starting values (`[0, 1]`, `[0, 1, 0]`, `[0, 1, 0, 1]`), so a job
  of several kinds of kernel now carries their union: one region a job, not one a kernel. The attention op
  (`silicon_probe_attention_rows`, card 0, `1792430708`): **35.2 -> 25.0 us** a layer at 64 positions, 89.4 -> 79.4 at
  512.
- **RMSNorm up to its scale as one op** (`Session::rms_norm`, `tensor::rms_divide`; burn-tt's `float_rms_norm`): every
  unit computes the statistic from the row's packed twin and divides its own tiles, where the statistic ran on one unit
  and the `DIV`'s 63 other units waited on its barrier. Bit for bit the two ops (`step210_rms_divide`).
  - **Isolated** (traced, `K` 2048, card 0, `1792431978`): the two ops 31.7 / 24.9 / 21.5 / 19.8 us on 8 / 16 / 32 / 64
    units; one op 22.8 / 16.4 / **14.4** / 17.5. Every job reads the whole 2-tile packed row, so 64 readers of one channel
    cost more than they save: at least 2 tiles a job (`session::RMS_DIVIDE_TILES`).
  - **In the step** the op took ~34 us at 64 units (profile `1792431191`), against ~36 for the two (`1792428728`): a
    small op costs about twice its isolated time inside the step, the next product's prefetch reading beside it.
- **Measured** (card 1): 1.7B 22.78 / 23.26 / 23.98 -> 22.43 / 22.91 / 23.64 ms with both (`1792430730`), -> **22.24 /
  22.70 / 23.43** with the norm on 32 units (`1792432143`; burn-flex 298.3 / 313.7 / 330.8).
- **Not fused, and why:** `x / stat * gamma`. burn-fusion puts `gamma`'s `Reshape` in a block of its own, so the product
  by it reaches the backend as a separate op that no fuser of the norm's block sees.
- **Gates:** `step210_rms_divide` (ttsim; card 0 `1792430716`, `1792432591`): bit for bit the two ops at `K` 1024, 2048
  and 4096 over signed zeros, subnormals, values near `f32::MAX`, rows holding NaN and infinities; its twin the packed
  result; one region fewer; a captured add-and-norm replayed over new rows equals the two run fresh. Negative control: a
  row with one datum moved gives every other output other bits (one ulp of one square was under the sum's ulp and moved
  nothing). `step209` again bit for bit with the shared initialisation.

## Decode attention as one op (2026-10-19, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 6 (the 2026-10-19 review's first lever). A decode
step's attention for a few query rows a key/value head (`Session::attention_rows`, `tt_kernels::attention`; burn-tt's
`module::attention_rows`) is one op: each head's `Q K^T`, scale and mask, maximum, `SUB_EXP`, sum, `DIV` and `P V`
on one unit, seven kernels in one job, the intermediates in L1. It replaces ten ops a layer (the products, their
stacking gathers, `P`'s gather, the softmax's four) and their barriers. Bit for bit the composition.

**What the kernels cost** (`silicon_probe_attention_rows`, card 0, 32 heads of 64, traced, a kernel left out at a
time; runs `1792424226`-`1792425322`):

| Per layer | 64 positions | 512 positions |
|---|--:|--:|
| first build | 70.9 us | 373.2 us |
| of which `SUB_EXP`, `DIV` | 21.3, 18.3 | 139.8, 144.7 |
| `DIV` swapped for `MUL`, `SUB_EXP` for `SUB` (timing only) | 40.7 | 116.7 |
| **a head's rows read into row 0; `SUB_EXP` row-limited** | **35.2** | **89.4** |
| reads, `Q K^T` and writes alone | 13.4 | 39.0 |

- **The cause was the layout, not the kinds.** `q` stacked by rows puts head `h` at row `h` of its tile; the first
  build computed rows `0..h + 1`, so the head at row 31 ran the whole-tile `SUB_EXP` and `DIV`, ~8 us a score tile.
  On one unit, alone, `DIV` of a `[1, 512]` row costs 29.6 us against `MUL`'s 21.7 (row-limited, ~0.5 us a tile more),
  whatever the divisor (zero, a denormal, NaN, infinity: the same); `SUB_EXP`, not then row-limited, 153.3 us (~8.5
  us a tile). Now each head's query rows are read into rows `0..m` of `A`'s slots (64-byte face rows), and `SUB_EXP` is
  a row-limited kind (`sfpu::ops::row_limited`, unit gate `row_limited_programs_keep_the_computed_rows`).
- **Row-limited reductions** (`reduce::math_programs_rows`) bought ~5 us at 512 positions: the reductions were not
  the cost.
- **Each kernel's block costs ~3.5-4 us** (its launch, credits and the roles' retirement): ~25 us of the 35.
- **Profile** (`1792423305`, before the last fix): `Step(64)` 53-55 us a layer against ~102 us for the ten ops
  (`1792382914`); `Step(512)` 217-224 us.

| Decode step, ms (32 / 128 / 256-token prompt), card 1 | Before (`1792383988`, `1792378993`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct | 24.04 / 24.48 / 25.39 | **22.78 / 23.26 / 23.98** (`1792425331`; 300.6 GB/s of weights at 32) | 296.0 / 310.2 / 328.3 |
| SmolLM2-135M | 11.40 / 11.80 / 12.26 | **9.58 / 10.11 / 10.96** (`1792425715`) | 27.2 / 29.8 / 32.4 |

- **First build, for the record** (`1792421939`): 1.7B 23.17 / 24.85 / ~27.1 ms, faster at 32 tokens and slower at
  256, from the row offset above.
- **Gates:** `step209_attention_rows` (ttsim, card 0 `1792425779`): bit for bit the composition
  (`burn_tt::set_attention_rows(false)`) at `head_dim` 32 / 64 / 128, MHA, GQA folded and `q` stacked by rows, 32 to
  512 positions, masked keys and values holding NaN and infinities; the report charges each call one job. Negative
  control: the positions permuted (not reversed: a two-tile chain and the lanes' butterfly fold sum a reversal to the
  same bits) give other bits for every output. Watched failing with `P V` reading the undivided exponentials.
- **Regression:** ttsim `step183`, `step184`, `step185`, `step187`, `step193`, `step199`, `step200`, `step12_mnist`, the
  tt-kernels unit tests; Burn conformance plain 2,973 passed, 52 as expected, `--fusion` 2,970 passed, 55 as expected;
  card 0 33 of 33 (`1792425779`: `step183`, `step184`, `step187`, `step188`, `step193`, `step199`, `step200`,
  `step209`); `--smoke` 1,142 of 1,142 (`1792426484`, `step209` added).

## Packed twins, a released barrier, and weights stored transposed (2026-10-19, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 3.

- **Packed twins** (`Session::set_packed_twins`): a one-row element-wise result over a long `K` also writes its
  row packed, in its own scatter, so products and RMSNorm's statistic run no packing op. 121 fewer ops a step; each
  element-wise op ~1 us more; RMSNorm's `DIV` 18.0 -> 25.6 us (its units now wait there on the one-unit statistic).
  1.7B 24.41 / 25.01 / 25.93 -> **23.95 / 24.55 / 25.52 ms** (`1792382455`, burn-flex 311.4 / 317.7 / 335.9).
- **A barrier released by unit 0** (tt-metal's pattern: each unit spins on its own L1, unit 0 multicasts the
  release). Same build, card 1: release **24.04 / 24.48 / 25.39 ms** (`1792383988`) against polling 24.09 / 24.65 /
  25.64 (`1792384336`, `TT_BARRIER_RELEASE=0`). The barrier's ~3.8 ms a step (profile, unit 0) is mostly waiting for
  the slowest unit, not the mechanism.
- **Profile `1792382914`** (twins and release): `Step(64)` 23.22 ms (23.62, `1792379163`), 835 ops (956); products
  15.58 ms at 463 GB/s; everything else 7.64 ms.
- **Weights stored transposed** (`[n, k]`, through the unpacker's transpose, so a column of `B` is consecutive tiles;
  `silicon_probe_decode_stream::decode_products_with_their_weights_stored_transposed`, card 1, isolated products on
  the decode deal): qkv 147.9 -> 157.0 us, o 67.3 -> 68.8, gate|up 341.9 -> 357.1, down 174.9 -> 179.9, head 993.0 ->
  1,021.7. Slower everywhere; not built. Isolated, the products read at 346-412 GB/s: the ~462 in the step is the
  prefetch reading part of their weights earlier.
- **Gates:** `step207_packed_twin`, `step208_barrier_release` (ttsim, card 0 `1792382182`, `1792383833`).

## The prefetch keeps its units (2026-10-19, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 3. In a capture, once a one-row product has streamed,
every op but a product runs on at most that product's units, so the units past them stay idle for the next product's
prefetch. At 512 positions attention had spread to 120 units and taken `o`'s.

| 1.7B, profile | Before | After (`1792379163`) |
|---|--:|--:|
| `Step(512)`: the products' time over their floor | 812 us (`1792363365`) | 392 |
| `Step(512)`: `o` a layer | 52.6 us (`1792363365`) | ~37 |
| `Step(512)`: `qk`, 120 units -> 64 | 27.2 us (`1792363365`) | 27.5 |
| `silu_mul`, 120 units -> 64 | 15.5 us (`1792376868`) | 18.3 |
| the `Step(64)` replay | 23.88 ms (`1792376868`) | **23.62** |

- **Timed** (card 1): 1.7B 24.72 / 25.38 / 26.17 -> **24.41 / 25.01 / 25.93 ms** (`1792378639`, burn-flex 296.1 / 312.7 /
  328.3; 280.5 GB/s of weights at 32 tokens, 55% of 512). 135M 11.40 / 11.80 / 12.26 (`1792378993`, burn-flex 27.0 /
  29.2 / 31.7), unchanged: none of its products prefetch.
- **Where the small-ops phase leaves the step** (four changes, this day): `Step(64)` 25.61 -> 23.62 ms; products 15.60
  ms at 462 GB/s (at the read ceiling); everything else 10.01 -> 8.02 ms; every byte 297 -> 322 GB/s (58 -> 63% of
  512); the timed step's weights 258.6 -> 280.5 GB/s (50 -> 55%).
- **Gates:** `step205::ops_after_a_streaming_product_keep_off_the_prefetch_s_units` (watched failing with the cap off);
  card 0 `1792378401` (28 of 28); `--smoke` on card 0 after the four changes, 1,134 of 1,134 (`1792378998`).

## Row gathers dealt by rows (2026-10-19, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 3. A decode attention's stacked outputs (`[32, 64]`, 2
tiles) were gathered a tile a unit: 64 face-row reads on each of 2 units, 22.3 us. With fewer output tiles than units,
`gather_rows` now deals rows (at least 4 a unit), each one 1,088-byte read and two 64-byte writes.

| 1.7B `Step(64)` | Before (`1792375116`) | After (`1792376868`) |
|---|--:|--:|
| `qk`'s and `pv`'s stacking gathers, 2 units -> 16 | 22.3 us each | 8.0 |
| `P`'s gather, 64 units -> 16 | 5.3 us | 8.0 |
| the replay | 24.58 ms | **23.88** |

- **Timed** (card 1): 1.7B 25.38 / 26.03 / 26.91 -> **24.72 / 25.38 / 26.17 ms** (`1792377589`, burn-flex 301.1 / 314.2 /
  333.3; 276.9 GB/s of weights at 32 tokens, 54% of 512).
- **Gates:** `step62::rows_dealt_over_units_are_the_host_s_selection` (16 units; watched failing); conformance 2,973
  passed, 52 as expected; card 0 `1792376471` (44 of 44).

## RMSNorm's statistic from the packed row (2026-10-19, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 3, "The small ops". A decode row's statistic read its
64 tiles on one unit, ~0.33 us an entry (30.1 us a norm). Packed (`pack_row`, `[K / 32, 32]`), the same squares sum in
the same order down two tiles' rows, bit for bit.

| Per norm, 1.7B `Step(64)` | Before (`1792372923`) | After (`1792375116`) |
|---|--:|--:|
| the packing, 64 units | — | 12.2 us (barrier 4.7, data 4.8) |
| the statistic, 1 unit | 30.1 | **10.9** |
| the `DIV`, 64 units | 14.7 | 18.0 |
| a norm | 44.7 | 41.1 |
| the replay | 24.71 ms | 24.58 |

- **Timed** (card 1): 1.7B 25.48 / 26.18 / 27.01 -> **25.38 / 26.03 / 26.91 ms** (`1792374654`, burn-flex 306.3 / 318.9 /
  327.3; 269.7 GB/s of weights at 32 tokens).
- **Short of the ~0.9 ms estimated:** the packing is an op of its own, with a 64-unit barrier. The saving needs the
  row written packed by the op that makes it (the residual `Add`).
- **Gates:** unit `a_packed_row_s_statistic_is_the_row_s`; `step196` `a_decode_row_s_statistic_reads_it_packed`
  (watched failing with one packed tile too few read); conformance `--fusion` 2,970 passed, 55 as expected; card 0
  `1792374366` (30 of 30).

## Where decode's bandwidth stands, and a column broadcast in the SFPU (2026-10-19, cards 0 and 1)

**The assessment** (1.7B, card 1, before this change: timed `1792364210`, profile `1792363365`):

| Measure | Value | Of 512 GB/s |
|---|--:|--:|
| Weights a step, as the bench counts them | 6.85 GB | |
| Decode step, 32 / 128 / 256-token prompt | 26.47 / 27.14 / 27.97 ms | |
| Weight bandwidth, timed (the bench's "decode weight bandwidth") | 258.6 / ~252 / ~245 GB/s | 50 / 49 / 48% |
| Every GDDR byte over the `Step(64)` replay (7.60 GB in 25.61 ms) | 297 GB/s | 58% |
| The products over their own spans | 462 GB/s | 90% |
| Everything else: 762 ops, 391 MB in 10.01 ms | 39 GB/s | 8% |

- **The products are at the read ceiling.** A layer's four take 591 us against ~584 us for their weights at 469 GB/s;
  the prefetch already reads part of `qkv`'s and `o`'s before them. Only `down` (172 us against ~143, not
  prefetched) is clearly over.
- **The gap to 90-95% is the small ops:** ~424 us a layer in the four windows between products (`gate|up` -> `down`
  ~25, `down` -> `qkv` ~80, `qkv` -> `o` ~237, `o` -> `gate|up` ~82). 4.37 ms a step of it runs on 1-2 units;
  barriers are 4.2 ms of the step.
- **At 512 positions** attention's `qk` and a `pv` gather spread to 120 units and take `o`'s prefetch units (`o`
  35.6 -> 52.6 us a layer).

**The change: a column operand broadcast by the SFPU.** A `[rows, 1]` operand (RMSNorm's division, the softmax's
`SUB_EXP` and division) was read with `READ_BROADCAST_COL`: the mover copied column 0 into every column a datum at a
time, ~10 us of each such op's ~15 us data phase. The mover now reads the tile as it lies
(`record::READ_RUN_COL_AS_IT_LIES`), and the program first copies column 0 across in `Dst`
(`sfpu::Program::broadcast_col0`: seven lane-row rotations, the first lane held, then four stores a row group), bit
for bit the mover's tile.

| Per op, 1.7B `Step(64)` | Before (`1792363365`) | After (`1792372923`) |
|---|--:|--:|
| RMSNorm's `DIV`, 64 units | 24.1 us | 14.7 |
| softmax `SUB_EXP` and `DIV`, 2 units | 24.7 | 15.0 |
| the replay | 25.61 ms | **24.71** |
| everything but the products | 10.01 ms | 9.10 |

| Decode step, ms (32 / 128 / 256-token prompt) | Before (`1792364210`, `1792364661`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct | 26.47 / 27.14 / 27.97 | **25.48 / 26.18 / 27.01** (`1792372396`; 268.6 GB/s of weights at 32) | 294.4 / 305.2 / 329.2 |
| SmolLM2-135M | 12.62 / 13.06 / 13.59 | **11.37 / 11.76 / 12.29** (`1792372749`) | 39.7 / 30.5 / 33.1 |

- **Gates:** unit `col_broadcast_tests` (the broadcast is the mover's tile in every computed row group; every kind
  that takes a column is its plain program over the mover's tile; watched failing with six rotations and with a row
  group skipped); `step206_sfpu_col_broadcast` (ttsim, NaN in the column's padding in GDDR; watched failing with the
  broadcast dropped); record unit `records_walk_rows_to_the_same_tiles_as_dividing_per_tile`.
- **Regression:** ttsim `step30`, `step43`, `step121`, `step183`, `step184`, `step187`, `step193`, `step195`, `step196`,
  `step199`, `step200`, `step12_mnist`; `step172`/`step173` in the safe, `fast-reads` and `fast-reads` + `encoded-guard`
  images; firmware clippy plain, `encoded-guard`, `profile`, `fast-reads`; Burn conformance 2,973 passed, 52 as
  expected; card 0 `1792371974` (45 of 45, `step188` among them) and `1792372371` (mover gates and `step206`, guarded
  fast-read image).

## Decode products: their rows, a packed `A`, a streamed `K`, prefetched weights (2026-10-18, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phases 4 and 5: three of the four larger changes compared
there (the fourth, the position-major cache, is the section below). Each is bit for bit, in the backend, for any
one-row product.

| 1.7B `Step(64)` replay (card 1 profile) | ms | Run |
|---|--:|---|
| after the position-major cache | 30.91 | `1792336760` |
| the m = 1 kernel computes only its rows (`LiveRows`, `step203`) | 29.55 | `1792341444` |
| a packed `A` (`pack_row`, `step204`) | 27.90 | `1792342758` |
| a deal rotated over the channels (reverted) | 27.84 | `1792343591` |
| a packed `A`'s K blocks of 128, not 64 | 27.77 | `1792344448` |
| every one-row product's `K` streamed (replaced) | 27.88 | `1792358552` |
| only a blocked `K` streamed | 27.51 | `1792359572` |
| weights prefetched on idle units, 56 / 32 / 20 / **40** | 25.96 / 25.60 / 26.74 / **25.61** | `1792360408`, `1792361675`, `1792362531`, `1792363365` |

| Decode step, ms (32 / 128 / 256-token prompt) | Before (`1792337485`, `1792337842`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct | 31.72 / 32.31 / 33.21 | **26.47 / 27.14 / 27.97** (`1792364210`) | 301.1 / 311.6 / 327.3 |
| SmolLM2-135M | 13.71 / 14.16 / 14.66 | **12.62 / 13.06 / 13.59** (`1792364661`) | 27.0 / 29.3 / 31.5 |

- **The 1.7B's first token:** 94.8 / 158.8 / 278.3 ms, unchanged.
- **What the prefetch costs:** the latency-bound small ops it runs under slow by ~60 us a layer at 56 units (silicon
  operating notes), hence the cap.
- **Gates:**
  - ttsim: `step203`, `step204`, `step205`, `step121`, `step190`, `step198`, `step187`, `step191`, `step193`, `step197`,
    `step199`, `step39`, `step176`;
  - Burn conformance: 2,973 passed, 52 as expected; `step12_mnist`;
  - card 0 `1792361154`: 58 of 58, `step188` (the 1.7B traced against eager) among them.

## A position-major key/value cache (2026-10-18, cards 0 and 1)

[decode-attention.md](../completed-plans/decode-attention.md) A-layout (in-place-cache-write D5, decode-small-ops S1d). It is the
first of the four larger changes compared in
[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md#the-larger-changes-compared-2026-10-18).

**What changed:**
- **The layout:** `FixedCache` stores each layer's keys and values as `[1, 1, L, kv d]` when `head_dim` is a
  multiple of 32.
- **The write:** a step's row is its projection's row as it is, one index for every head. Head-major, each step paid
  two 31 us repacks a layer on 2 units.
- **What attention reads:** the same head-major view of the same tiles, so the bits are unchanged.

| Decode step, ms (32 / 128 / 256-token prompt) | Before (`1792298195`, `1792298556`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct | 33.02 / 33.52 / 34.42 | **31.72 / 32.31 / 33.21** (`1792337485`) | 295.8 / 312.8 / 331.8 |
| SmolLM2-135M | 14.04 / 14.45 / 15.02 | **13.71 / 14.16 / 14.66** (`1792337842`) | 27.9 / 35.0 / 31.3 |

- **Profile `1792336760`** (`Step(64)`, 1.7B): the replay 32.32 -> 30.91 ms, and the ops 840 -> 810. The cache
  write is 1.94 -> 0.64 ms a step, and per layer it is now:
  - two row scatters of one index, on 64 units, 10.3 us each;
  - the fused `v`'s row copied out of `qkv`, 6 us.
- **The 1.7B's first token:** 94.8 / 158.9 / 278.3 ms.
- **Gates:**
  - `step199::a_position_major_cache_writes_the_projection_s_row_as_it_is` (ttsim);
  - card 0 `1792336651`: `step187`, `step188`, `step193`, `step199`, 21 of 21.

## The cache write's and the embedding's moves spread (2026-10-18, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 1. Profile `1792293993`, `Step(64)`, showed the
cache write's 96 ops at 3.06 ms, each on 2 units, and the embedding's row select at 253 us on 3. Three changes, each
bit for bit:
- **`repack_many`:** up to 32 source tiles are read into slots of their own before any copy. The reads used to run one
  after another, 38 us for a key's or value's row a head.
- **`SCATTER_ROWS` with an index range:** one batch is split between units. A repeated row is still written once,
  from its last index.
- **The row select:** its tile groups are narrowed to the units, because a ragged batch's fill costs ~10 us a tile.

| Decode step, ms (32 / 128 / 256-token prompt) | Before (`1792292588`, `1792293687`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct | 34.35 / 34.87 / 35.76 | **33.05 / 33.59 / 34.51** (`1792295836`) | 298.9 / 305.6 / 329.4 |
| SmolLM2-135M | 14.28 / 14.68 / 15.25 | **14.04 / 14.45 / 15.04** (`1792296202`) | 26.7 / 29.0 / 31.6 |

- **Profile `1792296384`** (`Step(64)`): the replay 33.68 -> 32.34 ms. The cache write 3.06 -> 1.94 ms: the row
  scatter 25 -> 8.8 us, the repack only 38 -> 31-33 us. The embedding's select 253 -> 67 us.
- **The repack's reads cut to the span they use** (a row's two face rows, 1,152 of 4,160 bytes), after it: 1.7B
  33.02 / 33.52 / 34.42 ms (`1792298195`), 135M 14.04 / 14.45 / 15.02 (`1792298556`). Neither the reads' latency nor
  their bytes bound the repack.

## Thin products on 64 units; attention's scale and mask as one op (2026-10-18, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 4 ("The deal") and
[decode-attention.md](../completed-plans/decode-attention.md) A4b.
- **The deal:** a one-tile-row product with `K` of at least 32 tiles runs on at most 64 units
  (`session::THIN_STREAM_UNITS`): 64 units saturate the weight stream, and more only add their own `A` reads and an
  uneven last round. Each output column keeps its `K` chain, so the bits are unchanged. It touches every 1.7B product
  (`K` = 64 or 256 tiles) and the 135M's `down` (`K` = 48); the 135M head (`K` = 18) keeps every unit.
- **The scale and mask:** `kind_sfpu::SCALE_MASK_FILL` is `MUL_SCALAR` then `MASK_FILL` in one pass, bit for bit;
  burn-tt's attention applies its first mask (the caller's, else the causal one) with the scale when there is no
  softcap.

| Decode step, ms (32 / 128 / 256-token prompt) | Before (`1792290295`, `1792290681`) | Scale and mask only | Both | burn-flex |
|---|---|---|---|---|
| SmolLM2-1.7B-Instruct | 35.64 / 36.22 / 37.20 | 35.56 / 36.10 / 37.00 (`1792293194`) | **34.35 / 34.87 / 35.76** (`1792292588`) | 295.0 / 313.2 / 327.2 |
| SmolLM2-135M | 14.43 / 14.92 / 15.46 | — | **14.28 / 14.68 / 15.25** (`1792293687`) | 26.6 / 29.0 / 31.3 |

## RoPE's sum as one op (2026-10-18, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 3.
- **The change:** `x cos + rotate(x) sin`'s second product and its sum run as one pass (`MUL_ADD`, the `MulAdd`
  chain fuser), bit for bit.

| Decode step, ms (32 / 128 / 256-token prompt) | Before (`1792287482`, `1792287884`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct | 36.12 / 36.52 / 37.54 | **35.64 / 36.22 / 37.20** (`1792290295`) | — |
| SmolLM2-135M | 14.80 / 15.29 / 15.86 | **14.43 / 14.92 / 15.46** (`1792290681`) | 26.9 / 29.1 / 31.1 |

## Attention's softmax in four ops (2026-10-18, cards 0 and 1)

[decode-attention.md](../completed-plans/decode-attention.md) A4a.
- **The change:** `exp(x - max)` is one pass (`SUB_EXP`), and each clamp rides on its reduction
  (`Session::reduce_then`), bit for bit the seven ops.

| Decode step, ms (32 / 128 / 256-token prompt) | Before (`1792280991`, `1792281384`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct | 36.39 / 37.02 / 37.98 | **36.12 / 36.52 / 37.54** (`1792287482`) | — |
| SmolLM2-135M | 15.33 / 15.79 / 16.47 | **14.80 / 15.29 / 15.86** (`1792287884`) | 26.6 / 29.0 / 31.4 |

## The bound on a decode product's `A` reads (2026-10-18, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 4.
- **The probe:** `silicon_probe_decode_stream`, with `tensor::probe_skip_a_reads` making every product block
  `A`-resident, so blocks read only `B`. The products are wrong; only the time counts. Run `1792283215`.
- **The bound:** without `A`'s reads a 1.7B layer's products are ~143 us faster, ~3.4 ms a step:
  - `qkv` 181 -> 157 us;
  - `o` 73 -> 56;
  - `gate|up` 383 -> 353;
  - `down` 270 -> 198;
  - the head 1,051 -> 1,034;
  - the 135M head 307 -> 285.
- **What is left:** even without `A` each product is above its weights' stream on the same units. That is the
  kernel tail and the barrier.

## A stacked product's tail rows left unread (2026-10-17, cards 0 and 1)

[decode-attention.md](../completed-plans/decode-attention.md) A2a.
- **The cost:** the batched product gathers each head's left block into a tile row of its own, and read its 31
  tail rows as zeros, 64 bytes at a time. At `Step(512)` a 1.7B step's `pv` gather was 32,768 read entries (3.06 ms,
  profile `1792278468`).
- **The change:** under a stacked output those `M` rows reach nothing, and they are no longer read
  (`tensor::GATHER_HOLE`).
- **Gate:** `step184`, with NaN-primed staging.

| Decode step, ms (32 / 128 / 256-token prompt) | Before (`1792272596`, `1792273005`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct | 37.24 / 38.66 / 40.50 | **36.89 / 37.30 / 38.36** (`1792279829`) | — |
| SmolLM2-135M | 17.10 / 17.52 / 18.25 | **16.05 / 16.48 / 17.29** (`1792280238`) | 28.0 / 29.2 / 31.2 |

**Then the batched product's padding off `K`, used as it is** ([A1](../completed-plans/decode-attention.md)): no fill of
`Q`'s padding rows before `q k^T`.
- 1.7B: **36.39 / 37.02 / 37.98 ms** (`1792280991`).
- 135M: **15.33 / 15.79 / 16.47** (`1792281384`, burn-flex 26.9 / 29.3 / 31.5).

## A transposed `B` transposed by the unpacker (2026-10-17, cards 0 and 1)

[decode-attention.md](../completed-plans/decode-attention.md) A0-A0b.
- **What A0 found:** at `Step(512)` a 1.7B step's `q @ K^T` took 144 us a layer for ~11 read entries a unit. The
  mover transposed each key tile it read, one datum at a time (`READ_TRANSPOSED`, ~10 us a tile).
- **The change:** the mover reads the tiles as they lie (`record::GATHER_B_UNPACK_TRANSPOSE`). Unpacker 0
  transposes within each face (`Haloize_mode`), and the kernel unpacks `B`'s faces in transposed order.
- **Bits:** bit for bit with the mover's transpose, special values included (`step201`, ttsim and card 0).

| Step, ms (32 / 128 / 256-token prompt) | Before (`1792268720`, `1792269106`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct decode | 37.69 / 40.20 / 43.41 | **37.24 / 38.66 / 40.50** (`1792272596`) | 310.1 / 308.4 / 325.7 |
| SmolLM2-1.7B-Instruct first token (prefill) | 101.7 / 172.5 / 297.3 | **98.7 / 169.7 / 293.4** | 7,131 / 7,621 / 12,359 |
| SmolLM2-135M decode | 17.51 / 17.97 / 18.76 | **17.10 / 17.52 / 18.25** (`1792273005`) | 26.8 / 28.9 / 31.3 |

**The context-length slope:** a 1.7B step's cost from 32 to 256 tokens fell from 5.7 to 3.3 ms.

## Element-wise ops on a decode row's row groups (2026-10-17, cards 0 and 1)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 3. A lanewise SFPU kind on a single tile row of
fewer than 32 rows runs its programs over only the row groups its rows occupy: one of eight for a decode step's
`[1, W]`. RMSNorm's statistic already did this. The output's padding is claimed `Undefined`.
- **Kinds:** add, subtract, multiply, divide, the scalar add and multiply, sigmoid, `silu(gate) * up`.
- **Gates:** unit `row_limited_programs_keep_the_computed_rows`; `step200_row_limited_eltwise` (card 0
  `1792268664`).
- **Measured** (card 1, release, every tile, burn-flex in the same runs):

| Decode step, ms (32 / 128 / 256-token prompt) | Before (`1792266392`, `1792266789`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct | 38.93 / 41.38 / 44.58 | **37.69 / 40.20 / 43.41** (`1792268720`) | 295.4 / 312.5 / 335.4 |
| SmolLM2-135M | 18.59 / 19.03 / 19.81 | **17.51 / 17.97 / 18.76** (`1792269106`) | 27.3 / 30.1 / 31.2 |

- **Against the prediction:** -1.2 ms a 1.7B step, against ~1 ms predicted (the kernels of `DIV`, `SILU_MUL`, the
  muls and adds were ~1.24 ms a step in profile `1792210770`).

## Captured barriers on the units an op ran on (2026-10-17, cards 0 and 1)

[replay-fixed-cost.md](../completed-plans/replay-fixed-cost.md) P1.
- **The change:** a captured op's barrier counts the units it ran on. A unit that sat ops out waits (a wait-only
  `BARRIER` in its stream) before its next op and at the trace's end, and a replay adds the arrivals the capture
  counted.
- **Gate:** `step176` (ttsim; card 0 `1792266278`, 43 trace gates; `step188` `1792266393`).
- **Measured** (card 1, burn-flex in the same runs):
  - 1.7B 38.97 / 41.41 / 44.58 -> **38.93 / 41.38 / 44.58 ms** (`1792266392`);
  - 135M 18.59 / 19.07 / 19.79 -> **18.59 / 19.03 / 19.81** (`1792266789`).
- **No change, below P0's ~1.5 ms estimate:** an idle unit's arrival at a barrier did not delay the units that
  waited at it.
- **What it is for:** a unit can stream between ops without holding their barriers, which is the condition for
  decode-step-bandwidth B2's prefetch.
- **On silicon, a trace with the waits dropped still gave the right bits** (unit 0 on a 1,024-tile `K` chain, units
  1-3 reading its output next). The replay's start closes that window, so the gate checks the streams' barrier
  entries instead.
- **Under `--profile` the race was real.** The profile mode syncs after every captured op, and the first version
  took the stream's waits from the card's catch-up state, so its streams had none. The 1.7B and 135M traced
  generations then gave garbage tokens.
  - **Fixed:** the capture counts its own barriers, and each wait says how many it stands for, for the profile
    window ([replay-fixed-cost.md](../completed-plans/replay-fixed-cost.md) P1).

## A traced cache written in place (2026-10-17, cards 0 and 1)

[in-place-cache-write.md](../completed-plans/in-place-cache-write.md) D1-D4, Phase 1 of
[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md).
- **The change:** a `SharedStateTraces` capture donates its state before the step runs, and a row scatter into a
  donated cache writes the cache's own buffer. That removes the scatter's tile copy of the cache and the write-back
  after the step.
- **Safety:** buffer generations refuse by name a read of the cache after its write.
- **Also:** the write's index column, a `[1, kv]` buffer read transposed, is read as a row, not copied by a one-tile
  block copy (11.6 us, twice a layer).
- **Gate:** `step199_in_place_cache_write`.

**Measured** (card 1, release, every tile, `silicon_bench_models::traced_generation`, burn-flex in the same run):

| Decode step, ms (32 / 128 / 256-token prompt) | Before (`1792209913`, `1792210419`) | After | burn-flex |
|---|---|---|---|
| SmolLM2-1.7B-Instruct | 41.83 / 44.25 / 47.40 | **38.97 / 41.41 / 44.58** (`1792263398`) | 300.5 / 309.2 / 324.6 |
| SmolLM2-135M | 20.03 / 20.55 / 21.19 | **18.59 / 19.07 / 19.79** (`1792263801`) | 26.11 / 28.53 / 31.02 |

- **Against the prediction:** -2.83 ms a 1.7B step, against -2.26 predicted for the two cache copies (profile
  `1792210770`) plus -0.56 for the index copies.
- **The decode weight bandwidth:** 164 -> 176 GB/s at 32 tokens.
- **Profile `1792264052`** (`Step(64)`): the replay 41.16 -> 38.28 ms, its ops 1,152 -> 1,008. `scatter_nd` is 5.94 -> 3.03 ms: the k/v repack (1.83) and the row scatter (1.2). The step's barriers are 4.77 -> 4.01 ms, and everything but the products is 14.56 ms over 863 ops.
- **Validated:**
  - card 0: `step199`, `step187` (with the 135M checkpoint), `step189`, `step193`, `step186` (`1792263323`) and
    `step188` (`1792263379`);
  - ttsim: those and `step191`, `step197`.

## Decode products against their weight stream (2026-10-17, card 0)

[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 0. `silicon_probe_decode_stream`, card 0, release,
every tile (120), runs `1792261830` (first), `1792261878` (repeat, within ~1%), `1792261957` (the unit sweep) and
`1792262011` (with the heads).
- **Method:**
  - each op is captured `REPS` = 8 times in one trace and once in another;
  - the op's time is the difference over 7, medians of 9 replays after 2 warm-ups;
  - rates are 4,160-byte slots over that time.
- **Validated:** every replayed product equals the eager product bit for bit, and a stream's last slots equal `B`'s
  tiles in GDDR on the first and last unit.
- **Products:** `Session::matmul_dram`, the decode path (thin `A`, `K` whole or K-blocked for `down`), at
  `Spread::Fixed(u)`.
- **Streams:** `Session::probe_stream`, every tile of `B` read once into 64 slots at the top of `DATA`:
  - *Columns:* a unit reads columns `u, u + units, ..` down their `K` tiles, the product's deal;
  - *Rows:* a contiguous share of consecutive tiles.

| SmolLM2-1.7B product, `m = 1` | Product, 64 units | Product, 120 | `B` alone, Columns, 64 | `B` alone, Columns, 120 | `B` alone, Rows, 120 |
|---|--:|--:|--:|--:|--:|
| `qkv` `[2048, 6144]`, 51 MB | 160 us (320 GB/s) | 180 (284) | 113 (454) | 112 (458) | 105 (489) |
| `o` `[2048, 2048]`, 17 MB | 74 (229) | 73 (232) | 38 (446) | — (64 columns) | 36 (471) |
| `gate\|up` `[2048, 16384]`, 136 MB | 352 (387) | 383 (355) | 300 (454) | 306 (445) | 280 (487) |
| `down` `[8192, 2048]`, 68 MB | 269 (253) | 269 (253) | 150 (453) | — (64 columns) | 141 (485) |

The unit sweep for a product (us; 32 / 48 / 64 / 80 / 96 / 104 / 120 units):

| Product | 32 | 48 | 64 | 80 | 96 | 104 | 120 |
|---|--:|--:|--:|--:|--:|--:|--:|
| `qkv` | 221 | 188 | **160** | 180 | 163 | 171 | 179 |
| `o` | 88 | 91 | 74 | 74 | 74 | 74 | 74 |
| `gate\|up` | 556 | 434 | **352** | 398 | 395 | 391 | 384 |
| `down` | 433 | 449 | 269 | 270 | 270 | 269 | 269 |
| head `[2048, 49152]`, 403 MB | 1,625 | 1,159 | **1,024** | 1,080 | 1,082 | 1,091 | 1,051 |
| 135M head `[576, 49152]`, 113 MB | 343 | **302** | 318 | 307 | 302 | 305 | 308 |

**What it shows:**
- **The ceiling:** reads reach ~488 GB/s, 95% of 512, in the default image.
- **Channels:** a column-dealt stream is ~7% below that, and P5's "one channel a column" is not what holds the
  products back.
- **Units:** 64 units saturate GDDR.
- **The products:** 1.2-1.8x their own weight stream. The profile mode (`1792210770`) splits the gap into `A`'s
  reads (an entry a `K` tile on every unit), a ~15 us kernel tail, and the barrier of an uneven last round.

**Per layer** (1.7B, today's deal):
- the products take ~907 us;
- their weights stream in ~600 us at the column-dealt rate, ~550 us at 488 GB/s.

## The 1.7B against its roofline, and a prefill product's rate (2026-10-17, cards 0 and 1)

Where SmolLM2-1.7B (F32, one card) stands against a roofline for it (the scoreboard's
[Roofline](performance-scoreboard.md#roofline-smollm2-17b-f32-one-card) holds the targets and their derivation).

**The generation, re-measured** (`silicon_bench_models::traced_generation`, `TT_GEN_MODEL=smollm2-1.7b-instruct
TT_TILES=all TT_GEN_FLEX_SAMPLES=1`, card 1, release, run `1792258449`, `c69b9c1+dirty` with B0/B1):

| Prompt + 64 tokens | Prefill (first token) | Decode step | burn-flex: prefill / step |
|---|---|---|---|
| 32 | **315 tokens/s** (101.7 ms) | 41.80 ms | 6.0 tokens/s / 299.1 ms |
| 128 | **741** (172.6) | 44.24 | 19.0 / 309.6 |
| 256 | **861** (297.4) | 47.44 | 21.9 / 328.1 |

- Decode is unchanged from `1792209913` (41.83 / 44.25 / 47.40).
- Prefill was last measured at 267 / 657 / 771 tokens/s (`1792082994`, 2026-10-15). It gained from the decode work
  since (fused projections, block views, the fusers), none of which targeted it.
- A chunk costs about **48 ms + 0.98 ms a token** (from the 128 and 256 prompts). The marginal token is ~3.5 TFLOPS of
  products.

**A prefill product's rate** (new: `silicon_bench_tensix_ops::matmul_throughput`, card 0, every tile, TF32/HiFi4, run
`1792258604`):
- **Validated:** a grid of elements equals exact integer arithmetic, and every replay equals the eager product bit
  for bit.
- **Timing:** the replay of one traced product, with the input write and output read excluded.
- **Bytes:** counted at capture (`set_count_trace_bytes`).

| Product | Replay | TFLOPS | GDDR read (`A` / `B`) | Of the operands' bytes | Read rate | Entries |
|---|--:|--:|--:|--:|--:|--:|
| `[256,2048] @ [2048,2048]` | 1,066 us | 2.0 | 204 MB (68 / 136) | 32x `A`, 8x `B` | 192 GB/s | 49,152 |
| `[256,2048] @ [2048,8192]` | 2,433 us | 3.5 | 801 MB (256 / 545) | 120x `A`, 8x `B` | 329 GB/s | 192,512 |
| `[1024,2048] @ [2048,2048]` | 2,504 us | 3.4 | 818 MB (273 / 545) | 32x `A`, 32x `B` | 327 GB/s | 196,608 |
| `[1024,2048] @ [2048,8192]` | 8,224 us | 4.2 | 3,203 MB (1,022 / 2,181) | 120x `A`, 32x `B` | 390 GB/s | 770,048 |

All four run on 120 units, one op each. Eager, the same products take 1.56 / 5.03 / 5.10 / 16.64 ms.

**Reading:**
- **The products are bound by GDDR, not by the Matrix Unit.**
  - `B` is read once per tile row of `A` (`m / 32` times).
  - `A` is read once per two-column output block, at most once per unit: 32x at `N` = 2048, 120x at 8192.
  - The largest product moves 3.2 GB for 77 MB of operands, at 83% of the 469 GB/s read ceiling.
- **Its arithmetic alone would take ~0.21 ms:** 524,288 tile products over 120 units at ~64 cycles each (HiFi4),
  1,350 MHz. That is ~2.5% of the replay.
- **So the product is ~40x from compute-bound.** About 4x of that is per-unit blocking: with an `A` strip and a `B`
  strip held in L1, each unit reads its operands once, ~0.8 GB in all. The rest is multicast, which shares the
  strips along the grid's rows and columns so each operand leaves GDDR once.
- **The peak of ~166 TFLOPS** (HiFi4, 120 units) is derived from the published figure, not measured: 774 TFLOPS at
  LoFi on 140 tiles at 1,350 MHz is 4,096 FLOP a cycle a tile, and HiFi4 runs four phases.

## A decode step in bytes, and the activation once a unit (2026-10-17, cards 0 and 1)

[decode-step-bandwidth.md](../completed-plans/decode-step-bandwidth.md) B0 and B1.

**B0: the count.** With the profile mode on, each captured op's GDDR traffic is counted when its trace is stored:
- every unit's stream and both sections of each `PAIR_CALL`;
- records expanded as the movers expand them;
- a gather's reads split into its `A` slots and its `B` slots.

`ops.tsv` gains `read_bytes`, `write_bytes`, `reads`, `writes`, `a_bytes`, `b_bytes` and `gbps`, and each trace in
`summary.md` a by-label traffic table and a "Step budget". The gate is `step197_trace_bytes`: a traced step's
products read each weight's tile slots once.

**The 1.7B step in bytes** (profile `1792202359`, `Step(64)`, card 1, 42.27 ms):

| | Ops | ms | GDDR MB (read + written) | GB/s |
|---|--:|--:|--:|--:|
| Products | 97 | 24.00 | 8,218 + 107 (`B` 6,952, `A` 1,247) | 347 |
| Attention's products | 144 | 2.93 | 64 + 26 | 31 |
| The cache write and its write-back | 240 | 5.93 | 423 + 403 | 139 |
| Everything else | 671 | 9.40 | 241 + 122 | 39 |

- **The whole step:** at 469 GB/s its bytes would take 20.5 ms, and the weights alone 14.8.
- **The products by shape:** 120 units 355 GB/s, `o` on 64 units 292, the K-blocked `down` 324.
- **One layer:** `qkv` 335 GB/s, `o` 295, `gate|up` **367** (396 over its data phase), `down` 327.
- **Refuted:** "`gate|up` at ~490 GB/s" (decode-matmul-bandwidth P3, below) does not hold.

**B1: the activation once a unit.** A product's later blocks on a unit skip `A` (`GATHER_A_RESIDENT`), bit for bit
(gate `step198`).
- **Where it applies:** `gate|up`, 272 blocks on 120 units, and the head, 816. The other products run one block a unit.
- **Bytes and entries** (profile `1792210770`):
  - `A` 1,247 -> 944 MB a step;
  - `gate|up` 50,176 -> 40,448 entries, 428 -> 383 us;
  - the head 1,223 -> 1,049 us;
  - the products 24.00 -> 22.83 ms, the replay 42.27 -> 41.16.

**Bench:** `TT_TILES=all TT_GEN_MODEL=<model> TT_GEN_FLEX_SAMPLES=1 cargo xtask bench --device 1 --filter
silicon_bench_models::traced_generation`; release, card 1, every tile, 2 warm-ups, 9 samples, burn-flex in the same
run.

| decode step, ms, 32 / 128 / 256-token prompt | before (`1792189445`) | B1 | burn-flex, same run |
|---|--:|--:|--:|
| SmolLM2-1.7B | 42.97 / 45.41 / 48.59 | **41.83 / 44.25 / 47.40** (`1792209913`) | 301.7 / 310.8 / 329.4 |
| SmolLM2-135M | 19.94 / 20.42 / 21.11 | 20.03 / 20.55 / 21.19 (`1792210419`) | 26.5 / 28.4 / 31.5 |

**The prefetch probe** (`silicon_probe_prefetch_overlap`, card 0, `1792210511` and after):
- Weight tiles streamed by units 64-119 into the top of `DATA` land bit for bit, and adds on units 0-63 under them
  keep their bits.
- Eagerly, overlap cannot be seen. An add takes ~290 us of host time to queue on 64 units, and the stream's ~300 us is
  its own queueing on 56 units, so "both" is the sum (2.53 + 0.30 -> 2.84 ms).
- In a replay, a captured barrier involves every unit, so the prefetch first needs replay-fixed-cost P1.
- **The ceiling:** L1 above a product's `A` is ~630 KB a unit, ~75 MB across the card, against 273 MB of weights a
  layer. That caps the prefetch at ~4.4 ms a step.

## RMSNorm's statistic over a decode row's row groups (2026-10-16, cards 0 and 1)

[decode-small-ops.md](../completed-plans/decode-small-ops.md) S3, "next if it pays". Bench: `TT_TILES=all TT_GEN_MODEL=<model>
TT_GEN_FLEX_SAMPLES=1 cargo xtask bench --device 1 --filter silicon_bench_models::traced_generation`, release, card 1,
2 warmups, 9 samples, burn-flex in the same run; profiles the same with `--profile` (1.7B, `Step(64)`, unit 0).

**What changed.** A decode row is tensor row 0 of each tile: 4 of the SFPU's 32 `Dst` loads a tile. The statistic's
programs (sum of squares, fold, `sqrt(sum / n + eps)`) run only the row groups that hold a tile row's rows
(`sfpu::reduce::row_offsets`); a ragged last tile row has programs of its own. Bit for bit as before (no value moves
between rows); the output's other rows were already claimed `Pad::Undefined`.

| A norm's statistic, `Step(64)`, 1.7B (us, 49 a step) | span | kernels | data |
|---|--:|--:|--:|
| before (`1792188326`) | 35.90 | 14.95 | 19.16 |
| row-limited (`1792190118`) | **26.52** | **5.58** | 19.15 |
| row-limited, rows read thin too (`1792192008`, reverted) | 28.32 | 5.58 | 21.01 |

The `DIV` after it is unchanged: 30.9 us on 64 units (kernels 8.90, data 15.7).

| decode step, ms, 32 / 128 / 256-token prompt | before (`1792186180`) | row-limited | burn-flex, same run |
|---|--:|--:|--:|
| SmolLM2-1.7B-Instruct | 43.42 / 45.85 / 49.00 | **42.97 / 45.41 / 48.59** (`1792189445`) | 303.4 / 311.2 / 329.3 |
| SmolLM2-135M | 20.20 / 20.66 / 21.34 | **19.94 / 20.42 / 21.11** (`1792189939`) | 28.0 / 29.9 / 32.6 |

**The thin read that lost.** `READ_RUN` with a row count read each tile through its used rows (`1024 + 64 r` bytes, as
a thin matmul `GATHER` reads `A`): ~74% fewer bytes, the same 64 entries. The read got slower (19.15 -> 21.01 us) and
the step did not move (1.7B 42.99 / 45.40 / 48.57, `1792191435`; 135M 20.06 / 20.54 / 21.24, `1792191823`). A row
read by one unit costs per read, not per byte, as decode-matmul-bandwidth P1 found for two face-row reads a tile. It
passed the mover gates in both read modes and `--smoke` (1,104 of 1,104, `1792192846`) and was reverted.

**Gates:** unit `sfpu::norm` (rows 1-49, NaN padding, control `a_row_group_too_few_differs`); `step196_row_limited_rms`
(ttsim; card 0 `1792194490`); `step195` and `step193` on ttsim and card 0 (`1792189325`, `1792194490`); `step187` on
ttsim; Burn conformance (`norm`, `rms`) plain and `--fusion`, no unexpected result.

## Decode fusers: sigmoid, SiLU and RMSNorm (2026-10-16, cards 0 and 1)

[decode-small-ops.md](../completed-plans/decode-small-ops.md) F0 (decode on `Tt`), S2b, S3;
[kernel-fusion.md](../plans/kernel-fusion.md) Phases 2 and 4.

**Gates:**
- On card 0: `step194_fused_sigmoid_silu` 4 of 4 (BF16 included, `1792186176`), `step195_fused_rms_norm` 3 of 3
  (`1792186165`), `step193_fusion_decode_trace` 4 of 4 (SmolLM2-135M on `Tt` included, `1792186169`).
- On ttsim: `step12` (`e2e`, `add_relu` still fused) and the Llama gates (`step187`, `step191`, `step192`).
- Burn conformance on ttsim, plain and `--fusion`: no unexpected result.

**Bench:** `TT_TILES=all TT_GEN_MODEL=<model> TT_GEN_FLEX_SAMPLES=1 cargo xtask bench --device 1 --filter
silicon_bench_models::traced_generation`, release, card 1, 2 warmups, 9 samples, burn-flex in the same run. The model
now runs on `Tt` (`TT_GEN_FUSION=0` gives `TtBackend`).

| decode step, ms, 32 / 128 / 256-token prompt | before (`TtBackend`) | `Tt`, three fusers | burn-flex, same run |
|---|--:|--:|--:|
| SmolLM2-1.7B-Instruct | 45.23 / 47.71 / 50.78 (`1792174499`) | **43.42 / 45.85 / 49.00** (`1792186180`) | 304.2 / 316.0 / 335.8 |
| SmolLM2-135M | 22.46 / 22.95 / 23.63 (`1792174412`) | **20.20 / 20.66 / 21.34** (`1792186583`) | 26.9 / 30.7 / 31.6 |
| 1.7B build (capture and warm-up), s | 70.2 | 69.3 | |

**What changed.**
- **Sigmoid.** burn-fusion 0.21 sends `sigmoid` as Burn's 8-op composition. The chain fuser runs `TtBackend`'s
  sigmoid for it, which removes F0's +1.5 / +2.2 ms. A decode step on `Tt` gives `TtBackend`'s logits bit for bit.
- **`silu(gate) * up`:** one SFPU pass (`SILU_MUL`), 49 us, where the sigmoid and two muls were three jobs.
- **RMSNorm** up to its scale: the statistic `sqrt(mean(x x) + eps)` as one reduction kernel (`sfpu::norm`), then
  the existing `DIV`. That is two jobs a norm where there were five.

**The version that lost** (run `1792184225`, profile `1792184874`):
- The norm was one kernel that also divided, the row unpacked a second time.
- It took **640 us a norm** (95% kernel), 31.3 of a 70.8 ms 1.7B step (71.53 / 73.94 / 77.14 ms; 135M 28.90-30.07).
- `DIV`'s body does not fit the 32-entry replay buffer, so each of its ~1,000 instructions a tile is pushed from the
  role program, and one unit pushed them for all 64 tiles. The separate `DIV` spreads those tiles over the units.
- The lesson: fuse a reduction's sequential part, and leave its element-wise map a parallel op.

## Block views: RoPE and SiLU without repacks or copies (2026-10-16, cards 0 and 1)

[decode-small-ops.md](../completed-plans/decode-small-ops.md) S1 and S2a; gate `step192_block_views` (ttsim; card 0 runs
`1792168902`, `1792174393`); `step188` on card 0 (`1792170465`); `--smoke` 1,096 of 1,096 (`1792175641`); Burn
conformance on ttsim with no unexpected result; the MNIST training regression (`step12`, `e2e`) matches its golden. Bench: `TT_TILES=all TT_GEN_MODEL=<model> TT_GEN_FLEX_SAMPLES=1 cargo xtask bench
--device 1 --filter silicon_bench_models::traced_generation`, release, card 1, 2 warmups, 9 samples, burn-flex in the
same run.

**What changed.**

- **Element-wise ops on a block view.** A view that is a block of its buffer (`Strided::as_block`: its elements fill
  a tile-aligned block one to one) runs the op on that block where it lies (`Session::eltwise_blocks`; each operand's
  `READ_RUN` counts over the output's grid at its parent's row stride). Examples: SiLU's `gate` and `up` columns of
  the fused product, and `q`'s heads along a projection's row. No firmware change.
- **RoPE in the projection's layout.** In decode, `q` is `[1, h, 1, d]` with every head in row 0 of the projection.
  Laying it out as `[h, d]` moves data from one row to many, which no tile move does, so both `cat` and `x cos` were
  element repacks (~38 us each on 2 units).
  - Now the table is laid over the heads by tile copies (`Strided::layout_moves`), kept beside it
    (`TtTensor::derived`), once a step.
  - The halves' `cat` is a permutation of the projection's tile columns (`region::cat_in_layout`).
  - `head_dim` 32 (halves of 16 columns) keeps the repack.
- **A regrouped GQA `q` is made plain once** (`operand_blocks`). Without this, SmolLM2-135M's step went 23 -> **40 ms**
  (profile `1792172763`): `q` in the projection's layout, regrouped `[kv, groups, d]`, is not a block, so attention
  fell to Burn's composition and repacked the keys a group, 214 us.

**Result.**

| Step (ms), 32 / 128 / 256-token prompt | before (`1792161623`, `1792162031`) | after (`1792174499`, `1792174412`) |
|---|--:|--:|
| SmolLM2-1.7B | 47.90 / 50.37 / 53.53 | **45.23 / 47.71 / 50.78** (22.1 / 21.0 / 19.7 tokens/s) |
| SmolLM2-135M | 22.91 / 23.35 / 23.98 | **22.46 / 22.95 / 23.63** (burn-flex 29.5 / 31.0 at 128 / 256) |

**Where the 1.7B step changed** (`Step(64)`, profile `1792171171` against `1792162257`):

| Part, ms a step | before | after |
|---|--:|--:|
| `float_cat` (RoPE's halves) | 1.83 | 0.30 |
| `float_mul` (RoPE, SiLU, the norm's `gamma`) | 3.75 | 1.91 |
| `sigmoid` | 1.28 | 1.08 |
| `attention/qk` (q's row gather became a fill-pad) | 1.75 | 1.55 |
| `float_scatter_nd` (the key write now repacks, as the value's did) | 3.89 | 4.80 |

- **The key write's new repack, 0.9 ms.** The key reaches the cache write in the projection's layout and repacks
  there (38 us a layer), as the value already did. Both repacks are S1d, a `SCATTER_ROWS` that reads its rows from a
  strided view.
- **The 135M step gained only 0.4 ms.** Its regrouped `q` is now made plain once (6 us), and its key write repacks
  too.

**F0: the same step on `Fusion<TtBackend>`** (`TT_GEN_FUSION=1`; gate `step193_fusion_decode_trace`, card 0
`1792174399`):

| ms | `TtBackend` | `Fusion<TtBackend>` |
|---|--:|--:|
| 1.7B decode step, 32 / 128 / 256 | 45.23 / 47.71 / 50.78 | 47.49 / 49.90 / 53.08 (`1792172342`) |
| 135M decode step | 22.46 / 22.95 / 23.63 | 24.00 / 24.52 / 25.15 (`1792174906`) |
| 1.7B build (capture and warm-up) | 70,158 | 74,080 |
| 135M build | 16,397 | 17,962 |

- **Capture works, and replays run no Burn op.** But burn-fusion 0.21 does not forward activations, so its
  `sigmoid` is Burn's default composition: eight ops (cast, `x -1`, `exp`, `+1`, `log`, `x -1`, `exp`, cast) where
  burn-tt has one.
- **The tax:** +1.5 / +2.2 ms a step, and logits not always bit for bit `TtBackend`'s (one case of four differed by
  7.9e-6).
- **What burn-fusion fuses today in a decode step: nothing.** The only fuser starts on `Add` or relu.

## Decode matmuls read only the activation rows they use (2026-10-16, cards 0 and 1)

Roadmap Track 1, SmolLM2-1.7B "Next, by that profile": the matmuls' bandwidth
([decode-matmul-bandwidth.md](../completed-plans/decode-matmul-bandwidth.md), P0-P2). They were 59.5% of a 1.7B decode step,
33.8 of 56.8 ms (`1792110380`).

**What the jobs read** (P0, host only, `tt-kernels` test `decode_products_jobs_rounds_and_bytes`, 120 units). Every
`m = 1` product read whole `A` tiles (4,160 bytes) for one row of 32: a step's products moved 12.06 GB, 5.11 GB of
it `A`'s padding, ~357 GB/s at the profile's 33.8 ms. `gate`/`up` (256 output columns, two a job, 128 jobs on 120
units) left 8 units running two jobs while 112 ran one. The L1 plan caps every K-whole `m = 1` block at two columns
of `K` = 2048 (64 `A` + 128 `B` slots of the arena's ~215), so a unit cannot take a third in one job.

**What changed:**
- **P1, thin `A` reads.** `GATHER`'s free flag bits 3-7 carry `r` (1..=16, `record::gather_rows`), set by
  `BlockPlan` on the gathers of `op(A)`'s last tile row when `m % 32` is 1..=16 and `A` is not transposed
  (`tensor::thin_rows`; `Session::set_thin_matmul_reads`, on by default). Each such tile is one read of its datums
  through row `r - 1` of face 1, `1024 + 64 r` bytes (1,088 for `m = 1`, was 4,160). The rest of the L1 slot keeps
  what it held; with face 0's rows past `r` (read from `A`'s padding) it reaches only the output's padding rows,
  whose claim is then `Pad::Undefined`. No zeroing is needed: consumers that need zero padding already refill it
  (`Session::meet`). Packed BF16 reads a tile with at most 16 valid rows the same way, from its metadata, with no
  flag (its fill already zeroes the rest).
- **P2, the last round spread.** For a one-tile-row product with `K` whole and unpipelined, `tensor::thin_runs`
  deals whole rounds of the plan's width, then the remainder as even runs over the units: `gate`/`up` 8 units with
  2 + 2 columns -> 16 with 2 + 1 (the busiest unit 4 -> 3 columns, `ceil(256 / 120)`); the tied head 14 -> 13.

**Read shape, measured (P1's decision).** Two 64-byte face-row reads a tile (2x the entries, 1/32 the bytes) first:
the 1.7B step 57.21 / 59.64 / 62.81 -> 55.69 / 58.13 / 61.30 ms (`1792114379`), and the 135M step **slower**, 24.40 /
24.84 / 25.53 -> 25.43 / 25.81 / 26.51 (`1792114782`). One prefix read a tile instead (the same entry count as a whole
tile, ~27% of the bytes): 51.15 / 53.55 / 56.71 and 24.07 / 24.51 / 25.21 (`1792115180`, `1792115571`). The B
mover's cost is per record-expanded entry as much as per byte, so a read shape must not add entries.

**Measured** (card 1, release, every tile, default spread, burn-flex in the same run):

| Decode step, 32 / 128 / 256-token prompt | Before (`1792109477`, `1792110130`) | P1 (`1792115180`, `1792115571`) | P1 + P2 (`1792118484`, `1792118871`) | burn-flex (same run as P1 + P2) |
|---|---|---|---|---|
| SmolLM2-1.7B | 57.21 / 59.64 / 62.81 ms | 51.15 / 53.55 / 56.71 | **49.78 / 52.27 / 55.44** (20.1 / 19.1 / 18.0 tokens/s) | 294.4 / 307.8 / 334.7 |
| SmolLM2-135M | 24.40 / 24.84 / 25.53 | 24.07 / 24.51 / 25.21 | **24.14 / 24.57 / 25.25** | 26.05 / 28.24 / 30.44 |

- A 256-token prompt plus 64 tokens: 1.7B 4,292 -> **3,830 ms** (burn-flex 31,206); prefill unchanged (267 / 656 /
  771 tokens/s).
- Decode reads the 1.7B weights at 123-138 GB/s, was 109-120.
- The 1.7B traces hold 155.6 KB of the 240 KB program cache (155.5 before: P2's one-column jobs add one program).

**Where the matmul time went** (the profile mode, `Step(64)`, unit 0, 1.7B; `1792110380` before, `1792115848` P1,
`1792119119` P1 + P2):

| Products | Before | P1 | P1 + P2 |
|---|--:|--:|--:|
| `q`/`k`/`v`/`o` (64 units), us each | 94.9 | 73.8 | 73.8 |
| `down` (K-blocked, 64 units) | 343.3 | 267.9 | 267.8 |
| `gate`/`up` and the head (120 units) | 335.6 | 286.4 | 261.3 (`gate`/`up` 241) |
| all 169 products, ms a step | 33.79 | 27.55 | **26.32** |
| the step, ms | 56.81 | 50.61 | 49.38 |

**What bounds them now: entries, not bytes.** A `q` job now reads 64 `B` tiles and 64 thin `A` tiles (337 KB) in
~60 us of data on each of 64 units, ~290 GB/s card-wide, below the ~358 GB/s whole tiles reached. Its 128
record-expanded entries at ~0.45 us each are most of that time. Fewer entries a tile, or more units on the narrow
products (P3's fused `q|k|v` on 120 units; split-K, P4), are what is left; not fewer bytes.

**P3, fused projections** (`Llama::fused`, gate `step191_fused_projections`, card 0 `1792161551`): each layer's
`q|k|v` and `gate|up` one product each, outputs split by column views, bit for bit the unfused model. The 1.7B step
**47.90 / 50.37 / 53.53 ms** (`1792161623`, burn-flex 291.5 / 300.4 / 328.5), the 135M step **22.91 / 23.35 / 23.98**
(`1792162031`, burn-flex 26.43 / 28.21 / 30.65). Profile `1792162257` (`Step(64)`, 47.46 ms):

- **Products 24.01 ms.**
  - `gate|up` is 426 us, two of 241 before: ~490 GB/s card-wide, GDDR's ceiling.
  - `qkv` is 180 us, three of 74 before. 37 us of it is unit 0 at the barrier: an uneven last round of 2 and 1
    columns.
  - `o` (74 us) and `down` (268 us) run on 64 units at ~300 GB/s. 64 x 8 requests in flight do not cover GDDR's
    latency.
- **Everything else 23.4 ms**, now as large as the products:
  - the RMSNorm's composed ops (`mean_dim`, `div`, `sqrt`, `powi`, scalars), ~5 ms;
  - RoPE's repacks, ~3.6 ms;
  - the cache write, ~5 ms;
  - the softmax, ~2 ms.

Gates: `step190_thin_matmul` (ttsim; card 0 runs `1792113956`, `1792115747`, fast-reads `1792116118`), with
`step77`'s BF16 matmuls (ragged rows, NaN-poisoned padding) for the packed path; `step185`/`step187`/`step188` bit for
bit (`1792115747`, `1792118267`); `--smoke` 1,083 of 1,083 (`1792116807`); Burn conformance on ttsim with no unexpected
result (`1792113791`; after P2 `1792117214`).

## A cache write of one row a head (2026-10-16, cards 0 and 1)

Roadmap Track 2 item 6, step 6 (`decode-length-cost.md` B3), from the 1.7B profile below: a fixed cache's write
expanded the new key and value to the cache's whole shape and `mask_where`d them in, 24% of a decode step.

**The change:**
- **`SCATTER_ROWS`**, NC's first record that reads indices (`tt_isa::dm::record`): B stages an index tile and the
  values' tile row; NC writes each staged row's two 64-byte face-rows a tile column at the row the index names, a
  repeated index's last row only, `DOMAIN` before any write.
- **`Session::scatter_rows`**: a tile copy, then the scatter, one job per group of tile columns (every index of those
  columns, in order, so a spread never splits a row's writers).
- **burn-tt**: `scatter_nd` with `Assign` is that op; with one coordinate the indices are read where they are, with
  no flat-row ops.
- **`FixedCache`**: a step writes `rows = h max_len + position` (`[kv_heads, 1]`, built once a step) with
  `scatter_nd`. Prefill chunks keep `mask_where` (their padded tail may run past the cache).

Gates: `step189_scatter_rows` (ttsim; card 0 run `1792109189`, with `step185`, `step187`, `step188` and the mover gates,
30 of 30), Burn's `scatter`/`gather_scatter_nd`/`select` conformance plain and under `Fusion` (186 of 186, ttsim).

**Measured** (card 1, release, every tile, default spread, burn-flex in the same run):

| | Decode step, 32 / 128 / 256-token prompt | Prompt + 64 tokens | burn-flex step |
|---|---|---|---|
| SmolLM2-1.7B before (`1792082994`) | 73.65 / 76.08 / 79.30 ms | 4,789 / 4,992 / 5,332 ms | |
| SmolLM2-1.7B now (`1792109477`) | **57.21 / 59.64 / 62.81** (17.5 / 16.8 / 15.9 tokens/s) | **3,757 / 3,957 / 4,292** | 298.3 / 307.5 / 333.9 |
| SmolLM2-135M before (`1792089070`) | 25.81 / 26.28 / 26.99 | | |
| SmolLM2-135M now (`1792110130`) | **24.40 / 24.84 / 25.53** | 1,580 / 1,615 / 1,682 | 26.66 / 28.97 / 31.12 |

- Prefill is unchanged (1.7B: 267 / 658 / 774 tokens/s).
- Decode reads the 1.7B weights at 109-120 GB/s, was 86-93.
- The 1.7B traces hold 1.10 GB of streams, was 1.54; the driver's build is 67.2 s, was 76.2.

**Where the cache write's time is now** (the profile mode, `Step(64)`, run `1792110380`; 56.8 ms a replay, every op
covered). 48 writes a step (24 layers, keys and values), 5.03 ms in all:

| Part | ops | ms | us each |
|---|--:|--:|--:|
| the row scatter (`SCATTER_ROWS`) | 48 | 1.30 | 27.0 |
| the scatter's tile copy of the cache | 48 | 1.13 | 23.5 |
| the trace's write-back (`copy_into`) | 48 | 1.13 | 23.5 |
| a repack of the value (once a layer) | 24 | 0.91 | 38.1 |
| a block copy of the value | 48 | 0.56 | 11.7 |

The two whole-cache copies (2.26 ms) are what writing in place would remove (the plan's Phase 2, capture-level
donation); the value's repack and block copy (1.47 ms) are its layout after RoPE and the head split, not the cache.
`float_matmul` is now 59.5% of the step (33.8 ms).

## Where a SmolLM2-1.7B step goes: the profile mode (2026-10-15, cards 0 and 1)

The first profile from the profile mode (`TT_PROFILE`, `cargo xtask bench --profile`; `burn_tt::profile`,
`tt_kernels::profile_mode`, gate `silicon_profile_mode`).

**The run:** `TT_TILES=all TT_GEN_MODEL=smollm2-1.7b-instruct TT_GEN_FLEX_SAMPLES=1 cargo xtask bench --profile
--device 1 --filter silicon_bench_models::traced_generation`, run `1792091115`. The profile is in
`target/silicon/profile/1792091115/`.

**Coverage:**

- Every decode step trace is fully covered (1,438-1,443 ops each, 341-693 replays, none overflowed).
- **Their per-op medians sum to 73.5 / 74.5 / 76.0 / 79.3 ms a replay**, against 73.7-79.3 ms for the unprofiled
  decode step (`1792082994`): the attribution accounts for the whole step.
- Prefill chunks get 11-12 replays each, so 32-46% of their ~1,500 ops are covered. The 24 layers are alike, so the
  covered stretch stands for the rest by label.
- Profiled replays are host-timed at ~208 ms against 74: the mode's per-replay window writes and syncs, not the device.

**A decode step (`Step(64)`, 73.5 ms):**

| Label | Ops | ms | Share |
|---|--:|--:|--:|
| `float_matmul` | 169 | 33.7 | 46% |
| `float_expand` | 72 | **17.9** | **24%** |
| `float_mul` | 241 | 3.6 | 5% |
| `float_mask_where` | 48 | 2.2 | 3% |
| `attention/softmax` | 168 | 2.0 | 3% |
| `float_cat` | 48 | 1.8 | 2% |
| `attention/qk` + `/pv` | 144 | 3.1 | 4% |
| the rest (norms, SiLU, adds, masks) | ~550 | ~9 | ~13% |

- **The cache write is a quarter of a decode step.** `FixedCache`'s masked write expands the new key and value to
  the cache's whole shape: a 120-unit row gather of ~355 us, twice a layer, since this model keeps all 32
  key/value heads. SmolLM2-135M has 3, so it never showed. A row write at a device-held position (the deferred B3
  of `decode-length-cost.md`) would replace both the expand and the `mask_where`.
- **The matmuls read the 6.85 GB of weights at ~200 GB/s**, 40% of the 512 peak. The tied output head (402 MB) takes
  1.44 ms, 279 GB/s.
- **The rest is ~1,200 small ops at 6-50 us each:** per-op cost and fusion territory.

**A 256-token prefill chunk** (32% covered): matmuls 62%, the softmax 10%, attention's mask 6.5%, `float_mul` 5%,
`float_select` 5%.

**The cost of stamping** (card 1, the 135M bench; runs `1792088908` and `1792089070`):

| | Decode step, 32 / 128 / 256-token prompt |
|---|---|
| Stamping compiled in, profiling off | 26.28 / 26.74 / 27.45 ms |
| Stamping compiled out (now the default) | **25.81 / 26.28 / 26.99 ms** |

About 0.46 ms a step, 1.8%. So stamping is now the firmware's `profile` feature: the default images carry none of
it, and profiling without it is refused by name.

## SmolLM2-1.7B-Instruct on the card (2026-10-15, card 1)

The first model past 1B parameters (Track 1; `tt_models::llama::SMOLLM2_1_7B_INSTRUCT`). Setup:

- **Model:** 24 layers, width 2048, 32 heads, F32 (6.85 GB of weights).
- **Bench:** `silicon_bench_models::traced_generation` with `TT_GEN_MODEL=smollm2-1.7b-instruct`, card 1, release,
  every tile, default spread, run `1792082994`.
- **Shapes:** chunks of 64/128/256, step lengths 64/128/256/512, a 512-position cache.
- **burn-flex:** the eager growing cache in the same run, 3 samples (`TT_GEN_FLEX_SAMPLES=3`), as a sample takes 23
  to 31 s.
- **Validated:** the traced 32-token prompt bit for bit against the eager schedule on the card. Gate
  `step188_smollm2_1_7b` on card 0 (`1792080640`) agrees with Flex and with the eager generation.

| Prompt + 64 tokens | Prefill (first token) | Decode step | Total | burn-flex: prefill / step / total |
|---|---|---|---|---|
| 32 | **267 tokens/s** (120.0 ms) | **73.65 ms, 13.6 tokens/s** | 4,789 ms | 7.6 tokens/s / 293.4 ms / 22,722 ms |
| 128 | **657** (194.9) | **76.08, 13.1** | 4,992 | 23.0 / 312.0 / 25,260 |
| 256 | **771** (331.9) | **79.30, 12.6** | 5,332 | 24.7 / 332.6 / 31,304 |

- **Traced against burn-flex:** decode 4.0-4.2x faster, prefill 29-35x, a whole generation 4.7-5.9x.
- **Decode is not memory-bound yet.**
  - A step reads every F32 weight once, 6.85 GB. Done in 73.7-79.3 ms, that is **86-93 GB/s, 17-18% of the card's
    512 GB/s** (469 measured for reads across 120 tiles).
  - The floor at that bandwidth is ~14.6 ms a token, so decode is about 5x from it. Its m = 1 matmuls (one job an
    output tile, the `K` tiles a serial chain on one unit) are the first suspect; profile before choosing.
- **Footprint:**
  - the seven traces hold 155 KB of the 240 KB program cache on the fullest unit (SmolLM2-135M: 89 KB) and 1.54 GB
    of streams;
  - the driver's build is 76.2 s.
- **Untraced** (gate run `1792080640`, card 0, every tile): a decoded token is about 530 ms; the first prompt pass is
  36.5 s, cold (the weights are uploaded on first use).
- **The simulator** (one tile) cannot capture a 2048-wide step: "a list's programs do not fit an empty program cache"
  on an element-wise op. The traced gate is silicon only until traces are segmented.

## Decode length and trace size (2026-10-15, cards 0 and 1)

Plan and full tables: [decode-length-cost.md](../completed-plans/decode-length-cost.md). The setup:

- **Benches:** `traced_generation` and `smollm2_replay_profile`, SmolLM2-135M F32 30 layers, card 1, release, every
  tile, default spread, burn-flex in the same run.
- **Gates:** card 0, bit for bit against the growing cache.

**Trace size** (`traced_generation`):

- **Before, `1792074320`:** the step and 64/128/256 chunks took 3,754 MB of streams against 545 MB of entries. Each
  `PAIR_CALL` section had its own slot-rounded region, ~4,360 bytes for ~810 of entries.
- **After, `1792076190`:** one region a unit, sections 64-byte aligned. 563 MB (1.0x the entries), and the driver's
  build went from 44.9 s to 18.8 s. Replay times are unchanged.

**Where a step's length cost went** (one layer, unit 0's device time):

- **64 against 512 positions** (`1792076366`, `1792076371`): +223 us. Of that, `repeat_kv`'s `cat` was +79 (and
  70 us at 64 already), attention's `qk`/`pv`/softmax/mask +77, the `k`/`v` expand +27, the masks +30 (once a
  step), `mask_where` +8 and the write-back copies +3.
- **After the grouped-query fold** (`1792078810`, 512 positions): 1,855.6 -> 1,682.3 us. `cat` went 149 -> 19,
  `qk` 92 -> 69 and `pv` 86 -> 66.

**Generation over a 512-position cache** (prompt + 64 tokens):

| | Decode step, 32 / 128 / 256-token prompt | Total | Run |
|---|---|---|---|
| Before | 32.29 / 32.29 / 32.29 ms | 2,077 / 2,087 / 2,111 ms | `1792076190` |
| Grouped-query fold | 27.32 / 27.31 / 27.32 | 1,761 / 1,770 / 1,795 | `1792078651` |
| Fold and steps of 64/128/256/512 | **26.13 / 26.60 / 27.31** | **1,688 / 1,726 / 1,795** | `1792078489` |
| burn-flex | 26.75 / 29.10 / 31.57 | 1,866 / 2,345 / 3,015 | `1792078489` |

With the step lengths: seven traces (4 steps and 3 chunks), 517 MB of streams, 89.3 KB of the 240 KB program cache on
the fullest unit. The first token is 35.1 / 46.0 / 69.3 ms (was 38.8 / 49.6 / 73.0). What still grows with the
cache is its write (`expand` and `mask_where`, whole-cache): 1.2 ms a step between 64 and 512 positions.

## Traced generation, end to end (2026-10-15, cards 0 and 1)

Roadmap Track 2 item 6, next steps 2 and 3. The setup:

- **What runs:** `tt_models::generate::TracedGenerator` on SmolLM2-135M (F32, 30 layers): the step and
  chunks of 64, 128 and 256 captured as traces over one cache (`burn_tt::SharedStateTraces`). Token ids
  go in (the lookup runs inside the trace) and logits come out.
- **Bench:** `silicon_bench_models::traced_generation`, card 1, release, every tile (`TT_TILES=all`),
  default spread, 2 warm-ups and 9 samples. burn-flex's eager growing-cache `Llama::generate` ran in the
  same run.
- **Validation:** a 32-token prompt's first 4 tokens bit for bit against the eager schedule on the card
  (`generate_fixed`), and every timed run's tokens equal. Gate `step187_traced_generation` on card 0
  (run `1792071747`): SmolLM2 at 30 layers, synthetic Llama shapes and a GPT-2-style decoder, bit for bit.

**The four traces fit together.** Program cache held on the fullest unit, of 245,760 bytes:

- **80,980 bytes** at 512 positions (`1792072109`);
- **63,980** at 320 (`1792072312`).

Per trace, the most on one unit at 512: the step 35,764, `Chunk(64)` 40,680, `Chunk(128)` 45,572,
`Chunk(256)` 59,344 (programs shared between traces are held once). **The streams are large:** 3.75 GB
of GDDR across 120 units at 512 (the step 0.45 GB, `Chunk(256)` 1.46 GB); 3.42 GB at 320. That scales
with ops times units, so it is the cost to watch for a larger model. The build (eager warm-up and four
captures) took 44.6 s at 512 and 40.1 s at 320.

| Cache | Prompt + 64 tokens | First token | Decode step | Total | burn-flex first / step / total | Run |
|---|---|--:|--:|--:|---|---|
| 512 | 32 | 38.7 ms | 32.28 ms | 2,075 ms | 180.1 / 26.57 / 1,856 | `1792072109` |
| 512 | 128 | 49.6 | 32.28 | 2,086 | 513.0 / 28.63 / 2,322 | `1792072109` |
| 512 | 256 | 72.9 | 32.28 | 2,110 | 1,028.1 / 30.82 / 2,985 | `1792072109` |
| 320 | 32 | 35.0 | 28.49 | 1,834 | 175.1 / 26.34 / 1,837 | `1792072312` |
| 320 | 128 | 42.7 | 28.49 | 1,841 | 506.5 / 28.93 / 2,331 | `1792072312` |
| 320 | 256 | 61.7 | 28.49 | 1,860 | 1,019.6 / 30.99 / 2,996 | `1792072312` |

(The first run, `1792071816`, timed with chunks of 64 and 256 only; a 128-token prompt then took the 256
chunk, 73.0 ms.)

**What it says.** A traced step attends to every position of its cache, so it costs the cache's length,
not the context: 26.46 ms over 64 positions (`1792036613`), 28.49 over 320, 32.28 over 512, against
burn-flex's 26.3 to 31.0, whose growing cache attends only to what it holds. The prefill is where the
traces win (5x to 17x on the first token). Decode is at parity at best, and behind once the cache is
longer than the context. Bounding the attended range by the position (step traces per attended
length) is the next step for any LLM, not only this one.

## A traced replay's fixed cost (2026-10-15, cards 0 and 1)

Roadmap Track 2 item 6, next step 1; plan and full tables: [replay-fixed-cost.md](../completed-plans/replay-fixed-cost.md).
Release, every tile (`TT_TILES=all`), default spread, burn-flex in the same run; every replay checked bit for bit against
the eager step by the bench.

**What a replay was** (`smollm2_decode_traced`, card 1, `1792034179`): input write 0.07 ms, replay 36.0, logits read 1.0;
2,418 captured ops, each ending in a barrier all 120 units reach, a median op on 6 units.

**Not the barrier** (`silicon_probe_trace_replay::replay_per_op_cost`, card 0, `1792034180`): a captured chain's cost an op
is 6.2 us on one tile and 6.8 us on 120 for an op on one unit; a `[1, 576] @ [576, 576]` is 21.0 us on 120 tiles.

**Op by op** (`smollm2_replay_profile`, one layer, card 1, `1792034647`; unit 0's mover stamps in 128 KiB at the top of the
program cache, `Session::set_profile_buffer`, an op's span from one of unit 0's `BARRIER` ends to the next, the spans
checked to account for 36.4 of the 36.0 ms): 1,123 us a layer, the head 2,329 us, the start 174 us. A tiny op is 5.7 us on
unit 0, 3.5 of it control. What the layer spent most on: a 16 us `fill-pad` before each of its 7 projections (an m = 1
input's padding rows), two 34 us zero-row `metadata` writes in attention, 8 ops to expand the cache write's operands,
RoPE's `neg` of a slice; the head read its `B` through `READ_TRANSPOSED` (about 10 us a tile, the transpose in software).

| Change (each adds to the one before) | Ops | Replay | Read | Step | burn-flex | Run |
|---|--:|--:|--:|--:|--:|---|
| baseline | 2,418 | 36.0 ms | 1.00 | 37.2 ms | 26.6 | `1792034179` |
| a matmul refills padding only along `K` | 2,207 | 32.6 | 0.96 | 33.8 | 25.9 | `1792035075` |
| one zero row per width kept; a buffer read transposed as `B` transposed once and kept | 2,147 | 28.7 | 1.19 | 30.0 | 26.4 | `1792035466` |
| the model's position mask expanded once a step; RoPE's sign in its `sin` table | 1,911 | 25.8 | 0.99 | 27.0 | 26.3 | `1792035579` |
| a tensor mostly of padding downloads untilized by the card, a unit per 96 tiles | 1,911 | 25.8 | 0.47 | **26.46** | 26.42 | `1792036613` |

- **The download's unit count** (the logits, `[1, 49152]`): untilized by the card on 4 / 8 / 16 / 24 / 32 / 48 / 120 units
  0.66 / 0.55 / 0.46 / 0.49 / 0.51 / 0.60 / 0.95 ms; as tiles detilized by the host on 4 / 16 / 120 units 0.68 / 0.77 / 0.99
  (`1792036386`-`1792036493`). Each unit is a list and a drain for the host.
- **The other traces** (card 1): prefill chunks of 1 / 32 / 64 / 128 / 256 tokens 32.7 / 34.8 / 38.7 / 49.7 / 73.1 ms
  (were 43.8 / 40.2 / 44.3 / 55.2 / 79.0; `1792036724`; burn-flex 184 / 540 / 1,098 ms for 32 / 128 / 256 tokens); ViT-Tiny
  11.6 ms (was 12.6; `1792036850`, burn-flex 112); ResNet-18 17.2 ms (was 17.6; `1792036818`, burn-flex 164). A first
  ViT run at 15.2 ms (`1792036810`) was taken with the conformance suite loading the host; two reruns gave 11.6.
- **Left** (by share): the cache write's `k`/`v` expands and `mask_where`s, ~70 us a layer; the RMSNorm's broadcast `div`,
  27 us twice a layer; the replay's start, ~170 us (a `CALL` must be a list of its own, so a unit's catch-up is a second
  enqueue); ~3.5 us of control an op.

## SmolLM2 prefill chunk size (2026-10-15, cards 0 and 1)

`Llama::step_chunk` (`crates/tt-models/src/llama.rs`) generalises the fixed-shape decode step to `c` prompt tokens from a
start position, both tensors:
- **cache write:** the chunk's keys and values are laid over the cache by a row gather (a one-hot matmul would
  truncate to TF32), then `mask_where` keeps positions `start..start + c`;
- **attention:** each query masks the positions after its own;
- **rotary rows:** selected per token, clamped for padding tokens past the cache;
- **logits:** taken at a `last` row index tensor.

A prompt is its chunks in order, the last padded. A padding token's cache row is overwritten by the decode step at that
position before anything reads it.

Gate `step185_fixed_decode` (ttsim at one layer; card 0 at 30, `1792032276`):
- the chunked prefill's logits, and the decode step's after it, equal the eager prefill's bit for bit, at prompt
  lengths 1, 3, 4, 5 with chunks of 4, and 5 with a chunk of 8;
- one captured chunk replays at the next start bit for bit;
- shifting every token's position by one, watched failing, breaks it.

`smollm2_prefill_chunk_sweep`: card 1, release, the 512-position cache, each chunk captured once with the cache as
written-back state, one replay checked bit for bit against the eager chunk, two warm-up and nine timed replays.
burn-flex's eager prefill was timed in the same run.

| Chunk `c` | every tile, default spread (`1792031467`) | a token | one tile (`1792032275`) | `work:64:4` (`1792032323`) |
|--:|--:|--:|--:|--:|
| 1 | 43.8 ms | 43.8 ms | 1,134.8 ms | 227.8 ms |
| 32 | 40.2 ms | 1.26 ms | does not capture | 248.6 ms |
| 64 | 44.3 ms | 0.69 ms | does not capture | 298.2 ms |
| 128 | 55.2 ms | 0.43 ms | does not capture | 348.8 ms |
| 256 | 79.0 ms | 0.31 ms | does not capture | 418.0 ms |

burn-flex's prefill takes 175 ms for 32 tokens, 514 for 128 and 1,040 for 256, about 4 ms a token.

- **The cost model.** A replay on every tile costs about **33 ms + 0.18 ms a token** (0.13 between 32 and 64). The
  fixed part is the 30 layers' per-op cost, the same as a decode step's. Two consequences:
  - **Small chunks lose.** A token of padding costs about 0.18 ms and one more replay about 33 ms, so a chunk up to
    about 180 tokens larger than the prompt still beats two replays.
  - **The most efficient prefill is one replay of the smallest captured chunk that covers the prompt**, and chunks of
    the largest only past it: buckets, not small chunks.
- **Which buckets.**
  - **64 and 256** cover up to 64 tokens in 44 ms and up to 256 in 79 ms. Past 256, each further 256 is one more
    replay.
  - **Adding 128** saves 24 ms for prompts of 65-128 tokens, at the cost of a third trace's program-cache footprint.
  - The per-token cost had not flattened at 256 (0.31 ms), so 512 is worth measuring with a longer cache.
- **Against burn-flex.** A 256-token prompt in one replay is **13x faster** (79 against 1,040 ms); 32 tokens 4.4x (40
  against 175).
- **One tile captures only single-token steps.** Its cost is attention over all 512 positions (1.13 s a token, against
  478 ms with a 64-position cache). Chunks wait for trace segmentation.
- **`work:64:4` is 5x slower when traced** than the default spread, as for the other traces.

## SmolLM2 decode step traced (2026-10-15, cards 0 and 1)

Roadmap Track 2 item 6. `Llama::forward_embedded` grows its attention by a position a step and writes its cache with
`slice_assign` at a host range, so no two steps have the same shapes. `Llama::step_fixed` (`crates/tt-models/src/llama.rs`)
takes the position as a tensor:
- the rotary rows are a row select from a `max_len` table;
- the key and value land by `mask_where` on a one-hot of the position;
- attention reads the whole cache with the later positions masked.

`burn_tt::TracedInference::capture_with_state` records a `copy_into` of each new cache tensor over the old one, so every
replay leaves the cache as the step computed it, on the card. Gate `step185_fixed_decode` (ttsim at one layer; card 0
at 30, `1792029209`):
- every fixed step's logits equal the growing cache's bit for bit;
- one captured step replays each later position bit for bit;
- without the write-back the replays diverge (negative control);
- masking the query's own position, watched failing, breaks the first claim.

Release, card 1, the 64-position cache, two warm-up and nine timed replays at positions 4-12, each checked bit for bit
against the eager fixed step, burn-flex in the same run (`smollm2_decode_traced`):

| Setting | Traced replay | Eager, fixed shape | Eager, growing cache | burn-flex |
|---|--:|--:|--:|--:|
| every tile, default spread (`TT_TILES=all`) | **37.1 ms** (`1792029144`) | 194.6 ms | not measured | 26.6 ms |
| every tile, `work:64:4` | 83.5 ms (`1792029158`) | 118.7 ms | 86.9 ms (`1792026124`) | 25.9 ms |
| one tile | 478.3 ms (`1792029169`) | 528.9 ms | 449.7 ms (`1792019917`) | 25.5 ms |

- **The replay is 1.4x burn-flex** on every tile, and 2.3x faster than the best eager step.
  - **Eager, the fixed step costs more than the growing one:** attention over all 64 positions, and a `mask_where` copy
    of each layer's cache.
  - **Traced, that host cost is gone.** What is left is device work.
  - **Next:** where the 37 ms of device work goes is not broken down yet; the replay profile
    (`Session::host_times`, the trace replay breakdown) would say.
- **The decode step captures even on one tile**, where ViT and ResNet-18 overflow the program cache. There it is
  device-bound on its m = 1 matmuls, as the eager step is.
- **The default spread wins traced** (37.1 against 83.5 ms) and `work:64:4` wins eager, as for ViT.
- **Regression.**
  - `forward_embedded` shares the layer code (`Write::At`). `step167` F32 and the seven `step168` plans pass on card 0
    (`1792029254`).
  - `tt-models`' host tests (against HuggingFace) pass.

## ViT-Tiny traced (2026-10-15, card 1)

Roadmap Track 2 item 6, after [attention-jobs.md](../completed-plans/attention-jobs.md) cut ViT's attention to 10 jobs
a call. `vit_tiny_forward_traced` makes one eager forward, captures one, then times replays: each writes the image
and reads the logits back with no op submitted by the host. It shares `traced_image_forward` with
`resnet18_forward_traced`. Release, card 1, two warm-ups and nine timed replays, burn-flex in the same run:

| Setting | Traced replay | Eager | burn-flex |
|---|--:|--:|--:|
| every tile, default spread (`TT_TILES=all`) | **12.6 ms** (`1792026627`) | not measured in this setting | 107.6 ms |
| every tile, `TT_SPREAD=work:64:4` | 61.9 ms (`1792026634`) | 129.1 ms (`1792026124`) | 107.6 ms |
| one tile | does not capture (`1792026639`) | 368.3 ms (`1792026138`) | 107.0 ms |

- **The replay's logits equal the eager forward's bit for bit**, and its top-1 equals burn-flex's.
- **ResNet-18 through the shared helper** is unchanged: 17.6 ms traced on every tile (`1792026644`; 17.6 in
  `1792000003`).
- **Capture at `work:64:4`.** ViT's capture fits the program cache at `work:64:4`, where ResNet-18's did not
  (`1792000003`). It still overflows on one tile, which is trace segmentation's case.
- **The default spread is faster when replayed, `work:64:4` when eager.** A replay has no host cost to amortise,
  so spreading every op over every tile wins: 12.6 against 61.9 ms. Eager, the per-unit cost made `work:64:4` the
  better setting. A traced deployment and an eager one want different spreads.
- **A decode step could not be traced as written** (its shapes grow a position a step). The fixed-shape step in the
  section above does it.

## Attention scores kept in tile rows, and a kept causal mask (2026-10-15, cards 0 and 1)

P2b and P3 of [attention-jobs.md](../completed-plans/attention-jobs.md).

- **ViT's scores.** After P1-P2 they were stacked after `Q K^T` and gathered back into whole tile rows for `P V`.
  Now `padded_attention` keeps them a head per whole tile rows throughout:
  - `Session::matmul_dram_batched_with`, `BatchedLayout { stacked: false }`, then `{ lhs_padded: true }`;
  - the scale, the mask and the softmax run on the padded `[heads·mt·32, sk]` tensor row by row.
  - It is taken where padding grows the scores by at most a quarter: ViT, not a decode's single query.
- **The causal mask** is made once an attachment, in the scores' own layout, so a call's mask is one `mask_fill`.

Release, card 1, two warm-ups and nine timed passes, burn-flex in the same run:

| Workload | Before (`1792019882`, `1792019870`) | After | burn-flex |
|---|--:|--:|--:|
| ViT-Tiny forward, every tile at `work:64:4` | 173.5 ms | **129.1 ms** (`1792026124`) | 109.3 ms |
| ViT-Tiny forward, one tile | 481.9 ms | 368.3 ms (`1792026138`) | 109.7 ms |
| SmolLM2 decode step, every tile | 86.5 ms | 86.9 ms (`1792026124`), unchanged | 26.5 ms |

- **ViT's attention server time, every tile.**
  - `qk` 26.5 -> **0.9 ms**: the stacking gather is gone.
  - `pv` 47.2 -> 30.4 ms: the gather back into tile rows is gone. What is left is the product, the scores' column
    padding fill (`meet`) and the stacking gather.
  - `softmax` 2.2 -> 4.0 ms, on 672 rows a call instead of 591.
- **ViT on one tile.** The softmax is 21.4 ms (was 40.9); `pv` is 64.2.
- **The decode step does not take the padded path.** It would be 288 rows for 9. Its attention is unchanged
  (`qk` 20.6, `pv` 13.4 ms).
- **A five-token causal prefill** is 11 jobs a call, was 13 (`step183`, ttsim). There is no prefill bench.
- **Correctness.**
  - Card 0 (`1792025224`): `step183`, `step184`, `step83` (single card), `step60`, `step166`, and `step167` in F32.
  - On ttsim: Burn's conformance has 0 unexpected results, plain (`1792025070`) and `--fusion` (`1792025609`).

## Attention products in one job (2026-10-14, cards 0 and 1)

P0-P2 of [attention-jobs.md](../completed-plans/attention-jobs.md). Before this, a batched matmul whose `m` was not whole tile rows
(decode m = 1, ViT m = 197, a prefill's m = t) ran one head at a time: two element repacks and a matmul a head, then a row
gather, so 28 of a decode call's 64 attention jobs for each product. Now `Session::matmul_dram_batched`
does three things, and the whole product is one server job:
- writes each product from a tile row of its own;
- stacks the products' rows with one row gather;
- gathers an operand whose heads are stacked by rows (`repeat_kv`'s `[9 T, 64]`, the stacked scores) into whole tile rows with zero
  tails.

`module::attention` charges its stages to parts (`attention/qk`, `/softmax`, ...). Release, card 1 (both cards were free;
the gates ran on card 0 at the same time), two warm-ups and nine timed passes, burn-flex timed in the same run:

| Workload | Before (card 0) | After (card 1) | burn-flex (same run) |
|---|--:|--:|--:|
| ViT-Tiny forward, every tile at `work:64:4` | 283.4 ms (`1792013104`) | **173.5 ms** (`1792019882`) | 107.2 ms |
| ViT-Tiny forward, one tile | 663.0 ms (`1792013112`) | 481.9 ms (`1792019870`) | 107.3 ms |
| SmolLM2 decode step, every tile | 99.6 ms (`1792013124`) | **86.5 ms** (`1792019882`) | 26.5 ms |
| SmolLM2 decode step, one tile | 450.4 ms (`1792013133`) | 449.7 ms (`1792019917`) | 25.1 ms |

- **Decode on every tile.**
  - Server jobs: 3,316 -> 1,696.
  - Server time: attention's 73 ms is now 36: `qk` 30 jobs, 20.6 ms; `pv` 30, 13.2 ms; `softmax` 210, 2.1 ms;
    `scale` 30, 0.3 ms.
  - A product job is 0.4-0.7 ms of server time. It runs up to two zero rows, two operand gathers, the product and
    the stacking gather.
- **Decode on one tile is unchanged.** It still waits on its m = 1 matmuls (roadmap, "Per-workload tile choice").
- **ViT on every tile.**
  - Server jobs: 766 -> 550.
  - Server time: `pv` 12 jobs, 47.2 ms; `qk` 12, 26.5 ms; `softmax` 84, 2.2 ms.
  - `pv` is the most expensive because the stacked scores `[3 x 197, 197]` are gathered by rows into whole tile
    rows before the product.
  - **Next:** the stacking gather after `qk` and the gather before `pv` undo each other. Keeping the scores padded
    through the softmax would remove both.
- **Correctness.**
  - Card 0 (`1792019871`): `step183_attention_jobs`, `step184_ragged_batched_matmul`, `step83_attention`, `step60`, `step182`,
    `step166_vit_tiny`, and `step167_smollm2` (F32 23.1 s, was 33; BF16 229 s).
  - Both cards (`1792020158`): the mesh attention, trace and module-reference tests.
  - On ttsim: Burn's conformance has 0 unexpected results (`1792018795`), and the MNIST e2e golden is unchanged.

## Slices and swaps as views (2026-10-14, card 0)

P2 of [decode-host-cost.md](../completed-plans/decode-host-cost.md). Three changes:
- **Slices are views.** A slice whose steps are all positive is a view of the same buffer (`sliced_native`) and
  queues no job.
- **A swap of a view stays a view.** `float_swap_dims` uploads only a tensor with no device copy, where it used to
  materialise any view first.
- **Ragged views are tile copies.** A view made plain is a tile copy wherever each output tile is one source block,
  now including a ragged last tile row or column where the source ends there too (`Strided::tile_moves`).

ViT's attention therefore reads q, k and v as blocks of the fused projection (`matrix_blocks`), with no copy. Same
conditions as "Native `cat`".

| Workload, card 0 | Before | After | burn-flex |
|---|--:|--:|--:|
| ViT-Tiny forward, every tile at `work:64:4` | 401.4 ms (`1792005220`, P0) | **283.4 ms** (`1792013104`) | 106.7 ms |
| ViT-Tiny forward, one tile | 855.9 ms (`1792005205`) | 663.0 ms (`1792013112`) | 112.5 ms |
| SmolLM2 decode step, every tile | 108.5 ms (`1792010467`, P3) | **99.6 ms** (`1792013124`) | 26.2 ms |
| SmolLM2 decode step, one tile | 451.7 ms (`1792010476`) | 450.4 ms (`1792013133`) | 26.6 ms |

- **ViT queues 766 jobs, was 853.** Its 37 slices and 49 swaps queue none, where they cost 83 ms of server time at
  P0. What is left on every tile is `attention`, 336 jobs and 187 of 270 ms (0.56 ms a job, device work). Then come
  the patch embedding's convolution (5 jobs, 44 ms) and the heads merged back by `reshape` (12 jobs, 10 ms). That
  merge is an element repack: flattened, a tile row of the 197-row heads crosses from one head into the next, so no
  tile copy applies.
- **The decode step queues 3,316 jobs, was 3,617.** Its `slice` jobs are gone. SmolLM2's value `v` is now a view
  of parts of rows (a projection split into heads), so a cache write first makes it plain: 30 small repacks, and
  the 90 jobs together take 1.9 ms. Before that fix the cache writes had fallen back to the whole-cache element map,
  at 149 us a job (`1792011825`).
- **Correctness.** Gate `step182_region_views` passes on ttsim and card 0 (`1792012830`); `step165`-`step168` pass on
  card 0 (`1792012839` to `1792012885`). Burn's conformance on ttsim: 3,025 run, 0 unexpected, plain and `--fusion`. The smoke
  tier on card 0 passes 1,052 of 1,052 (`1792013157`).

## Cache writes as a tile copy and written rows (2026-10-14, card 0)

P3 of [decode-host-cost.md](../completed-plans/decode-host-cost.md). A `slice_assign` whose region writes the last dimension whole and in
order (a key/value cache's positions) is now `Session::assign_rows`: a tile copy of the destination (`Session::copy`, a few run
records) with the value's rows written over it (`write_rows`, entries for the written rows only). A destination that is a view is one
row gather; anything else keeps the element map. The destination is never written in place. Same conditions as "Native `cat`".

| SmolLM2 decode step, lookup excluded, every tile at `work:64:4` | `slice_assign` (60 a step) | Step |
|---|--:|--:|
| After the native `cat` (`1792006312`): whole-destination element map | 15.3 ms, 254 us a job | 117.3 ms |
| One row gather over the whole cache (`1792009767`, not kept) | 8.8 ms, 147 us a job | 114.0 ms |
| **Tile copy and written rows** (`1792010467`) | **1.5 ms, 25 us a job** | **108.5 ms** (p10 90.7, p90 125.5) |

The row gather was the first version. It copies the cache row by row, so its host entries (two a row a tile column, about 768 for
this 64-position cache) grow with the cache's length; the tile copy's do not. On one tile the step is 451.7 ms (`1792010476`;
`slice_assign` 5.5 ms there, waiting on the device's matmuls). Gate `step181_region_assign`, ttsim and card 0 (`1792010463`);
`step167` F32, `step168` and `step166` pass on card 0 (`1792010494`, `1792010546`, `1792010734`).

## Native `cat` (2026-10-14, card 0)

P1 of [decode-host-cost.md](../completed-plans/decode-host-cost.md). `float_cat`, `int_cat`, `bool_cat` and the three `repeat_dim`s are
overridden (`crates/burn-tt/src/ops/region.rs`):
- A `cat` along any dimension but the last, of pieces that are whole rows of their buffers, is **one row gather**
  (`gather_rows`). The host names one source row per output row.
- Any other `cat` is **one element repack** over every piece.
- `repeat_dim` is a `cat` of the tensor.

Burn's default was a zero-fill (`Session::metadata`, mover immediates) and one whole-destination `slice_assign` a piece.
Release build, `0ba8d00` plus P0 and P1, card 0, nothing else on either card; `silicon_bench_models`, two warm-ups and
nine timed passes, burn-flex in the same run.

| SmolLM2-135M decode step, lookup excluded | Before (P0) | After | burn-flex |
|---|--:|--:|--:|
| every tile, `TT_SPREAD=work:64:4` | 232.6 ms (`1792005178`) | **117.3 ms** (p10 100.8, p90 136.0; `1792006312`) | 26.3 ms |
| one tile (default) | 623.9 ms (`1792005087`) | 458.1 ms (p10 425.2, p90 475.9; `1792006329`) | 26.5 ms |

Server-thread time and jobs on every tile, one reported pass:

| | Before | After |
|---|--:|--:|
| Jobs a step | 4,279 | 3,617 |
| Server thread busy | 323 ms | 146 ms |
| `cat` (`float_empty` + `float_slice_assign`, then `float_cat`) | 843 jobs, 196.6 ms | 121 jobs, **4.6 ms** (38 us a job) |
| `float_slice_assign` left (the two cache writes a layer) | (in the above) | 60 jobs, 15.3 ms (254 us each) |
| `attention` | 1,920 jobs, 71.9 ms | 1,920 jobs, 72.4 ms |
| `float_matmul` | 211 jobs, 18.6 ms | 211 jobs, 18.0 ms |
| `float_slice` | 361 jobs, 9.4 ms | 361 jobs, 10.4 ms |

- **What is left on every tile is attention.** Its 1,920 jobs (64 a call) take half the server thread. Then come the
  matmuls, and the cache's `slice_assign` (each still maps the whole `[1, 3, 64, 64]` cache on the host: P3).
- **On one tile the step waits on the device.** Matmuls take 268.6 ms (1.27 ms each, unchanged), which is the tile
  choice, not submission.
- **The models are unchanged.** On card 0 `step167_smollm2` F32 (30 layers, 16 greedy tokens equal to burn-flex's)
  passes in 23.4 s (was 33.2 s, `1791851959`; run `1792006367`). `step165`, `step166` and all seven `step168` plans
  pass (`1792006351`, `1792006363`, `1792006391`).
- **The gate.** `step180_native_cat` passes on ttsim and on card 0 (`1792006303`, 6 of 6). Burn's conformance suite on
  ttsim: 3,025 run, 2,973 pass, 52 failed as listed, 0 unexpected (`--fusion`: 2,970 pass, 55 failed as listed, 0
  unexpected). The smoke tier on card 0 passes 1,040 of 1,040 (`1792006807`).

## Decode step: where the host time goes (2026-10-14, card 0)

P0 of [decode-host-cost.md](../completed-plans/decode-host-cost.md). The model benchmarks' reported pass now also counts the
**jobs each Burn op queues on the server thread** (`OpStat::jobs`, charged to the innermost op on the calling thread)
and the **server thread's wall time per op** (`burn_tt::server_report`), so a view no longer counts as device work
and a slow op can be told from a slow device. Release build, `0ba8d00` plus the counters, card 0, nothing else on
either card, `silicon_bench_models`, two warm-ups and nine timed passes, burn-flex in the same run.

| Workload | Tiles | burn-flex | burn-tt | Server jobs | Server busy, reported pass | Run |
|---|---|--:|--:|--:|--:|---|
| SmolLM2-135M decode step, lookup excluded | 1 (default) | 25.8 ms | 623.9 ms (p10 525, p90 705) | 4,279 | 770 of 771 ms | `1792005087` |
| the same | all 120, `TT_SPREAD=work:64:4` | 26.2 ms | **232.6 ms** (p10 178, p90 293) | 4,279 | 323 of 326 ms | `1792005178` |
| ViT-Tiny/16 forward | 1 (default) | 106.8 ms | 855.9 ms | 853 | 846 of 856 ms | `1792005205` |
| the same | all 120, `work:64:4` | 106.5 ms | **401.4 ms** | 853 | 392 of 401 ms | `1792005220` |

The one-tile decode is the 623 ms of `1791852097` again: the Oct 14 barrier and spread changes did not move it (they
help only a session with many tiles open). The 2,779 "reported device ops" are 4,279 jobs; 1,091 `float_device` calls
and 363 of 393 `float_reshape` calls queue nothing.

**Server-thread time by op, decode step** (ms in one pass, then us a job):

| Op | Jobs | 1 tile | all tiles, `work:64:4` |
|---|--:|--:|--:|
| `float_slice_assign` | 722 | 100.5 (139) | 99.4 (138) |
| `float_empty` (`cat`'s zero-fill) | 121 | 224.8 (1,858) | 97.2 (803) |
| `attention` (64 jobs a call) | 1,920 | 100.7 (52) | 71.9 (37) |
| `float_matmul` | 211 | 268.2 (1,271) | 18.6 (88) |
| `float_slice` | 361 | 9.5 (26) | 9.4 (26) |
| `float_neg` | 60 | 13.4 (223) | 0.6 (10) |
| `float_swap_dims` | 90 | 13.1 (146) | 1.8 (20) |
| everything else (incl. 4,278 frees, 1.1 ms) | | 39.9 | 24.6 |

Reading them:

* **On one tile the decode is waiting on the device, not on submission.** `TT_HOST_TIMES=1` (run `1792005154`, the whole
  attachment, 12 passes): of 6,519 ms queueing, 6,055 ms is the `List` stage with 5.5 million PCIe reads, about 70 a list,
  which is the host waiting for room in the one tile's ring. On all tiles (`1792005178`) the same stage is 1,085 ms and
  140 thousand reads. The device work that fills the ring is mostly the m = 1 matmuls (1.27 ms a matmul on one tile, 88
  us on all tiles). The roadmap's "host submission, 2,779 operations at about 220 us each" was the per-op average of a
  device-bound step.
* **On all tiles, `cat` is the cost.** Burn's default `cat` (no override in burn-tt) is a zero-fill and one
  `slice_assign` a piece. `float_empty` and `float_slice_assign` are 196.6 of the 323 ms (61%). A `slice_assign` costs
  ~138 us on either session, so it is host work: the whole-destination element map. A zero-fill costs 800-1,860 us, because
  `Session::metadata` writes the zeros as mover immediates. A native `cat` removes all 121 fills and turns the 720 piece writes
  into 120 jobs (P1).
* **Attention is the next cost after `cat`.** 1,920 jobs, 64 a call, 37-52 us each. That is the composed attention's own job
  count, and outside this plan's P1-P3.
* **The per-op fixed cost is small.** Frees cost 0.3 us each (1.1 ms in all), and element-wise ops 8-30 us a job, so P4 waits.
* **ViT-Tiny is not per-op submission either.** It has 853 jobs. At all tiles the time is `attention` (348 jobs, 211 ms, 0.6 ms
  each, device work on 197 tokens), then `float_swap_dims` (37 jobs, 55 ms, 1.5 ms each) and `float_slice` (37, 28 ms). Both are
  whole-tensor element repacks, which P2 targets. Its convolution (patch embedding) is 44 ms in 5 jobs.

## Chunk-free convolution and max pooling (2026-10-14, cards 0 and 1)

ResNet-18 took 16.3 s a forward (105x burn-flex) because `conv2d` was one `float_matmul` per 32 output positions, each with a
host-built patch gather (`mapped_native`: about one 32-byte `COPY_WORDS` mover entry a datum), plus per-element weight and NCHW
joins, and `max_pool2d` was 32 windows at a time (6,272 chunks of repack, argmax and gather for 64x112x112).

**The change** (roadmap Track 2 item 2; `crates/burn-tt/src/ops/nhwc.rs`, `Session::select_taps`):
- A 2-D convolution is one tap select and one product. The activation's NHWC table `[N H W, C]` and a resident `[taps, P]` I32
  index of table rows (depends on the shapes alone: made once by `server::metadata` and kept per attachment) give the patch
  matrix `[P, taps x C]` through B's existing `SELECT_ROWS` record, one record a tap and output tile row (tap `t`'s indices are row
  `t % 32` of an index tile, reached by moving `idx_at`; no firmware change). Its K order (tap, channel) is burn-flex's im2col
  order. The weights relaid to `[taps x C, O]` are kept on the weight's cell (`TtTensor::derived`; not while capturing, nor for a
  buffer written in place). A padding tap reads the table's zero row (its first padding row, made zero; a table of whole tile rows
  is first copied into a zeroed one a row longer).
- The `[P, O]` result is returned as an NCHW view (`nhwc_strides`), and element-wise ops run on a view that covers its buffer
  one to one in place (`ops::view_op`): BatchNorm's `[1, C, 1, 1]` is a row of the buffer, relu and the residual add are
  same-layout. The next convolution and max pool read the view's buffer as their table: nothing is relaid between layers.
- Max pooling (F32, `C % 32 == 0`) is one select, a padding tap reading its window's first valid datum (the same bits), and a
  fold over the taps' column blocks with exact compares and selects: the first NaN, else the first maximum.

**Card 1, release, `silicon_bench_models::resnet18_forward`** (cats.jpg, pretrained weights, batch 1, 2 warm-ups, median of 9,
burn-flex timed in the same run; top-1 equal to Flex's):

| Session | burn-tt | burn-flex | Run |
|---|--:|--:|---|
| one tile (the default, unchanged) | 782.3 ms (was 16,288 ms, card 0, `1791846735`) | 156.9 ms | `1791996580` |
| every tile, `TT_SPREAD=work:64:4` | **131.1 ms** | 151.4 ms | `1791996716` |
| every tile, spread `all` (the default spread) | 203.8 ms | 151.3 ms | `1791996730` |

A first run of the one-tile row while ttsim gates loaded the host gave 781.8 ms against burn-flex 182.5 (`1791996284`): the
card time does not move, burn-flex does.

**Where the one-tile forward goes** (warm, card 1, device-time per op kind): the host submits the whole forward in ~15 ms; the
other ~768 ms is the card, waited on at the final download. Of it, conv1 alone is ~366 ms from an NHWC view (49 taps of a
3-channel table: each 64-byte face-row read carries 3 useful datums, ~1.2M reads on one tile's mover) and relaying the image
into its table ~95 ms (a per-element repack, the one left in the forward).

**`probe_resnet_op_cost`** (card 1, `1791996580`; one tile, median of 3 warm). The first rows start from a plain NCHW tensor
and read the result back, so they now include relaying the input in and the output out, a datum an entry each; the second
set is as in the model (an NHWC view in, the result left on the card, timed to a `sync`):

| Op | was (card 0, `1791846963`) | NCHW in, read back | NHWC view in, on the card |
|---|--:|--:|--:|
| max pool 3x3/2 on 64x112x112 | 2,817 ms | 558.0 ms | 37.4 ms |
| conv 3x3/1 64->64 on 56x56 | 895 ms | 232.3 ms | 29.9 ms |
| conv 3x3/1 128->128 on 28x28 | 517 ms | 111.8 ms | 15.5 ms |
| conv 3x3/1 256->256 on 14x14 | 529 ms | 56.4 ms | 9.9 ms |
| conv 3x3/1 512->512 on 7x7 | 1,411 ms | 32.8 ms | 8.2 ms |
| add + relu 64x56x56 | 0.6 ms | 0.6 ms | 0.1 ms |

**Accuracy.** `step165_resnet18` on card 0 (`1791996290`): Flex's top-5, max |flex - device| 5.69e-2 against a largest logit of
14.65 (5.13e-2 before; not asserted: no derived bound for a whole network). On ttsim at 64x64: Flex's top-5, 1.45e-1 against
17.11.

**Traced** (`silicon_bench_models::resnet18_forward_traced`, card 1, run `1792000003`, every tile with the default spread;
one eager forward first, which makes and keeps the relaid weights, then one capture; each timed pass writes the image, replays
and reads the logits back):

| `TT_TILES=all` | burn-tt | burn-flex |
|---|--:|--:|
| untraced | 205.7 ms | 156.7 ms |
| traced replay | **17.6 ms** (p10 17.59, p90 17.64) | 151.7 ms |

The replay's logits equal the eager forward's bit for bit. On one tile, or at `TT_SPREAD=work:64:4`, the capture fails: an op's
list of programs does not fit the 240 KB program cache (`a list's programs do not fit an empty program cache`); spread over every
tile it does. The benchmark skips with that reason until traces are segmented (roadmap Track 2, "Trace segmentation").

**What is left:** the default session is one tile, and the grid (`TT_SPREAD=work:64:4`) is what takes ResNet-18 under burn-flex:
roadmap Track 2, "Per-workload tile choice". On one tile, conv1's sparse table is the largest op (a wider table, or the image's
relayout fused into its select, would cut its reads). Backward passes, max pooling with indices, average pooling, grouped and
3-D convolutions still take the chunked path.

## tt-metal reference: DRAM reads by core count (2026-10-13, card 1)

The same measurement on tt-metal (`crates/tt-tests/bench/tt_metal_dram_read/`, v077 `d53c2a71fb0`, fast dispatch): N cores each
read their share of one interleaved DRAM buffer page by page (`noc_async_read_page`, a `TensorAccessor`), `--batch` requests then a
barrier, into a 256 KiB window of their own L1, timed by the tile wall clock inside the kernel (first request to last landing; all
bytes checked against a poisoned window). Card 1, AICLK 1350 MHz; ours is `gddr_aggregate` (Read mix, rotating channels, cap 8)
on the same card in the same session. GB/s for the whole card, and per core in brackets. tt-metal's fast dispatch reserves cores:
**110 here, ours 120**.

| Cores | 2 KiB: ours safe | ours fast | tt-metal | 4 KiB: ours safe | ours fast | tt-metal | 16 KiB: ours safe | ours fast | tt-metal |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 7.4 | 14.4 | 25.5 | 14.7 | 28.8 | 44.2 | 58.2 | 85.1 | 69.2 |
| 4 | 29.4 | 57.1 | 101 | 58.6 | 114 | 174 | 232 | 330 | 257 |
| 8 | 58.7 | 114 | 197 | 117 | 227 | 314 | 463 | 452 | 368 |
| 16 | 117 | 226 | 240 | 234 | 343 | 321 | 483 | 482 | 374 |
| 32 | 233 | 288 | 250 | 397 | 447 | 361 | 484 | 484 | 370 |
| 64 | 335 | 393 | 357 | 462 | 474 | 402 | 488 | 489 | 383 |
| 110 (tt-metal) / 120 (ours) | 386 | 446 | 378 | 480 | 491 | 415 | 496 | 496 | 387 |

Ours: 2 KiB safe / fast `1791910320` / `1791910651`, 4 KiB `1791910902` / `1791911151`, 16 KiB `1791907949` / `1791908197`. tt-metal's
logs: `target/silicon/bench/ttmetal-v077-card1-*.log`.

**Per core, few cores** (the entry cost; 1 core): a 4 KiB page is ~125 cycles on tt-metal (44.2 GB/s), 175 on ours fast (28.8), 359 on
ours safe (14.7); a 2 KiB page ~108 / 175 / 359. Ours fast is within 1.5x of tt-metal's compiled reader at 4 KiB (1.8x at 2 KiB), safe
within 3x (3.4x). At 16 KiB, where the NoC is the limit, ours fast is faster, 85 against 69 GB/s: our window of requests slides, where
tt-metal's loop drains at every barrier.

**Whole card, many cores:** ours reaches 94-97% of the 512 GB/s at 4 and 16 KiB (safe and fast alike) and 77 / 87% at 2 KiB; the plain
interleaved tt-metal pattern reaches 81% at 4 KiB, 76% at 16 KiB, 74% at 2 KiB. The difference is already there at 64 cores (tt-metal 402
against our 462 / 474 at 4 KiB), so it is not the 110 cores.

Variants of tt-metal's side (4 KiB unless noted; whole-card GB/s at 1 / 8 / 110 cores):

| Variant | 1 | 8 | 110 |
|---|--:|--:|--:|
| barrier every 8 pages, NoC0 (the table) | 44.2 | 314 | 415 |
| barrier every 32 pages | 68.0 | 322 | 415 |
| NoC1 (NCRISC, tt-metal's default reader), batch 8 | 42.1 | 96.3 | 249 |
| core i reads bank i mod 8 directly (`--pinned`), batch 8 | 35.8 | 264 | 371 |
| the same, batch 32 | 54.1 | 293 | 339 |
| 16 KiB pinned, batch 8 | 54.1 | 307 | 364 |
| 2 KiB, one request in flight (the stock `6_dram_offchip` pattern) | 5.3 | 42.3 | 299 |

**Read this with its limits.**
- Two things I did not do: tt-metal's tuned DRAM benchmark (its report places one reader per bank next to it to avoid NoC
  congestion; this run uses the first N cores in row order), and a port choice: its interleaved and bank-id addressing reach each bank
  through one port, where ours rotates over the channel's three (`gddr_aggregate_affinity`'s Nearest mixes, one port, reach only
  50-70% on our side too). So "tt-metal tops out at 76-81%" is the idiomatic pattern on this placement, not tt-metal's limit; their
  published figure on Wormhole is 92.7% with the tuned layout. **The port spreading is my hypothesis for the gap, not something tested
  on tt-metal.**
- Their barrier-per-batch loop leaves bubbles that our sliding cap does not; the batch-32 row shows it only helps at one core.
- Timing is by the same wall clock and the bytes are checked on both sides; ours and tt-metal's ran on card 1, one after the other, at 1350 MHz,
  16,000 MT/s, 8 channels. tt-metal's `compute_with_storage_grid_size` is 11x10 under fast dispatch.

## Host-encoded read entries (2026-10-13, card 0)

`op::READ_ENCODED` (`tt_isa::dm::encoded`). The host sends a read as `[READ_ENCODED, TARG, TARG_HI, RET, RET_HI, CHECK, 0,
LEN]` (the same 32 bytes; `TAG` and `CTRL` of a B read are constants the card supplies) and validates it in full
(`encoded::validate`, by reconstruction: it must equal what `Descriptor::decode` + `DramMove` make for some valid move).
The card verifies `CHECK`, an integrity word, and issues. It is a **build-time mode of the B mover**, firmware feature
`fast-reads` (`cargo xtask silicon --feature fast-reads`):

| Mode | Build | The card |
|---|---|---|
| **safe** (default) | no feature | decodes and checks every read itself; `READ_ENCODED` is an unknown op (`error::OP`), refused before any NIU write |
| **fast** | `fast-reads` | verifies a checksum; issues |
| **fast + guard** | `encoded-guard` | the checksum, and `encoded::guard` (usable-endpoint bitmap, return coordinate, bounds, mod-64 congruence) |

The image writes `dm::CAPS` as it starts and the host reads it (`DataMover::fast_reads`): a safe image is never encoded for
(`set_encode_reads(true)` is `DmError::FastReadsNotBuilt`), a fast one is by default. `DataMover::set_encode_reads` rewrites every
plain single-request `READ` after the usual check (outside records; in a packet's reader section too; one entry for one).
Gate `step172_encoded_reads` (ttsim and card 0), in whichever mode is built. `dm_b`: safe 24,412 bytes (24,404 before the
capability word), fast 24,832, fast + guard 24,992; `dm_nc` unchanged.

**Closing the safety gap to safe mode (plan phase 1, 2026-10-13, branch `fast-mode-hardening`).**
- *Context-bound checksum.* The checksum's seed is `encoded::context_seed(key, tile, usable, op)`: `key` is a fresh random word the
  host writes to `dm::ENCODE_KEY` before it starts the mover (the firmware reads it once at boot into a `static`), so an entry
  made for an earlier mover instance (a list left in L1), another tile or chip, or another op fails the card's check
  (`step172 ... refuses_an_entry_made_for_an_earlier_mover`, a valid read in every other respect, so safe to send on silicon). A trace
  replay (`CALL`) flips the seed by `TRACE_DOMAIN`, so an encoded entry inside a trace fails it; the host never encodes in a trace.
  A binding against mix-ups, not a MAC: whoever can write L1 can read the key. Unit tests: every bit of key, x, y, usable and
  op changes the seed; an entry verifies for no other context. Watched failing with the key removed from the seed.
- *`validate` is not circular.* It still reconstructs the entry through `encode` (so the card cannot run a request the safe decode
  would refuse), and now also requires `guard`, a check that shares no code with it, so an encoder bug that `validate` agrees with is
  caught on the host in both builds. The fuzz property "validate accepts => guard accepts" holds over 5 million cases.
- *`enqueue_checked` validates every `READ_ENCODED`* (an unknown op, `error::OP`, on a safe image) and the gates that forge entries on
  purpose use the `#[doc(hidden)]` `enqueue_raw`.
- *A destination moved by 64 bytes is not refusable.* The earlier plan expected `encoded-guard` to refuse an encoded entry with
  `ret += 64` and a recomputed check. It is another valid read (congruent, inside L1): neither `validate` nor the guard can call it
  wrong, because only the caller knows where it was meant to land. What protects against it is that the host only makes entries from
  plain reads it has checked, and the card's checksum is keyed. `step173_mover_differential` holds the end-to-end property instead:
  seeded random lists (mixed sizes, one request and several, every channel and port, `WAIT`s between, disjoint destinations)
  land the host-memcpy oracle's bytes in the safe build, in fast mode with plain entries and with encoded ones. Its negative control
  is that very `ret += 64` entry, which the comparison reports as a mismatch (the comparison has teeth).
- *Cost.* Silicon, card 0 (gate runs `1791925982` safe and `1791926071` fast, entry cost `1791926086`, safe plain entry `1791926103`): all 14 gate runs pass in the safe and fast builds; the encoded
  entry is **180.5 cycles** (175 before: the seed is a load from local RAM instead of an immediate; P2's tight loop hoists it) and the
  safe build's plain entry unchanged (362 / 359 / 360 against 362 / 362 / 361 before at N = 64 / 256 / 448). `dm_b`: safe 24,400
  bytes, fast 24,924, fast + guard 25,092; `dm_nc` 14,252.

**End-to-end, after phases 0-3 and 7 (card 0, release, runs `1791930590` safe, `1791931447` `--feature fast-reads`).** The smoke
selection, one card, one boot each: safe 606 of 607 pass, fast 611 of 612 (the five extra are step173 and the new step172 gates); the one
failure in both is the two-card Ethernet gate `step76 bf16_mesh_product`, which needs both cards and the Ethernet link in a known
state: it failed on `--device all` too, and passed on both cards after `tt-smi -r` of both boards
([silicon-operating-notes](silicon-operating-notes.md#running-tt-metal-after-this-repos-gates-2026-10-13-card-1)), so it is link state
and not the movers. Neither build refused a list.

**Traced execution, with the traces left plain (2026-10-14, card 0; the capture-time encoding of a trace's reads was built, measured and
reverted: `ff39af0`, `2315646`).** Replay time, three runs each, pre-branch commit (`7f18dde`) / this branch's safe build / its fast build: traced
MNIST inference, batch 64, 1 tile 0.493 / 0.494 / 0.469 ms per batch, all tiles 0.510-0.522 / 0.509-0.524 / 0.513-0.524; traced CNN training, 1
tile, 146.2 / 145.6 / 146.8 ms per step. So **the branch's safety and speed commits did not slow traced execution** (safe equals the
pre-branch commit), and **fast mode alone does not speed it up**: a trace holds plain entries, which the card decodes at the safe rate, and the
fast image's one effect on them is the initiator-1 issue path (`READ_FAST`, on by default there: plain reads 361 -> 334 cycles), worth ~5% on a
one-tile replay. Encoding a trace's reads needs the trace's reads to be encodable, and nearly all of a streaming op's reads are records
(a captured layer held 0 plain reads); expanding the records at capture gave -16% (inference, 1 tile) and -17% (CNN training, 1 tile) but grew a
trace 1.3x to 7x in entries (1.0x in the default build), needing a size budget and an unexpanded fallback, for replays that are mostly compute
and synchronisation. Not kept. If a traced workload turns out to be read-bound, the size-neutral route is sealed static read records (the
card validates a record once and issues its tiles at the encoded rate, the record staying three entries), not expansion.

**Containment (plan phase 7, 2026-10-13; both modes, host only).** `DataMover::check_as` now requires every read's or write's L1
range, top-level, encoded or expanded from a record, to lie in the data arena (`tt_isa::l1::DATA`, `0x2_0000` to the mailbox
base): a list cannot be aimed at the mover's key, its list ring, its mailbox or its image, which neither mode's card-side
decode forbids (`Descriptor::decode` bounds by `L1_SIZE`). A survey first (`TT_CONTAIN=report`, the whole simulator suite, 1,484 tests
passing) found **no list that names another region**, so nothing needed a named exception and enforcement is the default
(`TT_CONTAIN=off` or `report` override it). `step172 a_read_cannot_be_aimed_at_the_movers_own_l1`, in both builds: the encode key,
the mailbox, the ring, the image and a read running past the arena's end are refused (`error::RANGE`) before any PCIe, and the same
test fails with `TT_CONTAIN=off` (the read onto the key is accepted). Not covered, and what remains trusted: the other entry kinds
that name L1 (`INDEX_PICK`, `COPY_WORDS`, `FILL`), `MY_X`, `MY_Y` and `USABLE` (host-written in both modes), and the key, which
is a binding against mix-ups and not a MAC. The survey also met one failing test unrelated to the movers, `burn-tt`
`essentials::dtype_capabilities_advertise_what_the_device_computes_and_no_more`, which fails the same on the commit before this change.

**The tight read loop (plan phase 2, 2026-10-13, card 0).** Three steps, each measured on card 0 with a resident list rerun from the
sequence word (device cycles per encoded entry, 4 KiB; 64 B in brackets):

| Step | Fast | Fast + guard | Safe (plain) | Run |
|---|--:|--:|--:|---|
| after phase 1 (keyed checksum) | 180.5 (180.5) | | 361 | `1791926086` |
| 1. request initiator 1 (X6) by default in a fast image | 159.7 (155.2) | | 361 (fast image's plain entry 334) | `1791926392` |
| 2-3. `noc::ReadBatch` and `run_encoded_reads`, a loop of its own | **90.8 (81.0)** | **108.7 (108.6)** | 363 / 358 / 360 (N = 64 / 256 / 448; unchanged) | `1791926751`, `1791926891`, `1791926977` |
| 4. software pipelining | not done: the bare issue loop is ~88 at 4 KiB, 69 at 64 B (read-loop probe) | | | |

- *Step 1* costs nothing but a host write (`READ_FAST = 1` in `start_on` when the image reports `FAST_READS`): each request
  writes the address words, `CTRL` and the command, and the rest of initiator 1 once per list (`step118` holds it
  byte-identical to the slow path on silicon, with its negative controls). It takes the fast image's plain entries from 361 to 334 too.
- *Steps 2-3.* `run_encoded_reads` runs a list's consecutive `READ_ENCODED` entries in one loop, untraced, on the fast path:
  the checksum seed, the guard's tile word, the in-flight room and the initiator's key stay in registers for the run;
  the entry is read word by word, not copied into an array; and `CMD_CTRL` is read back **once per run**
  (`noc::ReadBatch`, over `tt_isa::noc::niu::Batch`) instead of after every request -- the next request's own wait for the
  initiator to be free reads the same register behind the same store, so only the counter reads need the fence (before a
  refill, and when the run ends). Error semantics are the one-at-a-time path's: entries before a bad one are issued, then
  `RESULT = READ_ENCODED` and the code, with no final wait; `step172` holds it for a bad first, middle and last entry of a run
  of eight, watched failing with the issue moved before the check. The accounting is unit-tested on the host against the
  NIU model (the counter never passes the cap, it is read only when the batch is out of room and always after a fence, one
  fence per refill and per non-empty batch). 90.8 is within 3 cycles of the bare issue loop, so there is nothing left for
  software pipelining to win; the guard costs 18 cycles in the loop (it was 40).
- *What it did to the card.* The first card-wide runs after the tight loop read the same as before (1 tile 29.1 GB/s at 4 KiB) and
  were taken as the loop not mattering; they were traced runs, which bypass the loop. Untraced it takes a tile from 15 GB/s to
  57 (see "What bounds one tile's read rate" in this section).

**What bounds one tile's read rate (2026-10-13, cards 0 and 1; this corrects the first card-wide runs after the tight loop, and the first
in-flight cap sweep).** Those read 29 GB/s for one tile at every cap, with the bound unexplained, and were taken as the tight loop not
mattering. They measured the benchmark, not the mover: `gddr_aggregate` times its lists with the timestamper, which stores two events
around every entry (`dm::TRACE`), and a traced run does not take the tight loop (`run_encoded_reads` is for untraced lists) and pays the
events on top. The probe `silicon_probe_read_loop::what_bounds_one_tiles_read_rate` (card 1, fast build, one tile, 256 reads of 4 KiB,
resident lists rerun from the sequence word, every repetition's landed bytes compared; run `1791932966`) isolates it:

| 4 KiB reads, one tile | per entry | rate |
|---|--:|--:|
| one channel, untraced, plain (the safe path's cost) | 346.5 cycles | 16.0 GB/s |
| one channel, untraced, **encoded** | **90.1** | **61.4 GB/s** |
| eight channels in turn, untraced, plain | 354.7 | 15.6 |
| eight channels in turn, untraced, **encoded** | **94.7** | **58.4** |
| one channel, **traced**, encoded | 184.0 | 30.0 |
| eight channels in turn, traced, encoded | 186.2 | 29.7 |
| traced, plain | 359-369 | 15.0-15.4 |

Tracing costs an encoded read ~94 cycles (the events, and the loop it excludes) and a plain read ~13: the benchmark understated the fast mode
by 2x and the safe mode by 4%. A new `dm::trace_mode::LISTS` (`TRACE = 2`: the list's begin and end and every entry but a plain or encoded
read) gives `gddr_aggregate` what it needs (the barrier's release and the list's end) with the reads untraced; it is the default now, and
`AGG_TRACE=full` restores the old runs. The safe image is unchanged by the firmware change (plain 358 / 358 / 358 cycles at N = 64 / 256 /
448; 363 / 358 / 360 before), the fast entry is 91.5.

**Card-wide reads, list-level trace** (GB/s; safe and fast builds, card 1 at 4 KiB, card 0 at 2 KiB; runs `1791933129` and `1791933479`
at 4 KiB, `1791933130` and `1791933480` at 2 KiB):

| Tiles | 4 KiB safe | 4 KiB fast | fast / safe | 2 KiB safe | 2 KiB fast | fast / safe |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 14.9 | 57.0 | 3.8x | 7.5 | 30.0 | 4.0x |
| 2 | 29.7 | 112.1 | 3.8x | 14.9 | 58.9 | 4.0x |
| 4 | 59.4 | 219.3 | 3.7x | 29.8 | 115.0 | 3.9x |
| 8 | 118.8 | 340.0 | 2.9x | 59.6 | 222.1 | 3.7x |
| 16 | 237.4 | 376.0 | 1.6x | 118.8 | 252.3 | 2.1x |
| 32 | 411.2 | 460.7 | 1.12x | 229.7 | 315.5 | 1.37x |
| 64 | 454.0 | 484.0 | 1.07x | 353.3 | 404-414 | 1.15-1.17x |
| 120 | 480.1 | 494.8 | 1.03x | 401.3 | 451-453 | 1.13x |

(That lane's 2 KiB fast run read 312 and 375 GB/s at 64 and 120 tiles, an outlier: three other runs of the same configuration, the cap
sweep's cap 8 included, read 404-414 and 451-453, so those two are not used.) A tile reads 57-61 GB/s, 89-95% of one channel; the card is
3.7-3.8x the safe default up to 4 tiles at 4 KiB, at 66% of its bandwidth with 8 tiles (23% safe) and 90% with 32; the channels, not the
movers, bound it from 16 tiles at 4 KiB and from 32 at 2 KiB.

**In-flight depth** (plan phase 3, not built): with the list-level trace the cap (2, 3, 4, 6, 8; fast; card 0 at 2 KiB, card 1 at 4 KiB)
changes nothing beyond noise at any tile count: 4 KiB, 8 tiles 338 / 326 / 337 / 337 / 335 GB/s, 32 tiles 450 / 455 / 449 / 460 / 459, 120 tiles
492 / 494 / 492 / 494 / 494; 2 KiB, 8 tiles 222 / 223 / 185 / 204 / 222, 120 tiles 447 / 450 / 440 / 450 / 451 (one cap-4 point is low). The plan
gated a per-list cap on 5% at 1-4 tiles with no regression at 16 or more; the cap does not matter either way, so it stays 8 and the machinery
is not built. (The first sweep, with every read traced, showed no effect either, for the wrong reason.)

**End to end (`tt-mnist`, card 0, release, the safe and the `fast-reads` firmware embedded in otherwise identical binaries, alternated, three
runs each; built with `cargo build --release -p tt-mnist -p tt-firmware-images --features tt-firmware-images/fast-reads`).**

| Workload | safe | fast | change |
|---|--:|--:|--:|
| transformer training, 1 tile, 50 steps | 104.7 ms/step (104.6, 104.8, 104.8) | **89.9** (90.1, 89.8, 89.7) | **-14%** |
| transformer training, all tiles | 416 ms/step (413-420) | 434-444 (418-431 in other runs) | +4-6% slower |
| MNIST training, 1 tile, 300 steps | 4.5 ms/step | 4.5 | none (the host bounds it) |
| MNIST training, all tiles | 12.7 ms/step | 13.2 | +4% slower (one run each) |

The fast mode helps where a step is bound by the device reading a tile's operands (one tile, 14%) and loses a few percent at all tiles.
**That loss is not the host's encoding** (my first reading, from a run with encoding switched off, was noise): timing the host's phases in the
all-tiles transformer (temporary counters in `DataMover`, reverted; 50 steps) found **17.7 million enqueues, 355,000 a step -- one per tile per
op -- taking 19.8 s in the safe build and 20.3 s in the fast one, ~390-400 ms of every ~416 ms step**: the host's PCIe writes of the
list, the queue slot and the head to each of 120 tiles, for each of ~3,000 ops. Encoding is 0.17 s of that in total (3.4 ms a step, 0.8%);
list checking ~1 s in both. The fast build's ~20 ms a step over the safe one is mostly the same per-enqueue work (the encoder, and the
`enqueue_checked` walk over the entries' op words) multiplied by 355,000, not a new cost. The all-tiles transformer is bound by the number of
enqueues; the fix is fewer of them (a replayed trace, or a tile subset per op), not a cheaper entry. The one-tile run is not bound by them
(~3,000 enqueues, ~3 ms a step): its ~100 ms is the device busy.
All of these runs are **an order of magnitude slower than the scoreboard's** (transformer
1 tile 8.8 ms/step, MNIST 1.0-1.1) and the same on the commit that recorded them (`7495436`: 329 ms/step), on the branch's merge-base
(`7f18dde`: 105) and on both cards, after a reset of both boards; the host (`burn-flex` 3.7 ms/step) and the cards' PCIe links (Gen4 x16
today, 32 GT/s capable) look normal and the micro-benchmarks' cycle counts are as before. **Unexplained**, and independent of this branch: the
step is the device busy (a 40 ms wait for the last download, 64 ms of caller-side time), so these absolute numbers are comparable only with
each other, not with the scoreboard.

**Per entry, a resident list rerun from the sequence word alone** (no upload; host clock less an empty list's time; it
reproduces the 359 device cycles the probe measured by the tile clock), 256 reads, cap 8, card 0, cycles per entry:

| Entry | 64 B | 4 KiB | run |
|---|--:|--:|---|
| plain `READ` (safe mode) | 359 | 359 | `1791904598` |
| **fast: checksum** (rotate-and-XOR form) | 175 | 175 | `1791904598` |
| fast: checksum (multiply form, shipped) | 176 | 176 | `1791904722` |
| fast, the check removed (not a build) | 138 | 138 | `1791904816` |
| **fast + guard** | 215 | 215 | `1791904922` |

Freshly uploaded lists (`submit_list` + `wait`): plain 651, fast 481, fast + guard 521. The upload (~300 cycles an entry, 32 B
written over PCIe) is now more than the card's time.

- **The check costs ~37 cycles however it is written.** The rotation form and the multiply form cost the same, and 138 cycles
  without either: it is two more words read and combined, not the arithmetic. The semantic guard on top is ~40 more.
- **What a checksum protects.** Any one word damaged, any two swapped (the check word included), a hand-made entry that did not
  come from the encoder (it has the right check only by computing it). It cannot see an entry that is consistent and wrong, which
  only a bug in `encode` makes; the guard is the independent check for that. A first checksum, a plain XOR of an unrotated word,
  let a swap of that word with the check pass: found by the unit test and fixed (every word is mixed with its own constant).
- **Negative controls, watched failing.** With the checksum verification removed, `the_card_refuses_a_damaged_encoded_read_...`
  fails (ttsim) and the other fast tests pass; with the guard removed in an `encoded-guard` build, `the_guard_refuses_a_
  consistent_but_wrong_encoded_read` fails and the others pass. In safe mode the gate holds the opposite: the card refuses a
  *valid* encoded entry. On silicon the entries sent past the host are only ones whose acceptance would still be a valid read into
  the test's own L1/DRAM (a moved address, a flipped checksum bit, a halved length): a bad coordinate is the hang `AGENTS.md`
  warns of, so those are held on ttsim and by `encoded`'s unit tests (the code the card runs).
- An earlier layout (the seven NIU words, and a guard only) measured 194 with the guard and 141 without (runs `1791900861`,
  `1791900958`); the guard written branch-free cost the same as the `&&` chain (`1791901089`), and alone the bitmap lookup
  added 24 cycles and the eight compares 36 (`1791901194`, `1791901286`).

**Real flows, fast mode against safe** (`1791905017` against `1791901818`; host-timed unless marked; card 0):

| Benchmark | safe | fast |
|---|--:|--:|
| `mover_read_sweep`, 64 B to 4 KiB, cycles per entry (device) | 374 | 191 |
| `mover_read_sweep`, 16 KiB entries, cycles per entry | 387 | 355 |
| `mover_overhead`, 256 x 4 KiB, untraced | 128.3 us | 96.2 us |
| `queue_steady_state`, 16 x matmul 32x256x32, host per op | 137.1 us | 123.4 us |
| the same, device first list -> last per op | 128.9 us | 115.5 us |
| `workflow_ops`, matmul 512x512x512 HiFi4 | 1869 us | 1871 us |
| `workflow_ops`, sum rows 64 tiles on sfpu | 789 us | 770 us |
| `copy_pipeline`, 16 to 120 tiles | | within 3% |

Counting entries per upload in six ttsim Session gates, most lists held no plain `READ` at all: their reads are record entries
(`GATHER`, `READ_RUN`), which expand on the card and are not touched; a few packets held 180 to 256 plain reads. Where a flow's
reads are plain entries it gets the saving; where compute or the host dominates it gets nothing. With encoding forced on for
every mover (the earlier layout, with its guard), the whole smoke selection passed on card 0: 1,026 of 1,026.

**Card-wide reads by entry size and tile count** (`gddr_aggregate`, the Read mix: every tile reads its own lists at once; device
clock, GB/s, % of the card's 512 GB/s; `AGG_LEN` sets the entry size, safe image against `--feature fast-reads` on the same
card; the 64 KiB baseline of the scoreboard is unchanged, 466 to 496 GB/s in both). Safe -> fast:

| Tiles | 2 KiB entries (card 0) | 4 KiB (card 0) | 16 KiB (card 1) |
|--:|---|---|---|
| 1 | 7.4 -> 14.4 (1.4% -> 2.8%) | 14.7 -> 28.8 (2.9% -> 5.6%) | 58.2 -> 85.1 (11% -> 17%) |
| 4 | 29.4 -> 57.1 | 58.6 -> 114 (11% -> 22%) | 231 -> 330 (45% -> 65%) |
| 8 | 58.8 -> 114 | 117 -> 227 (23% -> 44%) | 463 -> 452 (90% -> 88%) |
| 16 | 117 -> 226 (23% -> 44%) | 234 -> 344 (46% -> 67%) | 483 -> 482 |
| 32 | 233 -> 290 (46% -> 57%) | 407 -> 446 (79% -> 87%) | 484 -> 484 |
| 64 | 339 -> 392 (66% -> 77%) | 456 -> 464 (89% -> 91%) | 488 -> 489 |
| 120 | 392 -> 442 (77% -> 86%) | 479 -> 489 (94% -> 96%) | 496 -> 496 |

Runs, safe / fast: 2 KiB `1791907945` / `1791908194`; 4 KiB `1791907286` / `1791907626`; 16 KiB `1791907949` / `1791908197`.
Per tile the encoded entry is 1.95x at 2 KiB and 4 KiB (the entry costs 359 against 175 cycles, whatever its size) and 1.45x
at 16 KiB, where the NoC begins to share the time. **Where it matters:** the smaller the entry, the more tiles it takes
to fill the card: 16 KiB entries fill it with 8 tiles in either mode, 4 KiB entries with about 64, and 2 KiB entries
(BF16 tiles) not at all in safe mode (77% with all 120) and 86% in fast mode. On one DRAM channel, 4 KiB entries
fill it (89%) with 2 tiles in fast mode and 4 in safe. The 16 KiB column ran on card 1 and the others on card 0 (two jobs at
once, one card each); a size is compared only with the same size on the same card. The post-run data check of
`gddr_aggregate` compared 64 KiB whatever the entry size; it now compares the entry size run.

**Not changed, and what else this run met** (none of it related to the change):
- Trace lists in GDDR (`CALL` replays) hold plain entries; encoding them is open.
- `silicon_bench_path::matmul_pipeline_sweep` fails with `event 119: an entry began outside a list or inside one`, with the
  committed `mover.rs` as well; it is the role-profile export problem `streaming-dataflow-architecture.md` ("Profiling")
  already records for `sfpu_pipeline_sweep`. `silicon_bench_memory::gddr_aggregate_nocs` fails with `Invalid(10)`
  (`DIRECTION`): it still asks B to write, which the reader/writer split removed.

## Read-loop probe: what the interpreter costs per read entry (2026-10-13, card 0)

`silicon_probe_read_loop::{interpreter_cap_sweep, bare_loop_against_interpreter}` (release, card 0, AICLK 1350 MHz, branch
`fw-architecture-review`; runs `1791859752` (cap sweep, bare loop), `1791859931` (adds the decoded mode)). One tile, one
channel, 256 reads of 64 B or 4 KiB per list. The bare image is `read_loop_b` (`tt_isa::noc::read_loop`), timed by the tile
wall clock around nine repetitions after a warm-up. Every repetition's window checksum is compared with the expected
bytes (the window is poisoned between repetitions) and the last window byte for byte; a probe with the last request
dropped must fail, and does, in every mode.

**Device cycles per request, cap 8 / cap 128** (4 KiB; 64 B):

| Path | cap 8, 4 KiB | cap 8, 64 B | cap 128, 4 KiB | cap 128, 64 B |
|---|--:|--:|--:|--:|
| bare, `issue_dram_on`, address stepped | 95.4 | 90.5 | 88.5 | 78.1 |
| bare, `issue_read` (X6 fast path) | 88.6 | 69.0 | 88.6 | 51.1 |
| replay of encoded requests from L1 | 105.9 | 101.3 | 89.6 | 89.1 |
| `Entry::decode` + `DramMove` + issue per entry | 188.8 | 188.4 | 180.6 | 180.3 |
| shipped mover (list-level stamps, a temporary build) | 359.3 | 358.9 | | |

The temporary build (not committed) also stamped around `exec`: `exec` 312, the list loop outside it 59, a `WAIT` entry 139
in all (151 with the stamps). The host-timed numbers of `mover_read_shapes` and `interpreter_cap_sweep` are 648 cycles
(0.48 us) per entry: the 359 device cycles plus ~290 cycles (0.21 us) for the host to write the 32-byte entry into the
list ring over PCIe, which a host-timed list includes. The same split fits a `WAIT` entry (0.31 us host, 0.11 device).

**In-flight cap sweep** through the shipped mover, host-timed us per entry (64 B / 4 KiB): cap 1 0.585 / 0.680, 2 0.518 /
0.520, 4 0.492 / 0.496, 8 0.479 / 0.483, 16 0.481 / 0.479, 32 0.477 / 0.479, 64 0.477 / 0.475, 128 0.477 / 0.475.

**Read, and what it refutes.**
- The X6 section below concluded that a request's cost is its round trip and that more requests in flight is the lever. The
  X6 measurement stands (the register writes are ~17 ns of an entry); the explanation does not. Past cap 4 more requests in
  flight change nothing, and a bare loop issues a 4 KiB read in 95 cycles at the same cap: the entry is software, 359
  cycles of it, about 95 of them decode and validation and the rest the loop and `exec` around them. Roadmap X7's
  "the cost is the request round trip" is corrected accordingly.
- A replay of host-encoded requests (an entry of the op word and seven request words: the same 32 bytes) is 3.4x under the
  shipped path with the rest of the interpreter intact.
- The probe's device cycles set against the interpreter's host-timed cycles would read 7x; that mixes clocks. The like-for-like
  gap is 3.4-4x; host-visible per fresh list it is smaller, 648 -> ~390 cycles (1.7x), because the upload stays.
- Not measured: more than one tile (the card's GDDR bandwidth limits there: 452-480 GB/s at 4 KiB entries), NC's writes, other
  entry kinds, any model.

## Open-all made strictly better (2026-10-14, cards 0 and 1)

The [per-op tile spread](#per-op-tile-spread-2026-10-14-card-1) left two costs of opening every tile: per-op work that still looped over
every open tile (~5% of a transformer step), and a catch-up that was a list of its own, which made a spread that varies per op lose to churn.

**The changes** (`Session::enqueue_work_inner`):
- Everything an op lays out is sized by the units it runs on: its queues, the units that arrive at its barrier, what each must catch up
  on and which barriers were folded. A capture still involves every unit, as before. Nothing on the fresh path loops over the session's
  other tiles per op.
- A unit that sat ops out catches up inside its first list for the op (`lead_with`): the wait-only `BARRIER` goes first in a packet's
  reader section (its count in the header raised; NC's writes wait on credits only the reader and the roles release, so they follow it
  too) or first in a plain list, with the list's kernel and wait indices moved past it. Only a list already `LIST_MAX` long gets a wait of
  its own, still for the target taken before the op's own barrier was counted. Buffers freed while lists may read them are given back
  only at the next sync, so a write never lands under another unit's read: ordering a unit's reads after the wait is what is needed.

**`tt-mnist`, card 1, one run each (ms/step):**

| Session, spread | transformer | MNIST (300 steps) |
|---|--:|--:|
| 2 tiles, all | 79.8 | 3.5 |
| 8 tiles, all | 81.2 | 2.2 |
| 120 tiles, all | 89.3 (96.2-96.8 before) | 6.4 (6.7) |
| 120 tiles, spread 2 | **77.9** | 3.5 |
| 120 tiles, spread 4 | 79.3 | **2.2** |
| 120 tiles, `work:64:2` / `work:256:4` | 77.8 / 77.2 | 3.0 / 3.0 |

- **120 tiles at a fixed spread now match or beat the best small session** in the same run: the transformer 77.9 at spread 2 against 79.8 on a
  2-tile session, MNIST 2.2 at spread 4 equal to an 8-tile session. (The 2-tile transformer measured 73.9-75.7 in earlier runs, so run to run
  is a few ms.) Every tile with no spread is better too: 96 -> 89 and 6.7 -> 6.4.
- **A catch-up costs no list**: the barrier stage is 0.9 ms over a 300-step MNIST run under either a fixed or a varying spread (24.5 ms before at
  `work:64:4`).
- **Over 300 steps a varying spread still looks worse for MNIST** (2.8-3.2 against 2.2), but that is one-time: starting the movers on the
  tiles a large op first reaches (~240 ms of enqueue time outside every stage, 116 tiles) and their first programs and descriptors (drains 134
  against 16). Over 1,000 and 3,000 steps `work:64:4` is 2.4 against 2.3. `work:16:4` stays at 2.7-2.8: it gives a matmul ~13 tiles at ~5 us of
  host each, so the share has to be large enough for the host's cost a tile.

**Mixed op sizes** (`silicon_bench_spread::small_and_large_ops_by_spread`, card 1, 120 tiles, medians of 7, run `1791988111`): 64 chained
relus of a 64x64 tensor, host-timed per op, and one 2048x2048 add to its end.

| Spread | small op | large op |
|---|--:|--:|
| `All` | 22.7 us | 1,107 us |
| `Fixed(4)` | 19.6 us | 1,054 us |
| **`Work { share: 64, min: 4 }`** | **19.4 us** | **725 us** |
| `Work { share: 16, min: 4 }` | 19.4 us | 1,104 us |

A spread by work is as good as the best fixed one on small ops and 1.45x faster on the large one: `All` is host-bound (120 tiles at ~5 us),
`Fixed(4)` device-bound (1,024 tiles each), and a share of 64 gives the add 64 tiles. A share of 16 clamps to 120 and is host-bound again.

Gates: `step176` holds the fold -- with the wait dropped from the list the reader reads before the write and fails; with every wait a list
of its own the units that caught up show one more list than unit 0 (`[1, 2, 2, 2]`) and fail. The default (`All`) folds too -- an op
with fewer jobs than tiles leaves tiles behind -- so the whole set ran again: 45 simulator binaries, `step12_mnist` with `e2e` (8/8),
and the smoke selection on card 0, 1,027 of 1,027 (run `1791988149`).

## Per-op tile spread (2026-10-14, card 1)

After the [barrier change](#barriers-on-the-units-an-op-ran-on-2026-10-14-card-0) a tile an op does not use costs nothing, so a
session can open every tile and give each op only some. **The best session-wide tile count differs by workload** (card 1, release,
`tt-mnist`, one run each; ms/step):

| Session tiles | 1 | 2 | 4 | 8 | 16 | 32 | all (120) |
|---|--:|--:|--:|--:|--:|--:|--:|
| transformer, 50 steps | 104.3 | **73.9** | 79.2 | 82.0 | 81.9 | 85.5 | 96.8 |
| MNIST, 300 steps | 4.6 | 3.5 | 2.2 | **2.1** | 2.8 | 3.6 | 6.7 |

**The change.** `Session::set_spread` (`tt_kernels::session::Spread`; burn-tt `TT_SPREAD`): `All` (every unit, the default, as
before), `Fixed(k)`, or `Work { share, min }` (one unit for each `share` of the op's work, at least `min`). The work is output tiles
for an element-wise op, input tiles for a reduction, tiles moved for a copy, gather or transfer, and tile products `mt * nt * kt` for
a matmul. Each op builder gets the unit count it builds for, and `execute_on`/`submit_jobs_on` carry the same count to
`enqueue_work`, which deals the jobs round-robin over those units; builders that take no unit count (`repack`, `repack_many`,
`gather_indexed`, ...) are sized by their output (or their job count) and dealt over the units the spread gives them. Jobs of one op
are independent -- two jobs on different units already have no order between them -- so dealing them over fewer units only adds order.

**What it took to make a fixed spread on 120 tiles match a small session.** The first sweep (spread 2 at 120 tiles: 93-96 ms/step
against 74 on a 2-tile session) had two causes, both found with the new `TT_HOST_TIMES=1` (burn-tt prints `Session::host_times`
and lists per tile when it detaches):
- `repack`/`repack_many` (918 calls a transformer step), the host DMA transfers and the matrix-unit ops dealt their jobs over every
  unit whatever the spread; now they follow it.
- `enqueue_work` laid out one segment queue for every unit of the session on every op, empty or not: `Segments` 1,034.5 ms over 50
  steps against 238.9 on the 2-tile session, ~7 us an op against 1.6. Now one queue a unit the op can run on: 388.5 ms.

**At 120 tiles, after both** (card 1, one run each, ms/step):

| `TT_SPREAD` | all | 2 | 4 | `work:16:2` | `work:64:2` | `work:256:2` | `work:16:4` | `work:64:4` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| transformer | 96.2 | 80.3-80.9 | 80.7-82.0 | 79.7 | 80.6 | 80.6 | 80.6 | 79.0 |
| MNIST | 6.7 | 3.6-3.7 | **2.2-2.3** | 3.1 | 3.0 | 4.3 | 3.2 | 2.9 |

- **A fixed spread on every tile is close to the best small session**: MNIST 2.2-2.3 at spread 4 (2.1 on an 8-tile session, 6.7 on
  every tile), the transformer ~80 at 2-4 (74-76 on 2 tiles, 96.8 on every tile). The ~5 ms a transformer step that is left is the
  per-op work that still scales with the session (per-op vectors of every unit, the barrier loops): 4,069 ms attached over 50 steps
  against 3,832 on 2 tiles, 388 ms of `Segments` against 239.
- **The transformer is bound by its lead tile.** At spread 2 tile 0 takes 151,737 of 283,024 lists and the host waits for ring room
  (394k reads in `List`); a wider spread does not move it (spread 4: 81-82), so what is left there is per-op device time, not the host.
- **A spread that varies per op loses to churn.** `work:16` with no floor put nearly every transformer op on one tile, as slow as a
  one-tile session (106 ms; 154k lists on one tile). A floor (`work:<share>:<min>`) fixes that (79-81) but does not beat a fixed
  spread, and for MNIST it is worse (2.9 at `work:64:4` against 2.2): its lists land on all 120 tiles, units that join a large op and
  sit out the small ones rejoin with a catch-up each time (barrier writes 37,311 against 13,503 over 300 steps) and programs are
  uploaded to more tiles (`Place` writes 2,037 against 907). Varying the spread per op would pay only with a cheaper catch-up (folded
  into the unit's next list) and program placement that knows which tiles hold what.
- **The default is unchanged** (`All`; and burn-tt's auto-attach still opens one tile). Opening every tile with a fixed spread of 4
  would take the transformer from 104 to ~80 ms/step and MNIST from 4.5 to ~2.3 against today's one-tile default; it changes every
  model's tile count, so it is a decision, not part of this change.

Gates: `step177_op_spread` (ttsim and card 0): six ops (a matmul with each operand transposed and `K` in blocks, a row-broadcast add, a
relu, sums over rows and columns, a copy) against the host bit for bit under `All`, `Fixed(1)`, `Fixed(2)` and two work spreads, with
the units each spread chose the only ones that enqueued anything; watched failing with the spread ignored. With every session forced to
`Work { share: 16, min: 1 }`, every numerical check of the 41 multi-tile simulator gates passes (only the checks that count units or
arrivals differ, by design: `step20`'s "every unit worked", `step34`'s arrival count, `step176`'s reader on all four units).

## Barriers on the units an op ran on (2026-10-14, card 0)

The host-time split (`silicon_bench_path::host_time_per_op`, run `1791946223`) showed what the all-tiles transformer's 355,000
enqueues a step were: every op on a multi-tile session ended with a `BARRIER` on **every** unit, and a unit the op gave no job to
got a barrier list of its own -- one PCIe enqueue (three posted writes) a tile an op. A 64x784 add on 120 tiles runs on 50 of them
and paid 70 us and 210 writes for the other 70; the transformer's ops are 2-16 tiles, so nearly all of its 120 enqueues an op were
those lists.

**The change.** The barrier counter now counts arrivals, and an op's barrier adds only the units it runs on (`Session::barriers` is
the latest target). A unit that sat ops out catches up before its next list with one wait-only `BARRIER` for the latest target
(`Session::catch_up`; `dm::op::BARRIER` word 4 = 1 polls without the atomic increment), which the units that ran those ops reach
only after their writes have landed. The catch-up is taken *before* the op's own barrier is counted -- that target includes the
unit's own arrival, which it would otherwise wait for in vain -- and a successful `sync` marks every unit caught up. A capture's
barriers still involve every unit, so a trace's streams and its `k * n` targets are unchanged; a replay catches its units up first
and advances the count by `barriers * n`.

Card 0, release, `tt-mnist` from the commit before (`8205dce`) and with the change, alternated, three runs each (same session):

| Workload | before | after |
|---|--:|--:|
| transformer training, all tiles, 50 steps | 404.2 / 407.9 / 422.2 ms/step | **96.3 / 96.2 / 97.8** |
| transformer training, 1 tile | 105.1 / 105.0 / 105.2 | 105.3 / 105.5 / 105.3 |
| MNIST training, all tiles, 300 steps | 12.9 / 13.1 / 13.4 ms/step | **6.7 / 6.7 / 6.7** |
| MNIST training, 1 tile | 4.5 / 4.5 / 4.5 | 4.5 / 4.5 / 4.5 |

- **The all-tiles transformer is 4.2x faster, and now faster than one tile** (96-98 against 105 ms/step) for the first time. Its losses
  are the same to every printed digit (card 4.4355 -> 3.4883), and MNIST's test accuracy is the same (89.63%) at all tiles.
- **Per op** (`host_time_per_op`, run `1791947516`, against `1791946223`): at 120 tiles the barrier stage is 70.3 -> 0.7 us for the
  64x784 add and 54.9 -> 0.6 for the 256^3 matmul, writes an op 360 -> 150 and 336 -> 192, and the call 331 -> 276 us and 379 ->
  328. An op that fills every tile (the 512^2 add on 120, everything on 8 and 32) is unchanged, as it should be: every unit arrives.
- **What is left at many tiles** is each *participating* unit's own cost, ~4.6 us a unit an op (segments, placement, reserve, check,
  three posted writes): the 64x784 add still takes 50 tiles for 50 output tiles and 276 us. That is plan item 1a (an op on as many
  tiles as its work pays for), and why all-tiles MNIST (6.7 ms/step) is still slower than one tile (4.5).

Gates: `step176_barrier_participants` (ttsim and card 0). A slow op on unit 0 alone (one output tile, `K` 1024), then an op on four
units that gathers its output as `B`: the result is the host's product bit for bit on binary operands (exact in TF32 and FP32) over
three rounds; the slow op ran on one unit and the others enqueued nothing for it; the reader ran on all four. **With the catch-up
skipped, the reader reads the slow op's output before it is written and the gate fails** (round 0, ttsim). A second test captures and
replays a trace between partial ops (behind units before the capture and between replays) against the host. The `BARRIER` decode
refuses a word 4 other than 0 or 1. All 39 multi-tile simulator gates, `step12_mnist` with `e2e` (8/8, golden unchanged), and on card 0
`step33_barrier`, `step39_traces`, `step60_streaming` and `step176` pass. The smoke selection on card 0: 1,027 of 1,027 (the five
two-card tests first failed to attach because a benchmark held card 1, and passed when rerun with it free).

## Descriptor runs in a trace's prologue (2026-10-14, card 0)

The first thing the [replay breakdown](#trace-replay-where-a-replayed-ops-device-time-goes-2026-10-14-card-0) found: every replay
re-establishes the three roles' descriptors with 51 `op::POKE` entries, 8,824 device cycles (6.5 us), the same on every replay.
Each `POKE` writes one word and fences it (`publish`), so the cost is seventeen entries and seventeen fences a role.

`record::POKE_RUN` writes a run of consecutive role-mailbox words in one two-entry record, with one fence for the run
(`mover::poke_run`). A descriptor is three runs -- the program's address and length divide it, since each `KERNEL` and `LAUNCH`
writes those itself, and the live handshake words (`generation`, `ack`) sit between two of them -- so the prologue is 9 records
of 2, 4 and 11 words instead of 51 entries. `trace::UnitCapture::poke_descriptor` emits them; a run of one word stays a `POKE`,
which is the smaller of the two.

Card 0, release, safe image, `silicon_probe_trace_replay::replay_breakdown`, medians of 7 (runs `1791944369` before,
`1791945827` after; the before column is the published breakdown):

| us a replay | chain8, 1 tile | chain8, 8 tiles | layer, 1 tile | layer, 8 tiles |
|---|--:|--:|--:|--:|
| **host-timed, unstamped**: before -> after | 73.5 -> **71.2** | 79.0 -> **76.3** | 129.0 -> **124.4** | 82.5 -> **78.2** |
| device span: before -> after | 69.8 -> 68.1 | 59.3 -> 56.3 | 125.0 -> 120.4 | 64.1 -> 60.0 |
| the prologue in it | 6.54 -> **3.62** | 6.54 -> **3.63** | 6.54 -> **3.63** | 6.54 -> **3.62** |

- **The prologue is 8,824 -> 4,892 cycles (6.54 -> 3.62 us), and a replay is 2.3-4.6 us shorter by the host's clock.** The host
  number is the one to read: the device span also falls because there are 84 fewer stamps (~12 cycles each), which the host-timed
  runs do not pay.
- **A record is ~544 cycles against ~173 for a `POKE`**, so it pays from three words up; the 2-word run is a wash and is left as a
  record for one rule rather than two (worth ~0.4 us a replay to split, not measured).
- **The stream is 124 -> 91 entries and its top level 57 -> 24** (`step174_trace_footprint`), which puts the layer's top-level
  stream back under one 64-entry chunk: the 0.75 us chunk boundary an 8-tile replay paid is gone, and the padding stays zero.
  The pinned program cache and the GDDR a trace holds do not change.
- **What is left of the prologue** is 9 records, 544 cycles each. Writing the descriptor as one run would need the program's
  address and length in it, and those change per op, so the run would be re-emitted for every op rather than once a trace.

Gates: `step175_poke_run` (ttsim) holds the firmware's own loop to the `POKE`s the record expands to -- the same words through
one entry each, bit for bit in all three mailboxes, at every length a record carries -- and watched failing with the loop one word
short. Its controls: a count of none or past the record, a value past the count, an address outside a role mailbox, a run that
starts inside one and ends past it, and NC, which refuses the record as it refuses a `POKE` (`Mover::permits`); each is refused by
the host with the code the tile gives, and the tile, sent it past the check (`enqueue_raw`), writes none of the words.

## Trace replay: where a replayed op's device time goes (2026-10-14, card 0)

`silicon_probe_trace_replay::replay_breakdown` (and `replay_dump`, the raw stamps), release, card 0, safe image, plain traces, branch
`fast-mode-hardening`; runs `1791944369` (breakdown) and `1791944173` / `1791944389` (dumps, 1 and 8 tiles). One replay is profiled at
a time (`profile_start`, `replay`, `sync`, `profile_stop`; the roles do not stamp, `set_profile_roles(false)`), unit 0's mover stamps
are split by what lies between two of them, and the parts are checked to sum exactly to the replay's `LIST_BEGIN`..`LIST_END` span
(a replay whose stream is more than 64 entries is several lists: the gaps between them are the chunk boundaries). Medians of 7.
Two traces: the MNIST-size layer forward (matmul, add row, relu, matmul) and **chain8**, eight relus of one 64x64 tensor, which has
next to no compute or data, so what is left is the replay's own cost.

| Device us per replay (unit 0) | chain8, 1 tile | chain8, 8 tiles | layer, 1 tile | layer, 8 tiles |
|---|--:|--:|--:|--:|
| **span** (per op) | **69.8** (8.73) | **59.3** (7.41) | **125.0** (31.2) | **64.1** (16.0) |
| host, `replay` + `sync`, unstamped | 73.5 | 79.0 | 129.0 | 82.5 |
| `POKE` prologue + setup `KERNEL` | 7.2 | 7.2 | 7.8 | 7.8 |
| chunk boundary (`LIST_END` to next `LIST_BEGIN`) | 0 | 0.75 | 0 | 0 |
| pair begin (first op) + pair gap (later ops) | 22.1 | 7.5 | 10.2 | 4.4 |
| `LAUNCH` | 1.9 | 1.9 | 0.9 | 0.9 |
| `CB` credits | 5.6 | 5.4 | 3.3 | 2.7 |
| data records (`READ_RUN`, `GATHER`) | 12.9 | 6.7 | 63.7 | 19.6 |
| `KERNEL_WAIT` (the roles' run) | 16.7 | 7.2 | 34.4 | 9.7 |
| `BARRIER` | 0 | 9.7 | 0 | 12.7 |
| loop gaps between entries | 1.4 | 11.9 | 2.9 | 6.2 |
| last entry to `LIST_END` | 2.0 | 0.1 | 1.6 | 0.05 |

- **A tiny streaming op costs 7.4-8.7 us on the device, about half of it control.** In chain8 on one tile, data (2.2 k cycles an op) and the
  roles' run (2.8 k) are 42% of an op; pair begin/finish, launch, credits, loop gaps and the last-entry gap are the other ~4.1 us. The
  steady-state op is ~10.6 k cycles (7.8 us) after the prologue.
- **A streaming op's fixed costs, in cycles** (dump, 8 tiles, steady state): starting the `PAIR_CALL` ~1,420 (its mailbox handshakes
  and the reader section's fetch from GDDR; the same ~1,405 for the first op, where nothing precedes it); `LAUNCH` ~320; two `CB`
  entries ~345 + ~560 (they wait on NC and the roles, so part of that is not overhead); finishing the pair ~1,800 (B waits for NC's
  output writes, which are real data movement, 4 tiles here); `BARRIER` ~800-950 once the tiles are aligned (6,100 the first time,
  which absorbs the skew of the `CALL`s' start); ~55 cycles a gap between entries.
- **The 51 `POKE`s cost ~173 cycles each (116 for the entry, ~58 of loop gap), 6.5 us a replay, 9-11% of a small trace.** They write
  role descriptor words one by one and are the same on every replay. Their stamps are ~12 cycles of the 116.
- **A chunk boundary is 1,012 cycles (0.75 us)**: the progress write, the next 64 entries' fetch from GDDR, the patch pass. Seen where
  the top-level stream (51 `POKE`s, a `KERNEL`, the `PAIR_CALL`s, `BARRIER`s) passes 64 entries (8 tiles); each reader section's fetch is
  inside "pair begin". So the chunk loop is not where a replay's time is: one boundary is under 1.3% of chain8 on 8 tiles. The filler
  `WAIT`s the host pads with are zero in these traces ([trace footprint](#trace-footprint-what-a-trace-costs-a-tile-2026-10-14-ttsim)).
- **On many tiles the host is the larger part.** Host minus device is 3.7-4.0 us on one tile (the 4.25 us round trip, with the device's own
  tail) and 18.5-19.7 us on 8: ~2 us a tile for the `CALL` entry's three posted writes and the sync's per-unit polls. A replay of 8
  tiles is 79 us by the host's clock for a 59 us device span; the device is not what bounds the small ones.
- **The barrier is 16-20% of an 8-tile replay.** 4,300 cycles an op in the layer (it includes waiting for the slowest tile), ~1,600 in chain8.

Reading with its limits: unit 0 only; spans include waiting for the other tiles at barriers; NC is not stamped, so the pair gap
and the last-entry gap include the wait for its writes; stamping costs ~12 cycles a stamp (204 stamps, ~2.6% of chain8's span, and
host minus device agrees with the known round trip, so it is not distorting the shape); the safe image, plain entries, one card.

## Trace footprint: what a trace costs a tile (2026-10-14, ttsim)

`Session::trace_footprint` and `step174_trace_footprint` (ttsim; the counts are host-side and do not depend on the card, so silicon
reads the same for a given tile count). A trace is bounded by two things per tile, the program cache (`l1::PROGRAM_CACHE`, 240 KiB of
L1, every program a trace names pinned for its life) and its streams in GDDR. Branch `fast-mode-hardening`, safe image, plain traces.

| Capture | Entries (top level + sections) | Padding | Entry bytes | GDDR allocated | Programs pinned |
|---|--:|--:|--:|--:|--:|
| layer forward 64x784x128x10 (matmul, add row, relu, matmul), 1 tile | 124 (57 + 67) | 0 | 3,968 B | 36 KiB | 28, 16 KiB (6.9% of the cache) |
| the same x2 / x4 in one trace | 195 / 337 | 0 | | 69 / 134 KiB | 28, 16 KiB (unchanged) |
| the same, 2 tiles (each) | 116 | 0 | 3,712 B | 36 KiB | 26, 9 KiB |
| two layer shapes in one trace (x2), 1 tile | 221 | 0 | 7,072 B | 69 KiB | 49, 35 KiB (14.9%) |
| add 2048x2048, 1 tile | 1,668 | 16 (1.0%) | 52 KiB | 77 KiB | 23, 59 KiB (24.6%) |

- **Programs are shared by hash.** The same pass captured again adds entries and pins no program (28, 28, 28), and a pass of another shape
  does (28 -> 49): the control that shows the count can move. So a trace's pinned set is the number of *distinct* (op, shape) programs,
  about 4 KiB each for a layer's four ops (roles and streaming bodies), not the number of ops. At that rate ~60 distinct op shapes fill the
  cache, which is the shape of the model-ladder overflow (roadmap "Trace segmentation"); the per-model count has not been measured.
- **A pass of four ops is ~71 stream entries (~2.3 KiB) but ~32 KiB of GDDR.** Each `PAIR_CALL` stores its reader and writer sections as
  allocations of their own, and an allocation is whole tile slots (4,160 B): a 17-entry section takes a slot. GDDR per op is therefore set
  by the number of allocations (~8 KiB an op here), not by entries. GDDR is not the tight limit (a 2,779-op decode step on one tile at this
  rate is ~22 MB), but it is the one place a trace's size is 13x what its entries need.
- **Chunk padding is small where the sections are short.** 0 entries in the layer forward (every section is under one 64-entry chunk) and
  1.0% in the 2048x2048 add (16 of 1,668 entries), whose sections are long enough to cross chunks. The padding is not a large share of a
  trace's bytes; its cost is the cycles the mover spends running each filler `WAIT` (139 cycles each, from the read-loop probe), which this
  does not measure.
- **The 51 `POKE`s are one per trace, not one per op.** The capture pokes only the descriptor words that changed (`poke_descriptor`), so
  1, 2 and 4 passes all hold 51. A trace prologue for invariant setup would save nothing in entries; what it could save is the
  `KERNEL`/`LAUNCH` round trips, which are per op.
- **Per-op entries are mostly `CB` (credit) records:** 5 a packet in the layer forward, beside a `LAUNCH` and a `KERNEL_WAIT` each and a
  `GATHER`/`SCATTER` or `READ_RUN`/`WRITE_RUN` pair. The 2048x2048 add is `CB` 456, `READ_RUN` 228, `WRITE_RUN` 114 and `RELEASED` 106
  (`op::RELEASED`) in 4 packets.

Not measured: footprints of the three models (they do not capture yet), of CNN training, or on more than 2 tiles.

## Per-tile cost of the movers' records and NC's writes (2026-10-13, cards 0 and 1)

`silicon_probe_read_loop::records_against_entries` (card 0) and `silicon_probe_nc_writes::nc_writes_against_records`
(card 1; `cargo xtask bench --device 1 --filter silicon_probe_nc_writes`, run `1791925106`, release, branch
`fast-mode-hardening`). Resident lists rerun from the sequence word, device cycles by the host clock less an empty list's
time, per tile, N = 64 / 256 / 448 tiles of a tensor over the eight channels. Every repetition poisons the destination,
reruns, and compares every tile's datums (writes: the 4096 datum bytes, header untouched), so a form that is cheap
because it moved nothing fails.

| Per tile, device cycles | N = 64 | N = 256 | N = 448 |
|---|--:|--:|--:|
| B, plain 4160 B `READ` (card 0) | 351-363 | | |
| B, host-encoded `READ_ENCODED` (card 0) | 175-177 | | |
| B, `READ_RUN` record, 32 tiles each (card 0) | 340-351 | | |
| NC, plain `WRITE` (card 1) | 328 | 345 | 343 |
| NC, `WRITE_RUN` record, 32 tiles each (card 1) | 327 | 326 | 320 |

- A record's tile costs what a plain entry does: the record is expanded into the same `DramMove` per tile, so encoding a
  plain entry (175) saves nothing there, and only a validated static record path (plan phase 4/5) can. NC's writes
  cost the same ~330-345 cycles as B's reads; a record saves 0-7% on the write side.
- The probe's first run failed on its own error, not the mover's: a tile's slot holds 4096 datum bytes and 48 bytes of
  padding (`TILE_DATA + 4096 <= TILE_SLOT`), which a `WRITE_RUN` correctly does not write; the probe had compared and written the
  padding. Both forms now move exactly the datums.
- `gddr_aggregate_nocs` is still unusable for NC, and is not fixed here: its lists begin with a `BARRIER`, which only B runs,
  so NC answers `DIRECTION`. The probe above does what it was for without one.

**Where NC's requests come from** (ttsim, temporary instrumentation in `DataMover::check_as`, reverted; the NC list of every
upload, top-level `WRITE` entries against writes a record expands to):

| Gate | Lists | Top-level `WRITE` | Records | Record-expanded writes |
|---|--:|--:|--:|--:|
| `step68_k_block_matmul` | 114 | 0 | 287 | 1,765 |
| `step56_scatter_on_nc` | 64 | 0 | 1,076 | 22,848 |
| `step11_burn` | 91 | 14 | 100 | 367 |
| `step171_select_rows` | 141 | 321 | 87 | 210 |
| `step62_gather_rows` | 97 | 596 | 52 | 212 |
| `step52_nc_mover` (plain writes by design) | 2 | 312 | 0 | 0 |

Matmul, Burn and scatter flows write through records (0-4% top-level); only the row-select and gather gates, whose output rows
are ragged, write plain entries in bulk. An NC fast path therefore has little to win from encoding plain entries (~340 -> ~170
cycles at best) and most from a validated static record path; sealed `WRITE_RUN`/`SCATTER` first, `WRITE_ENCODED` only if a
model flow needs the row writers. This is a tally of gates, not of production flows on silicon.

## Firmware image budget and core-assignment (2026-10-13, card 0)

Why: `dm_b` had 172 bytes left of its 24,576 (silicon-operating-notes, "RISCV B's image has little room
left"). Review and design space: [firmware-architecture-review.md](../proposals/firmware-architecture-review.md).
Conditions: card 0, AICLK 1350 MHz, release, branch `fw-architecture-review` on `7f18dde`; the benches are
`silicon_perf::mover_read_shapes` and `silicon_bench_path::null_kernel`, medians as those tests report them.
Not measured here: live tt-metal/ttnn timings (the installed ttnn 0.72 needs SFPI 7.52.0 and the machine has
7.83.0, so its JIT compile of the dispatch kernel fails; `/home/carl/projects/tt-metal-v077`'s ttnn hangs in device
init). `crates/tt-tests/bench/ttnn_reference.py` is the script for when a matching toolchain exists.

**Whole-image `opt-level`** (the Cargo profile of `crates/tt-firmware`; all five images change together):

| opt-level | `dm_b` | `dm_nc` | `role_t0/1/2` | WAIT entry | 64 B read entry | 16 KiB reads | 64 KiB reads | 1024-NOP role, list begin->end | role push rate | run |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 3 (shipped) | 24,404 | 14,252 | 8,340 / 7,996 / 8,408 | 0.31 us | 0.48 us | 34.0 GB/s | 53.9 GB/s | 3,593 cycles | 2.91 cycles/word | `1791855052` |
| 2 | 22,660 | 13,004 | 8,232 / 7,900 / 8,296 | 0.31 us | 0.48 us | 33.8 GB/s | 53.4 GB/s | 3,604 cycles | 2.93 cycles/word | `1791855317` |
| s | 21,220 | 12,996 | 7,056 / 6,796 / 7,044 | 0.48 us | 0.76 us | 21.6 GB/s | 53.0 GB/s | 22,648 cycles | 21.05 cycles/word | `1791855151` |
| z | 21,164 | 13,824 | 6,872 / 6,500 / 6,920 | 0.52 us | 0.83 us | 19.8 GB/s | 51.1 GB/s | 24,964 cycles | 23.2 cycles/word | `1791855234` |

`opt-level` 2 costs nothing measurable and saves 1,744 bytes on `dm_b`; `s` and `z` save at most 3.2 KB and make
the mover 1.6x slower per entry and the roles' instruction push about 7x slower (the push loop is the
roles' whole job). Size optimisation is not a lever for the roles. `opt-level` 2 was measured on these two
benches only, not adopted: the shipped profile stays at 3.

**Repacked images (V3a), adopted.** The role images are linked in 10 KiB slots packed against NC's slot
(`tt_isa::l1::roles`: T0 `0xA800`, T1 `0xD000`, T2 `0xF800`) instead of at the cores' default reset PCs;
`Device::load_held` already sets the reset-PC override for every core but B, so the host needed no change. B's
slot is now everything below T0's: `dm::IMAGE_MAX` 24,576 -> 43,008 bytes, **+18 KiB of room with the images
byte-identical in size** (`dm_b` 24,404, 18,604 left). No arena or other region moved. Role images use 8.0-8.4 KB
of their 10,240-byte slots. Silicon, same benches: WAIT 0.31 us, 64 B read 0.48 us, 16 KiB 33.7 GB/s, 64 KiB
53.2 GB/s, 1024-NOP list 3,599 cycles, push rate 2.92 cycles/word (run `1791855559`): no change from the
shipped layout. Smoke selection on card 0: 1,030 of 1,030 passed (run `1791855592`, one boot throughout).
ttsim: `step16_dm`, `step52_nc_mover`, `step171_select_rows`, `step24_padding`.

**Negative result: refusing the other direction's ops before decoding them** (`M.permits(w[0])` ahead of
`Entry::decode` in `exec`, so each image could drop the decode arms it never runs). Predicted from symbol sizes:
about 240 bytes on B, 1.9 KB on NC. Built: `dm_b` -4 bytes, `dm_nc` +96. LLVM already shares the decode arms, so
the check only adds a compare chain. Reverted. Symbol-size estimates of what a check will remove are not
evidence; measure the build.

## Row select: an embedding lookup without staging (2026-10-13, card 0)

`select` along dimension 0 of a rank-2 F32, I32 or Bool table now runs `Session::select_rows`
(`crates/tt-kernels/src/index.rs`; B's `SELECT_ROWS` record in `tt_isa::dm::record`): each batch reads
one tile of 32 resident indices, and B turns each into two 64-byte face-row reads a tile column, finding the source
tile on the card, so a lookup reads the rows it returns and builds no host address. Before, `gather_native`
staged every row of the table for every element it returned (576 x 49,152 = 28.3 million host addresses a token).
Gates: `step171_select_rows` (ttsim; card 0 run `1791851883`, 10 of 10), which compares with the host indexing bit
for bit (specials, I32, Bool, views, ragged shapes), refuses an index outside the table with `DOMAIN`, and replays a
trace with changed indices. Release build, git `e17f4c9` plus the change, card 0, nothing else on the card.

### The lookup alone (`probe_embedding_cost`, run `1791851940`)

A 49,152 x 576 table through Burn's own `Embedding`. A warm-up lookup, then seven timed, each of different rows, from
host dispatch through the readback, and each validated bit for bit against the host's copy of the weights.

| Lookup | Before (`1791845218`, 2026-10-12) | After: median of 7 (min to max) |
|---|--:|--:|
| 1 token | 15.9 s | 260.2 us (259.1 to 267.0) |
| 5 tokens | 63.3 s | 278.1 us (273.0 to 371.8) |
| 32 tokens | not measured | 343.7 us (338.0 to 352.1) |

The first lookup of all, 404.5 us, is not a cold table upload: the probe had already downloaded the table
(for the validation), which materialised it. Before, the cost was linear in tokens; now a token adds 3 to 5 us
(4.5 us from 1 to 5 tokens, 2.7 us from 1 to 32) to the fixed cost of a dispatch and a readback.

### SmolLM2-135M on card 0

| | Before | After | Run |
|---|--:|--:|---|
| `step167_smollm2` F32, 30 layers, greedy 16 tokens, agrees with burn-flex | 575 s (`1791844568`) | 33.2 s | `1791851959` |
| Decode step from a token id, median of 9 (p10 to p90) | about 14 s a token (`step167_smollm2`, 2026-10-12; the lookup alone was 15.9 s) | 623.1 ms (525.4 to 709.2), 2,781 reported ops | `1791852097` |
| The same step, the lookup excluded | 619 ms (card 1, `1791846823`) | 621.7 ms (525.7 to 707.4), 2,779 reported ops | `1791852097` |
| burn-flex, the same steps, same run | 25.0 ms | 26.4 ms from a token id, 26.2 ms without the lookup | `1791852097` |

So the lookup is now about 1.4 ms of a 623 ms step, and a decoded token is back to what the roadmap's item 3 describes:
about 24x burn-flex, host submission (2,781 operations at about 220 us each). The two decode numbers before and
after come from different cards (1, then 0); the with-lookup and without-lookup rows of one run are the comparison.

### What did not change

BF16, F16 and BFP tables, tables of rank 3 and up, other dimensions, and `gather` with per-element indices still take
the staged path (`gather_native`), and their gates pass unchanged on card 0 (run `1791852139`): `step167` BF16, six layers, 229 s (441 s in `1791848957`, a different load; the BF16 lookup was not touched), and all seven `step168` mixed-precision plans, 5 to 101 s each. The B image has no room for a packed-BF16 branch
([silicon-operating-notes.md](silicon-operating-notes.md), "RISCV B's image budget").

## Model ladder: real models on the card (2026-10-12, cards 0 and 1)

First measurements of pretrained models (`crates/tt-models`, `tests/silicon_bench_models.rs`), taken to
order the performance work. Release build (`dd8172b769f1+dirty`), two warm-ups and nine timed forward
passes, medians in milliseconds, timed from host dispatch through the final readback, batch 1, the
photograph `cats.jpg`, F32. Each device number's output is validated outside the timing (the top-1 equals
burn-flex's). The two jobs ran at the same time, one per card, each single-card, which is why the ResNet run
is card 0 (`1791846735`) and the other two card 1 (`1791846823`); a number is compared only with the baseline
measured in the same run, on the same card.

| Workload | burn-flex (host) | burn-tt (card) | Slowdown | Reported device ops | Backend calls | Run |
|---|--:|--:|--:|--:|--:|---|
| ResNet-18, 224x224 | 154.8 ms | 16,288 ms | 105x | 211 | 509 | `1791846735` (card 0) |
| ViT-Tiny/16, 224x224, 12 blocks | 104.7 ms | 815 ms | 7.8x | 709 | 764 | `1791846823` (card 1) |
| SmolLM2-135M decode step, 30 layers, the embedding lookup excluded | 25.0 ms | 619 ms (p10 523, p90 706) | 24.8x | 2,779 | 3,874 | `1791846823` (card 1) |
| SmolLM2-135M, the embedding lookup of one token alone | n/a | 15.9 s | n/a | one gather | | `1791845218` (card 0) |
| SmolLM2-135M in BF16, 6 layers, a decoded token end to end (lookup included) | n/a | 37.5 s (prompt 87-90 s) | n/a | | | `1791848957` (card 0) |

Reading them:

* **The embedding lookup is the SmolLM2 decode.** One token from the 49,152 x 576 table takes 15.9 s and five
  take 63.3 s (`probe_embedding_cost`), so a decoded token costs 14 s end to end (`step167_smollm2`, run
  `1791844568`: prompt 66-69 s, then 13.8-14.3 s a token, growing only with the attention's cache length). The
  cause is in `gather_native`: it builds, for each chunk of 32 output elements, a host address list of
  `32 x rows` entries, so one token costs 576 x 49,152 = 28.3 million host-built addresses. It is the
  roadmap's "Gather without staging", now measured on a real vocabulary.
* **ResNet-18's cost is convolution and pooling, and it is chunking, not the count of reported ops.** The
  211 and 709 above count the top-level operations the report lists as run on the device; one reported
  `conv2d` or `max_pool2d` hides many more submissions. Convolution issues one `float_matmul` per
  `PATCH_ROWS = 32` output positions, each with its own host-built patch gather (`ops/conv.rs:5,181-192`: a
  56x56 convolution is 98 matmuls, conv1 on 112x112 is 392), and max pool splits its windows into chunks of
  32, each a host-built `repack`, an argmax and a gather (`ops/pool.rs:153-200`: 6,272 chunks for 64x112x112).
  The weights are resident (588 KiB goes up a pass, the patch tables). Isolated on card 0 (`1791846963`,
  `probe_resnet_op_cost`, median of three): max pool 3x3/2 on 64x112x112 **2,817 ms**; conv 7x7/2 (conv1)
  1,170 ms; conv 3x3 64->64 on 56x56 895 ms; 128->128 on 28x28 517 ms; 256->256 on 14x14 529 ms; 512->512 on
  7x7 **1,411 ms**; against 0.6 ms for an add + relu on 64x56x56 and 3.8 ms for the global average pool (one
  reported op, one submission each). The layer-4 convolution (7x7, few positions, 2.4 million weights)
  costs more than layer 2's (28x28), so the weight gather per chunk matters as much as the chunk count. The
  warm-up passes did not make a forward faster (p10 16,266 ms, p90 16,334 ms), so none of this is
  amortised across calls.
* **BF16 is slower still.** The same decoded token in the checkpoint's own BF16 costs 37.5 s (six layers, so the
  layers are a small part of it) against F32's 14 s, so the BF16 lookup is about 2.7x the F32 one
  (`step167_smollm2` BF16, run `1791848957`); the whole 30-layer BF16 model did not finish inside 1,500 s
  (`1791847160`).
* **A decoded token is about 2,800 reported device operations** at about 220 us each: the decode step is
  host-bound like the transformer training step was (the report does not see submissions nested inside an
  op, so the true count is higher). `cat` is built from `slice_assign` (23,826 `float_slice_assign` calls in
  33 forward passes, 722 a pass: the nine-way `repeat_kv` and the rotary halves), and `float_reshape`,
  `float_slice` and `float_device` calls number in the tens of thousands.
* **ViT-Tiny is the nearest to usable**: 709 reported operations, about 1.1 ms each.

Not measured: traced execution of any of the three (a decode step has the host cost a trace would remove, but
trace segmentation is open, so a forward this size does not fit the 240 KB program cache), the other card for
a model that ran on card 0 (the single-card rule), and BF16. The same three forward passes are the
correctness gates `step165_resnet18`, `step166_vit_tiny` and `step167_smollm2` (runs `1791843753`,
`1791843886`, `1791844568`).

**A tooling defect found on the way:** two `cargo xtask` runs that finish building in the same second took the
same run ID, so the second collected-benchmark file (`target/silicon/bench/<stamp>.jsonl`) replaced the first
(the per-test output files, named by stamp, device and test, were intact). The stamp is now claimed by
creating its log exclusively (`xtask/src/silicon.rs`, `claim_stamp`), so one job per card is safe. Run
`1791846398` is the pair that collided; its numbers are the first measurement without the burn-flex baselines
and agree with the rerun. The runs `1791846735` and `1791846823` label the operation count "device jobs";
it is the reported-operation count described above, and the benchmark now says so.

**A second tooling defect:** when a test passed its per-test time limit the runner killed only the process it had
started. The gates do their device work in a forked child (`tt_ttsim::fork_scope`), which survived, kept running
and kept holding the card, so the next run failed with "card 0 is in use by another process". Each test now runs
in its own process group and a timeout kills the group (`xtask/src/testrun.rs`; the unit test
`a_timeout_kills_the_forked_child_too` fails without the change).

## Accurate matmul cost (2026-10-12, card 0)

`MatmulMode::Accurate` ([`ops/accurate_matmul.rs`](../../crates/burn-tt/src/ops/accurate_matmul.rs)) runs integer slices with
shared exponents at `Fidelity::Lo` on the Matrix Unit and adds twelve slice pairs, with NaN and infinity handled by three more
0/+-1 matmul pairs. It is built from the existing resident ops, so it submits many jobs: one `[64,96]@[96,48]` is **127 device jobs**
(101 element-wise, 18 matmuls, 4 reductions, 4 gathers and copies) against 1 for the fast matmul (counted on ttsim with a temporary
counter in `server::submit`, since removed).

**Conditions.** Run `1791818553` (`cargo xtask bench --device 0 --filter step163_accurate_matmul::benchmark`), card 0, release,
`Config::default()` (one tile, HiFi4 for the fast mode, `Tf32FromFp32`). Host `Instant` around `matmul` and the read of its result,
two warm-ups and `REPS` samples, median (p10 to p90). Every sample validated: the first sixteen rows of the accurate result inside the
derived bound of `step163_accurate_matmul` (a bound the fast matmul leaves), the fast one inside a loose sanity bound.

| `m x k x n` | fast (us) | accurate (us) | accurate / fast |
|---|--:|--:|--:|
| 64 x 32 x 64 | 72.8 (70.6 to 76.8) | 1,393 (1,334 to 1,426) | 19.1 |
| 1024 x 27 x 32 | 146.6 (132.3 to 158.0) | 9,444 (9,377 to 9,471) | 64.4 |
| 128 x 256 x 128 | 126.9 (109.1 to 138.8) | 4,996 (4,994 to 5,000) | 39.4 |
| 256 x 256 x 256 | 277.2 (272.7 to 288.3) | 10,964 (10,956 to 10,981) | 39.6 |
| 32 x 784 x 128 | 101.1 (100.5 to 110.5) | 6,081 (6,077 to 6,092) | 60.2 |
| 512 x 512 x 512 | 1,546 (1,545 to 1,562) | 49,586 (49,526 to 49,641) | 32.1 |
| 1024 x 1024 x 1024 | 14,922 (14,787 to 15,007) | 279,692 (279,286 to 279,948) | 18.7 |

For scale, the exact mode (same card, run `1791761944`) took 70 ms at 64x32x64 and 8.2 s at 256 cubed: accurate is about 50x and 750x
faster than exact at those two shapes, and 19x to 64x slower than fast.

**Where the time goes** (a scratch profile on the same card, medians of the same host timing, not kept): limiting the slice pairs to
the leading one (`set_accurate_matmul_slicing(0, 0)`: 11 matmuls and 11 adds fewer, everything else unchanged) gives

| `m x k x n` | 12 pairs (us) | 1 pair (us) | 11 pairs cost | the rest |
|---|--:|--:|--:|--:|
| 64 x 32 x 64 | 1,448 | 1,133 | 315 us (29 us a pair) | 78% |
| 256 x 256 x 256 | 11,027 | 9,523 | 1,504 us (137 us a pair) | 86% |
| 1024 x 1024 x 1024 | 279,266 | 178,449 | 100,817 us (9.2 ms a pair) | 64% |

**Reading.** The Matrix Unit part (the LoFi matmuls) is not what costs: the rest, which is scaling, slicing and the NaN/infinity
classification, all element-wise on one tile's SFPU, is 64% to 86% of the time, and at 1024 cubed 178 ms of it is spent on
operands of a million elements, about 100 element-wise jobs each. Two things would cut it without touching the arithmetic: fused SFPU
kinds that make a weighted slice in one job (one input and one scale in, one slice out, instead of `trunc`, subtract, scale), and a
cheaper classification of NaN and infinity (about 45 of the 127 jobs). Neither is built.

## Exact matmul cost (2026-10-11, card 0)

`MatmulMode::Exact` ([`ops/exact_matmul.rs`](../../crates/burn-tt/src/ops/exact_matmul.rs)) computes F32
products on the SFPU and sums them in `k` order, in place of the Matrix Unit's group adder
([silicon-operating-notes.md](silicon-operating-notes.md), "Matmul accumulation: the Matrix Unit's group
adder"). It is built from existing resident ops, so what it costs is what a gather, a multiply and a
reduction cost.

**Conditions.** Run `1791761944` (`cargo xtask bench --device 0 --filter
step159_exact_matmul::benchmark`), card 0, release, `Config::default()` otherwise (one tile, HiFi4,
`Tf32FromFp32`). Host `Instant` around `matmul` and the read of its result, two warm-ups and nine samples,
median (p10 to p90). Every sample is validated: the exact result bit for bit against the host oracle, the
fast one within a loose sanity bound.

| `m x k x n` | products | chunks | fast (us) | exact (us) | exact / fast |
|---|--:|--:|--:|--:|--:|
| 64 x 32 x 64 | 131 k | 1 | 68.2 (66.3 to 74.9) | 70,430 (70,180 to 70,569) | 1,033 |
| 1024 x 27 x 32 | 885 k | 1 | 149.1 (145.7 to 155.9) | 495,350 (472,299 to 497,103) | 3,322 |
| 128 x 256 x 128 | 4.2 M | 4 | 164.0 (159.9 to 169.8) | 2,109,880 (2,106,610 to 2,113,014) | 12,863 |
| 256 x 256 x 256 | 16.8 M | 16 | 376.2 (341.0 to 387.2) | 8,192,931 (8,184,219 to 8,199,700) | 21,775 |

**Reading.** The exact path costs about 0.5 us per product (0.54, 0.56, 0.50, 0.49) at every size, so it is
linear in products while the fast one is nearly flat: 22,000x at 256 cubed. Whether the host's two address
tables per chunk (a 16-byte entry per product each) or the device's gathers dominate is **not profiled**. The
untried alternatives that need far fewer addresses: a loop over `k` of `acc = acc + a[:, p] * b[p, :]` (about
`m + n` addresses a step, a few device ops a step, the same sum and the same order, so the same bits), or one
output row at a time. Until one of them is built and measured, the exact mode is for validation and for work
that needs CPU-order accuracy, not for training.

## `.ttinsn` push fusion, precise `gelu` (2026-10-10, card 0)

`probe_ttinsn_push` (`docs/completed-plans/ttinsn-push-experiment.md`), release, card 0, the gate tile (3, 4),
built with `--feature ttinsn-experiment`. One image, `ttinsn_t1` (the T1 runner with two hooks), run
several ways per repetition: the runner's own push (`lw`/`sw`, sixteen words at a time), the same
program pushed as fused `.ttinsn` words built into the image ("baked"), and the same program
**translated into fused code at run time** by the runner and called after invalidating T1's instruction
cache. ABAB after warm-ups, median of 9. T1's `START -> PUSHED -> RETIRED` come from the tile's
timestamper (the roles only, no mover, so no concurrent-export corruption). Result rows are poisoned
before every run (`Dst` keeps its contents between runs on silicon) and every element a program reads is
defined by its prelude, both column parities; every run's result is compared bit-exact between the ways:
`Dst` bands at the push level, every output byte at the kernel level. The results are the same on ttsim
and silicon (the `gelu` result band hashes to `0x0a6ed2c5` on both, for all three ways).

**Baked fused push** (final build; runs `1791654655` push, `1791654657` kernel; earlier build, same
numbers within 1%: `1791651322`, `1791651644`, `1791651513`, `1791651645`):

| What | Runner push | Fused `.ttinsn` | Speedup |
|---|--:|--:|--:|
| Precise `gelu` body, 11,645 words pushed, push phase | 38,578 cycles (3.31/word) | 13,868 (1.19/word) | 2.78x |
| the same, push + retire | 38,630 | 13,914 | 2.78x |
| Kernel of 16 tiles (T0 unpack, T1 math, T2 pack), T1 push | 607,665 | 218,499 | 2.78x |
| Kernel of 16 tiles, whole kernel (cycles per tile) | 608,841 (38,053) | 219,741 (13,734) | 2.77x |

The first build also had a one-tile kernel (39,323 -> 14,824 cycles, 2.65x) and a 130-word program
(610 -> 414, 1.47x); both programs were dropped from the image to make room for the translator.

**Run-time translation** (run `1791654639`; 516 stored words expand to 11,645 pushed; the program is
stored once and the loops are loops in the translated code):

| What | Runner | Baked | Translated | Translated, no opcode check |
|---|--:|--:|--:|--:|
| `gelu` push phase, cycles (of which translating + invalidating) | 38,578 | 13,868 | 25,308 (11,490) | 20,907 (7,089) |
| 194-word program with no loops, push phase | 818 | | 4,791 (4,369) | 3,130 (2,708) |
| Kernel of 1 tile, whole kernel | 39,328 | | 23,219 | |
| Kernel of 16 tiles, whole kernel | 608,840 | 219,741 | 228,421 (2.67x) | |

- **Translating costs 13 to 22 cycles a word**, not the 3-4 I expected: about 13 for the copy loop alone
  (an L1 load and an L1 store per word, with a rotate), 9 more for the per-word opcode check, plus
  about 330 cycles fixed (the load-back and the 24 instructions the invalidation sequence needs).
  Batching sixteen loads, as the runner's push does, changed nothing (26 against 28), so it is not load
  latency. A translator is therefore only worth it for a program that is long once expanded and short
  once stored (loops): `gelu` is 23 times longer expanded, so the cost is 4% of a 16-tile kernel; a program
  with no loops loses (4,791 against 818).
- **The speedup is not instruction gathering.** Blackhole boots with gathering (the hardware fusion of
  adjacent `.ttinsn` words, up to four a push) enabled, and this repo's firmware never touched it, so every
  number above ran with it on. tt-metal's firmware turns it off (`configure_gathering`, tt-metal#16439). Run
  `1791671588`, gathering on against off with the same image: baked `gelu` push 13,868 cycles both ways;
  runner 38,576 / 38,559; translated 20,902 / 20,896; 16-tile kernel baked 219,767 / 219,788, runner
  608,874 / 608,885. Every mode stays bit-exact. A `.ttinsn` push is one store with an immediate, so the
  gain is the removed load and loop bookkeeping at the frontend's one instruction a cycle (1.19 cycles a
  word), not four-a-cycle fusion.
- **Not measured:** the Session level (mover and host around the kernel), kinds other than `gelu`, the
  matmul (backend-bound, `role_push_rate`), card 1, and translation on another core.
- **The kernels are push-bound, now measured.** The earlier "39 of 73 kinds push-bound" was a static
  model (`step121_wait_planner`'s `per_kind_push_table`: 2.8 cycles a word over a one-instruction-a-cycle
  backend). The runner measures 3.31 cycles a word on `gelu` and the retire tail is the same ~45-52 cycles
  either way, so the backend keeps up at the fused 1.19 cycles a word.
- **The per-tile cost of `gelu` in `approx_per_tile_saving` (28.46 us, precise) is this.** 38,053 cycles
  a tile at the card's ~1.35 GHz is 28.2 us: the Session-level slope was T1's push time.

## X6 mover NIU fast path (2026-10-10, card 0)

`silicon_perf::mover_read_fast_path`, release, run `1791600377`: reads through request initiator 1 of
NoC #0 writing only the words that change (`dm::READ_FAST`) against the path that writes every
register of initiator 0, ABAB after three warm-up lists each, median of `REPS`, an empty list's time
subtracted, destination bytes checked against the host's copy. 64 B x 256: 0.481 -> 0.464 us per
entry; 2 KiB: 0.482 -> 0.464 (one port), 0.485 -> 0.471 (all channels); 4 KiB: 0.480 -> 0.462,
0.487 -> 0.473 (3 ports), 0.484 -> 0.470 (all channels); 16 KiB: 0.485 -> 0.471. Fast/slow is
0.961-0.972 everywhere: about 17 ns of the ~0.48 us a request costs. The request's cost is its round
trip, not the register writes, so a gather's share of a step does not move; more requests in flight
is the lever, not cheaper issue.

> **Superseded in part (2026-10-13).** The measurement holds; the explanation does not. A cap sweep and a bare read loop
> show the entry is software (359 device cycles, a bare loop 90-106) and that the cap does not matter past 4: see
> [Read-loop probe](#read-loop-probe-what-the-interpreter-costs-per-read-entry-2026-10-13-card-0).

## Approx transcendentals, per-tile saving (2026-10-10, card 0)

`silicon_perf::approx_per_tile_saving` (lane T8, `MathMode::Approx` against `Precise`; the device
programs equal the interpreter bit for bit): `exp` 8.08 -> 6.51 us per tile (1.24x), `log` 10.96 ->
7.97 (1.37x), `recip` 7.82 -> 0.95 (8.24x), `sigmoid` 12.18 -> 7.40 (1.65x), `tanh` 13.09 -> 8.10
(1.62x), `gelu` 28.46 -> 7.31 (3.89x). Interpreter instruction counts per tile: 1.51x, 2.52x, 2.12x,
2.82x, 3.17x and 7.10x fewer. `sqrt` and `rsqrt` were measured and dropped (1.36x and 1.17x in
instructions, with special-value handling costing as much as Precise's). SFPU math programs are
push-bound at the runner's 2.8 cycles per word (39 of 73 kinds have a push/backend cycle ratio above
1, median 1.17, max 2.87, taking the vector unit at one instruction per cycle as a floor); the
matmul is backend-bound (rows AC/AD). (That ratio is a static model, not a measurement; the
[`.ttinsn` section](#ttinsn-push-fusion-precise-gelu-2026-10-10-card-0) measures the push on silicon.)

## P2 K-blocking and R3 norm release baselines (2026-10-10)

Conditions: release silicon, isolated runner (`cargo xtask bench --device all --filter
silicon_bench_tensix_ops::<name>`), both cards, AICLK 1350 MHz, GDDR 16000 MT/s x 8 channels, git
`c49c2ed` (working tree with the lane commits, runs `1791593690` K-block, `1791593692` norm
forward, `1791593699` norm forward+backward), two warmups and seven host-timed samples, median
(p10-p90 in the run files), validation outside the timing: every K-blocked result equals the
unsplit result bit for bit, and `[64,8192]@[8192,64]` also equals an exact oracle; every norm is
checked against an f64 oracle and burn-flex within a derived bound before timing (F32 forward also
bit-exact against the step70 specification model). No speedup is claimed.

K-block matmul (TF32 Src, F32 storage, HiFi4, two tiles; "unsplit" is the planner's own choice),
median us, card 0 / card 1:

| Shape | unsplit | k_block=1 | 4 | 16 | 64 |
|---|--:|--:|--:|--:|--:|
| [64,8192]@[8192,64] | 751 / 732 | 5821 / 5880 | 1797 / 1791 | 843 / 839 | 725 / 726 |
| [37,4097]@[4097,35] | 496 / 492 | 2935 / 2921 | 955 / 954 | 498 / 494 | 527 / 521 |

A one-tile K block costs 7.7-8x the planner's choice (each block re-packs and reloads the FP32
partial); blocks of 16 tiles or more are within about 5% of unsplit, and the planner default is at
or near the best on both shapes.

Norms (epsilon 1, gamma 1, beta 0), median ms, card 0 / card 1:

| Op | dtype | Shape | forward | forward+backward |
|---|---|---|--:|--:|
| LayerNorm | F32 | [37,8193] | 15.64 / 15.50 | 70.8 / 71.0 |
| LayerNorm | BF16 | [37,8193] | 78.5 / 78.0 | 307.5 / 309.3 |
| RmsNorm | F32 | [37,8193] | 8.81 / 8.88 | 53.1 / 53.4 |
| RmsNorm | BF16 | [37,8193] | 52.6 / 52.5 | 186.8 / 186.3 |
| LayerNorm | F32 | [65,70] | 0.464 / 0.465 | 1.85 / 1.81 |
| LayerNorm | BF16 | [65,70] | 1.47 / 1.48 | 4.81 / 4.69 |
| RmsNorm | F32 | [65,70] | 0.318 / 0.327 | 1.50 / 1.46 |
| RmsNorm | BF16 | [65,70] | 1.08 / 1.07 | 3.30 / 3.22 |

The BF16 norms are 3-5x slower than F32 (each Burn op widens and narrows once); the compositions
are unfused by design (norm fusion is deferred). Norm benchmarks record only downloads per run,
because Burn exposes no `dataflow_stats`.

## ADC Z/W plane-copy tranche (2026-10-06)

Release card-0 run `1791324901`, dirty tree based on `2ca901b2d6be`, two
surviving Tensix units, default pipeline/batch/streaming settings. Resident F32
source shape is `[2,3,33,33]`, stored as 198×33, with values `i % 37`. W/Z origin
is `[0,1]`; selected counts are `[1,1]`, `[1,2]` and `[2,2]`. Native repacking
uses the equivalent precomputed logical indices in W-major/Z-major order.
Host timing runs from dispatch through `Session::sync`, excluding source upload,
index construction, output download/validation and free. Each of nine
invocations per case is validated bit-for-bit; two warmups precede seven samples.
No other silicon runner overlapped this run, and simulator/workspace regression
jobs had finished. NC timestamp exports are not used.

| Selected planes / output storage | Native repack median (µs) | ADC median (µs) | ADC / repack |
|---|---:|---:|---:|
| 1×1 / 33×33 | 48.230 | 111.066 | 2.30× |
| 1×2 / 66×33 | 85.429 | 168.504 | 1.97× |
| 2×2 / 132×33 | 164.877 | 282.738 | 1.71× |

The explicit ADC API is **71–130% slower** for these fixtures. No speedup or
automatic Burn routing is claimed. The fixed 64-row unpack traversal and
per-output-tile gathers are measurable costs even for small ragged outputs.

Across nine invocations, ADC `dataflow_stats` `(regions,batches,transfer_packets)`
is `(18,36,0)`, `(18,54,0)` and `(18,90,0)` respectively. Native repack reports
`(0,0,18)` in each case. Standalone transfer packets do not count kernel
source gathers/output scatters; program audits separately establish NoC0 B
reads, logical-word staging, Z/W instruction use and NoC1 NC output writes.

Collector artifacts: `target/silicon/bench/1791324901.{jsonl,md}`, six validated
records. Correctness: card-0 step99 plus subsequent CNN gates 13/13
(`1791324670`), full release SMOKE 212/212 (`1791324245`), and fresh copies with
`TT_PIPELINE=0` / `TT_BATCH=0` (`1791324866` / `1791324883`). MNIST e2e is 8/8
(271.51 s), with the golden unchanged. Other instruction families and performance
optimization remain deferred.

Preliminary run `1791324740` also validates all six records, but overlapped
simulator workspace testing on the host. Its 1.76–2.33× ratios are retained in
the collector artifacts; the final quiet run above owns the scoreboard.

### Explicit L1 movement APIs (step101/102, 2026-10-07)

Validated release card-0 run `1791389713` (3/3 benchmarks), with no simulator
workloads running; rustc 1.98.1, default Session bring-up/power policy, ARC
watchdog 10, no clock override. Two warmups and seven measured samples; each
output/guard region is validated outside the timed interval. Artifact:
`target/silicon/bench/1791389713.{jsonl,md}`. Earlier validated exploratory run
`1791389291` ran alongside simulator regression checks and is superseded here.

Local measurements use one tile and **128 repeated transfers per sample**.
XMOV setup is done once per resident launch, each issue drains C9; the native
B baseline submits 128 COPY_WORDS descriptors (zero broadcasts a resident zero
word with source stride zero). Both include their different host launch and
completion costs, and neither includes GDDR/staging/readback. These are local
execution costs, not a pure mover-bandwidth measurement.

| Local bytes per issue | B copy, µs / 128 | XMOV copy, µs / 128 | XMOV zero, µs / 128 |
|---|---:|---:|---:|
| 16 | 301.210 | 17.863 | 17.753 |
| 128 | 321.878 | 17.793 | 17.723 |
| 4096 | 1034.564 | 40.735 | 36.970 |

B's 4096-byte broadcast zero baseline is 891.167 µs per 128 issues. Local
throughput alone does not imply a beneficial tensor route.

Whole-tensor F32 measurements use two Session units and time allocation,
build/staging/launch through sync; final download/validation/free are excluded.
Native copy is Session::copy. Native zero is the existing metadata-immediate
zero path (the backend's 32-bit zeros implementation), not a host upload or
arithmetic fallback. The explicit APIs initialize destination padding.

| Shape | Native copy µs | XMOV copy µs | Native zero µs | XMOV zero µs |
|---|---:|---:|---:|---:|
| 32×32 | 11.531 | 14.356 | 516.010 | 14.096 |
| 256×256 | 28.353 | 242.250 | 17949.838 | 207.276 |
| 97×99 (ragged) | 16.882 | 117.959 | 3348.486 | 62.135 |

Over all nine dispatches, XMOV recorded 9/18/18 ownership regions and
9/576/144 batches respectively, with **zero transfer-only packets**. Native
copy recorded 9/18/18 transfer packets, and metadata zero 27/1440/225.
Each XMOV output tile is one bounded local-movement job; the larger native copy
amortizes launches across runs. Ragged movement additionally zeros and copies
face-row fragments. The explicit copy is slower end to end in every measured
shape despite the faster local engine. Keep all four APIs opt-in; automatic
Burn routing remains unchanged, including zero routing.

## ADC rectangle-copy instruction tranche (2026-10-06)

Release card-0 scoreboard: run `1791322068`, dirty tree based on `2ca901b2d6be`,
two surviving Tensix units, default streaming/pipeline/batch settings. Input is
a resident 128×128 F32 matrix with values `i % 37`; origins are `[1,16]` for
16×16 and `[15,16]` for the other rectangles. Timed from host dispatch through
`Session::sync`, excluding input upload, output validation/download and free.
Every invocation is validated bit-for-bit. Two warmups precede seven samples;
the table reports medians in microseconds. No concurrent NC timestamp exports
are used.

| Rectangle | Existing native repack | ADC unpack/Dst/pack | ADC / repack |
|---|---:|---:|---:|
| 16×16 | 15.879 | 28.413 | 1.79× |
| 37×48 | 53.249 | 82.733 | 1.55× |
| 65×80 | 130.622 | 161.030 | 1.23× |

The new route is **23–79% slower** in these cases. This tranche establishes
instruction semantics and a production consumer; it does not establish a
speedup. Automatic Burn ADC slice routing was subsequently removed at the
user's request; float slices again use row views and the original native repack
path. The explicit Session ADC API and instruction gates remain. Future optimization should
reduce per-output-tile setup and per-row unpack/wait/advance issue costs.

Across nine invocations, ADC dataflow `(regions, batches, transfer_packets)` is
`(9,9,0)`, `(18,36,0)`, `(18,81,0)` respectively. Existing native repack is
`(0,0,9)`, `(0,0,18)`, `(0,0,18)`: transfer_packets counts standalone transfers,
not kernel gathers/scatters. Output download is outside both the timed region
and these dataflow counters. Builder audits confirm B reads source tiles
without element copies and NC writes each packed output tile.

Collector artifacts: `target/silicon/bench/1791322068.{jsonl,md}` (six records),
with the validated per-test output under `target/silicon/out/`. This final run
includes counter cleanup and starts after the full smoke runner has exited.
Earlier run `1791321354` measured 22–57% overhead before that cleanup. Run
`1791322057` passed validation but overlapped the smoke runner's final gates;
its timing is excluded from the scoreboard.

## Resident matrix chain benchmark (2026-10-06)

Release run `1791317719`, cards 0 and 1, SHA `08b300ea0fb6+dirty`, two Tensix
tiles per card, resident F32 operands, TF32/BF16 Src precision, HiFi4, normal
Session streaming defaults. Compare `(a+b)*b` as one resident chain against two
matrix calls, with constant operands 2 and 3 (every output must equal 15).
Two warmups precede seven host dispatch-through-sync samples; output downloads
and frees are outside timing. All 144 outputs were validated (including warmups).
No other test or benchmark ran concurrently. Medians in microseconds:

| Card | Shape | Src precision | Two calls (µs) | Chain (µs) | Ratio |
|---|---|---|---:|---:|---:|
| 0 | 64×64 | TF32 | 35.465 | 25.568 | 1.39× |
| 0 | 64×64 | BF16 | 36.718 | 25.537 | 1.44× |
| 0 | 65×70 | TF32 | 57.846 | 41.096 | 1.41× |
| 0 | 65×70 | BF16 | 58.148 | 42.148 | 1.38× |
| 1 | 64×64 | TF32 | 36.558 | 24.637 | 1.48× |
| 1 | 64×64 | BF16 | 37.099 | 25.077 | 1.48× |
| 1 | 65×70 | TF32 | 58.419 | 42.409 | 1.38× |
| 1 | 65×70 | BF16 | 58.368 | 41.928 | 1.39× |

The measured cases improve 1.38–1.48×; this does not establish an application
speedup. Across nine invocations, `dataflow_stats` reports 36 versus 18 regions,
72 versus 36 batches for 64×64, and 162 versus 81 batches for 65×70 (separate
calls versus chain), on both cards and at both precisions. Standalone transfer
packets are zero for both paths; kernel gathers/scatters are not counted by that
field. Production builder audits establish two source reads and one final write
per output tile, only final GDDR allocation and no intermediate GDDR round trip.

Artifacts: `target/silicon/bench/1791317719.{jsonl,md}` (all 16 records), with
per-card validated logs under `target/silicon/out/`. Earlier run `1791317688`
validated outputs but its first BENCH record shared libtest's test-name line and
was omitted by collection. The benchmark now ends that line before reporting;
use the complete final run above.

## Native operation baselines, 2026-10-05

Run `1791235277`, card 0, two Tensix tiles, release, SHA
`83729d294e06+dirty`. Resident operands, two warmups, seven host-timed samples;
timing includes dispatch, synchronization and final output download, with output
validation outside timing. These are operation baselines, not comparative speedups.

| Operation | Shape/conditions | Median (us) | p10/p90 (us) |
|---|---|---:|---:|
| Checked I32 division | [37,70] / 3 | 397.496 | 391.495 / 404.820 |
| F32 average pooling | [1,1,9,10], kernel 4×8 | 391.053 | 385.114 / 404.509 |
| F32 Conv2D | x [1,1,9,10], w [2,1,2,2] | 274.258 | 268.246 / 278.776 |
| F32 attention | Q [1,1,3,32], K/V sequence 64 | 186.376 | 185.745 / 191.133 |

Artifacts: `target/silicon/bench/1791235277.{md,jsonl}`; benchmark source
`silicon_bench_tensix_ops.rs`. BF16 and distributed baselines are recorded below.

## BF16 and mesh operation baselines, 2026-10-05

Run `1791239400`, release SHA `83729d294e06+dirty`, resident operands, two
warmups/seven samples. Single card 0 uses one Tensix tile; the mesh uses cards
0+1 with one tile per card. Host timing includes dispatch through final readback;
validation is outside timing. Every mesh case checks positive product counts on
both cards and acknowledged Ethernet bytes. Packed mesh transport remains deferred.

| Storage / cards | Conv2D median us (p10/p90) | Attention median us (p10/p90) |
|---|---:|---:|
| BF16 / 0 | 3140.697 (3105.041 / 3145.897) | 457.967 (449.772 / 462.185) |
| F32 / 0+1 | 2791.860 (2762.157 / 2818.321) | 565.325 (564.574 / 569.132) |
| BF16 / 0+1 | 3303.418 (3296.014 / 3317.463) | 838.079 (829.765 / 842.718) |

Conv2D: x [1,64,2,3], w [64,64,1,1]. Attention: Q [1,1,3,64], K/V [1,1,64,64].
The earlier single-card F32 baselines use smaller shapes and two tiles; these
rows cannot establish a mesh speedup. Artifacts:
`target/silicon/bench/1791239400.{jsonl,md}` (the JSONL retains both condition records).

## Packed BF16 update, 2026-10-05

Run `1791162075`, card 0 p150a, one Tensix, release, SHA
`0d6ba5227fdb+dirty`, 1350 MHz AICLK, 16000 MT/s GDDR, eight channels, HiFi4,
pipeline/profiling off, resident operands, one warmup, nine synchronized host
samples, output validated outside timing:

| GEMM | Earlier packed BF16 (us) | Compact packed BF16 (us) | Current TF32 (us) |
|---|---:|---:|---:|
| 64×784×128 | 661.742 | 141.092 | 97.741 |
| 64×128×10 | 80.840 | 53.499 | 18.083 |

Compact GATHER descriptors replace per-tile read/fill entries; only ragged lanes
are filled. The larger BF16 case improves about 4.7×. Both BF16 cases remain
slower than TF32, so no MNIST speedup is established. Results:
`target/silicon/bench/1791162075.{md,jsonl}`. The separate BF16 accuracy run
achieves 91.82% after one epoch; see the implementation record for conditions.
Ordinary benchmarks now use one card; test both for actual cross-card behavior.

## Streaming ownership rollout

The current architecture paragraph moved to [performance-scoreboard.md](performance-scoreboard.md#current-architecture-streaming-ownership);
everything below is the rollout evidence.

After consolidation, slot reuse waits only for the earlier batch's pack where
gathers and scatters do not meet in L1, the roles skip the retirement barrier after
a region's last batch, credit waits run the full peer check every 64th poll, and
consecutive transfers share a control list. Sweep run `1791067111` against
`1791060004` (streaming, µs): traced 2048² add 2418.7 -> 2260.5 / 343.9 -> 325.1 /
239.3 -> 228.6 on 1/8/32 tiles; fresh 64² add 18.86 -> 17.15 (legacy best 14.80);
fresh 32-tile 256³ matmul 239.6 -> 239.7 (legacy best 181.1), host-bound at ~130 µs
of enqueueing per op. MNIST 1.4 ms/step (unchanged), transformer 8.8 (burn-flex
4.35). See [the ownership status](streaming-dataflow-architecture.md#validation).

Post-consolidation silicon run `1791063683` rechecks the identity benchmark under
the default ownership scheduler: traced read/write payload is 178.29 GB/s each
(356.58 combined) at 32 tiles, and 164.39 GB/s each (328.78 combined) at 120.
These remain whole-operation host-timed useful-payload rates, not isolated DRAM
read/write bandwidth. The removal does not claim an additional speedup.

2026-10-03, silicon run `1791060004`, device 0. Resident B-reader / NC-writer
ownership uses one host B commit per region and one role generation per compatible
batch group. These are **host end-to-end medians**, not concurrent-core timestamper
estimates: three warmups followed by 15 samples, against the best legacy B/NC path.

| Workload | Tiles | Legacy best (µs) | Streaming (µs) | Ratio |
|---|--:|--:|--:|--:|
| Add 2048², traced | 1 | 3271.76 | 2418.66 | 0.739 |
| Add 2048², traced | 8 | 457.59 | 343.87 | 0.751 |
| Add 2048², traced | 32 | 281.61 | 239.33 | 0.850 |
| Add 64², fresh | 1 | 14.80 | 18.86 | 1.275 |
| Matmul 256³, fresh | 32 | 181.09 | 239.63 | 1.323 |

The historical ≥10% mover-improvement gate passed, but the ≤5% regression gate
failed. No universal speedup is claimed. The initial role stream keeps a
retirement barrier between existing arithmetic batches, and fresh packets still
carry per-batch script and credit work. Reducing that overhead is follow-up work.
The sweep covers add 64²/512²/2048² and matmul 256³/512³ on 1/8/32 tiles, fresh
and traced. Existing `Session::host_times`, transport traffic and
`dataflow_stats`/`dataflow_progress` provide submission and ownership diagnostics.
The known concurrent-NC timestamper corruption remains: streaming profiles can
contain repeated or missing events even with role stamps disabled. A silicon
test checks that profile collection preserves fresh/traced output correctness
and reports export failures diagnostically; it does not certify device timings.

```
cargo xtask silicon --release --include-ignored --filter step60_streaming::streaming_performance_sweep
cargo xtask silicon --release --include-ignored --filter step60_streaming::streaming_stress --timeout-secs 300
```

### Overlap thresholds for NC ownership (run 1791079782, 2026-10-04)

Element-wise and reduce ops overlap their runs where the host's cost for the
extra lists is paid back. The old constants were measured on the B-only pipeline.
Host end to end, one op, serialized against overlapped (< 1 wins), card 0, release:

| Add, tiles a unit | 8 tiles, fresh (forced) | 8 tiles, traced | 32 tiles, fresh (forced) | 32 tiles, traced |
|---|--:|--:|--:|--:|
| 8 (256² on 8, 512² on 32) | 0.99 | 1.00 | 0.99 | 1.02 |
| 32 (512² on 8, 1024² on 32) | 1.20 | 0.90 | 1.39 | 0.95 |
| 128 (1024² on 8, 2048² on 32) | 1.10 | 0.77 | 1.37 | 0.92 |
| 512 (2048² on 8, 4096² on 32) | 1.07 | 0.69 | 1.44 | 0.87 |
| 1152 (3072² on 8, 6144² on 32) | 1.03 | 0.66 | 1.38 | 0.86 |
| 1568 (3584² on 8) | 0.97 | 0.67 | | |
| 2048 (4096² on 8) | 0.87 | 0.67 | | |

(Runs 1791079466 and 1791079480, forced and under the old constants; below 12
tiles a run, nothing overlaps either way.)

Fresh overlap lost on many tiles until a unit holds about 160 tiles for each
unit beyond the first; a replay pays no host time for its runs and gained from
about 32 tiles a unit. `tensor::Overlap` encodes both (`Fresh`: 48 + 180
(units - 1) tiles a unit; `Captured`: 32), replacing the old
`PIPELINE_SHARE * units²` and the reduction's 4x share. With them no sweep cell
is over 3% slower than serial; fresh 8-tile 2048² add 1.07 -> 1.00, traced
8-tile 512²/1024² adds 1.00 -> 0.90/0.77, traced 32-tile 1024²/2048² 1.00 ->
0.95/0.93, one-tile reductions of 64-256² 1.00 -> 0.91. Per-cell noise across
three runs is up to about 0.05, rarely 0.15. `SWEEP_SHARE_PERCENT` (0 forces
overlap above `MIN_PIPELINED_RUN`) scales the shares in both sweeps.

Host enqueue of a fresh 32-tile 256³ matmul, per op (`host_time_per_op`):
143.9 µs, of which segments 34.7, placement 22.2, reservation 16.5, list checks
12.6 (new `HostStage::Check`), list writes 38.8, idle checks 3.5.

### GDDR and Ethernet remeasurement

2026-10-03, device 0, release, AICLK 1350 MHz, GDDR 16000 MT/s.
All benchmark invocations passed. Raw GDDR/Ethernet run `1791060908`, isolated
NC/NoC #1 writes run `1791061578`, streaming runs `1791061555` and `1791061613`.
Each throughput is a nine-sample median; the streaming benchmark uses three
warmups per mode and phase and checks the identity output bit for bit.

**Streaming workload:** an 8192² FP32 identity operation (`MUL_SCALAR 1.0`),
256 MiB useful input and 256 MiB useful output, through B reads on NoC #0,
resident T0/T1/T2 computation, and NC writes on NoC #1. Host timing includes
submission, unpack/compute/pack, credits and synchronization, but excludes
payload upload/download, trace capture and output validation. Read and write
payload rates are the same bytes divided by the same whole-operation time:
they are not independently timed physical DRAM bandwidth. Headers, padding and
command traffic are not counted as useful payload. Concurrent NC device
timestamps are not used.

Results from the repeat run `1791061613`, GB/s:

| Tiles | Streaming fresh read / write (each) | Streaming traced read / write (each) | Streaming traced combined | Best legacy traced combined |
|--:|--:|--:|--:|--:|
| 1 | 9.03 | 10.12 | 20.24 | 15.54 |
| 8 | 53.30 | 80.00 | 160.00 | 111.60 |
| 32 | 62.34 | 177.49 | 354.98 | 215.76 |
| 120 | 72.88 | 163.86 | 327.71 | 244.09 |

Traced streaming is 1.30×/1.43×/1.65×/1.34× the best legacy B/NC throughput,
respectively. 32 tiles outperform 120 for this workload in both runs (354.97
versus 325.86 GB/s in the first run). Fresh streaming still loses to the best
legacy path: combined throughput at 120 tiles is 145.75 versus 186.31 GB/s,
with latency 3.68 versus 2.88 ms. Consolidating the architecture accepts this
regression; it does not overturn the failed historical performance gate.

**Raw transfer baselines, not the streaming executor:**

| Measurement | GB/s | Timing |
|---|--:|---|
| B read, one tile, all channels, 64 KiB entries | 81.36 | device |
| NC write, one tile, NoC #1, all channels, 64 KiB entries | 74.94 | device |
| B read, 120 tiles | 468.59 | device; host end-to-end 310.56 |
| B write on NoC #1, 120 tiles | 389.36 | device; host end-to-end 314.47 |
| B mixed read/write, writes on NoC #1, 120 tiles | 403.15 combined | device; host end-to-end 320.84 |
| Ethernet, one link, one way, 32 × 128 KiB | 19.92 | host; device 20.23 |
| Ethernet, two links, one way | 27.03 combined | host |
| Ethernet, two links, both ways | 33.08 combined across both directions | host |
| Ethernet staged wire slope, 64 → 128 KiB | 49.20 | E1 device |

The isolated NC run has no concurrent B/role stamps. Card-wide raw measurements
use B movers, including the NoC #1 write row: they do not measure 120 NC writers.
Ethernet's E1 path is unchanged by streaming ownership. Its wire is still near
50 GB/s per link, but store-and-forward staging, acknowledgement and host posting
keep actual two-link one-way throughput at only 27% of the 100 GB/s ceiling.

```
cargo xtask bench --filter silicon_bench_memory --filter silicon_bench_eth --keep-going
cargo xtask bench --filter step60_streaming::streaming_gddr_throughput
BENCH_MOVER=nc BENCH_WRITE_NOC=1 cargo xtask bench --filter silicon_bench_memory::mover_write_sweep
```

## GDDR6 through the data mover

| One tile, entry size | Read, 1 ch | Read, all ch | Write, all ch |
|--:|--:|--:|--:|
| 4 KiB | 16.3 GB/s | 16.3 | 14.6 |
| 16 KiB | 62.0 (97% ch) | 63.5 | 57.2 |
| 64 KiB | 62.0 | 81.4 (94% link) | 74.1 |
| 128 KiB | 62.0 | 80.7 | 68.0 |

- **Below 16 KiB the rate is set by the cost per entry, about 339 cycles** (317 at
  the baseline; see the change log). A `WAIT` entry alone costs 136 cycles.
- **One DRAM port now carries a whole channel of writes** (62.9 GB/s at 64 KiB).
  Before static VC 1 one port stopped at about 28.5 GB/s and 128 KiB entries
  fell to 27.5.
- Run 1790971715 (reads) and 1790970443 (writes).

| Tiles at once | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 120 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Reads, card GB/s | 85 | 164 | 296 | 370 | 397 | 404 | 404 | **429** |
| Writes on NoC #0, card GB/s | 76 | 78 | 79 | 83 | 102 | 136 | 150 | 161 |
| Writes on NoC #1, card GB/s | 76 | | 251 | | 293 | | 273 | 266 |
| Reads + writes (NoC #1), card GB/s | 97 | | 322 | | 341 | | 346 | 343 |
| All tiles on one channel, GB/s | 63 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| *Before (reads, run 1790950685)* | *85* | *168* | *318* | *244* | *170* | *161* | *146* | *127* |

Runs 1790970443 and 1790971715.

- **The reads no longer collapse past 4 tiles.** Two changes landed together, and
  they haven't been separated:
  - every request now goes out on static VC 1;
  - port 1 of each channel is now NoC #1's, so NoC #0 traffic that asked for port 1
    goes to CMFW's endpoint instead.
- **Reads belong on NoC #0.** With every tile reading on NoC #1, the card stayed
  at one link's rate: 4 tiles 86 GB/s, 120 tiles 58 (run 1790959226).
  - NoC #1's read data climbs the DRAM column, then runs left along the readers'
    shared row.
- **Writes scale on NoC #1 and not on NoC #0.**
- **Each GDDR endpoint belongs to one NoC** (`tt_isa::dram::DramChannel::owns`):
  - NoC #1 gets port 1; NoC #0 gets ports 0 and 2, including CMFW's.
  - Both NoCs on one endpoint is SYS-1419, which hung card 0 (`ttsim-divergence.md`
    row 73).

### What holds card reads at ~430 GB/s: unfair service, not distance

From `gddr_aggregate_affinity` (runs 1790975421 onward), 120 tiles reading,
each tile's share fixed:

| Placement | Card GB/s |
|---|--:|
| Cycle: every tile rotates over all 8 channels (today) | **429** |
| Column: its half's 4 channels, so no data wraps the torus | 417 |
| Nearest: one channel whose endpoint is at or just above the tile, 15 tiles per channel | 315 |
| Nearest, alternating NoC #0's two endpoints | 216 |

- **Distance doesn't explain the gap.** Nearest scored the same 315 GB/s with two
  different row assignments.
- **The finish times do.** Every tile starts within 27 µs of the others, but the
  last finishes up to 966 µs after the first, in a 1102 µs run. The NoC serves
  tiles unevenly, so the card total is set by the slowest tiles. Session splits
  ops evenly across tiles, so its ops wait on the slowest tile the same way.
- **A lower in-flight cap evens out the service:**

  | Reads, tiles | 1 | 4 | 16 | 120 |
  |---|--:|--:|--:|--:|
  | Default cap (`MAX_IN_FLIGHT` 128) | 84.7 | 294 | 397 | 420 |
  | Cap 32 | | | | 452 |
  | Cap 16 | | | | 460 |
  | **Cap 8** | 84.6 | **323** | **472** | **471** (92%) |
  | Cap 4 | 72.4 | 254 | 471 | 464 |

- Under cap 8, write mixes stay within noise of the default, except one tile mixing
  reads and writes, about 5% slower.
- **The default since 2026-10-02:** `dm::TILE_IN_FLIGHT_CAP`, set by
  `DataMover::start`. E1 keeps `MAX_IN_FLIGHT`.

**Cap 8 against the default, by entry size** (reads, card-wide GB/s; `AGG_LEN`,
`AGG_CAP`):

| Entry | 1 tile | 16 tiles | 120 tiles |
|--:|--:|--:|--:|
| 4 KiB | 16.3 → 15.7 | 255 → 245 | 452 → **480** |
| 16 KiB | 64.9 → 62.1 | 420 → **473** | 464 → **496** (97%) |
| 64 KiB | 84.7 → 84.7 | 396 → **471** | 425 → **467** |
| 128 KiB | 84.5 → 84.3 | 370 → **419** | 398 → **437** |

- **Many tiles: cap 8 wins at every size.** 16 KiB entries, one NoC request
  each, come within 3% of the card.
- **One tile: cap 8 loses 3–4% at 4 and 16 KiB.** Eight requests in flight no
  longer quite cover a small read's latency. From 64 KiB up there's no
  difference.
- **Writes: within noise at every size and tile count.**

### Instruction caches: about 4 KiB on every baby core

Measured by `probe_icache` on card 0 (2026-10-03); the Blackhole size is
documented nowhere. The probe runs the last N bytes of two 8 KiB blocks:
straight-line `nop`s, and a chain of jumps 32 bytes apart.

| Code size | Straight-line, cycles/byte | Jump chain, cycles/jump |
|--:|--:|--:|
| 256 B – 3.5 KiB | 0.25 (one per instruction) | 5.1 |
| 4 KiB | 0.25 | 5.4 |
| 5 KiB | 0.29 | 8.6 |
| 6–8 KiB | 0.31 | 10.6 |

- **All five cores measure the same,** B, NC and T0–T2 alike. T0–T2 were run
  with 6 KiB blocks to fit their 16 KiB slots. Wormhole's were 2 / 2 / ½ / 2 / ½
  KiB for B / T0 / T1 / T2 / NC.
- **A miss costs ~5.5 cycles per 32 bytes,** and straight-line code mostly hides
  it.
- **Why placement matters:**
  - The plain-entry hot path is ~2.5 KiB and fits.
  - A record's tiles also run `run_record` (~4.4 KiB), so their working set
    overflows the cache, and where the code sits changes how many lines
    collide.
- **A taken jump costs ~5 cycles even when cached.**

**Update 2026-11-14: the geometry, measured** (`probe_icache::instruction_cache_geometry_by_aliasing`,
`tt-firmware/src/icache_alias.rs`, card 0, run `1794619199`; B and NC identical). The probe calls single `ret`
instructions at chosen addresses, so each call touches exactly one line:

- **2-way set-associative, 16-byte lines, 128 sets: the set stride is 2 KiB.** In cycles per call:

  | addresses `k` apart | n=1 | 2 | 3 | 4 | 5 | 8 |
  |---|--:|--:|--:|--:|--:|--:|
  | 256 B | 9.3 | 19.1 | 17.1 | 16.0 | 15.4 | 14.5 |
  | 1 KiB | 9.3 | 19.1 | 17.1 | 16.0 | 19.6 | 22.2 |
  | 2 KiB | 9.3 | 19.1 | 22.9 | 22.3 | 23.0 | 22.3 |
  | 4 KiB | 9.3 | 19.1 | 23.0 | 22.3 | 23.0 | 22.3 |

  Two addresses 4 KiB apart share a set and both hit. A third address in the same set makes every one of them
  miss, which is LRU behaviour: at 1 KiB apart, 5 addresses put 3 lines in one set and miss partly (19.6).
- **A miss costs ~6.9 cycles a line.** Calls one every `step` bytes, descending, over 8 KiB:

  | step | 4 | 8 | 16 | 32 | 64 |
  |---|--:|--:|--:|--:|--:|
  | extra cycles a call | 1.7 | 3.4 | 6.9 | 6.7 | 6.4 |

  The cost stops rising at a 16-byte step, which is the line.
- **A sequential prefetcher.** Calls one every `step` bytes, ascending:

  | step | 4 | 8 | 16 | 32 | 64 |
  |---|--:|--:|--:|--:|--:|
  | extra cycles a call | 0 | 0.4 | 3.1 | 4.1 | 6.6 |

  Straight-line code hides its misses, as the straight-line column above showed. Jumps forward of 64 bytes or more
  don't.
- Calling the same target each time costs 9.3 cycles a call. A target that changes from call to call costs 14.5-19,
  with no miss at all.
- **What this means for placement:** code fits when **no set holds more than two hot lines**, not when it fits in some
  4 KiB window. A third hot line anywhere in the image, landing in an already-full set, makes all three lines of
  that set miss every time round. Moving cold code moves hot functions into and out of such collisions, which is how
  `run_record`'s size can move a product it never runs (silicon-operating-notes, "RISCV B's code placement").

### RISCV NC's mover costs what B's does

NC runs the same mover image (`dm_nc`). One tile, per entry, `BENCH_MOVER=nc`:

| Entry | B | NC |
|---|--:|--:|
| 4 KiB read | 351.6 cycles | 351.6 |
| 16 KiB read | 363.5 | 363.6 |
| 4 KiB write | 397.4 | 397.3 |
| `WAIT` (256 in a list) | 136.2 | 136.2 |

- **No sign of a smaller NC instruction cache on Blackhole.** On Wormhole NC's
  was a quarter of B's (`riscv-guide-review.md`), but here NC is as fast as B
  at every size.
- **NC can take any share of the moves.**
- **The 4 KiB read is up from 339 cycles** (the cap-8 default; see above).

### What a second mover buys: reads on B, writes on NC

`copy_pipeline` copies GDDR → L1 → GDDR in 64 KiB blocks, double-buffered,
writes on NoC #1, three ways:

- B alone, sequential.
- B alone, pipelined: block k+1's reads go out with block k's writes.
- Split: B reads, NC writes, synchronised by `SIGNAL` / `WAIT_PEER`.

Copy rate in GB/s (each byte read and written once):

| Entries | Scheme | 1 tile | 4 | 16 | 120 |
|---|---|--:|--:|--:|--:|
| 4 KiB | B pipelined | 5.7 | 22.6 | 90 | 171 |
| 4 KiB | **Split** | **9.1** | **36.0** | **143** | 173 |
| 16 KiB | B pipelined | 19.8 | 78.7 | 152 | 164 |
| 16 KiB | **Split** | **26.4** | **84.5** | 156 | 165 |
| 64 KiB | B pipelined | 28.8 | 85.5 | 161 | 164 |
| 64 KiB | Split | 29.7 | 89.9 | 157 | 164 |

- **The split pays where per-entry cost is the limit:** small entries, or few
  tiles busy. 4 KiB copies run 1.6× faster on one to 16 tiles, because each core
  issues half the entries.
- **Large entries:** B alone already overlaps reads and writes by
  software-pipelining, so the second core adds 3–5%.
- **At 120 tiles every scheme meets the card's copy ceiling,** about 165–173
  GB/s each way.
- **Ops that compute:** the further gain is that B blocks on a `KERNEL` entry
  while the roles run, and NC can keep moving meanwhile. Not yet measured: it
  needs the split in `Session`.

### Why card-wide writes stop at about 160 (NoC #0) and 270 (NoC #1) GB/s

**One channel absorbs a full channel of writes from 120 tiles, on either NoC:**
63.9 GB/s, 99.9% (`gddr_aggregate_nocs`, `Mix::OneChannelWrite`). So neither the
GDDR nor one channel's path is the limit. It appears only when all eight channels
are written at once, which points to links the channels share. Inferred from
dimension-order routing (`NoC/RoutingPaths.md`):

- **NoC #0 (X then Y, east then down):**
  - Write data runs east along the writer's row to a DRAM column (raw X 0 or 9),
    then down that column to the endpoint.
  - Channels 0–3 share column 0's downward links and 4–7 share column 9's: about
    2 × 86 GB/s.
  - Four writers in one row also share that row's link: 79 GB/s.
- **NoC #1 (Y then X, up then left):**
  - Write data climbs the writer's own column, then runs left along the endpoint's
    row.
  - NoC #1 owns port 1 only, and port 1 of channel k and channel k+4 sit in the same
    raw row, so eight channels arrive over four rows.
- **Reads are the mirror image:**
  - Their data leaves each DRAM column along its endpoint rows, then fans out down
    the readers' columns.
  - That is why reads scale and writes don't.

| Card writes (64 KiB, cap 8), tiles | 1 | 4 | 16 | 64 | 120 |
|---|--:|--:|--:|--:|--:|
| NoC #0 | 76 | 79 | 102 | 149 | 161 |
| NoC #1 | 77 | 257 | 296 | 273 | 268 |
| Alternating per entry (`write_noc::ALTERNATE`) | 85 | 146 | 182 | 250 | 263 |

**Port option C: NoC #1 on port 0 for channels 4–7 (`DramChannel::noc1_port`).**
Under tt-metal's assignment (port 1 on every channel) eight channels' NoC #1
writes arrived over four rows. Port 0 of channels 4–7 sits in four other rows and
is never CMFW's endpoint, so now each channel gets its own row:

| Card writes on NoC #1 (64 KiB, cap 8), tiles | 4 | 16 | 64 | 120 |
|---|--:|--:|--:|--:|
| Port 1 everywhere (tt-metal) | 257 | 296 | 273 | 268 |
| **Option C** | **299** | **421** | **382** | **378** |
| Reads on NoC #0 + writes on NoC #1, option C | 312 | 427 | 384 | 396 |

- **Card reads are unchanged:** 469 GB/s at 120 tiles.
- **Every endpoint is still owned by one NoC,** and CMFW's endpoint never sees
  NoC #1. The host reads and writes GDDR through CMFW's endpoint.
- **Stress:** 60 s, then a 10-minute soak (1440 rounds, 127 GiB), on 120 tiles clean.

**Alternating is not additive.** One core issues every request in order, so when
NoC #0's path backs up B stalls on its initiator and stops feeding NoC #1 too. An
independent NoC #1 issuer, NC, would not stall that way. The mode stays available,
but it is not the default.

## Core path: B → T0/T1/T2

The following tables are the pre-streaming baseline. Use the ownership rollout
above and the [scoreboard](performance-scoreboard.md#scoreboard) for current end-to-end measurements.

| Hop (empty kernel, `null_kernel`) | Cycles |
|---|--:|
| host writes the list → B begins it | ~4250 (3.1 µs, mostly PCIe) |
| B list begin → `KERNEL` entry → kick | 44 + 129 |
| kick → each role wakes | 2–9 |
| **role wakes → starts pushing** (T0/T1/T2) | **171 / 183 / 183** |
| start → last word pushed (empty program) | 75–82 |
| last push → retired → acknowledged | 9–10, then 24–26 |
| last ack → B sees all three → list end | 43 + 41 |

- **Pushing** costs 2.91 cycles per word on every role, after the fixed start. The
  backend retires within 10 cycles of the last push, so the roles are push-bound.
- **The host round trip is 4.25 µs,** of which the device is 0.42.

| Op, one tile (µs) | Host | Device | Gather | Kernel | Scatter | Roles busy |
|---|--:|--:|--:|--:|--:|--:|
| matmul 32×256×32 HiFi4 | 108.6 | 14.4 | 10.3 | 2.3 | 1.2 | 14% |
| matmul 128³ HiFi4 | 144.0 | 45.8 | 19.6 | 15.7 | 9.7 | 34% |
| matmul 512³ HiFi4 | 3304 | 2166 | 1060 | 944 | 153 | 43% |
| add, 64 tiles, SFPU | 251.4 | 135.8 | 76.0 | 20.9 | 38.3 | 15% |
| exp, 64 tiles, SFPU | 684.3 | 576.4 | 38.0 | 499.4 | 38.3 | 87% |

- **Roles busy** = the busiest role's program time / device time. Gather, kernel and
  scatter never overlap.
- **Queueing hides nothing:** 16 queued matmuls still cost 114 µs of host time each.

## Ethernet and 800G

Both links are up: X 3 ↔ X 3 and X 13 ↔ X 13.

| One link, 128 KiB transfer | Device | Of 50 GB/s |
|---|--:|--:|
| Staged → landed | 37.9 GB/s | 76% |
| Tensix → Tensix | 18.6 GB/s | 37% |
| Each further byte, staged (slope, 16–128 KiB) | 48–51 GB/s | ~97% |
| Each further byte, Tensix → Tensix | 23 GB/s | 46% |

- **Fixed cost per transfer:** 0.75 µs staged (the record and ack round trip), and
  1.37 µs Tensix → Tensix.
- **E1 is store-and-forward:** NoC read in (1.76 µs for 128 KiB), then the link, then
  the landing wait, then NoC write out (1.88 µs). Nothing overlaps.

| Streams of 32 × 128 KiB | Total (host-timed) | Of ceiling |
|---|--:|--:|
| 1 link, 1 way | 20.0 GB/s | 40% of 50 |
| 1 link, both ways | 27.7 GB/s | 28% of 100 |
| **2 links, 1 way (800G)** | **25.8 GB/s** | **26% of 100** |
| 2 links, both ways | 32.1 GB/s | 16% of 200 |

A send takes 3.46 µs on the device, but each send in a stream takes 6.47 µs. The
difference is the host polling for the ack and posting the next send over PCIe.

## Reader / writer specialisation (2026-10-03)

B only reads GDDR and NC only writes it (`dm::Mover::permits`); each image is the
shared `mover.rs` compiled with its direction's half. Standalone transfers
(uploads, copies, block copies, row gathers and writes, padding fills) became
kernel-less reader/writer packets on a transfer credit channel, so B no longer
writes at all. `SIGNAL` / `WAIT_PEER`, `dm::Peer` and B's NoC #1 write path are
gone: the "B writes on NoC #1" rows and the split-copy experiment above are
history, measured on retired paths.

Image sizes (`.text` + `.rodata` + `.bss`; B's limit 24,576 B):

| Step | B | NC |
|---|--:|--:|
| Before | 24,240 (336 free) | ~22,900 |
| SIGNAL / WAIT_PEER removed | 23,288 | 22,508 |
| B's NoC #1 write path removed | 22,108 | 22,508 |
| B never writes | 20,856 (3,720 free) | 23,096 |
| NC never reads, launches, barriers, tilizes or moves PCIe | 20,856 | 14,840 |

Silicon, card 0, release, against the same tree with B writing (the standalone
transfers as B-only lists; end to end from the host, medians):

- **Compute is untouched.** The streaming sweep (1 / 8 / 32 tiles) is within 3%
  of the last run everywhere it measures the same thing; 64² add fresh 17.4 µs
  on one tile (17.2 before).
- **Models:** MNIST 1.3 ms/step on one tile, 0.9 on four (burn-flex 0.5), 91.96%
  as the golden; transformer 8.72 ms/step (burn-flex 4.34), from 8.8.
- **Large uploads got faster:** 1024² and 8192×1024 host-tilized on one tile
  0.74 -> 0.50 ms and 4.97 -> 3.41 ms (-31%), presumably because B reads the next batch in
  while NC writes the last (not isolated). 512×1024×1024 streamed on 8 tiles 1118 -> 1105 µs.
- **Small uploads on many tiles got slower, 5-8%:** 64×784 on 8 tiles 53.5 -> 57.6 µs,
  on 32 tiles 155 -> 165; 1024² on 8 tiles 464 -> 490; 8192×1024 on 8 / 32 tiles
  2731 -> 2901 / 2769 -> 2945; the streamed 64×784×128 step on 8 tiles 74.9 ->
  74.4 queued, 96.7 -> 98.0 synced (the step is unchanged within noise).
  A one-tile 64×10 upload 7.0 -> 9.0 µs (+2 µs): the handoff, B starting NC and
  waiting for its acknowledged write. What costs the many-tile uploads is the
  packet's extra entries written over uncached PCIe (~6.7 ns a byte): a packet
  carries a header and credits, 9 entries against 6; credits that cannot block
  (the first `depth` reserves, the last pop) are left out, which took the 32-tile
  upload from +16% to +6%. The remaining entries are the protocol's.
- Gates: full silicon suite 296/296 on card 0, `step60_streaming`, `step56`,
  `step62`, `step24` on card 1; `stress_noc_ownership` 137 s, `streaming_stress`
  242 s, `stress_pipeline` 122 s clean.

## Scoreboard cell history, moved 2026-11-09

Text cut from [performance-scoreboard.md](performance-scoreboard.md) cells when they were compacted to their current
values, kept here verbatim because these run IDs or figures appeared nowhere else in this log. Everything else cut
from those cells is already in the dated sections above.

### Matmul rate at prefill shapes (Scoreboard)

- **Card 1, F4b.2, the block and the pull measured, the default** (2026-10-29, ABBA `1793299689`-`1793302179`, nothing set `1793304348`): through Burn with an FP32 `B`, `[2048,2048]@[2048,16384]` 19.19 -> **29.04-29.17 TFLOPS**, `[1024,2048]@[2048,8192]` 14.44 -> **18.57**, `[2048,8192]@[8192,2048]` 10.80 -> **14.16**, bit for bit.
- **Card 1, F4b.1, D5 decided** (2026-10-29, `pair_cost` through the session, `1793243755`-`1793244204`): `A` pulled from four holders a group (`TT_OPERAND_REUSE=pull:4`, opt-in) with an FP32 `B`: `[2048,2048]@[2048,16384]` 20.2 -> **28.38 TFLOPS**, `[1024,2048]@[2048,8192]` 15.9 -> **22.80**, `[2048,8192]@[8192,2048]` 18.7 -> **24.83**, bit for bit; through Burn at H1 25.2-26.0 (`1793236786`, `1793242396`).

### ViT-Tiny forward, traced replay (Model ladder)

- The row as it stood: | ViT-Tiny forward, 224x224 (card 1), every tile (`TT_TILES=all`), traced replay | 111.9 ms | 11.6 ms; on card 0 (2026-10-25) **8.32 ms** with fused `.ttinsn` push, 8.97 without (`1792963996`, `1792963983`, burn-flex 105.5); (`1792036850`; 12.6 before `replay-fixed-cost.md`, `1792026627`; `work:64:4` 61.9, `1792026634`; one tile does not capture) | 0.10x | at or below burn-flex: **met** (one tile: "Trace segmentation") | 6 |

### SmolLM2-135M decode step, traced replay (Model ladder)

- and block views (RoPE and SiLU without repacks or copies) 22.46 / 22.95 / 23.63 (`1792174412`, burn-flex 29.52 / 30.95 at 128 / 256), and on `Tt` with the decode fusers (sigmoid, `silu(gate) * up`, RMSNorm's statistic) 20.20 / 20.66 / 21.34 (`1792186583`, burn-flex 26.94 / 30.74 / 31.61), and the statistic over a decode row's row groups 19.94 / 20.42 / 21.11 (`1792189939`, burn-flex 27.96 / 29.87 / 32.60)

### ResNet-18 forward, traced replay (Model ladder)

- The row as it stood: | ResNet-18 forward, 224x224 (card 1), every tile (`TT_TILES=all`), traced replay | 164.1 ms | 17.2 ms; on card 0 (2026-10-25) **13.74 ms** with fused `.ttinsn` push, 13.88 without (`1792963996`, `1792963983`, burn-flex 155.3); (`1792036818`; 17.6, `1792000003`; untraced, same settings, 205.7 ms) | 0.10x | at or below burn-flex: **met** (one tile does not capture: program cache, item "Trace segmentation") | 6 |

### SmolLM2-135M generation (Model ladder)

- **1,795 ms** (step 27.31; 32-token prompt **1,688**, step 26.13; `1792078489`, after the GQA fold and step lengths; was 2,110 and 2,077, `1792076190`)

### SmolLM2-1.7B-Instruct decode step (Model ladder; labelled F32, weights stored BF16)

- 10.06 / 11.21 ms (99 tokens/s) with the weights laid by column, one copy (roadmap 2b Phase C1, 2026-11-04, card 1, `1793808030`; 10.06 / 11.21 again, `1793808246`; `1ff07dc` 11.00 / 12.18 and the layout off 11.05 / 12.25 in the same session, `1793807556`-`1793808695`; [log](performance-log.md#weights-laid-by-column-one-copy-a-17b-decode-step-1100---1006-ms-the-default-2026-11-04-cards-0-and-1));
- with **BFP4 weights 10.31 / 10.86 / 11.46** (97-87 tokens/s, `1793175898`), BFP8 10.53 / 11.02 / 11.70 (`1793175245`), BFP2 10.31 / 10.81 / 11.38 (`1793176550`)
- **11.18 / 12.58 ms** at 32 / 256 tokens with RMSNorm's scale inside the norm's op (card 0, `1793114653`; 11.31 / 12.63 with `TT_RMS_NORM_SCALED=0` in the same session, `1793114447`; a residual sum and its norm as one op, opt-in, 11.26 / 12.73: slower, `1793122494`;
- 11.59 / 12.17 / 12.95 ms with the barriers no data needs pruned from the capture (card 0, `1793039248`, tokens checked; 11.76 / 12.23 / 12.95 before, `1793035290`; burn-flex 333.0 / 322.6 / 338.5;
- 20.95 / 21.41 / 22.18 ms (47.7-45.1 tokens/s; `1792444936`, the token on the card, RoPE as one op and three copies gone, burn-flex 296.5 / 307.7 / 326.4 in that run;

### SmolLM2-1.7B-Instruct prefill at long context (Model ladder)

- **0.284 / 5.98 s** at 512 (3,524 / 1,336 tokens/s; card 0 on the merged tree, `1793060076`, [log](performance-log.md#the-decode-and-prefill-streams-merged-2026-10-27-card-0); card 1 the same, BF16 weights, `1793039593`; 0.347 / 6.39 s before on card 1, `1793035166`)
- 0.375 / 6.62 s at 512 (2,670 / 1,208 tokens/s; F32 weights, card 0, `1792992817`)

### Qwen3.5-4B decode step (Model ladder)

- 62.88 / 63.24 ms with the weights laid by column (2026-11-04, card 1, `1793813571`, `1793814381`; 64.21 / 64.59 off, `1793812735`, `1793815192`;
- 64.2 / 64.6 ms (2026-10-30, `1793346925`; on the merged F4a/F5 tree 64.28 / 64.65, `1793409872`

### Analysis cells cut from the same rows

The goal and analysis cells below were cut to their current pointer; their prose is kept here verbatim.

#### ResNet-18 forward, untraced (Scoreboard)

- chunk-free convolution and pooling landed (roadmap Track 2 item 2): the host submits a forward in ~15 ms, the rest is the card. On one tile conv1 alone is ~366 ms (49 taps of a 3-channel table, ~1.2M 64-byte reads) and the image's relayout ~95 ms; the default tile choice (roadmap, "Per-workload tile choice") is what is left

#### SmolLM2-135M decode step, untraced (Scoreboard)

- attention 36 ms of server time (was 73): 10 jobs a call, was 64 (`attention-jobs.md`, done; a single query keeps the stacked path). One tile waits on its m = 1 matmuls (1.28 ms each)

#### Accurate matmul (Scoreboard)

- the element-wise slicing and NaN/infinity classification are 64% to 86% of it (127 device jobs a matmul): fuse the slicing into one SFPU kind a slice, cheapen the classification, one matmul for the pairs; see roadmap, "Fused slicing for `MatmulMode::Accurate`"

#### Exact matmul (Scoreboard)

- cut the host-side table cost: a k-loop of broadcast multiply-adds (m + n addresses a step) instead of two `k x outputs` gathers; see roadmap Track 1

#### Matmul rate at prefill shapes (Scoreboard), Of ceiling and Goal

- ~3-11% of ~166 (derived, HiFi4 on 120 tiles); GDDR reads at 130-340 GB/s blocked
- the gathers. Packed weights take whole tiles too since H7 (2026-10-28, card 1, `1793167801`): pair cost at HiFi4 BFP8/4/2 `[1024,2048]@[2048,8192]` 14.9 -> **22.4 TFLOPS** (BF16 22.5), `[1024,8192]@[8192,2048]` 11.7 -> **26.6-29.1** (BF16 22.1), bit for bit ([log](performance-log.md#one-matmul-for-every-format-pair-and-bfp-weights-through-the-model-2026-10-28-cards-0-and-1)). With each tile whole in its `Src` (P4, 2026-10-26, card 1) the kernel runs a K-tile pair in ~0.14-0.23 us (was ~0.4-0.6) and a blocked product is bound by what it reads (`[1024,2048]@[2048,8192]` 14.71 -> 14.88, `[1024,8192]@[8192,2048]` 9.49 -> 9.31 TFLOPS through Burn, `1793035145` -> `1793039140`; [log](performance-log.md#a-k-tile-pairs-order-each-tile-whole-in-its-src-2026-10-26-card-1)); next, each operand out of GDDR once (Step 2)

#### SmolLM2-1.7B-Instruct decode step (Model ladder), Target and Roadmap item

- at or below burn-flex: **met**; next, GDDR's bound (~14.6 ms at 469 GB/s; now 123-138 GB/s). Planned L1 residency, **on by default** since 2026-10-21 (2h: rows held by 2 readers, never-read writes dropped, the region sized under the products' cliff; `TT_RESIDENCY=0` turns it off): 21.00 / 22.25 -> **20.07 / 21.28 ms** at 32 / 256 tokens on card 0 (`1792556241`, `1792554892`); Phase 3, the products' outputs in their readers' L1: **19.50 / 20.71 ms** (`1792595329`, off 21.02 / 22.21 in the same session, `1792593062`); with busy prefetch, once NC stopped draining B's prefetch ID, **on by default** at a prefetch cap of 2: **18.39 / 19.90 ms** (`1792615740`; 19.51 / 20.76 with `TT_BUSY_PREFETCH=0`, `1792615881`); Phase 4 re-scoped and the reader sections read ahead (`dm::TXN_FETCH`): 18.32-18.44 / 19.78-19.83 ms, unchanged at the default (`1792619550`, `1792619858`): the small ops 5.00 -> 4.47 ms and the products 12.92 -> 13.46 (profile `1792620146`), the weight stream taking what they gave up; 19.27 / 20.48 with `TT_BUSY_PREFETCH=0` (`1792620919`); the stream's rate (2026-10-22, card 0, decode-to-bandwidth Phase 8): the prefetch `WAIT` drained at B's read cap 18.28 / 19.84 (`1792631901`), then a weight stream's reads at 2 in flight (`record::GATHER_STREAM`, `dm::STREAM_CAP`), which serves the product's units evenly: **17.27 / 18.71 ms** (`1792637346`; the 135M unchanged), the step's weights at 416 GB/s over its spans (389 before, profiles `1792629809`, `1792638075`); then `down` prefetched (each of 40 idle units reading a streamed column's first two chunks ahead, `Session::set_stream_prefetch`), which also ends `qkv`'s wait for its prefetch: **16.87 / 18.30 ms** (`1792679220`; 17.29 / 18.72 with `TT_STREAM_PREFETCH=0`, `1792679522`), 426 GB/s (profile `1792678073`); the unit counts re-swept and kept at 40 / 64 / 40; the 135M, ResNet-18 and ViT-Tiny unchanged; then each unit's prefetch anchored at the last product it took part in (`Session::set_prefetch_anchor`, on by default): **16.79 / 18.20 ms** (`1792695341`; 16.87 / 18.29 with `TT_PREFETCH_ANCHOR=last`, `1792695646`), 429 GB/s with the same 3.48 GB read ahead (profile `1792696105`: L1 holds one job's `B` a unit), the 135M 0.01-0.03 ms slower
- in bytes (profile `1792210770`, [decode-step-bandwidth.md](../completed-plans/decode-step-bandwidth.md)): the step moves 9.3 GB, 19.8 ms at 469 GB/s, the weights 14.8 ms; products 22.8 of 41.2 ms at 351 GB/s (`gate\|up` 384, `o` 295, `down` 324: not at GDDR's ceiling), `A` 0.94 GB, the cache copies 0.83 GB, the other 1,007 ops 17.4 ms at 70 GB/s; earlier, matmuls 24.0 of 44.7 ms (`1792171171`, [decode-matmul-bandwidth.md](../completed-plans/decode-matmul-bandwidth.md)); the other ~20.7 ms small ops (RMSNorm ~2.8 up to its scale, `1792190118`: the statistic 26.5 us and `DIV` 30.9 a norm; cache write ~5.9 with the key's repack, attention ~4.4; RoPE 1.4, was 4.9: [decode-small-ops.md](../completed-plans/decode-small-ops.md))

#### SmolLM2-1.7B-Instruct prefill at long context (Model ladder), Roadmap item

- chunk captures reuse their GDDR and keep their residency plans (G2: 17.70 / 15.07 GB free after the build at 64 / 512); what is left at 7,992 tokens is mostly attention over the prefix (`pv` 27% of a chunk of 512 before this work, `1792968733`; the softmax's mask read once a head); nothing in it pushes at the runner's rate any more (the profile mode's push table, `1792956684`)
