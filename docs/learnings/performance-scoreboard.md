# Performance scoreboard

This is the reference for how fast the firmware is: the data mover, the
B → T0/T1/T2 path, and E1. It holds what is true now, how to measure it and the
stated bottlenecks. Dated runs, change history and the evidence behind each row are in
[performance-log.md](performance-log.md).

**Contract.** AGENTS.md requires performance numbers to be recorded with their benchmark
conditions and run IDs. After each optimization, run `cargo xtask bench` and update the
Scoreboard rows it moved **in place**; history (what the row used to be, the run that
moved it, conditions and raw tables) goes in the [Change log](performance-log.md#change-log)
and the dated sections of the log, never as a second copy here.

## How to measure

- `cargo xtask bench` runs every benchmark in release, one per process. It writes
  the results to `target/silicon/bench/<stamp>.{jsonl,md}`.
- **Device-timed by default:**
  - Tensix: the tile's debug timestamper, one counter for B and T0–T2.
  - Ethernet: E1's own `mcycle`, gated alone in `silicon_eth_clock` (ttsim does not
    model it; divergence row 71).
  - *Host* figures use `Instant` and include host submission and synchronization;
    payload upload/download is included only when the benchmark times it.
- **Each figure:** the median of 9 runs after a warm-up. Every benchmark checks
  that its data arrived intact.
- **Code:**
  - `crates/tt-tests/tests/silicon_bench_{memory,path,eth}.rs`
  - Shared helpers and peaks: `crates/tt-tests/src/bench.rs`
- **Conditions:** card 0 (p150a), AICLK 1350 MHz, GDDR6 16000 MT/s × 8 channels.
- **The burn-flex baseline changed on 2026-10-29.** Until then burn-flex was built without
  `rayon`, so every "burn-flex" figure below ran on one core. Since then it uses all 12
  host cores (`Cargo.toml`, [test tiers](test-tiers.md#burn-flex-on-every-core)). Compare a
  new run's burn-flex column only with runs from after that date.

| Ceiling | Value | Source |
|---|--:|---|
| NoC link, one NIU, one direction | 86.4 GB/s | 64 B flit/cycle × 1350 MHz (`NoC/README.md:64`) |
| GDDR6, one channel | 64 GB/s | 16000 MT/s × 32 pins (x32 per channel is reasoned, not published) |
| GDDR6, card | 512 GB/s | 8 channels |
| Ethernet, one link | 50 GB/s | 400 GbE per Ethernet tile |
| 800G (both links, one QSFP-DD) | 100 GB/s each way | 2 tiles per port |

## Scoreboard

The single-tile mover and the Ethernet wire are near their ceilings. Card-wide
GDDR6 reads reach 92% of the card with the current ownership rules and in-flight
cap; card-wide writes and 800G are still off their ceilings. Raw mover and Ethernet
rows were refreshed in run `1791060908`; these bypass the streaming executor.

| Target | Now | Of ceiling | Goal |
|---|--:|--:|---|
| Resident matrix chain `(a+b)*b`, two tiles, host | 64×64: 24.6–25.6 µs; 65×70: 41.1–42.4 µs (TF32/BF16, cards 0/1; `1791317719`) | separate calls 35.5–37.1 / 57.8–58.4 µs; 1.38–1.48× | explicit Session composition; no application speedup claim |
| Matrix ELW packed BF16 equal-shape add, 64×64, two tiles, host | 40.2 / 41.9 µs (cards 0 / 1, initial M1) | SFPU adapters 105.1 / 108.6 µs | reduce per-tile dispatch costs; SFPU remains default |
| Matrix ELW row multiply, 65×70, two tiles, host | F32 41.6 / 42.0 µs; BF16 60.8 / 61.3 µs (cards 0 / 1) | initial materialized RHS F32 ~1129 / 1133 µs; BF16 ~1157 / 1161 µs | hold direct broadcast addressing; reduce per-tile dispatch costs |
| GDDR6, one tile, 64 KiB entries | 81.4 GB/s | 94% NoC link | hold |
| GDDR6, one tile, 4 KiB entries | 16.3 GB/s | 26% channel | cut per-entry cost |
| GDDR6, one tile, 4 KiB entries, `fast-reads` build (host-encoded reads, tight loop; list-level trace; the image deleted 2026-11-28, historical) | 57.0 GB/s (14.9 in the safe default; 2026-10-13, card 1) | 89% channel | hold: one channel's own rate |
| A `GATHER`'s tile reads, one tile, 2,112-byte BF16 tiles (`silicon_bench_memory::mover_gather_rate`) | **214 cycles a tile** safe (2026-11-28, card 1, profile image, `1795909023`/`1795909046`; a gather row in one loop, main's `c8ec5e5`, with B's read table read in place: 216.6 with it copied each record, `1795909043`/`1795909045`, [log](performance-log.md#bs-read-table-read-in-place-the-merges-04-ms-back-2026-11-28-card-1)); was 260 safe, 241 `fast-reads` (2026-11-14, card 0, `1794613522`, `1794613541`, [log](performance-log.md#w2-a-cheaper-gather-the-send-ahead-kept-and-bs-code-placement-2026-11-14-card-0)) | ~2.6x a host-encoded read's 99 | strips contiguous on a channel: fewer, larger reads |
| GDDR6 reads, card, 4 / 8 / 32 tiles, 4 KiB entries: safe -> `fast-reads` | 59 -> 219 / 119 -> 340 / 411 -> 461 GB/s (card 1) | 12% -> 43% / 23% -> 66% / 80% -> 90% | 512 GB/s |
| GDDR6 reads, card, 120 tiles, 2 KiB entries: safe -> `fast-reads` | 401 -> 452 GB/s (card 0; three runs 451-453) | 78% -> 88% | 512 GB/s |
| GDDR6 reads, card, 120 tiles | 469 GB/s (64 KiB entries, cap 8); `fast-reads` ~505 steady, 495 overall (2026-10-28, card 0, [log](performance-log.md#why-card-wide-reads-plateau-at-469-and-what-it-means-for-decode-2026-10-28-card-0)) | 92% | 512 GB/s |
| GDDR6 reads, card, 120 tiles, a weight's consecutive tiles as `READ_RUN` records, traced (`silicon_probe_decode_stream`, card 0) | **487-489 GB/s**; a column a unit (an `m = 1` product's `B`) 446-458 (`1792261878`) | 95% | the decode products' ceiling ([decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 0) |
| GDDR6 reads, tt-metal's Blackhole CI gate (`8_dram_adjacent_core_read`) on our movers (`gddr_adjacent_banks`, card 1, [log](performance-log.md#tt-metals-adjacent-core-dram-read-gate-on-our-mover-2026-10-26-card-1)) | **507.7-508.3 GB/s** `fast-reads`, 16 KiB entries; **511.2** with 128 KiB; safe image 414 / 511 (`1793028574`, `1793028275`) | 99% / 99.8% | tt-metal's gate: 490-512 GB/s |
| GDDR6 writes, card, 120 tiles (writes on NoC #1) | 389 GB/s | 76% | 512 GB/s |
| GDDR6 reads + writes, card, 120 tiles (writes on NoC #1) | 403 GB/s | 79% | 512 GB/s |
| Ethernet wire, one link (per-byte slope) | 48–51 GB/s | ~97% | hold |
| 800G, both links streaming | 27.0 GB/s | 27% | 100 GB/s |
| Ethernet hop, device-driven (E1 queue mode, NoC #1), Tensix L1 -> Tensix L1, 4 / 16 / 64 KiB (`silicon_bench_eth_hop`, cards 0 and 1, host-timed over 1,000 round trips) | **1.48 / 2.04 / 4.24 us** (`1795967565`, 2026-11-29; NoC #0, retired, 1.41 / 1.96 / 4.16, `1795960778`; [log](performance-log.md#f2-an-ethernet-hop-and-a-two-card-exchange-device-driven-2026-11-29-cards-0-and-1)); 22 GB/s a byte (store and forward) | — | chunks pipelined in E1 for large transfers (~2.2x a byte) |
| Two-card exchange round, 4 / 8 / 16 / 64 KiB a half, rung and signalled through Tensix credit words (`silicon_bench_eth_hop::exchange`) | **2.46 / 2.63 / 3.00 / 5.20 us** (`1795960810`, 2026-11-29); kill criterion 1 (15 us) passed at the E1 level (`1795962449` the same: 2.46 / 2.63 / 3.00 / 5.21); its stalls: the bench's start (fixed), then E1 sharing base firmware's NoC #0 (H1, confirmed). **On NoC #1: 2.66 / 2.84 / 3.22 / 5.41 us at 4 / 8 / 16 / 64 KiB** (`1795967565`; 40 of 40 stress processes clean, `1795965201`-`1795965347`) | — | Z1: a slotted ring in E1 |
| Mesh exchange (`Mesh::exchange`), traced chain of 96, sessions on every tile, F32 `[1, 512]` / `[1, 2048]` (64 / 256 KiB of tiles) | **39.23 / 60.90 us** on NoC #1 (`1795967612`; NoC #0 38.72 / 59.27, `1795962825`); eager 81.0 / 104.9. Taken apart (`1795968174`): into preallocated tensors 10.48 / 39.27 us at `[1, 32]` / `[1, 512]`, of which the op alone 1.15 and the E1 chain's period 2.88 / 7.47; the rest the host's per-replay list reload over the BAR (~95 ns a word). **Lists loaded once a trace: 3.12 / 7.70 us** (`1795971805`, `aef418b`; the E1 period 2.86 / 7.45; host issue ~5.4 us a replay) | — | whole tiles for one row; Z1's ring under its kill line so far (`1795976122`/`-136`: pull 18.7, push up to 23.2 GB/s; the slot protocol alone, `ring_l1_to_l1`, decides) ([plan](../plans/tensor-parallelism.md#transfer-speed-second-priority-2026-11-29)) |
| SmolLM2-1.7B decode split over two cards (tensor parallelism, `TT_TOPOLOGY=tp:0,1`), performance contract, the Megatron layout with dense partial rows packed by their products and the halves' sum fused into the residual add, bit for bit its one-card oracle (`TT_ROW_PARALLEL=halves`; tokens one card's default over the gated steps) (`traced_generation_stream_ceiling`, cards 0 and 1, `TT_GEN_PROMPTS=32 TT_GEN_CHUNKS=32`) | **~7.30 ms** (7.272 / 7.333) against one card's 7.61-7.63 on main merged (`0356146`, ABBA `1796074546`-`1796075104`, 2026-11-30): **-4.2%**; the pre-merge tree in the same window 7.280 against 7.642 (window drift, not the merge). Before: ~7.19 (7.181-7.245 over `9fe72ad` and `b61c101`'s put-back arms) against one card's 7.55 in the same windows (`1796023220`-`1796026871`): -4.8%; v1 11.43, v2 9.21-9.46, 13a 8.36, Megatron 8.09-8.19, dense rows 7.54, dealt pack 7.50 | — | the replicated small ops and per-op fixed costs and barriers, shared with one card ([plan](../plans/tensor-parallelism.md) status) |
| Inkling 2 Mini decode over two cards (tensor parallelism, T5 first form: experts dealt by id, each card's routed `down` a `K` half, the rest replicated), batch 1, performance contract, **BFP8 experts** (27 GB: do not fit one card with their traces), traced on `Tt` (`silicon_tp_inkling`, cards 0 and 1) | prefill of 8,192 tokens **42.34 s** (193 tokens/s) at 128-row chunks with flash attention at any block count (against 50.06 s, -15.4%; decode **55.66 ms**; `1797714040` / `1797712380`, 2026-12-19, one run an arm, [log](performance-log.md#inkling-2-mini-flash-attention-at-any-block-count-kept-2026-12-19-cards-0-and-1)); prefill of 1,016 tokens **6.59 s** (154 tokens/s) at 128-row chunks on main with D1, a repack's single words as strided copies (against main's 7.09 s, -7.1%; decode **56.74 ms** against 58.69, -3.3%; B A A B `1797643352` / `1797644304` / `1797645377` / `1797646457`, 2026-12-19, block choices pinned, [log](performance-log.md#inkling-2-mini-d1-a-repacks-single-word-copies-folded-into-strided-copies-kept-repeated-copies-killed-2026-12-18-cards-0-and-1)); 6.55 s at 128-row chunks with the router's logits as one op (against 8.45 s, -22.5%, `1797618499` / `1797619613`, 2026-12-18, measured on D1's tree `5858a801`, decode +0.07%, [log](performance-log.md#inkling-2-mini-the-routers-logits-as-one-op-kept-2026-12-18-cards-0-and-1)); 17.54 s at 32-row chunks with D1, a repack's single words as strided copies (against 19.01 s, -7.7%; decode **58.58 ms** against 60.31, -2.9%; `1797590953` / `1797593278` against `1797591561` / `1797592420`, 2026-12-18, [log](performance-log.md#inkling-2-mini-d1-a-repacks-single-word-copies-folded-into-strided-copies-kept-repeated-copies-killed-2026-12-18-cards-0-and-1)); 19.03 s with loop 2's slice 10, attention's piecewise work out of the trace (against 28.56 s, -33.4%, `1797531599` / `1797532343`, 2026-12-17, decode +0.04%, [log](performance-log.md#inkling-2-mini-slice-10-attentions-piecewise-work-out-of-the-prefill-trace-kept-2026-12-17-cards-0-and-1)); 28.56 s with slice 9, experts grouped by expert (against 30.74 s, -7.1%, `1797473792` / `1797480906`, [log](performance-log.md#inkling-2-mini-slice-9-prefill-experts-grouped-by-expert-first-measure-2026-12-17-cards-0-and-1)); decode about **60.3 ms** (the 56-token prefill **2,082.8 ms** with loop 2's slice 7, a prompt started apart, -5.48%, `1797317561`-`1797318451`, [log](performance-log.md#inkling-2-mini-slice-7-a-prompt-started-apart-the-chunks-resets-out-kept-2026-12-15-cards-0-and-1)) with loop 2's slice 6, narrow weights laid by column on their own channels (`1797294554`-`1797295425`, 2026-12-15, -1.84%, [log](performance-log.md#inkling-2-mini-slice-6-narrow-weights-laid-by-column-on-their-own-channels-kept-2026-12-15-cards-0-and-1)); about 61.5 ms with loop 2's slice 5, residency classes near in ops in separate bytes (`1797269615`-`1797270475`, 2026-12-14, -2.06%, [log](performance-log.md#inkling-2-mini-slice-5-residency-classes-near-in-ops-in-separate-bytes-kept-2026-12-14-cards-0-and-1)); about 62.7 ms with loop 2's slice 4, the mixes' scaled short softmax over live rows (`1797186922`-`1797187923`, 2026-12-13, -1.25%, [log](performance-log.md#inkling-2-mini-slice-4-the-mixes-scaled-short-softmax-over-live-rows-kept-2026-12-13-cards-0-and-1)); about 63.5 ms with loop 2's slice 2, norm rows moved, not repacked (`1797015455`-`1797016463`, 2026-12-11, -1.06%, [log](performance-log.md#inkling-2-mini-slice-2-norm-rows-moved-not-repacked-kept-2026-12-11-cards-0-and-1)); about 64.1 ms with loop 2's card B4, a one-query step's position bias from gathered profile rows (`1796977068`-`1796978082`, 2026-12-11, -1.73%, [log](performance-log.md#inkling-2-mini-card-b4-a-one-query-steps-position-bias-from-gathered-profile-rows-kept-2026-12-11-cards-0-and-1)); about 65.2 ms with loop 2's card B2, the head splits as a row move (`1796961995`-`1796962883`, 2026-12-11, -4.16%, [log](performance-log.md#inkling-2-mini-card-b2-head-splits-as-a-row-move-kept-2026-12-11-cards-0-and-1)); about 67.9 ms with loop 2's slice 1, the router joined (`1796948963`-`1796949830`, 2026-12-11, -1.16%, [log](performance-log.md#inkling-2-mini-slice-1-the-router-joined-kept-2026-12-11-cards-0-and-1)); about 69.3 ms with C2u on top (`1796878187`-`1796879084`, 2026-12-10); **70.04 ms** with C2r and C2s, after the full gate set (`1796875798`); about 70.1 ms in C2s's ABBA (`1796867472`-`1796868330`), about **71.0 ms** with C2r (`1796863231`-`1796864094`, 2026-12-10); **73.09 ms** a step measured with P0, C8 and C2' together (`1796855732`, 2026-12-09, after the full gate set); about 73 expected with C8 and C2' (-1.93 ms measured on P0's base); about **75.0 ms** expected with C8 (its -1.35 ms measured before P0); **76.32 ms** a step with P0's split-phase barriers on top of C6, the slice's first proof, C4, E2' and E1 (`1796835016`-`1796835911`; 78.39 without P0); 79.06 measured with C6, the vertical slice's first proof, C4 and E1 together (E1's ABBA, `1796815307`-`1796816170`; 80.48 without E1), about 78 expected with E2' on top; (each measured on its own: C4 -2.96 ms, 82.355 / 82.396 against 85.333 / 85.333, `1796799166`-`1796800045`, 2026-12-09; the slice -1.53 ms; [log](performance-log.md#inkling-2-mini-c4-the-moe-glue-as-one-element-wise-op-kept-2026-12-09-cards-0-and-1)); the combined step is measured by the next profile. **83.4 ms** a step, host-timed, a decode step's KV write as one segment scatter (inkling-loop C6, 83.403 / 83.475 ABBA against 85.385 / 85.435, `1796777631`-`1796778529`, 2026-12-09: **-2.31%**, bit for bit; [log](performance-log.md#inkling-2-mini-c6-the-kv-write-as-one-op-kept-2026-12-09-cards-0-and-1)). Before: **85.4 ms**, with planned L1 residency on the mesh's traces (85.318 / 85.432, ABBA against 90.529 / 90.460, `1796742967`-`1796743800`, 2026-12-08: **-5.65%**, the same tokens; [log](performance-log.md#inkling-2-mini-c1-planned-residency-on-mesh-traces-2026-12-08-cards-0-and-1)). Before: **90.75 ms** (`1796083701`, 2026-12-01) against one card's BFP4 79.70 the same day (`1796084511`): +13.9% for top-1 99.22% / top-5 100% against HuggingFace (BFP4 one card: 92.19% / 99.22%), PCC 0.99937 against burn-flex's emulated BFP8 model. BFP4 on two cards on `TtBackend` 105.63 (its one-card halves oracle 107.80, bit for bit, `1796082469`) | not run by tt-metal | profiled 2026-12-08 (90.58 ms, `1796699269`/`1796700008`; `--profile` `1796700917`, 97.0 ms of spans a card): barrier 14.7%, control 9.7%, data 52.5%; the routed products 16.2 ms (4.33 GB with zero blocks, against one card's 9.3), the remap and exchanges only ~1.4 ms (48 exchanges, 168 us a step); no planned residency on a mesh (one card's is worth 5.5 ms). After C1 (`1796757350`): 92.1 ms of spans a card, barrier 18.3%, control 9.2% (27.5% together), 8.1 GB read a replay; the routed products 15.3 ms, the residual mixes 8.7. Ranked cards: [inkling-loop.md](../plans/inkling-loop.md) |
| Inkling 2 Mini served over two cards (`tt-serve`, BFP8 experts, a 2,048-position cache, 8-token chunks, performance contract; [serving.md](../plans/serving.md)) | decode **90.9 ms** a step after 32 tokens, 113.9 after 1,024; prefill **~16 tokens/s** (first token 16.4 s after 256 tokens; before C3, which takes a chunk's rows through each routed product at once: the bench's 56-token prefill 2,665.5 -> **2,338.0 ms**, -12.3%, ABBA `1796765301`-`1796766265`, 2026-12-08, [log](performance-log.md#inkling-2-mini-c3-a-chunks-rows-through-the-moe-together-2026-12-08-cards-0-and-1); one card BFP4 2,412.8 -> 2,123.1 ms); a sampled step (top-p 0.95) **95.7 ms**, the choice captured after the step (136.3 eager, 336.7 before the row fold, 66.5 s before the sampler's rebuild; `1796358341`, `1796409355`, `1796415911`, `1796420597`, 2026-12-04) | not run by tt-metal | prefill: chunks above 8 tokens outgrow a mesh trace's exchange list, 4,096 positions refused; sampling: ~4.6 ms a token above greedy, its capture ~0.6 s once a trace |
| Qwen4-35B-A3B decode over two cards (tensor parallelism: 256 routed experts dealt by id, BFP8, each card's routed `down` a `K` half summed card 0's first; attention, the shared expert, the four streams and the rest replicated; the n-gram rows the host's one upload a step, ADR 0007), batch 1, performance contract, traced on `TtBackend` (`silicon_tp_qwen4`, cards 0 and 1) | **As a layer pipeline, off by default, twenty layers a card (2026-12-20, c256, cache 8,448, two pairs in both orders): 8,192-token prefill 27.56 / 27.69 -> 16.21 / 16.25 s (-41%), decode 84.13 / 84.16 -> 84.31 / 84.35 ms (`1797754379`, `1797764599` against `1797755719`, `1797763694`; [log](performance-log.md#qwen4-35b-a3b-a-layer-pipeline-over-the-two-cards-2026-12-20-cards-0-and-1)).** **At an 8k context (2026-12-20, `1797736069`, `ab9ebef3`, c128, cache 8,320, Auto blocks, no measurement, one run of two prefills): 8,192-token prefill 41.88 s, decode 84.09 ms a step, ~12.7x the 6.6 ms short-context GDDR floor ([log](performance-log.md#the-whole-model-on-two-cards-2026-12-20)).** Before it 47.76 s and 85.49 ms (2026-12-19, `1797715424`, main `64b37a96` + #115, the same conditions; [log](performance-log.md#qwen4-35b-a3b-an-8192-token-prefill-at-128-row-chunks-4776-s-2026-12-19-cards-0-and-1)), itself from 211.6 s at 16-row chunks (code and chunk both changed). The -12.3% is the fused delta rule and main's changes between the two trees, #107's zero-stride expand the one that can matter. The rule's own share: the chunkwise delta rule as one fused op (PR #114), on the first four layers, card 0, a 2,040-token prefill at 256-row chunks, cache 2,048, Auto blocks: 1,030.8 / 1,027.8 -> 890.4 / 905.3 ms (**-12.8%**), decode flat (`1797717957`, `1797718049`, `1797718153`, `1797718256`, B A A B); whole-model agreement at 32-row chunks top-1 95.31%, top-5 100%, PCC 0.992758 (`1797734515`) ([log](performance-log.md#qwen4-35b-a3b-the-chunkwise-delta-rule-as-one-fused-op-its-solve-on-the-sfpu-four-layers-2026-12-19-card-0)). Before: **62.68 ms** a step, host-timed, the Gated DeltaNet's rule one op a layer, its state in L1 across a step's or a chunk's tokens (qwen4-loop slice A: B 62.689 / 62.664 against A 72.471 / 72.568, **-13.57%**, `1797305357`-`1797306694`, 2026-12-15, `e08d521`, the same tokens); 56-token prefill **1,273 ms** against 1,397 (-8.9%); the n-gram rows cold (`TT_PROBE_NGRAM_COLD=1`, the table read at random with every row's read issued first): decode +0.06 ms, prefill +28.6 ms (`1797310948`); the prompt's rows prefetched by host threads when a prefill starts: cold prefill 1,303.7 -> 1,283.9 ms (**-1.52%**, ABBA `1797350656`-`1797351910`, `5bb5363`, after the inkling-loop merge, whose decode step there is ~59.2 ms in both arms). Long context (`1797418553`, `1797419455`, 2026-12-16, `85e6cc7`, router op on, [qwen4-loop.md](../plans/qwen4-loop.md) 6.11): decode **60.71 / 119.36 / 194.35 ms** after 1,024 / 3,968 / 8,000-token prompts (59.47 after 32), prefill **20.5 / 84.8 / 337.9 s** (chunks of 16, 16 and 8: a fixed ~330 ms a chunk); past QSA's 2,051-position switch a step grows ~19 us a cached position (the pooled keys redone over the cache each step), and a chunk's delta rule runs its tokens in turn (~110 ms of a chunk). Since the QSA pooled-key cache ([qwen4-loop.md](../plans/qwen4-loop.md) 6.12, `a6d2d61`, 2026-12-16, `1797443466`, `1797444257` against `1797445101`, `1797440834`): decode **94.75 / 159.58 ms** after 3,968 / 8,000 tokens (**-16.3% / -15.3%**), 60.57 after 1,024 and 59.39 after 32 (unchanged), prefill 82.9 / 307.0 s (-2.3% / -9.1%); with 16-row chunks, which now fit the 8,192 cache, the 8,000-token prefill is **211.6 s** (-31%, `1797441802`; the chunkwise WY delta rule composed of Burn ops did not beat it within the quality floor, 6.13a, 2026-12-17: blocks of 16 188.8 s at PCC 0.9870 under the floor, blocks of 4 247.6 s). The QSA top-k's sort as one op a stage of its network, a stage's passes spread over units (`d8ff868`, 2026-12-17, card 0, four layers, 8,192 cache, chunks of 16, `1797524959` against `1797486194`, A/B not ABBA): decode after 8,000 tokens **18.14 -> 11.68 ms (-35.6%)**, 8,000-token prefill 25.07 -> 21.71 s (-13.4%), decode at a 64 cache 8.81 -> 8.78 ms; bit for bit (step305's QSA gates pass). Each 1,024-wide sort was 432 passes in turn on one unit, ~2.15-2.5 ms an op, three an attention layer, which no profile measured until `103e6472` (spans from unit 0). Before: 73.03 ms on `21e9d34` (72.983 / 73.068, `1797295719`, `1797297036`: Inkling's C4-C8, E1/E2', P0, slices 1-5); **75.94 ms** a step, host-timed (75.893 / 75.994, `1796828335`, `1796841809`, 2026-12-09, `2c1d744`: Inkling's C6 and joined routed `gate` / `up`, 6,336 ops); 76.79 ms on `c68c980` (ABBA medians 76.853 / 76.725, `1796774213`, `1796778817`: residency planned on mesh traces since Inkling's C1; on `Tt` 77.48, +0.9% with 11% fewer ops, `1796776327`, `1796780686`); 81.9-82.0 ms on 2026-12-05 (median of 31, `1796434790`, `1796433171`, `1796446713`); 56-token prefill 1,484 ms (37.7 tokens/s); prompts of 19-27 tokens 1.6-1.9 s. Quality: top-1 94.53% / top-5 100% against HuggingFace (burn-flex's emulation of the stored values: 96.09% / 100%), PCC 0.993082 against it (the reference contract's arithmetic on the same values: 0.992340, `1796436451`). Load 108.7 s (~400 s before 2026-12-07's host packing and dealing, [startup-cache.md](../plans/startup-cache.md)), traces 214.7 s (`1796692541`, 2026-12-08: both cards' end of capture at once, streams stored by DMA, analysis linear; 385.5 s before, `1796665719`; [trace-build.md](../plans/trace-build.md)), 7.55 GB of GDDR free after tracing | not run by tt-metal | op count (4 layers: 13.1 ms a step on card 0, `step305_qwen4`): the hyper-connections' reads and writes (81 a token: 37% of the step, 33% of its 3,209 entries), DeltaNets in fewer ops, the router as one op; floor 8.0 ms (10%), barrier + control 24.8% of spans, a coupled valley; `Tt` loses 6.2 ms in the DeltaNet's q / k widening (`1796846224`), a read's tail is `inject` on one unit (`1796836281`); ranked cards in [qwen4-loop.md](../plans/qwen4-loop.md) (profile `1796797437`, weight stream skipped -15.6%) |
| One unit's GDDR read rate by entry size (`silicon_bench_memory::decode_unit_read_rate`, card 0, `1796009645`, 2026-11-30) | **~0.33 us an entry at any size or depth**: 1,152 B 3.0-3.5 GB/s a unit (caps 1-8), 4,608 B 10-14, 16 KiB 25-45, 64 KiB 25-56; card-wide 335-409 (120 units, 1,152 B), 420-484 (64, 4,608 B), 410-470 (32, 16 KiB) | 16 KiB one unit ~52% of a NoC link | larger entries for streamed products (item 13e); one card's weight reads ~2.3 ms of its 7.65 ms step (`TT_PROBE_STREAM=skip`) |
| Qwen4-35B-A3B, first four layers on one card, a 2,040-token prefill at 256-row chunks (`silicon_bench_models::qwen4_traced_generation`, performance contract, card 0), grouped expert products reading by column | **972.9 ms** against 1,012.7 (**-3.9%**; B 994.2 / 951.6, A 1,010.2 / 1,015.2, so the size is uncertain), decode 8.026 against 7.999 ms (+0.33%); B A A B `1797746481` / `1797746591` / `1797746729` / `1797746845`, 2026-12-20, `0a4612a1`, before #114's delta rule ([log](performance-log.md#qwen4-35b-a3b-grouped-products-read-a-by-column-weight-by-column-four-layers-kept-2026-12-20-card-0)) | — | the whole model on two cards is not timed |
| Qwen4-35B-A3B, first four layers on one card, cache 8,704, 256-row chunks, `TT_MATMUL_BLOCK=auto` (`silicon_bench_models::qwen4_traced_generation`, performance contract, card 0), the key selection as one op | decode **8.889 / 8.953 ms** against 10.783 / 10.737 (**-17.1%**), 8,192-token prefill **3,080 / 3,075 ms** against 3,221 / 3,203 (**-4.2%**); A B B A `1797797698` / `1797797845` / `1797798001` / `1797798101`, 2026-12-20, both arms with the mask fix `fb9ab6d9` ([log](performance-log.md#qwen4-35b-a3b-the-key-groups-a-query-leaves-out-chosen-by-one-op-four-layers-kept-2026-12-20-card-0)) | — | the whole model is not timed |
| Qwen4-35B-A3B, first four layers on one card, cache 8,704, 256-row chunks, `TT_MATMUL_BLOCK=auto` (`silicon_bench_models::qwen4_traced_generation`, performance contract, card 0), short reductions over a long row split over the units | decode **10.722 / 10.793 ms** against 11.229 / 11.194 (**-4.05%**), 8,192-token prefill 3,616 / 3,631 ms against 3,614 / 3,616 (+0.24%); A B B A `1797791631` / `1797791756` / `1797791866` / `1797791976`, 2026-12-20 ([log](performance-log.md#qwen4-35b-a3b-short-reductions-over-a-long-row-split-over-the-units-four-layers-kept-2026-12-20-card-0)) | — | the whole model is not timed |
| E1 small requests, strided pieces through queue mode (`ping_pong_pieces`, `1795995944`) | **~430 ns a piece** (32 or 64 B) | — | the row form by pieces killed; a dense row from the producer instead |
| Striping one direction over both links, Tensix -> Tensix, 8 / 32 / 128 KiB (`ping_pong_striped`) | one link 1.66 / 2.78 / 7.18 -> both **1.60 / 2.16 / 4.43 us** on NoC #1 (`1795967565`, both processes; on NoC #0 the second hung an E1, `1795962852`) | — | chunks pipelined in E1 |
| Empty kernel, B → T0–T2 → B (device) | 566 cycles (0.42 µs) | — | lower |
| Cross-core credit handoff, two units, 64 B page (`silicon_bench_channel_credit`, card 1, host, H8) | **1.81 µs** (`1793200301`, 2026-10-28) | two-unit barrier 2.66 µs polled / 2.59 released: 0.70x | per page or batch until H4 measures overlap (D6) |
| Device busy, 16 queued 32×256×32 matmuls | 12.6% of wall | — | ~100% |
| MNIST training, the default: every tile, traced (`tt-mnist --host`; `cargo xtask bench --filter bench_training`), a step after the first | **1.14-1.15 ms/step** with a sync a read a unit (card 0, 2026-11-29, `1795981069`, `1795981142` against `main` 1.31-1.34, `1795981006`, `1795981215`; 784-128-10 0.91-0.96 against 1.11-1.12); before: default 784-512-256-10 **1.31-1.39 ms/step**, `--hidden 128` 1.06; eager every tile 1.55-1.81, eager one tile 2.17 (card 0, 2026-11-09, [log](performance-log.md#training-on-every-tile-traced-by-default-2026-11-09-card-0)); one tile eager was 2.882 on 2026-10-27 (`1793128372`, total over the steps) | burn-flex 2.28-2.62 in the same runs | ≤ burn-flex: **met** |
| Transformer training, the default: every tile, traced (`tt-mnist --model transformer`) | **3.75 ms/step**; eager every tile 9.42, eager one tile 8.52 (card 0, 2026-11-09, same log) | burn-flex 3.86-4.36 in the same runs | ≤ burn-flex: **met** |
| Data-parallel training, two cards, traced, a step after the first (`tt-mnist --data-parallel 0,1 [--ethernet] [--resident-data]`) | over Ethernet, batches from the resident set (`9704020`): MNIST 784-512-256-10 **1.62 ms per 128 images**; written batches 1.77-1.82; the transformer **4.25 ms per 8 sequences** (`05835e6`) (cards 0 and 1, 2026-11-29, [log](performance-log.md#data-parallel-training-over-the-cards-ethernet-2026-11-29-cards-0-and-1)) | one card 1.05 ms per 64 images resident (1.10 written): **~1.29x**; the transformer 3.73 per 4: **~1.76x** | MNIST ≥ 1.3x: the replay start (0.27 ms) and the exchange (~0.25, Z-#3 parked) ([plan](../plans/data-parallel-training.md)); transformer met |
| ResNet-18 forward, 224x224, batch 1, host (`silicon_bench_models`) | every tile at `work:64:4` **145.9 ms** (not bisected against 131.1 of 2026-10-14), spread `all` 232.4, traced 12.90 (card 1, 2026-10-27, `1793119700`, `1793119618`); one tile (the default) 782.3 (2026-10-14, `1791996580`) | burn-flex 155.5 ms (2026-10-27); 156.9 beside the one-tile run | the default tile choice; on one tile conv1 is ~366 ms, the image's relayout ~95 |
| ViT-Tiny forward, 224x224, batch 1, card 1, host | every tile at `work:64:4` **116.2 ms**, spread `all` 223.3, traced 7.89 (2026-10-27, `1793119700`, `1793119618`); one tile 368.3 (2026-10-15, `1792026138`) | burn-flex 106.0-107.1 ms in the same runs | left on every tile: `attention/pv`, the patch convolution, the heads' merge |
| SmolLM2-135M decode step, embedding lookup excluded, card 1, host | every tile at `work:64:4` **86.5 ms** (p10 86.0, p90 89.1; 2026-10-14, `1792019882`); one tile 449.7 (`1792019917`) | burn-flex 26.5 ms in the same run | attention 36 ms of server time; one tile waits on its m = 1 matmuls (1.28 ms each) |
| SmolLM2-135M decode step from a token id, lookup included, card 0, host | 623 ms (p10 525, p90 709), 2,781 reported ops (`1791852097`) | burn-flex 26.4 ms (23.6x slower); without the lookup 622 ms | the lookup is ~1.4 ms; the rest is host submission |
| SmolLM2-135M embedding lookup, one token from 49,152 x 576, card 0, host (`probe_embedding_cost`) | 260 us, median of 7 warm, validated (`1791851940`); five tokens 278 us, 32 tokens 344 us | was 15.9 s (`1791845218`) before `Session::select_rows` | hold; BF16, F16 and BFP tables still take the staged path (roadmap, "Gather without staging") |
| SFPU precise `gelu`, three-role kernel, device cycles per tile (`probe_ttinsn_push`, card 0) | 38,053 cycles (T1 push 3.31 cycles/word: push-bound) | fused `.ttinsn` push 13,734 cycles, 2.77x; the default since 2026-10-25 ([log](performance-log.md#fused-ttinsn-push-from-the-host-the-default-2026-10-25-card-0)) | done; what stays push-bound is in the profile mode's push table |
| Accurate matmul (opt-in `MatmulMode::Accurate`), F32 `[256, 256] @ [256, 256]`, card 0, host | 10.96 ms (`1791818553`) | the fast matmul 277 us (39.6x); 19.1x-64.4x over seven shapes | slicing and NaN/infinity classification are 64-86% of it; roadmap, "Fused slicing for `MatmulMode::Accurate`" |
| Exact matmul (opt-in `MatmulMode::Exact`), F32 `[256, 256] @ [256, 256]`, card 0, host | 8.19 s (~0.5 us a product, 16 chunks; `1791761944`) | the fast matmul 376 us (22,000x); 64x32x64 1,000x, 1024x27x32 3,300x | cut the host-side table cost (roadmap, "A faster exact matmul") |
| Matmul rate at prefill shapes, every tile, TF32/HiFi4, traced replay, through Burn with an FP32 `B` (`matmul_throughput`) | F5 (`Dst` subblocks, half-sync; the default since 2026-10-30, bit for bit): `[2048,2048]@[2048,16384]` / `[1024,2048]@[2048,8192]` / `[1024,8192]@[8192,2048]` / `[2048,8192]@[8192,2048]` **30.4 / 24.7 / 10.9 / 14.5 TFLOPS** on card 0 (`1793388902`), 30.6 / 22.5 / 11.4 / 14.3 on card 1 (`1793396429`) ([log](performance-log.md#f5-dst-subblocks-and-half-sync-2026-10-30-card-0)) | ~7-18% of ~166 (derived) | the gathers: each operand out of GDDR once, then the performance contract (roadmap W1, W2) |
| Requests that waited under the in-flight cap (120 tiles × 300 × 16 KiB, one channel) | 8762 per run | — | watch: revisit `MAX_IN_FLIGHT` if it binds below the NoC's own limit |

### Parity with tt-metal, same card

tt-metal v0.77 (`d53c2a71fb0`) on card 1, 2026-11-09, against our current rows on card 1. Roadmap W0. Method, conditions
and full tables are in the [log](performance-log.md#tt-metal-on-the-same-card-smollm2-17b-and-its-products-2026-11-09-card-1).
Re-run it when a W item lands (`crates/tt-tests/bench/ttnn_parity/`).

| Workload | Ours (contract) | tt-metal (precision) | Ours / theirs |
|---|---|---|---|
| A replay's start and sync, 120 units, a one-`relu` trace (`silicon_probe_trace_replay::replay_start`) | issue **100.4 us** (360 PCIe writes, the `CALL` stores), sync **121.6** with a read a drained queue (was 341.0) (card 0, 2026-11-29, `1795980527`, `1795976190`, [log](performance-log.md#w9-the-cards-go-and-the-syncs-read-on-silicon-2026-11-29-card-0)); the card's go (10.0 us) killed: flat on one card, slower on the DP pair | 1 unit: issue 1.2, sync 12.6 | backlog: [replay-start.md](../plans/replay-start.md) |
| SmolLM2-1.7B decode, batch 1, ms a step | **7.54-7.58** at 32 tokens with a sync a read a unit (`w9-sync-read` `9f816f9`, card 0, 2026-11-29, ABBA `1795982513` / `1795982895` against `main` 7.81-7.82, `1795982118` / `1795983278`, -3.2%); before: **7.84** at 32 tokens, 8.85 at 256, **18.89 at 2K, 38.67 at 8K** (performance contract, the inference default: BFP8 weights, BF16 activations into the products, the tied table stored once, BF16, for its lookup and its head, and a BF16 KV cache since 2026-11-12, HiFi4; top-1 98.28% / PCC 0.99976 against HuggingFace, `step269` `1794506203`; `1794506197`, `1794507634`; an F32 cache 7.70 / 8.85 / 19.44 / 43.44, `1794501712`, `1794504384`, [log](performance-log.md#w1-a-bf16-kv-cache-the-performance-contracts-default-2026-11-12-cards-0-and-1); the untied BFP8 head, the option, 7.52 / 8.70, `1794463218`, [log](performance-log.md#w1-the-bf16-defects-fixed-the-bf16-lookup-and-one-tied-table-2026-11-12-cards-0-and-1)); 9.81 / 10.93 reference (bit for bit, `1794292593`); BFP4 `gate\|up` option 6.90 / 8.06 (`1794293267`; misses tt-metal's floors on this model) ([log](performance-log.md#w1-bfp8-weights-the-inference-default-behind-the-contract-switch-and-a-model-gate-2026-11-10-cards-0-and-1)); all-BFP4 weights 6.34 (probe, `1794261722`) | 10.55 performance (BFP4/BFP8); 11.3 all-BF16; 12.24 accuracy (~128-token prompts) | **0.74x performance, 0.93x reference, against 10.55: ahead** |
| SmolLM2-1.7B decode, batch 32 | **17.20 / 17.37 ms, 57.9 tokens/s/user, 1,842-1,861 tokens/s** at 32-token prompts (one-tile-row products in streamed blocks, the block measured per product in the capture; 2026-11-28, card 0, `1795812723` / `1795816873` against 19.02 / 19.00 ms, `1795808642` / `1795820987`, [log](performance-log.md#d1-one-tile-row-products-in-streamed-blocks-2026-11-28-card-0); batch 8 13.72 / 14.32 ms, 559-583 tokens/s; 128- and 256-token prompts not yet rerun with it), 23.15 ms at 128, **28.47 ms** at 256 (performance contract, one shared position, each sequence bit for bit its batch-1 run; before the blocks 18.96 ms at 32-token prompts; batch 8 15.44 / 17.03 / 19.70 ms, 518 tokens/s at 32-token prompts; batch 16 16.64 / 19.31 / 22.61 ms, 958 tokens/s; attention several heads a job, every unit `ceil(heads / units)` heads or one fewer, the mask read once a unit; 2026-11-25, card 0, `1795538581` / `1795541578`, batch 8 and 16 `1795656167`, [log](performance-log.md#w3-attentions-read-rate-metered-the-mask-read-once-a-unit-2026-11-24-card-0); 23.26 / 28.96 ms before the mask's change, `1795502484` / `1795505252`, [log](performance-log.md#w3-batched-decode-attention-several-heads-a-job-2026-11-24-card-0); before, 20.9 / 24.9 / 34.0 ms, `1795278351` / `1795279385`, [log](performance-log.md#w3-p1-attentions-repacks-and-rmsnorms-statistic-at-batch-32-2026-11-21-card-0)) | 24.82 ms, 40.3 tokens/s/user, **1,289 tokens/s** | **1.43x ahead** at short context (1.31x before the blocks), 1.07x at 128-token prompts, 0.87x at 256 |
| SmolLM2-1.7B generation end to end, batch 32, 64 tokens a sequence (prefill and decode) | **1,498 / 1,096 / 627 tokens/s** at 32 / 128 / 256-token prompts (decode with attention several heads a job and the mask read once a unit, 2026-11-25, `1795538581` / `1795541578`; 1,498 / 1,090 / 619 before it, `1795502484` / `1795505252`; 1,375 / 1,037 / 565 before several heads a job); the batch's prefill 0.17 / 0.41 / 1.48 s: several prompts in one chunk (`[32, c]` a replay, each sequence's keys and values written into its block of the batch's cache), 256-token prompts still one at a time (32 x 256 rows past a unit's program cache) (performance contract, each sequence bit for bit its batch-1 run, 2026-11-23, card 0, `1795460420`, [log](performance-log.md#w3-several-prompts-in-one-prefill-chunk-2026-11-23-card-0); 976 / 793 / 563 one prompt at a time, `1795294000`) | not reported end to end; TTFT ~55 ms for a 32-user batch of 128-token prompts (Llama-3.1-8B, p150) | prefill of 256-token prompts at batch 32: groups of sequences a chunk next |
| SmolLM2-1.7B prefill, ~128 tokens | **4,832 tokens/s** (26.49 ms; a capture laid out in a cache cleared of what no trace holds, 2026-11-19, card 0, ABBA medians of `1795042808` / `1795043294` / `1795044742` / `1795045230` against 27.71 ms on the parent; 1,730 / 5,814 at 32 / 256 tokens, unchanged; [log](performance-log.md#w2-a-captures-programs-in-the-program-cache-the-capture-clear-kept-packing-killed-2026-11-19-card-0)); before, 4,573 tokens/s (the KV cache's chunk write as whole tiles, 2026-11-17, card 0, `1794882068` against 3,978 on the parent, `1794880224` / `1794881482`; 1,732 / 5,795 at 32 / 256 tokens (256 since the short list took `[4,8,9]` pulled, `1794948335` / `1794949023` / `1794950438`); a 128-token chunk 25.9 ms on the card, `1794886832`; [log](performance-log.md#w2-the-kv-caches-chunk-write-as-whole-tiles-2026-11-17-card-0)); before, 4,025 tokens/s (block gathers read weights a column a request, 2026-11-14, card 0, `1794639138` / `1794641348` against 3,757 on the parent, `1794639831` / `1794640576`; 1,562 / 4,768 at 32 / 256 tokens, [log](performance-log.md#w2-block-gathers-read-a-weight-a-column-a-request-2026-11-14-card-0)); before, 3,799 tokens/s (the cheaper gather, 2026-11-14, card 0, `1794616637`, against 3,441 on the same build with the old record path, `1794617319`; 1,379 / 4,437 at 32 / 256 tokens, [log](performance-log.md#w2-a-cheaper-gather-the-send-ahead-kept-and-bs-code-placement-2026-11-14-card-0)); before, 3,552 tokens/s (performance contract with BF16 activations, `1794435175`; F32 activations 3,258, `1794435865`; reference 3,091, `1794292593`); 4,266 at 256 tokens (F32 activations 4,007). The "~2,150 since 2026-11-03" was the stream-ceiling probe's row, not a regression | TTFT 18.3 ms, ~6,600 tokens/s (performance) | 1.4x behind |
| GEMM `2048x8192x2048` | 49.3 TFLOPS F32 `A` x BF16 `B` HiFi4; 55.9 BF16-HiFi4, 56.0 BF16-HiFi2; 68.0 BF16 x BFP8 LoFi (session, slope-timed, a packed `A` whole in `SrcB` since 2026-11-10, card 0 `1794330574`, [log](performance-log.md#w1-a-packed-tile-whole-in-srcb-a-bf16-a-past-the-fp32-as-rate-2026-11-10-card-0)); 14.3 through Burn with an FP32 `B` | 204 BF16-HiFi2; 117 BF16-HiFi4; 315 BFP8-LoFi | 2.1-4.6x behind |
| GEMM `2048x2048x16384` | 55.3 / 69.8 / 77.1 TFLOPS (F32 `A` HiFi4 / BF16-HiFi2 / BF16 x BFP8 LoFi, as above; BF16-HiFi4 69.7); 30.6 through Burn. The performance-contract probe at its measured block (2026-11-15, card 0, `[8,4,9]`): **70.2 / 99.2** BF16-HiFi2 / BF16 x BFP8 LoFi with `A`'s reads inline beside the weight's column reads (`1794757820`; **70.5 / 100.0** since a gather row reads in one small loop, 2026-11-26, `1795725862`, the 2-D multicast `[7,8,7]` 82.7 / 89.4, `1795726139`, [log](performance-log.md#a-gather-row-in-one-small-loop-2026-11-26-card-0); the 2-D multicast, opt-in, **79.7 / 96.2** on 10x12, `1794757949`; [log](performance-log.md#w2-as-reads-inline-beside-a-weight-read-by-column-2026-11-15-card-0); against the [roofline](#roofline-a-products-tflops-on-one-p150): 21% / 15% of the Matrix Unit's peak on 120 tiles); before, 70.7 / 98.7 with the gathers reading the weight a column a request (`1794638523`, `[8,3,9]` / `[8,4,9]`, [log](performance-log.md#w2-block-gathers-read-a-weight-a-column-a-request-2026-11-14-card-0)), from 69.0 / 92.3 (the block choice made stable, five processes `1794628263`-`1794628816`, [log](performance-log.md#w2-a-stable-measured-block-choice-2026-11-14-card-0)); the 2-D multicast (opt-in) 79.3 / 95.3 on 10x12 (`1794638654`) | 122 / 74 / 192 (BF16-HiFi2 / BF16-HiFi4 / BFP8-LoFi) | 1.1-2.5x behind |
| Decode products, 24 layers + head, M=32, derived | 10.67 ms BF16 x BFP8 HiFi2, 10.68 LoFi, 17.33 the reference (probe sums, no prefetch, a packed `A` whole in `SrcB`, card 0 `1794332034`; 11.9 / 11.0 / 17.4 before, card 1 `1794257871`) | 7.34 ms BF16-HiFi2; 11.61 BF16-HiFi4; 6.41 BFP8-HiFi2; **4.22 BFP8-LoFi** | 1.7-2.5x behind; fidelity no longer binds, what does is not isolated |
| Decode products, 24 layers + head, M=1, a BF16 `A` (probe sums, no prefetch: each product packs its own row) | **6.99 ms** BF16 x BFP8 HiFi2 (FP32 `A` 7.00), 10.22 BF16 x BF16 HiFi2 (10.15): a BF16 row packed and prefetched since 2026-11-10, was 10.74 / 14.30 (card 0, `1794348097` against `1794332034`, [log](performance-log.md#w1-the-one-row-path-for-a-bf16-a-its-decode-products-at-the-fp32-as-step-2026-11-10-cards-0-and-1)) | — | — |
| Decode product rate, BF16-HiFi2, best | — | 453-479 GB/s (`down`, `gate\|up`, head) | — |
| Qwen3.5-4B decode, batch 1, ms a step ([log](performance-log.md#tt-metal-on-the-same-card-qwen35-4b-2026-11-09-card-1)) | **26.61** host-timed after a 32-token prompt, the Gated DeltaNet's rule one op a layer (qwen4-loop slice A, `1797313049` against 29.18 composed, `1797313235`, card 0, 2026-12-15: -8.8%; prefill 32 / 256 tokens 280 / 2,239 ms against 359 / 2,870, -22%; 491 ops a step against 851). Before: **34.10** host-timed (performance contract: BFP8 weights, the tied head the BF16 table its lookup reads, a BF16 KV cache, the greedy pick one op on the grid, since 2026-11-12, `1794520159`, [log](performance-log.md#w4-the-wide-vocabulary-greedy-pick-one-op-for-any-vocabulary-2026-11-12-cards-0-and-1); 54.71 with the pick in eight parts, `1794508679`; no Qwen quality gate yet); 62.49 reference (BF16-stored weights, eight-part pick, `1794295094`; not re-measured) | 38.0 on the card, 44-46 host-timed with a host argmax (`qwen36` path; BFP4 MLP, BFP8 rest, LoFi) | **ahead:** 0.90x tt-metal's card time, 0.74-0.77x its host time (W4) |
| Inkling 2 Mini decode, batch 1, ms a step ([log](performance-log.md#g22-a-convolutions-row-sum-and-a-column-in-a-chain-2026-11-30-card-0)) | about **55.0** with loop 2's slice 6, narrow weights laid by column on their own channels (`1797293679`-`1797294220`, 2026-12-15, -2.09%, [log](performance-log.md#inkling-2-mini-slice-6-narrow-weights-laid-by-column-on-their-own-channels-kept-2026-12-15-cards-0-and-1); the 56-token prefill 1,989 ms, +0.23%); about 56.2 with loop 2's slice 5, residency classes near in ops in separate bytes (`1797268809`-`1797269381`, 2026-12-14, -2.07%, [log](performance-log.md#inkling-2-mini-slice-5-residency-classes-near-in-ops-in-separate-bytes-kept-2026-12-14-cards-0-and-1); the 56-token prefill 1,984 ms, -0.02%); about 57.3 with loop 2's slice 4, the mixes' scaled short softmax over live rows (`1797185967`-`1797186687`, 2026-12-13, -1.32%, [log](performance-log.md#inkling-2-mini-slice-4-the-mixes-scaled-short-softmax-over-live-rows-kept-2026-12-13-cards-0-and-1); the 56-token prefill 1,984 ms, -0.12%); about 58.1 with loop 2's slice 2, norm rows moved, not repacked (`1797012436`-`1797017506`, 2026-12-11, -0.98%, [log](performance-log.md#inkling-2-mini-slice-2-norm-rows-moved-not-repacked-kept-2026-12-11-cards-0-and-1); the 56-token prefill 1,987 ms, -0.77%); about 58.6 with loop 2's card B4, a one-query step's position bias from gathered profile rows (`1796976200`-`1796976851`, 2026-12-11, -2.09%, [log](performance-log.md#inkling-2-mini-card-b4-a-one-query-steps-position-bias-from-gathered-profile-rows-kept-2026-12-11-cards-0-and-1); the 56-token prefill 2,002 ms, +0.06%); about 59.8 with loop 2's card B2, the head splits as a row move (E3a retried; `1796961297`-`1796961821`, 2026-12-11, -4.28%, [log](performance-log.md#inkling-2-mini-card-b2-head-splits-as-a-row-move-kept-2026-12-11-cards-0-and-1); the 56-token prefill 2,001 ms, -0.66%); about 62.5 with loop 2's slice 1, the router joined (`1796948158`-`1796948694`, 2026-12-11, -1.56%, [log](performance-log.md#inkling-2-mini-slice-1-the-router-joined-kept-2026-12-11-cards-0-and-1); the 56-token prefill 2,013 ms, -1.77%); about 64.1 with C2u on top (`1796877505`-`1796878016`, 2026-12-10); **65.11** with C2r and C2s, after the full gate set (`1796875628`); about 65.1 in C2s's ABBA (`1796866783`-`1796867299`), about **65.8** with C2r (`1796862542`-`1796863059`, 2026-12-10); **67.97** measured with P0, C8 and C2' together (`1796855561`, 2026-12-09); about 68 expected with C8 and C2' (-1.82 ms measured on P0's base); about **69.8** expected with C8 (its -1.38 ms measured before P0); **71.19** with P0's split-phase barriers on top of C6, the slice's first proof, C4, E2' and E1 (`1796834142`-`1796834828`; 73.18 without P0); 73.96 measured with C6, the vertical slice's first proof, C4 and E1 together (E1's ABBA, `1796808759`-`1796809283`; 75.29 without E1), about 73 expected with E2' on top; (each measured on its own, card 0, 2026-12-09: C4 -2.54 ms, 77.186 / 77.192 against 79.746 / 79.704, `1796788735`-`1796789261`; the slice -1.33 ms, `1796779397`-`1796779986`; [log](performance-log.md#inkling-2-mini-c4-the-moe-glue-as-one-element-wise-op-kept-2026-12-09-cards-0-and-1)); the combined step is measured by the next profile. **77.8** host-timed on `Tt`, card 0, 2026-12-09 (a decode step's KV write as one segment scatter, inkling-loop C6, 77.771 / 77.767 ABBA against 79.736 / 79.748, `1796762440`-`1796762984`: -2.47%, bit for bit; [log](performance-log.md#inkling-2-mini-c6-the-kv-write-as-one-op-kept-2026-12-09-cards-0-and-1)). Before: 79.7 host-timed on `Tt`, card 0, 2026-12-08 (the loop's baseline, `1796699037`/`1796699831`, drift with main; profiled `1796700390`: 85.35 ms a replay, 3,691 entries, barrier 19.5%, control 10.0%, floor 8.8 ms; [inkling-loop.md](../plans/inkling-loop.md)). Before: 78.9 host-timed on `Tt`, card 0 (a convolution's row sum and a column in a chain, G2.2, ABBA `1796058165`/`1796059569` against 80.8 with `TT_CHAIN_REACH=0`, `1796057695`/`1796060036`; 85.5 ms a replay on the card profiled, `1796058687`). Before: 80.8 (element-wise chains as single SFPU ops, `burn_tt::fusion::dag`, ABBA `1795991094`/`1795991571` against 85.1 with `TT_CHAIN_FUSION=0`, `1795990550`/`1795992031`). Before: **85.2** host-timed on `Tt`, **91.6** on `TtBackend`, with main `c25f94c` merged and B's read table read in place (85.19 / 85.15 and 91.59 / 91.64, `1795904760`/`1795906819`, against 85.61 / 92.07 with main's per-record table, `1795905803`, [log](performance-log.md#bs-read-table-read-in-place-the-merges-04-ms-back-2026-11-28-card-1)). Before the merge: 85.2 host-timed on `Tt` (the model's broadcasts left to the kernels' column broadcast, ABBA `1795846423`/`1795849542` against 91.5 (`1795847436`/`1795848487`); 93.3 ms a replay on the card profiled, `1795850562`, 3,625 entries); **91.6** on `TtBackend` (the same runs, against 97.9). Before: 91.5 host-timed on `Tt` (long lanewise SFPU programs built for a decode row's rows, ABBA `1795836509`/`1795839648` against 94.6 (`1795837556`/`1795838596`); 100.2 ms a replay on the card profiled, `1795840706`); **97.9** on `TtBackend` (the same runs, against 101.0). Before: 94.6 host-timed on `Tt` (`Fusion<TtBackend>`, the QK L2 clips one fused op, ABBA `1795824722`/`1795827886` against 101.6 (`1795825771`/`1795826838`); 103.4 ms a replay on the card profiled, `1795828937`); **101.0** on `TtBackend` (its BF16 embedding no longer widened, the same runs, against 108.5). Before: 108.5 (attention with its bias and sinks one op a key/value head, ABBA `1795807020`/`1795809880` against 122.5 (`1795808777`/`1795809317`); 116.6 ms on the card profiled, `1795810421`. Before it: 122.5 (performance contract with **BFP4 experts**, routed: top-k on the card once a visit, each token's products reading its 8 experts' blocks, bit for bit the dense form; BFP8 projections, BF16 tables and KV cache, F32 router; traced with L1 residency in a 96 KiB region above `DATA`, card 1, 2026-11-27, ABBA `1795796855`/`1795799265` against 125.6 (`1795798187`/`1795798713`), itself ABBA against 139.0 (`1795791567`/`1795793222` against `1795792135`/`1795792673`); 131.7 ms on the card profiled, `1795799810`; the router ~8.7 ms); 139.0 with the region above `DATA` (ABBA `1795768287`/`1795769897` against 143.1 with the region at `DATA`'s top, which holds 0 bytes here (`1795768818`/`1795769352`, [log](performance-log.md#inkling-2-mini-a-residency-region-above-data-2026-11-27-card-1)); 150.2 ms on the card profiled, `1795759175`; before, 143.2 (2026-11-26, `1795719446`/`1795719993`, 146.2 without residency); the MoE ~44 ms, the router 25.9 of it, `1795711095`). From 312.1 dense (`1795647097`). Quality, routed: top-1 92.19% / top-5 99.22% against HuggingFace, PCC 0.99969 against its emulated values (`1795711926`, the dense form's; the format's own top-1 91.41%). BFP8 experts run eagerly only: top-1 99.22% / top-5 100%, PCC 0.9992, `1795656360` | not run by tt-metal | op count (4,199 ops): the attention residuals (~9.3 ms, one op ~4-5 to gain), element-wise chains (the experts' activation ~3.1, the message gates ~4.4: one or two ops each since G2.1, −4.3 ms), the short convolutions (~4.8; `cat` and one chain op since G2.2, −1.9 ms); the routed products' fixed costs ([inkling-speed.md](../plans/inkling-speed.md) 4e) |

### Model ladder: now against target

Pretrained models, batch 1, F32, release, medians, burn-flex timed in the same run (`silicon_bench_models`; method and
conditions in the [log](performance-log.md#model-ladder-real-models-on-the-card-2026-10-12-cards-0-and-1)). Update a
row in place when its fix lands, add the run ID, and keep the old row in the log. Work items: [roadmap](../plans/roadmap.md) tracks W1-W6.

| Workload | burn-flex | Now (run) | Slowdown | Target | Roadmap item |
|---|--:|--:|--:|---|---|
| ResNet-18 forward, 224x224 (card 1), one tile (default) | 156.9 ms | 782.3 ms (2026-10-14, `1791996580`) | 5.0x | at or below burn-flex | 2 (done), then the default tile choice |
| ResNet-18 forward, 224x224 (card 1), every tile, `TT_SPREAD=work:64:4` | 155.5 ms | 145.9 ms (2026-10-27, `1793119700`, `1793119618`) | 0.94x | **met** | default tile choice |
| ViT-Tiny forward, 224x224 (card 1), every tile, `work:64:4` | 106.0-107.1 ms | 116.2 ms (2026-10-27, `1793119700`, `1793119618`) | 1.09x | at or below burn-flex | 9 (done), then the default tile choice |
| SmolLM2-135M decode step, lookup excluded (card 1), every tile, `work:64:4` | 26.5 ms | 86.5 ms (`1792019882`) | 3.3x | at or below burn-flex | 9 (attention), then the default tile choice |
| SmolLM2-135M embedding lookup, one token (card 0) | not measured | 260 us (`1791851940`) | n/a | milliseconds: **met** for F32 | 1 |
| SmolLM2-135M decode step from a token id, lookup included (card 0) | 26.4 ms | 623 ms (`1791852097`) | 23.6x | at or below burn-flex | 3 |
| SmolLM2-135M BF16 decoded token, six layers, lookup included (card 0) | not measured | 37.5 s (`1791848957`) | n/a | no slower than F32 | 5 |
| ViT-Tiny forward, 224x224, every tile (`TT_TILES=all`), traced replay | 106.0-107.1 ms | **7.89 ms** (card 1, 2026-10-27, `1793119700`, `1793119618`); 8.32 on card 0 (2026-10-25, `1792963996`) | 0.07x | **met** (one tile: "Trace segmentation") | 6 |
| SmolLM2-135M decode step, lookup excluded, every tile (`TT_TILES=all`), BF16 weights, traced, 32 / 128 / 256-token generations | 26.5 / 29.1 / 30.5 ms | **6.92 / 7.47 / 8.14 ms** (card 0, 2026-10-27, `1793059270`, [log](performance-log.md#the-decode-and-prefill-streams-merged-2026-10-27-card-0)) | 0.26x | **met** | 6 |
| SmolLM2-135M prefill of 256 tokens (card 1), every tile (`TT_TILES=all`), one traced chunk | 1,098.2 ms | 73.1 ms (`1792036724`; 32 / 64 / 128-token chunks 34.8 / 38.7 / 49.7) | 0.07x | **met** | 6 |
| ResNet-18 forward, 224x224, every tile (`TT_TILES=all`), traced replay | 155.5 ms | **12.90 ms** (card 1, 2026-10-27, `1793119700`, `1793119618`); 12.72 on card 0 at `38f87a6` (`1793129414`) | 0.08x | **met** (one tile does not capture: "Trace segmentation") | 6 |
| SmolLM2-135M generation (card 1), every tile, `TracedGenerator`, 512-position cache: 256-token prompt + 64 tokens, ids in, logits out | 3,015 ms (step 31.57; 32-token prompt 1,866, step 26.75) | **1,795 ms** (step 27.31; 32-token prompt **1,688**, step 26.13; `1792078489`) | 0.60x (0.90x at 32 tokens) | **met** at every prompt length measured | 6 (left: the whole-cache write, longer chunks) |
| SmolLM2-1.7B-Instruct decode step (card 1), every tile, traced, 512-position cache, 32 / 128 / 256-token prompt | 294.4 / 307.8 / 334.7 ms | **Performance contract (the inference default, BFP8 weights, BF16 activations into the products, one BF16 tied table, a BF16 KV cache): 7.84 / 8.31 / 8.85 ms** (128 tokens/s; 2026-11-12, `1794506197`, [log](performance-log.md#w1-a-bf16-kv-cache-the-performance-contracts-default-2026-11-12-cards-0-and-1); the F32 cache, `TT_KV_CACHE=f32`, 7.70 / 8.24 / 8.85 the same day, `1794501712`; at 8,192 positions the BF16 cache 7.85 / 18.89 / 38.67 ms at 32 / 2,000 / 7,992-token prompts against 7.71 / 19.44 / 43.44, `1794507634`, `1794504384`; one F32 cache, 7.68 / 8.21 / 8.85, `1794462559`, [log](performance-log.md#w1-the-bf16-defects-fixed-the-bf16-lookup-and-one-tied-table-2026-11-12-cards-0-and-1); the untied BFP8 head, the two-copy option, 7.52 / 8.03 / 8.70, `1794463218`; before, 2026-11-11: 7.52 / 8.01 / 8.64, `1794435175`). Reference contract (weights stored BF16, the F32 model's values, bit for bit): **9.90 / 10.95 ms** at 32 / 256 tokens (101 tokens/s), the default even deal (2026-11-07, mean of the medians of `1794024534`, `1794025139`, `1794025528`; `TT_EVEN_DEAL=0` 10.14 / 11.18; [log](performance-log.md#the-even-deal-the-default-a-17b-decode-step-1014---990-ms-2026-11-07-cards-0-and-1)). Weights stored F32, dated: 16.79 / 17.19 / 18.09 ms (2026-10-26, card 0, `1793002966`, [log](performance-log.md#re-tuned-for-bf16-weights-2026-10-26-card-0)) | 0.03x | **met**; next, 90-95% of GDDR's bandwidth over the step ([roofline](#roofline-smollm2-17b-f32-one-card)) | 2b ([decode-bytes-in-flight.md](../plans/decode-bytes-in-flight.md)): products bound by their reads in flight ([log](performance-log.md#a-decode-products-pipeline-metered-from-inside-read-bound-by-its-reads-in-flight-2026-11-02-cards-0-and-1)) |
| SmolLM2-1.7B-Instruct prefill (card 1), every tile, traced, BF16 weights, 32 / 128 / 256 tokens | 6.0 / 19.0 / 21.9 tokens/s | **1,075 / 3,040 / 3,827 tokens/s**, paged programs restored on the card (H15, 2026-11-01, `1793549551`, [log](performance-log.md#program-restores-on-the-card-paged-programs-copied-back-by-the-b-movers-2026-11-01-cards-0-and-1)). **Confirmed 2026-11-09:** 1,098 / 3,084 / 3,890 (`1794260351`); the ~1,090 / ~2,150 / ~2,090 quoted since 2026-11-03 were `traced_generation_stream_ceiling`'s rows (prefill in chunks of 64), not a regression ([log](performance-log.md#w1-bounded-the-performance-contract-on-this-stack-before-any-plumbing-2026-11-09-cards-0-and-1)) | 0.006x | **met**; next, the [roofline](#roofline-smollm2-17b-f32-one-card) (~12,000 tokens/s at 256) | roadmap W1, W2 |
| SmolLM2-1.7B-Instruct prefill at long context, every tile, traced, 8,192-position cache, 1,000-8,000 tokens | 1,847 s for 7,992 tokens and 8 more (`1792800061`, `generate_fixed` on the host) | **0.193 / 5.01 s** at 1,024 / 8,000 tokens (5,312 / 1,597 tokens/s; the default chunks `Shapes::for_cache`, 64-512 at 8,192 positions, performance contract, 2026-11-19, card 0, `1795063242`; at 2,048 positions, chunks to 1,024, 512 / 1,024 / 2,000 tokens 85.1 / 192.7 / 493.0 ms against 93.5 / 217.7 / 574.1 with `64,128,256`, ABBA `1795083035`-`1795087057`; [log](performance-log.md#w2-default-prefill-chunks-for-a-caches-length-2026-11-19-card-0)); before, 0.284 / 5.98 s at 1,000 / 7,992 (3,524 / 1,336 tokens/s; card 0, 2026-10-27, `1793060076`; card 1 with BF16 weights the same, `1793039593`; [log](performance-log.md#the-decode-and-prefill-streams-merged-2026-10-27-card-0)) | ~0.003x | **met** | mostly attention over the prefix (`pv`, the softmax's mask read once a head; [log](performance-log.md#the-long-prompt-softmax-a-column-read-once-a-run-the-statistics-in-the-passes-that-make-their-input-2026-10-26-card-0)) |
| Qwen3.5-4B decode step (card 1), every tile, traced, 32 / 256-token prompt | not measured | **Performance contract (BFP8 weights, the tied head the BF16 table, a BF16 KV cache, the greedy pick one op): 34.10 / 34.78 ms** (2026-11-12, `1794520159`, [log](performance-log.md#w4-the-wide-vocabulary-greedy-pick-one-op-for-any-vocabulary-2026-11-12-cards-0-and-1); with the pick in eight parts 54.71 / 55.40, `1794508679`; an F32 cache 54.43 / 54.83, `1794503679`, [log](performance-log.md#w1-a-bf16-kv-cache-the-performance-contracts-default-2026-11-12-cards-0-and-1); before it 54.47 / 54.86, `1794463906`; with the F32 table 56.93 / 57.29, 2026-11-10, `1794293972`; reference the same day 62.49 / 62.82, `1794295094`). Reference (BF16-stored weights): **62.48 / 62.84 ms**, the default even deal (2026-11-07, `1794027144`, `1794027958`). Where it goes (2026-11-08, profiled, `1794101823`, `1794105660`; [log](performance-log.md#qwen35-4bs-step-on-the-card-a-third-of-it-is-the-greedy-pick-the-even-deals-04-is-the-head-2026-11-08-cards-0-and-1)): ~21.4 ms the greedy pick (8 argmax parts; their slices' copies, it turned out; 153 us on the card since 2026-11-12), head 5.4-5.6 ms, weight products ~19.5 ms | n/a | ~2x the 17.5 ms BF16 roofline (new-architectures.md) | Track 1, new architectures |
| Traced rows for ViT-Tiny and SmolLM2 | n/a | not measured | n/a | measure once segmentation lands | 6 |

### Roofline: SmolLM2-1.7B, F32, one card

The ceiling the 1.7B rows above are working toward (2026-10-17; evidence and the product bench in the
[log](performance-log.md#the-17b-against-its-roofline-and-a-prefill-products-rate-2026-10-17-cards-0-and-1)). The
assumptions:
- **Bytes:** F32, 4 bytes a parameter. Decode moves 6.85 GB of weights plus the cache (32 key/value heads, 0.2 GB at
  512 positions).
- **Bandwidth:** 512 GB/s. Reads measure 469 across 120 tiles, so 14.8 ms is the weights' practical floor.
- **Compute:** ~166 TFLOPS, HiFi4 on 120 tiles, the most any card has usable. Derived (774 TFLOPS LoFi / 140 tiles / 1,350 MHz = 4,096 FLOP a cycle
  a tile, over four phases), not measured.
- **"Realistic":** 65% of the bandwidth, 45% of the compute.
- **Target for decode:** 90-95% of the bandwidth over the whole step: ~14.5-15.5 ms a 1.7B step
  ([decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md)). "Realistic" is a waypoint.
- **"Now" stores the weights BF16** (half these bytes, the F32 model's values bit for bit), so a decode below the F32
  theoretical is no contradiction.

| Case | Theoretical | Realistic | Now | Off realistic | What binds now |
|---|--:|--:|--:|--:|---|
| Decode, batch 1, ~512 positions (256-token prompt) | 13.8 ms | 25.0 ms | 10.95 ms (2026-11-07, see the decode row) | 0.44x | the small ops: at BFP8 (2026-11-26) the products read 402 GB/s in their spans, read-bound at their ideal deal, while 152 other ops take 2.7 ms of a 7.66 ms step and barriers 1.67 ([log](performance-log.md#review-d0-batch-1-decode-at-bfp8-what-binds-now-2026-11-26-card-0)); before, each product's reads in flight ([log](performance-log.md#a-decode-products-pipeline-metered-from-inside-read-bound-by-its-reads-in-flight-2026-11-02-cards-0-and-1)) |
| Decode, batch 1, short context (32-token prompt) | — | — | 9.90 ms (the same runs) | — | the same |
| Decode, batch 4-32 | 174-1,233 tokens/s | 132-863 tokens/s | not supported (batch 1 only) | — | no batched decode |
| Prefill, 64 tokens | 13.4 ms | 20.7 ms | ~30 ms (a 32-token prompt, 1,075 tokens/s, `1793549551`) | ~1.4x | a short chunk's products on few units ([log](performance-log.md#a-64-token-prefill-chunk-its-products-on-8-47-units-2026-10-31-card-1)) |
| Prefill, 256 tokens | 13.6 ms | 20.9 ms | ~67 ms (3,827 tokens/s, `1793549551`) | ~3.2x | the products' operand reuse (roadmap W2) |
| Prefill, 512-8,192 tokens | 13.8-209 ms | 23.8-464 ms | 1,000 tokens **284 ms**, 7,992 **5,984 ms** (card 1, `1793039593`) | ~13x at 7,992 | the products' gathers; attention over its prefix |

- **On 2026-10-17, decode's products alone ran near "realistic"** (22.8 ms at 347 GB/s, F32); the gap was the rest of the step.
- **On 2026-10-17, prefill's products were ~40x from compute-bound,** GDDR-bound only because they re-read their operands.

### Roofline: a product's TFLOPS on one p150

The compute ceiling the GEMM rows above work toward (2026-11-15). Derived, not measured:
- **A tile's Matrix Unit:** `MVMUL` multiplies 8x16 by 16x16 a cycle, 4,096 FLOP a cycle at one fidelity phase, one
  instruction a phase (`vendor/tt-isa-documentation/WormholeB0/TensixTile/TensixCoprocessor/MatrixUnit.md`; Wormhole's
  figures, whose ratios "broadly apply to Blackhole"). At 1,350 MHz, 5.53 TFLOPS a tile at LoFi.
- **120 tiles is the ceiling, on any card.** Harvesting always fuses off at least two of the 14 columns, so no
  Blackhole card has more than 120 usable Tensix tiles (these cards: 12 of 14 columns x 10, the mask `0xfff`). A
  figure over 140 tiles (the vendor's 774 TFLOPS FP8 is 4,096 FLOP x 1,350 MHz x 140) counts tiles no card can use;
  it is not a ceiling.
- **A K-tile pair** (32x32 by 32x32, 65,536 FLOP) takes 16 `MVMUL`s a phase: 11.9 ns at LoFi, 23.7 at HiFi2, a unit.

| Fidelity (phases) | A tile | 120 tiles (the most usable on any card; the peak) | 110 (tt-metal's compute grid, 11x10) |
|---|--:|--:|--:|
| LoFi (1) | 5.53 | **663.6** | 608.3 |
| HiFi2 (2) | 2.76 | **331.8** | 304.1 |
| HiFi3 (3) | 1.84 | 221.2 | 202.8 |
| HiFi4 (4) | 1.38 | 165.9 | 152.1 |

**Unresolved:** tt-metal's published 168.55 TFLOPS at HiFi4 on 11x10 ([parity](../plans/tt-metal-parity.md) §2.2)
is above this table's 152.1 for 110 tiles. Either its grid or clock differs from what §2.2 records, or a HiFi4
phase costs less than an `MVMUL` on Blackhole. Until a probe times `MVMUL` a phase on the card, the per-phase rows
are a model.

**H1, `[2048,2048]@[2048,16384]`** (137.4 GFLOP; 120 units, card 0, 2026-11-15, `[8,4,9]`; runs `1794757820`,
`1794757949`, `1794758100`):

| TFLOPS | BF16 x BF16 HiFi2 | BF16 x BFP8 LoFi |
|---|--:|--:|
| Matrix Unit peak, 120 tiles | 331.8 | 663.6 |
| GDDR floor, each operand read once and the F32 result written once (210 / 178 MB at 512 GB/s) | ~335 | ~395 |
| GDDR floor at today's reads alone (683 / 432 MB at 512 GB/s) | 103 | 163 |
| tt-metal's best GEMM, 11x10 (§2.2) | 239.5 | 472 |
| tt-metal, this shape (the GEMM row) | 122 | 192 |
| Ours with every gather skipped (the kernel's own ceiling) | 112-130 (34-39%) | 141-144 (21-22%) |
| Ours with every gather skipped, a deep `kq` (`[4,16,4]`, 2026-11-26, `1795711885`) | 183.9 (55%) | 209.7 (32%) |
| **Ours, default** | **70.5 (21%)** | **100.0 (15%)** |
| Ours, 2-D multicast (opt-in, 10x12) | 79.7 (24%) | 96.2 (14.5%) |
| Ours, 2-D multicast `[7,8,7]`, a gather row in one loop (opt-in, 10x12, 2026-11-26, `1795726139`) | 82.7 (25%) | 89.4 (13.5%) |

- **Past the gathers, the kernel binds.** With its operands free it runs a K-tile pair in 55-70 ns a unit against
  the Matrix Unit's 11.9-23.7, which is below tt-metal's delivered rate on this shape. Closing the reads alone reaches
  at most ~112-130 / ~143; tt-metal's 122 / 192 also needs the unpack, push and pack per pair cut.
- **What binds the kernel is its reload, then its packs** (K0 and K2, 2026-11-26;
  [log](performance-log.md#review-k2-the-instruction-census-the-reload-and-the-packs-bind-not-the-feed-2026-11-26-card-0)):
  with the gathers skipped T0 pushes ~15 words a K-tile pair, two thirds of them the reload's configuration switches;
  skipping the reload lifts the ceiling to **170.3 / 177.5** (from 111.0 / 138.2), after which T2's FP32 packs a chunk
  bind. Fewer pushed words alone (the pack under the `MOP`) bought nothing. The default (71 / 98) is read-bound and
  moved 0-2%.
- **The shape is compute-bound on paper** (a once-read GDDR floor at or above the peak), so the gap to the
  peak is the dataflow and the kernel, not bandwidth.

### Where each row is evidenced

| Scoreboard rows | Evidence in performance-log.md |
|---|---|
| Resident matrix chain | [Resident matrix chain benchmark](performance-log.md#resident-matrix-chain-benchmark-2026-10-06) |
| Matrix ELW equal-shape / row multiply | [M1 matrix elementwise comparison](performance-log.md#m1-matrix-elementwise-comparison-2026-10-06), [Direct matrix RHS broadcast comparison](performance-log.md#direct-matrix-rhs-broadcast-comparison-2026-10-06) |
| GDDR6 one tile, card reads/writes, in-flight cap | [GDDR6 through the data mover](performance-log.md#gddr6-through-the-data-mover), [GDDR and Ethernet remeasurement](performance-log.md#gddr-and-ethernet-remeasurement) |
| Ethernet wire, 800G | [Ethernet and 800G](performance-log.md#ethernet-and-800g) |
| Empty kernel B → T0–T2 → B | [Core path: B → T0/T1/T2](performance-log.md#core-path-b--t0t1t2) |
| Device busy, MNIST and transformer ms/step | [Streaming ownership rollout](performance-log.md#streaming-ownership-rollout), [Change log](performance-log.md#change-log) |
| Streaming traced/fresh sweeps | [Overlap thresholds for NC ownership](performance-log.md#overlap-thresholds-for-nc-ownership-run-1791079782-2026-10-04) |
| Operation baselines (BF16, packed, mesh) | [Native](performance-log.md#native-operation-baselines-2026-10-05), [BF16 and mesh](performance-log.md#bf16-and-mesh-operation-baselines-2026-10-05), [Packed BF16](performance-log.md#packed-bf16-update-2026-10-05) |
| Accurate matmul against the fast one | [Accurate matmul cost](performance-log.md#accurate-matmul-cost-2026-10-12-card-0) |
| Exact matmul against the fast one | [Exact matmul cost](performance-log.md#exact-matmul-cost-2026-10-11-card-0) |
| Model forward passes (ResNet-18, ViT-Tiny, SmolLM2) | [Model ladder](performance-log.md#model-ladder-real-models-on-the-card-2026-10-12-cards-0-and-1); ResNet-18 since: [Chunk-free convolution and max pooling](performance-log.md#chunk-free-convolution-and-max-pooling-2026-10-14-cards-0-and-1) |
| Embedding lookup, SmolLM2 decode from a token id | [Row select](performance-log.md#row-select-an-embedding-lookup-without-staging-2026-10-13-card-0) |
| Traced generation (prefill buckets and decode over one cache) | [Traced generation, end to end](performance-log.md#traced-generation-end-to-end-2026-10-15-cards-0-and-1), [Decode length and trace size](performance-log.md#decode-length-and-trace-size-2026-10-15-cards-0-and-1), [SmolLM2-1.7B-Instruct](performance-log.md#smollm2-17b-instruct-on-the-card-2026-10-15-card-1), [A cache write of one row a head](performance-log.md#a-cache-write-of-one-row-a-head-2026-10-16-cards-0-and-1) |
| Roofline, matmul rate at prefill shapes, 1.7B prefill | [The 1.7B against its roofline](performance-log.md#the-17b-against-its-roofline-and-a-prefill-products-rate-2026-10-17-cards-0-and-1) |
| SFPU `gelu` kernel, `.ttinsn` push fusion | [`.ttinsn` push fusion](performance-log.md#ttinsn-push-fusion-precise-gelu-2026-10-10-card-0) |
| P2 K-blocking, R3 norm, Approx, X6 | [P2/R3](performance-log.md#p2-k-blocking-and-r3-norm-release-baselines-2026-10-10), [Approx transcendentals](performance-log.md#approx-transcendentals-per-tile-saving-2026-10-10-card-0), [X6](performance-log.md#x6-mover-niu-fast-path-2026-10-10-card-0) |

## Current architecture (streaming ownership)

Streaming ownership is the only GDDR compute scheduler.
The legacy wave, B-only pipeline and two-host-queue NC schedulers are removed.
`Session::enable_dram(b, nc)` requires both images; Burn rejects retired
`TT_EXECUTION` and `TT_SCATTER` settings rather than silently ignoring them.
`TT_PIPELINE=0` and `TT_BATCH=0` change overlap/waiting, not ownership.
Standalone transfer/control primitives and diagnostic movers remain available.
Known fresh-execution regressions are accepted to consolidate optimization work;
the historical rollout gate did **not** pass. Measurements in the
[Streaming ownership rollout](performance-log.md#streaming-ownership-rollout) log predate removal
and remain the legacy comparison baseline. Current sweeps compare serialized
versus overlapped streaming only.

## Where the overhead is

**Status:** this section is historical: its content dates from the 2026-10-03 measurements and before streaming
consolidation. Current bottlenecks are in the Scoreboard and Model ladder rows above and their log entries.

**Current (2026-10-03 measurements):** fresh multi-tile submission remains
host-bound; streaming overlap thresholds still need tuning for NC ownership;
small mover requests pay per-entry setup cost; Ethernet still stores/forwards
one transfer at a time. Concurrent B/NC timestamp exports can be unbalanced,
so host timing and ownership counters are the primary evidence. Streaming
ownership, traced overlap, DMA and asynchronous Burn dispatch are implemented.
The full-reduction addition (2026-10-04) is correctness-gated separately; the
scoreboard above has not been remeasured for it. Full `sum`/`mean` now always
use native SFPU arithmetic, including in exact mode. Exact-mode MNIST uploads
its 256-byte host-produced loss vector for the mean and reads back 4 bytes;
the old 5120-byte steady-state transfer budget is now 5380 bytes. The resident
transformer loss instead removes its 512-byte mean-input download. Mesh
reductions stage through L1 on chip 0 and are limited by L1/program capacity.

**Historical ranking (before streaming consolidation):**

1. Host submission in every op/transfer: about 100 µs per matmul and 3 µs
   per Ethernet send at that baseline.
2. Card-wide writes used only NoC0. NC now writes on NoC1: the current
   raw 120-tile write measurement is 389 GB/s.
3. Per-entry request setup: about 339 cycles, with 116 before touching NIU
   registers at that baseline. B/NC caches were later measured near 4 KiB.
4. Gather/compute/scatter were sequential. Fixed ownership now overlaps them
   where the scheduler selects depth two and storage permits reuse.
5. E1's single staging buffer and a host round trip per transfer remain.
6. Single-port write collapse was fixed by static VC1 (see below).
7. Per-role wake/setup and instruction-push cost remains a tuning target.

**Open issues:**

- [x] **8-bit counter hazard (fixed).** The mover's completion wait reads
  `NIU_MST_REQS_OUTSTANDING_ID`, which is 8 bits and wraps at 256 in flight. A list
  or an on-tile record (up to 65536 tiles) could be reported done before its data
  landed.
  - `noc::issue` now caps each transaction ID at `MAX_IN_FLIGHT` = 128
    (`tt_isa::noc::niu::InFlight`).
  - Waits are counted in the mover mailbox (`THROTTLE_STALLS`, `THROTTLE_CYCLES`).
    You can read them with `DataMover::throttle` or `Session::throttle`.
  - A session prints a `session:` warning the first time it sees waits, and again
    each time they double.
  - Benchmarks report the waits per run; traced lists carry a `THROTTLE` event.
  - Tests: `step49_in_flight` (500 requests in one list), and
    `silicon_bench_memory::gddr_in_flight` (300 requests per tile × 120 tiles on
    one channel, which must stay ≤ the channel's ceiling).
- [x] **Single-port writes (fixed by static VC 1).**
  - Before: 128 KiB write entries collapsed to 27–33 GB/s, and 16 KiB single-port
    writes varied from run to run.
  - After every request went to static VC 1, one port holds 62.9 GB/s at 64 KiB
    and 128 KiB (run 1790970443).
  - The single-port write path changed in nothing else: port hint 0 maps to port
    0 on NoC #0.
- [ ] **Per-request cost** (checklist 9.14). The detailed observations below
  are from the 2026-10-02 profile, before streaming consolidation and the
  direction-specialized images; removed symbols such as `dm::Peer` are historical.
  - **Where a 4 KiB read entry's ~350 cycles go** (2026-10-02). Measured with a
    temporary build stamping the wall clock between stages, about 8 cycles per
    stamp taken off:

    | Stage | Cycles |
    |---|--:|
    | Fetch the entry, record length, trace check | ~30 |
    | Decode and dispatch (`Entry::decode`) | ~88 |
    | Build the request (`Command::registers`) | ~110 |
    | In-flight cap check | ~14 |
    | Initiator-busy poll | ~9 |
    | The ten NIU register writes | ~10 |
    | Issue and read-back | ~6 |
    | Return and trace | ~47 |

  - **The NIU's MMIO is nearly free; the software around it is not.**
    `Command::registers` re-checks every request after `Descriptor::decode`
    has checked the whole move.
  - **Writing only the registers that change was tried and dropped.**
    - Every register reads back as written (`step51_nc_probe`, card 0).
    - But comparing against a copy cost more than the writes it saved: +21
      cycles per entry.
  - **The fixes so far:**
    - Moves are checked once per descriptor and issued from registers
      (`DramMove`, `issue_dram_on`): −40 cycles per entry.
    - **Records walk rows with a cursor.** A software division per gathered
      tile (32 steps) was more than half of a gathered tile's cost. Removing it
      halved matmul gathers.
    - **A record's plain moves skip the general entry path.** Each goes from
      `record::expand` through `Descriptor::decode` straight to the issue
      (`record_entry`), placed beside `issue`.
    - **The firmware divides in hardware** (6–33 cycles). The instruction gate
      had refused `div`/`rem` on the false belief that T2 lacks them; only T2's
      vector divide is missing. Transposed, broadcast and per-row divisions
      gain.
  - **Entry size matters.** Carrying a whole `dm::Mover` in an `Entry` variant
    made every decode about 100 cycles slower, as did decoding rare kinds out
    of line. Both were fixed by a one-byte `dm::Peer` and inline decode.
  - ~350 cycles per entry at any size up to 4 KiB.
  - **Re-measured 2026-10-13** ([read-loop probe](performance-log.md#read-loop-probe-what-the-interpreter-costs-per-read-entry-2026-10-13-card-0)):
    359 device cycles per read entry (64 B or 4 KiB), against 90-106 for a bare loop or a replay of host-encoded
    requests; `Entry::decode` + `DramMove` + issue alone is 189. The host-timed 0.48 us an entry is those 359 cycles
    plus ~0.21 us of list upload.
  - Each request rebuilds and writes ten NIU registers.
  - GATHER records expand into one ~4 KiB read per tile.
- [x] **Resident compute streams, fresh and traced** (checklist 9.15).
  B reads, resident T0–T2 compute and NC writes under batch credits, with one
  role generation per compatible region. Depth-two selection and backend
  retirement still need tuning; long row-sum chunks retain their ordered
  intermediate dependencies.
- [~] **The host queues units one at a time** (checklist 9.17): ~6 µs a unit
  an op, now ~3.4 (PCIe reads, separate barrier lists and program-memo misses
  gone). The rest is three posted writes and CPU work a unit: follow-ups are one
  list fanned out on the card or further reductions in fresh submission work.
  Trace replay is implemented. Low-level `KERNEL` remains for setup/control;
  GDDR compute uses resident streaming regions.
- [ ] **Ethernet moves one transfer at a time** per direction, store and forward
  through one buffer each way (checklist, Ethernet pipelining).
- [x] **Instruction-cache size:** ~4 KiB on B and NC (`probe_icache`).
- [ ] **Not yet measured:**
  - tile-to-tile L1 over the NoC (the mover has no op for it)
  - card 1 (`cargo xtask bench --device all`)
