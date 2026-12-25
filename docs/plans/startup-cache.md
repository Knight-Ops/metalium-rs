# Startup: a model's load and trace build, metered, packed on the host and kept across processes

Status: **in progress** (2026-12-08, cards 0 and 1, branch `qwen4-35b`). Phases 0-2 landed, and four items of the
trace build's plan ([trace-build.md](trace-build.md)): Qwen4-35B-A3B on two cards loads in 108.7 s (from ~400) and
builds in 214.7 s (from ~460; 388.8 before the trace-build items). Serving a model is a load (its weights stored on the
card) and a trace build (its steps captured). Both were redone from nothing by every process, for every model:

| Model | Load | Trace build |
|---|---|---|
| Qwen4-35B-A3B, two cards | ~400 s | ~460 s |
| Inkling 2 Mini, two cards (BFP8) | ~280 s | 200-370 s |
| Inkling 2 Mini, one card (BFP4) | 251 s | 123 s |
| SmolLM2-1.7B | 60-90 s | ~487-554 s of bench captures |

Everything here lives in the shared layers (`tt-layout`, `tt-kernels`, `burn-tt`, `tt-models`' loader and
`TracedGenerator`), so any model gets it; a model opts in at most. Nothing changes a stored bit or a trace word.

## Phase 0: the meter

- [x] `tt_kernels::startup` (re-exported as `burn_tt::startup`): spans of `Stage`s, exclusive and inclusive time and
  bytes, by thread (the caller decodes and queues; a card's server thread, `burn-tt tt:<n>`, uploads, packs and
  stores). Always on: the spans are a tensor, a capture or a product's question each.
- [x] Stages: `Load`, `Decode`, `HostCopy`, `Upload`, `Tilize`, `Pack`, `Deal`, `Wait` (a caller blocked on the
  server), `Build`, `WarmUp`, `Capture`, `Measure`, `Plan`, `Analyse`, `Store`.
- [x] Printed by the profile mode's `summary.md` and by the model gates (`step305_qwen4`, `step278_inkling`,
  `silicon_tp_qwen4`) after their load and build.
- [x] **Qwen4, first four layers, card 0** (run `1796661048`): load 45.7 s, of which the caller's checkpoint decode
  15.9 s (0.96 GB/s) and host copies 18.6 s (0.91 GB/s); the server's F32 upload 10 GB/s and the card's BFP pack 9.8 s.
  Build 121.7 s: the one-row-tile products' measured choice (`measure_thin`) 64.6 s of it (18 questions, each
  candidate captured, stored and replayed: 1,020 trace stores in a build of 9 captures), barrier analysis and store
  of the real captures ~20 s, residency planning 4.8 s, warm-ups 15.6 s.
- [x] Two cards (`silicon_tp_qwen4`) broken down the same way: [trace-build.md](trace-build.md) (run `1796678205`).
  Inkling (`step278_inkling`) is still to do.
- [x] The build taken apart further (2026-12-07, [trace-build.md](trace-build.md#the-meter-built-2026-12-07)):
  - `Analyse` into `Graph`, `Barriers` (`Footprints`, `Segments`, `Dependencies`, `Classes`, `Unread`) and `Prune`;
  - `Plan` into `ResidencyGraph`, `Rows` and `Period`;
  - `Store` into `Drain`, `Encode`, `StreamWrite` and `ProgramWrite`, with their bytes;
  - one `WarmUp` span a run;
  - a table of the traces stored, with their footprints and, under `TT_PROBE_TRACE_DIGEST=1`, a digest of their
    words;
  - build events: each warm-up and capture, with the tensors it kept (`burn_tt::kept_made`).

## Phase 1: measured choices kept across processes

- [x] `tt_kernels::cache`: one root (`$TT_CACHE_DIR`, else `$XDG_CACHE_HOME/metalium-rs`, else
  `~/.cache/metalium-rs`; `TT_CACHE=0` off) and a stable `Fingerprint` (FNV-1a over length-prefixed parts).
- [x] The measured block choices (`BlockQuestion`) and one-row-tile choices (`ThinQuestion`) are appended to
  `blocks/<fingerprint>.tsv` as they are decided, and read back by the next process at `Session::enable_dram`
  (silicon only). The fingerprint is the role, B and NC firmware images and `TT_OPERAND_REUSE`, `TT_PIPELINE`,
  `TT_BATCH`. A question is keyed by its `Debug` form; a line that does not parse is skipped; a failed measurement is
  never kept; `forget_measured` forgets what was read. A kept choice is one of bit-equivalent schedules (ADR 0005) and
  is checked to fit where it is asked, so a stale one costs speed, never bits.
- [x] **Qwen4, first four layers, card 0**, cold then warm with a fresh cache (runs `1796661382`, `1796661617`):
  build **120.3 -> 55.7 s**; the same distance to burn-flex (1.1771e-2), the same top-1 margin, decode 13.1 ms.
- [x] What an entry depends on, made whole (2026-12-08, `cache::build`): the fingerprint also folds in this build's
  source (`cache::SOURCE`, a hash of `tt-kernels`' and `tt-isa`'s sources made by `tt-kernels/build.rs`: the code
  that builds a product's programs, lists and candidates can change without the firmware images changing) and every
  `TT_*` variable set (`cache::knobs`, all but the runner's, the caches' own and the trace digest's; `TT_PROFILE` as
  set or not), replacing the three knobs. Any change to those sources makes the file miss once (Qwen4's four layers:
  ~+65 s, once). The file in use is printed in the startup report (`Block choices: ...`, with what was read and
  kept) and named in every `BENCH` result (`block_cache`); `cargo xtask bench-diff` lists a pair whose files differ.
  Not in it: which card (a choice measured on card 0 is used on card 1, checked to fit there).
  - Measuring again re-rolls near-ties: one build measured Qwen4's four layers twice into fresh files and 3 of 18
    one-row choices differed (runs `1796695350`, `1796695590`); the block choices did not. Bits and the logits'
    distance are the same either way, but the trace words are not, so a new file changes the digests.
  - `TT_BLOCK_CHOICES=<file>` pins a file whatever the fingerprint, for comparing a code change's trace words
    with the same choices (the report says it is pinned). Pinned to the 2026-12-07 file, today's build gave the
    baseline's three digests (run `1796695804`).
- [ ] The 1.7B bench's captures and the batch-32 build (44 min, roadmap) measured cold and warm.

## Phase 1a: a measured product's fastest candidates kept across builds (2026-12-24)

A choice is kept for its own build of the kernels, so any change to their source searched again for every product.

- [x] `tt_kernels::shortlist`: a full search also keeps its five fastest candidates, and the best of each kind (unshared,
  pulled, blocked), with their times, in `shortlists/<fingerprint>.tsv`. Its fingerprint is the firmware's, the knobs'
  and that of `tt-isa` and the files that make a product's programs and jobs (`build.rs`, `PRODUCT`). Of the 195 commits
  to the kernels, `tt-isa` and the firmware from 2026-12-08 to 12-24, 151 leave those alone.
- [x] Another build times the list alone, and a multi-row product climbs from its fastest. If every candidate takes the
  time it took, within 10%, the fastest is the choice. If one does not, the code under the product changed: it is
  searched in full, and the new times kept. An answered list keeps its first times, so drifts do not add up.
- [x] Why the list is checked and not trusted, and why its choice is not kept as it was (searches of one product by two
  runs, read from the logs of the card runs of 2026-12-24, 01:21 on): the earlier choice is not among the later one's
  five fastest in 15 of 241 multi-row pairs. The earlier five hold the later choice in 95 of 100, and one within 5.8% of
  it in 98; what is left is products whose full search ends on another peak from run to run. Before that date a
  candidate could be timed far too fast (a 30 x 312 x 208 product at 3.56 us for ~1,150), and a list trusted would have
  kept such a choice for good.
- [x] What it can miss: a change outside the fingerprint (`session.rs`, `tensor.rs`) that makes a candidate off the list
  faster and moves none on it. An empty `TT_CACHE_DIR` searches in full.
- [x] The startup report counts the products a shortlist answered beside those measured.
- [x] Gate (ttsim, the gate's own scores for times): `step245_measured_block::another_build_times_an_earlier_one_s_fastest_alone`,
  a multi-row and a one-tile-row product, each build its own process: fewer candidates, the full search's choice, the
  same bits. Controls: one candidate off its time, and another fingerprint, each searched in full.
- [x] On cards, the whole Qwen4 server at 131,072 positions (2026-12-25, [log](../learnings/performance-log.md#qwen4-35b-a3b-a-servers-start-cold-after-a-kernel-change-and-warm-2026-12-25-cards-0-and-1)):
  trace build 449.6 -> **331.7 s** with an earlier start's lists, measuring 166.0 -> 46.3 s. All 14 products answered by
  their lists; the same text and step time. One run each, of the same binary.
- [ ] The same after a change to the kernels that leaves the fingerprint alone.

## Phase 1b: residency plans kept across processes (2026-12-24)

Every step a build captures runs its graph twice after the warm-up: a plan pass, which decides what lives in L1, and
the capture that applies the plan. The plan pass is about half of a warm build's capture time.

- [x] `tt_kernels::plan_store`: a plan (`residency::Applied`) in one file, `plans/<fingerprint>/<name>.plan` under the
  cache root. It names tensors by their place in the capture's allocations, so it holds at other GDDR addresses. The
  fingerprint is the block choices' (source, knobs, firmware) with the toolchain's hasher; the name is the caller's
  (`SharedStateTraces::set_plan_name`, `PairStateTraces::set_plan_name`: the model's type, the stage or set, the step's
  key, the contract, every input's and state's shape and dtype) with the session's residency settings and units.
  A dummy card's plans are kept apart from a card's.
- [x] Named by `TracedGenerator`, `TracedPipeline`, the batched generator and Muse Glimmer's `Traced` (one card, or the
  pair).
- [x] A kept plan is applied as one of the same process is: every op's moves held to the plan's before it is queued, the
  whole capture at its end, and refused by name if it is another graph's. The caller then plans again and the file is
  replaced. `Applied::verify` also refuses a plan that keeps in L1 a tensor this capture returns, or the other card's
  E1 moves: neither shows in the streams, so a later build's graph could differ in it alone.
- [x] On a mesh both cards' plans are used or neither's: a card whose file is lost would capture plainly, slower, with
  nothing said. A card whose plan pass found nothing says so in a `.none` file.
- [x] A capture applying a plan pauses to make the constants its plan pass would have (a short softmax's mask, a zero
  row, a constant row's packed twin; data movement alone). Without it Qwen4's step was refused at op 147 of a warm
  start. Bounded attention's constants are uploads, not data movement: the eager pass makes them first.
- [x] Gates (ttsim): `step219_residency_decode::a_plan_kept_by_name_is_applied_by_a_later_process` (another session,
  other addresses, one capture, bit for bit; controls: no store, another name, another setting, another graph) and
  `::a_kept_plan_s_capture_makes_the_constants_its_plan_pass_made` (fails with the pause refused). Unit tests: the
  file's round trip, every truncation and one flipped bit a byte a miss, `verify`'s two new refusals.
- [x] On dummy cards (performance contract; host time of the trace build alone, one run each, no card):

  | Build | Caches off | Cold | Kept plans |
  |---|--:|--:|--:|
  | Qwen4, 4 layers, 10,240 positions, a 2,048-row chunk, one card | 43.9 s | 43.5 s | **27.3 s** |
  | The same, two cards, a stage each | 38.1 s | 38.3 s | **25.5 s** |
  | Inkling, 6 layers, 2,048 positions, a 512-row chunk, one card | 60.3 s | 53.5 s | **36.9 s** |
  | Muse Glimmer, 4 layers, 8,640 positions, a 960-row chunk, one card | 9.8 s | 10.3 s | **6.8 s** |

  A cold build's digests equal a build's with caches off. Warm, every decode step's digest is the cold one, and so are
  Glimmer's two traces and both Qwen4 stages' chunks. The one-card chunks' are not, nor Qwen4's catch-up's: their
  tensors lie at other addresses (Qwen4's chunk then has 298 barriers for 304, Inkling's 860 for 860). Each unit's
  entries of every kind but waits are equal in all those compared (Qwen4 on one card, Inkling).
- [x] A warm start of a whole model on cards (Qwen4 at 131,072 positions, 2026-12-25, one run each,
  [log](../learnings/performance-log.md#qwen4-35b-a3b-a-servers-start-cold-after-a-kernel-change-and-warm-2026-12-25-cards-0-and-1)): ready in 547 -> **288 s**, trace build 449.6 -> **204.4 s**; the same
  text, first text after 10,048 tokens 6.90 / 6.85 s, 57.0 / 57.2 ms a token.
- [ ] Old plans are never deleted: 19 MB a build of the kernels for the whole of Qwen4 at 131,072 positions.

## Phase 2: weights packed on the host, uploaded packed

- [x] `tt_layout::bfp`: the card's BFP packer on the host, bit for bit (BF16 truncation, the group's largest raw
  exponent, BFP8 magnitudes rounded half away from zero and clamped, BFP4/2 truncated, a zero magnitude unsigned),
  in integer shifts; unit tests hold it to `step92`'s independent f64 oracle on its measured tile and random tiles.
- [x] `Session::upload_bfp`: packed into the pinned staging ring (threads, as the F32 tilize) and moved by
  `tensor::host_packed_upload_jobs`: B brings a batch in (`HOST_READ`), NC writes each tile to its slot (`WRITE`, the
  entry `bfp::compress` scatters with), so interleaved and by-column weights alike; through the BAR without host
  memory. No firmware change.
- [x] Gate `step306_packed_upload`: every slot's bytes equal `store_bfp`'s over an F32 upload, BFP8/4/2, both layouts,
  DMA and BAR, ragged and multi-batch shapes; a perturbed packing differs. ttsim and card 0.
- [x] `TtTensor::with_storage` of a host-only F32 tensor packs on the host (`Engine::upload_bfp`, every engine and
  `tt_tests::burn_device`'s ttsim engine): `step306`'s Burn test checks the decoded bits against the card-packed path
  and that exactly the packed tiles were uploaded.
- [x] Burn conformance unchanged (`cargo xtask conformance --release`: 2973 passed, 52 expected failures, 0 unexpected).
- [x] Load measured: Qwen4 first four layers, card 0 (run `1796662284`): **46.0 -> 26.3 s**, upload 15.8 -> 6.3 GB,
  the card's packing 9.8 -> 2.1 s, host copies 18.6 -> 4.2 s; the same distance to burn-flex. Gates `step95`, `step240`,
  `step96`, `step12_mnist` pass on card 0. What is left is the caller's decode, 16.6 s at 0.93 GB/s.
- [x] Two cards: the expert deal on the host. `burn_tt::tp::place_experts` of a host-only matrix records the deal
  (`TtTensor::deal_on_upload`) instead of uploading it; its first upload (`with_storage`, packed, or a plain F32
  upload) is `Engine::store_experts`, which on `TpEngine` sends each card only its half and names it
  `Placed::Experts`, as `place_by_expert` does (one card: the whole matrix, as before). Model code is unchanged.
  Gate `step302_tp_experts::experts_dealt_on_the_host_are_the_one_card_oracles_bit_for_bit` (ttsim's two chips, F32 and
  BFP8), and its model MoE-layer test now takes the deferred deal.
- [x] Two cards on silicon: `silicon_tp_qwen4` four layers bit for bit the one-card oracle (run `1796663938`, load
  26.1 s, the gate 188 s from 309 s).
- [x] The decode measured: Qwen4's four layers load 26.3 -> **15.6 s** (decode 16.6 -> 5.7 s; run `1796662980`);
  Inkling 2 Mini on one card, BFP4, load 251 -> **62.8 s** with the same agreement (run `1796663086`).
- [x] The whole Qwen4 model on two cards (runs `1796664141`, `1796665719`): load ~400 -> 192.4 -> **108.7 s**, build
  ~460 -> 385.5 s, the gate 1,608 -> 1,233 s; the same agreement and decode step. The second step: `ExpertLayout::lay_out`
  in parallel, and a card's column half packed where it lies (`Session::upload_bfp_part`, `step306`'s part test).
- [x] The two-card build profiled ([trace-build.md](trace-build.md), run `1796678205`, build 388.8 s):
  - analysis 121.7 s, of which `Dependencies` 78.2 and `Footprints` 23.6;
  - store 74.4 s, of which the BAR writes 48.8 (7.06 GB at 0.14 GB/s) and host encoding 24.8;
  - both cards one after the other on one thread;
  - warm-ups 72.7 s that keep no tensor.

  The ranked plan is there.
- [ ] Inkling's experts-first ordering re-measured ([inkling-2-mini.md](inkling-2-mini.md)).
- [x] The decode side of the load, in parallel and without per-expert copies: `fp8::dequantize_blocks_transposed`
  (an E4M3 table, block scales, written transposed into its place) for Qwen4's `ExpertBank::dense`; Inkling's
  `ExpertBank::dense` fused the same way for NVFP4 and MXFP8 (a rounded bank keeps the per-expert path); the
  shard loader's BF16/F32 decode and `Linear` transpose in parallel. Each held to the previous path bit for bit by a
  unit test (`fp8`, `qwen4::experts`, `inkling`).
- [x] The packer and the FP8 decode vectorised (2026-12-24), every byte as before: `tt_layout::bfp::pack_tiles` packs a
  tile in ~1.0 us a thread from 6.4-8.7 (held to `pack_tile`, still the reference, over every BF16 value under every
  group exponent within its rounding's reach); `fp8::dequantize_blocks_transposed` decodes by arithmetic, not a table,
  32x32 values at a time. Qwen4's first four layers on a dummy card, two runs each, alternated: load 18.8-20.4 ->
  **13.7-14.8 s**, packing 5.6-6.5 -> 1.9-2.0 s, decode 7.4-8.4 -> 4.8-5.2 s, every trace's digest the same. Not timed
  on cards. Walking the transpose in squares without the arithmetic decode gained nothing at Qwen4's expert shapes.
- [x] An F32, BF16 or F16 host tensor's upload shares its buffer with the device's server thread (2026-12-24); it was
  copied twice first, 3.9 GB in 4.2-5.1 s of the same four layers' load, now none. Load 13.0 -> **10.3 s** and, on a
  busier host, 23.8 -> 19.0 s (dummy card, alternated), every trace's digest the same.
  Both changes against main (`7816875c`), three runs each, alternated: load 18.3 / 18.5 / 21.7 -> **10.8 / 10.9 / 10.9 s**.
- [ ] Further: dequantised straight into the packer's tiles, without the whole F32 matrices (`ExpertLayout::lay_out`
  and the halves' column copy remain).
- [ ] BF16 tables and by-column BF16 weights through the DMA (zero-copy H1/H4), and `widened_on_host`'s upload
  deferred to the storing (zero-copy H2) without marking the cast host-computed.

## Phase 3: packed-weight snapshots (the warm load)

- [ ] Only if Phase 2's meter shows the decode and pack still worth skipping: each parameter's packed per-card bytes
  and placement saved under `weights/<model key>/` (the key: model and config, the `PINS.toml` digests, the storage
  plan, the contract, the layout and the firmware fingerprint), and a lazy skeleton filled from them.

## Phase 4: the trace build

Moved to [trace-build.md](trace-build.md): measured by stage on Qwen4 (four layers on card 0, the whole model on two
cards), and a ranked plan. In order:

1. [x] (m) both cards' end of capture at once;
2. [x] (a) trace streams stored by the card's DMA, encoded into the staging ring;
3. [x] (p) plan-pass traces that are dropped never analysed or stored;
4. [x] (b) barrier analysis per entry and in parallel;
5. [-] (c) warm-ups only where they make something: killed, they change trace words;
6. (d) traces resident on demand;
7. (e) trace snapshots;
8. (f) per-replay streaming from the host, bounded and not to be built;
9. [x] (g) a server thread a card for a mesh pair (2026-12-25; not yet timed on cards).

With 1-4 (2026-12-08, every digest unchanged): the whole model on two cards builds in 214.7 s (from 388.8, run
`1796692541`), its first four layers on card 0 in 36.3 s (from 56.5, run `1796692286`).

- [ ] (e) Trace snapshots, for what (m), (a), (p) and (b) left: the warm-ups and the captures' own run, ~215 s on two
  cards. Traces hold absolute GDDR, L1 and NoC addresses, so a snapshot
  is valid only where every placement is reproduced (Phase 3's fixed placements), and is refused otherwise. ttsim
  first, with a perturbed placement as the negative control.
