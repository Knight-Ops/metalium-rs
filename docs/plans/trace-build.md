# Trace build: where a build's time goes, and what to cut first

Status: **(m), (a), (p) and (b) landed; (c) measured and killed** (2026-12-08, cards 0 and 1, branch `qwen4-35b`).
Split out of [startup-cache.md](startup-cache.md) Phase 4. Qwen4-35B-A3B's two-card build is **388.8 -> 214.7 s**,
its first four layers on card 0 **56.5 -> 36.3 s**, every trace's digest unchanged (see "Results" below). What is
left is the warm-ups (72 s on two cards, which the trace words need) and the captures' own run and host build.

Everything here lives in the shared layers (`tt-kernels`, `burn-tt`, `tt-models`' `TracedGenerator`), so Qwen4,
Inkling 2 Mini, SmolLM2/Llama and Qwen3.5 all get it. The rules for every item:

- **No trace word changes.** Each capture's digest stays equal; see "How a change is accepted" below.
- **No decode step gets slower.** Build time is never bought with step time, GDDR in a default, or a default.

## The meter (built 2026-12-07)

`tt_kernels::startup` (re-exported as `burn_tt::startup`) now takes the build apart further:

- **`Analyse`** is a parent of three stages:
  - `Graph`: the L2 graph, built in plan passes only.
  - `Barriers` (`barriers::analyse`), itself split into `Footprints`, `Segments`, `Dependencies`, `Classes` and
    `Unread`.
  - `Prune`.
- **`Plan`** contains `ResidencyGraph` and `Rows`, with `Period` inside `Rows`.
- **`Store`** is split into:
  - `Drain`: the capture's own run.
  - `Encode`: stamps, chunk layout, section addresses and byte buffers.
  - `StreamWrite` and `ProgramWrite`: the BAR writes, with their bytes, so the report prints GB/s.
- **One `WarmUp` span per eager run.**
- **A "Traces stored" table**, one line per stored trace (`startup::TraceRecord`):
  - pass (plain, plan pass, planned), ops, units;
  - entries, padding and top-level entries, summed and on the fullest unit;
  - stream and program GDDR bytes;
  - programs on the fullest unit;
  - its Analyse and Store seconds.
- **A "Build events" table** (`startup::note`): each warm-up run and capture, timed, with the tensors it made and kept
  beside their sources (`burn_tt::kept_made`: a weight's plain transpose for a product, `TtTensor::derived`).
- **A digest of every stored trace, under `TT_PROBE_TRACE_DIGEST=1`.**
  - It is FNV-1a over each unit's stream and sections as captured, taken before the `PAIR_CALL` section addresses
    are filled in, so a region may move without changing the digest.
  - It also covers each unit's programs (address and words).
  - Two warm runs of `step305_qwen4` gave the same six digests (`1796677970`, `1796678090`), and so did two
    whole-model runs on two cards (`1796678205`, `1796679465`).
  - A cold run does not match. A block question measured inside a capture moves its allocations (`1796677764`): its
    Chunk(16) planned trace has the same entries but another digest. Compare warm runs only.
- **A host-only sweep:** `barriers::tests::barrier_analysis_by_capture_length` (`#[ignore]`) times each analysis
  stage as a capture grows, without a card.

## Measurements

All runs are release, under the performance contract, with block choices warm.

- **Qwen4, first four layers, card 0** (`step305_qwen4::the_first_four_layers_trace…`, runs `1796677970`,
  `1796678090`): build 56.5 / 56.6 s, max |flex - device| 1.1771e-2, decode 12.9 ms.
- **The whole model, two cards** (`silicon_tp_qwen4::the_whole_model…`, runs `1796678205` and `1796679465`): build
  388.8 / 390.2 s, top-1 94.53%, PCC 0.993082 (least 0.951759), decode median 81.88 / 81.90 ms. The table shows the
  first run; the repeat is within 1 s in every stage.

| Stage (server thread, seconds) | Four layers, card 0 | Whole model, two cards |
|---|--:|--:|
| Build (caller, inclusive) | 56.5 | 388.8 |
| Warm-ups (caller) | 15.7 (3 runs: Step 11.7, Chunk 8 1.5, Chunk 16 2.5) | 72.7 (Step 23.7, Chunk 8 17.4, Chunk 16 31.6) |
| Analyse | 11.7 | 121.7 |
| · Footprints | 2.7 | 23.6 |
| · Segments | 0.5 | 4.6 |
| · Dependencies | 4.7 | **78.2** |
| · Classes | 0.8 | 4.4 |
| · Unread | 0.4 | 4.0 |
| · Prune | 2.4 | 5.3 |
| · Graph (plan passes) | 0.06 | - |
| Plan (residency; one card only) | 4.9 (ResidencyGraph 2.1, Rows 0.8 of it Period 0.4, verify) | - |
| Store | 8.3 | 74.4 |
| · Drain | 0.03 | 0.4 |
| · Encode (host) | 1.3 | **24.8** |
| · StreamWrite (BAR) | 6.6: 0.95 GB at **0.14 GB/s** | **48.8**: 7.06 GB at 0.14 GB/s |
| · ProgramWrite (BAR) | 0.37: 0.05 GB | 0.37: 0.05 GB |
| Captures' remaining run and host build | ~16 | ~120 |

**What each capture stores.** Ops are counted before pruning merges any; streams and sections are summed over 120
units.

| Capture | Ops | Entries | Fullest unit | Streams | Programs | Analyse | Store |
|---|--:|--:|--:|--:|--:|--:|--:|
| Four layers, Step(64), plan pass / planned | 723 | 0.79 M / 0.69 M | 15.9 k | 26.9 / 23.4 MB | 5.3 MB | 0.33 / 0.31 s | 0.26 / 0.23 s |
| Four layers, Chunk(8), plan pass / planned | 8,593 | 5.23 M / 5.06 M | 1.47 M (47 MB) | 172.0 / 166.0 MB | 9.0 MB | 2.81 / 2.09 s | 1.48 / 1.45 s |
| Four layers, Chunk(16), plan pass / planned | 9,521 | 8.74 M / 8.42 M | 2.12 M (68 MB) | 287.0 / 276.4 MB | 11.7 MB | 3.24 / 2.97 s | 2.46 / 2.40 s |
| Whole model, Step(64), card 0 / 1 | 6,426 / 6,466 | 5.87 M | 133 k (4.5 MB) | 198.8 / 198.9 MB | 5.4 MB | 3.9 / 3.9 s | 1.8 / 1.9 s |
| Whole model, Chunk(8), card 0 / 1 | 23,926 / 23,966 | 35.9 M | 1.93 M (62.6 MB) | 1,188.6 MB each | 9.0 MB | 19.6 / 18.9 s | 11.8 / 11.9 s |
| Whole model, Chunk(16), card 0 / 1 | 34,806 / 34,846 | 64.7 M | 2.91 M (94.4 MB) | 2,140.5 / 2,141.0 MB | 11.7 MB | 37.1 / 38.3 s | 23.3 / 23.7 s |

### What the numbers say

1. **Store is the BAR.** On both runs, 80-90% of the trace-write time is `dram_write` at 0.14 GB/s. That is below
   the 0.226 GB/s ttsim-divergence row M recorded for the same uncached path, perhaps because of the readback fences.
   The card's DMA moves ~20 GB/s. The rest of Store is host encoding: 24.8 s on the whole model, for 7 GB. A
   zero-filled region-sized `Vec`, a `put` closure that copies one word at a time, a stream clone and `chunked` twice
   make it 0.28 GB/s.
2. **Analysis is roughly linear in entries, and `Dependencies` dominates.**
   - Seconds per million entries: 0.36 (four layers, Chunk 16), 0.57 (whole model, Chunk 16), 0.66 (whole model,
     Step). That is mild growth, a log factor from the segment maps as `touch` fragments them, not N².
   - In the host sweep, `Classes` is the one quadratic loop: 0.16 / 0.59 / 2.32 s at 500 / 1,000 / 2,000 ops when a
     whole run is pruned. On the models it is only 4.4 s, because kept barriers keep runs short.
   - One unplaceable move early in a capture makes `Dependencies` ~6x slower for the rest of it. `last_unknown` is
     never reset, so every later (op, unit) merges a U-entry map (sweep: 0.11 -> 0.63 s at 2,000 ops).
3. **On two cards, both cards' analysis and store run one after the other** on the TP engine's one thread
   (`Mesh::end_trace`, `tt-kernels/src/mesh.rs`). Each card's half is the same size, so half of 196 s is serial for no
   reason. Replay already runs the cards at once (`each_card`).
4. **One-card residency builds analyse and store every plan pass in full and then drop it.**
   - The plan pass is half the stored bytes: 486 of 949 MB.
   - On four layers that is 6.4 s of Analyse and 4.2 s of Store. Its Plan stays, since the plan pass exists to make
     it.
   - The TP engine refuses residency, so the two-card build has no plan passes.
5. **The warm-ups keep nothing on this model.** Kept transposes and derived tensors are 0 in every warm-up and
   capture, because a plain transpose is kept only for an F32-stored buffer, and Qwen4's weights are BFP8 and BF16.
   - Whatever the warm-ups prime is host-side or model-side, such as program builds, memos and a model's zero rows.
     The first run costs the most (four layers: Step 11.7 s, the chunks 1.5 and 2.5 s).
   - Whether a capture without them stores the same words, and how much of their time moves into the capture, is
     unmeasured. Item (c) measures it.
6. **(f), streaming traces from the host every step, fails by an order of magnitude.**
   - The step's stream is 199 MB a card (whole model) or 23.4 MB (four layers).
   - At ~21 GB/s of host DMA (`silicon_bench_host_dma`) that is 9.5 ms of an 81.9 ms step (11.6%), and 1.1 ms of a
     12.9 ms step (8.6%), against the 0.5% kill line.
   - That is before each unit's per-chunk PCIe latency, the link shared with Qwen4's per-step n-gram upload, or the
     firmware path it would need.
   - The 1.7B's `Step(64)` was 19.3 MB in October: 0.92 ms of its 16.8 ms step (5.5%).
   - It is recorded in [failed-approaches](../learnings/failed-approaches.md) as bounded and not built.
7. **A prefill lead, outside this plan.** One unit holds 23-25% of a Chunk trace's entries: 2.12 M of 8.74 M on four
   layers, 2.91 M of 64.7 M on the whole model, that is 94 MB of stream. At the measured ~0.3-0.9 µs an entry, that
   unit's B mover alone may bound a chunk replay. Find the op; it is not a build cost.

## Results (2026-12-08)

Runs with every item built: four layers on card 0 `1796692286` (and `1796690665` before the last two analysis
changes), the whole model on two cards `1796692541` (and `1796691018` before them). Every digest equals the
baseline's: the four layers' three planned traces (`2256b4ee7e172b81`, `34499dc0668a3ff7`, `7b796ee56dce9a92`) and
the whole model's six. Accuracy is the same (max |flex - device| 1.1771e-2; top-1 94.53%, PCC 0.993082).

| Seconds (server thread; on two cards each card's thread) | Four layers, before | after | Whole model, before | after (each card) |
|---|--:|--:|--:|--:|
| Build | 56.5 | **36.3** | 388.8 | **214.7** |
| Warm-ups | 15.7 | 15.6 | 72.7 | 72.3 |
| Analyse | 11.7 | 2.2 | 121.7 (both cards) | 14.5 |
| · Dependencies | 4.7 | 0.6 | 78.2 | 7.3 |
| · Footprints | 2.7 | 0.4 | 23.6 | 1.5 |
| Store | 8.3 | 0.76 | 74.4 (both cards) | 11.4 / 10.6 |
| · StreamWrite (host time) | 6.6 | 0.07 | 48.8 | 1.6 / 0.75 |
| · Encode (rest of host) | 1.3 | 0.47 | 24.8 | 9.0 (then made parallel: four layers 0.38) |
| Plan-pass traces stored | 3 of 6 | 0 | - | - |

- **(m)** card 1's analysis and store now run on the mesh's `mesh card 1` thread beside card 0's.
- **(a)** streams are encoded into the staging ring and written by the card: 3.5 GB a card in 1.6 s of host time,
  where the BAR took 48.8 s for both. Program stores (0.026 GB) stay on the BAR.
- **(p)** the four layers' plan passes are analysed and stored no more (`plan pass, unstored` in the table).
- **(b)** `Dependencies` 78 -> 15 s serial, now each card's 7 s.
- **After merging `main`'s serving work (#64)**, whose chunks read the embedding table through a resident row
  select, one such op's footprint took 11.6 and 17.1 s (run `1796696684`): `barriers::indexed` expanded each
  row-select record for every 32-row band of the 248,320-row table. Only the first and last 16 bands are taken now,
  exact for every table these records read (`an_indexed_record_s_extent_is_every_row_s`, watched failing with one
  band): the four layers' analysis 30.2 -> 1.7 s, the build 59.0 -> 30.5 s, the merged build's digests unchanged
  (run `1796697201`). The whole model was not run after the merge.
- Decode: four layers 12.9-13.1 ms, as the baselines' own spread (12.9, 13.15); the whole model 82.02 / 82.06 ms
  against 81.88 / 81.90 that day and the scoreboard's 81.9-82.0. The traces are word for word the baseline's, so no
  replay changed; an ABBA bench of the medians was not run.

## The ranked plan

The predictions are from the tables above. Every item keeps the current trace words and is accepted by the gates in
"How a change is accepted". A rough end state: the two-card build 389 -> ~210 s after (m), (a) and (b), and
~150-160 s if (c) holds; the four layers 56.5 -> ~38 s after (p), (a) and (b).

### (m) Both cards end a capture at once: two cards, ~98 s (landed)

- [x] `Mesh::end_trace` runs each card's `Session::end_trace` on its card's thread (`each_card`, as `Mesh::replay`
  does). Each card's analysis, pruning and store touch only that card's `Session`. A card that fails gives back the
  other's trace.
- [x] Check what is process-wide (the thread-locals `end_trace` resets, `l1::ARENA_END`, `RING_END` and
  `graph::PLANNED`, are reset to their defaults, which the worker's already are):
  - `barriers::intern`'s `NAMES` mutex (the merged labels: correct under contention, order-independent);
  - `IGNORE_DECLARED` and `MESH_WORDS_LOCAL` (read-only atomics);
  - the startup meter's spans (thread-local; card 1's work then shows under the `mesh card 1` thread).
- [x] Gates (2026-12-08):
  - `step302_tp_experts` and `step291_mesh_gather` on ttsim;
  - `silicon_tp_qwen4::four_layers_on_two_cards_are_the_one_card_oracles_bit_for_bit` (cards 0 and 1; 188 -> 136 s);
  - the whole model's six digests equal to runs `1796678205` and `1796679465`;
  - its decode median within noise.
- Prediction: the two-card build's Analyse plus Store, 196 s, is serial today and becomes the slower card's ~98 s.
  Kill line: under 60 s saved.
- Risk: low.

### (a) Trace streams and program stores written by the card's DMA, encoded straight into the staging ring: every model, ~70 s on two cards (landed, streams only)

- [x] A raw-region form of `tensor::host_packed_upload_jobs` (`tensor::host_bytes_upload_jobs`, runs of bytes cut in
  pieces of one staging half):
  - whole `TILE_SLOT` slots of a one-channel `Placement`, with no tile semantics;
  - B brings a batch in from the staging ring (`HOST_READ`);
  - NC `WRITE`s each slot on NoC1, under the GDDR endpoint ownership rule (SYS-1419).
- [x] Queued like an upload, with its barrier after it (`Session::flush_trace_writes`, once a trace or when the ring
  would wrap). The trace's `CALL`s and program `restore_reads` come later in
  the queue. No firmware change, no new entry.
- [x] `store_stream` encodes into the ring (`trace::encode_region`, held to the old construction by a unit test).
  `store_programs` stays on the BAR: its 0.026 GB a card cost 0.18 s, and a replay restores programs from it before
  its barrier catch-up, which a DMA store would have to order. The plan was:
  - the stream and sections laid out in place (one `chunked`, the `PAIR_CALL` fill-in on the laid-out words);
  - word slices copied as bytes, not one word at a time;
  - no region-sized zeroed `Vec`.

  That takes the 24.8 s of `Encode` with it. The BAR path stays for a session without a staging ring.
- [x] Gates: `step307_trace_store_dma` on ttsim and card 0 (a first capture is taken and released before the two
  compared: a cold first capture's measured blocks put its programs elsewhere, run `1796690821`). The plan was:
  - a new ttsim and card 0 gate in the manner of `step306_packed_upload`: one capture stored both ways, its stream
    region and program store read back byte for byte, and the trace replayed bit for bit;
  - its negative control: a flipped staging byte gives a different readback;
  - also check a replay queued right after a store, with no op between them;
  - digests equal;
  - medians unchanged.
- Prediction:
  - four layers: `StreamWrite` + `ProgramWrite` 6.95 s -> <0.1 s, so the build ~56.5 -> ~49.5 s;
  - two cards: 49.2 s of writes plus most of the 24.8 s of `Encode`, ~65-70 s of serial store, ~35 s of wall time
    once (m) has landed.
  - Kill line: under 3% of the build.
- Risk: low to medium. It is upload ordering the session already keeps, applied to a new payload.

### (p) A plan-pass trace that is dropped is never analysed or stored: one-card residency builds, ~19% (landed)

- [x] `Session::begin_trace_planning`: a plan pass whose capture, once its plan is made, is neither analysed nor
  stored; `end_trace` returns a trace that holds what a stored one would (programs, deferred frees, pool) until
  released, and refuses a replay by name. burn-tt's planned capture takes it (`Engine::begin_trace_planning`); a pass
  that plans nothing is stored as before. `begin_trace_plan_pass` is unchanged for the gates that replay a plan pass.
- [x] The GDDR allocator must be in the state it is in today when the planned capture begins: the plan pass's
  region is freed before the planned capture today, so never allocating it should leave the same free list. The
  digests decide.
- [x] Gates: `step219_residency_decode::a_plan_pass_only_to_plan_is_not_stored_and_the_planned_trace_is_the_same`
  (the planned trace's regions byte for byte after either pass), and:
  - `step235_barrier_pruning`;
  - the residency gates (`step217_residency_plan`, `step219_residency_decode`) and `step187_traced_generation`;
  - `step305_qwen4` and `step278_inkling` on card 0 with equal digests;
  - unchanged medians.
- Prediction: four layers 6.4 s of Analyse and 4.2 s of Store (2.1 s and 0.6 s of them once (a) and (b) land), of
  56.5. Inkling on one card, the 1.7B and Qwen3.5 similarly. Kill line: 3% of the build.
- Risk: low.

### (b) Barrier analysis cheaper per entry, and parallel: every model, ~90 s of serial analysis on two cards (landed)

The order is `Dependencies` first, then `Footprints`; they are 84% of Analyse on the whole model.

- [x] Keep today's `analyse` as a test-only `analyse_reference` (`barriers::reference`;
  `the_analysis_is_the_reference_field_by_field`, 400 random captures and the sweep's chain, watched failing by three
  planted faults). Compare `Analysis` field by field (`deps`,
  `classes`, `unseen`, `unread`) on every unit capture, the sweep's captures and a random capture generator.
- [x] `Dependencies`:
  - `last_unknown` kept as one shared floor that later ops name (`Analysis::floor_of`, `Analysis::deps_of` gives the
    whole), not merged into every (op, unit); not reset, which would change the classes;
  - no `latest.clone()` per unknown access;
  - then the pass split by `Space`: each GDDR channel and each unit's L1 is its own `Memory` map, dealt to up to 16
    threads (`std::thread::scope`), and the per-(op, unit) dependencies max-merged in op order;
  - a space's map found by index, not hashed, and a query that reads its segments without splitting them.
- [x] `Footprints`:
  - built in parallel by op (read-only over the capture);
  - `pair_calls.iter().position` made a search of `trace::CallIndex` (also in `residency::from_capture_as`,
    `residency::signatures` and the store's `op_stamps`, where it was most of the 11 s of host work a card);
  - `reaches` answered by the op's moves sorted by start with each prefix's furthest end (`GddrMoves`), exact for
    empty moves too.
- [x] `Classes`: `since` kept incrementally as a unit set, reset where `start` moves.
- [x] `Prune`: a run's merged label built once, not interned at every step; each mark's next arrival found once.
- [x] The sweep spread over eight channels: every stage linear, an unplaced move no longer slower.
- [x] Gates (the TSVs not compared: the digests of the pruned streams are, on both Qwen4 runs; Inkling not run):
  - the reference comparison;
  - `TT_PROBE_BARRIERS` TSVs identical on Qwen4 (four layers) and Inkling;
  - `step235`;
  - `step283` under `TT_PROBE_L2_GRAPH=1`;
  - `step291` and `step296` (mesh credits);
  - equal digests.
- Prediction: whole-model Analyse 121.7 -> ~25-35 s serial, ~15 s wall a card after (m). Four layers 11.7 -> ~4 s.
  Kill line: under 3% of the build.
- Risk: medium. The reference comparison carries it.

### (c) Warm-ups only where they make something: up to 72.7 s on two cards, 15.7 s on one (killed)

**Killed (2026-12-08):** the warm-ups change trace words. On the four layers (card 0, digests on): with none, the
first capture refused a model table's first upload (a BF16 `[248320, 2048]` made on first use, run `1796692371`);
with the Step warm-up only, the build was 32.2 s against 36.3, but Chunk(8)'s planned capture was refused ("tensor
52 is not the plan's": its plan pass made the chunk's state, the planned capture found it made) and every digest
moved with the allocations (run `1796692421`). The knob is deleted; the comment at the warm-ups says what they prime;
[failed-approaches](../learnings/failed-approaches.md) has the row. A model whose lazy state is made at load could
be measured again.

- [x] Measure first, with a temporary probe knob that skips the warm-ups, to be deleted with the decision:
  - on Qwen4, four layers and the whole model, compare each capture's digest and the build's time with and without
    the warm-ups;
  - the same on the 1.7B, whose F32 head does keep a transpose (the 9.04 against 7.84 ms of
    [batched-decode.md](batched-decode.md)).
- [-] If the digests match where nothing is kept (they did not):
  - `build_under` stops warming once a run made nothing kept and left no buffer read once (a pending
    `PlainTranspose` use, counted beside `kept_made`);
  - a model whose first run makes nothing pays one warm-up, not one a shape.
- [x] If the digests differ: record what the warm-up still primes, in the code comment and failed-approaches, and
  keep it.
- [-] Gates: digests equal per capture; unchanged medians (the 1.7B batch 1 and batch 32 especially). Not reached.
- Prediction: Qwen4 drops the chunks' warm-ups, 49 s on two cards and 4 s on one, less whatever their captures then
  build themselves. Kill line: 3% of the build.
- Risk: low if the digest decides.

### (d) Traces uploaded to GDDR on their first replay, and evicted when GDDR is short: GDDR, not build time

- [ ] Only if GDDR binds. Qwen4 keeps 3.53 GB of trace streams a card, 3.33 GB of it the two chunks, used only while a
  prompt is fed. A longer cache, batched decode or more chunk sizes would want them evictable.
- [ ] The host keeps each unit's encoded region (the staging-ring bytes of (a)). `store_stream`'s fill-in already lets
  a region move; the weight and activation addresses inside it cannot.
- [ ] Gate: a trace replayed, evicted, uploaded again and replayed bit for bit, on ttsim and card 0.
- Prediction: build time only for shapes a process never replays, since with (a) an upload is milliseconds. It also
  costs the host the bytes (7 GB for Qwen4's two cards).

### (e) Trace snapshots on disk (startup-cache Phase 4): what is left after (m), (a), (b) and (c)

- [ ] It needs Phase 3's fixed weight placements. A snapshot is valid only where every placement is reproduced:
  weights, cache, activations, L1 arena and residency region, program-cache layout, the firmware fingerprint and the
  grid.
- [ ] Its key includes a digest of the allocation log at the first capture. A snapshot is refused where any part
  differs.
- [ ] Gates: ttsim first; a perturbed placement must be refused (the negative control); then card 0, with digests
  equal to a fresh build's.
- Prediction: it skips the warm-ups and the captures' run and host build, ~120 s plus the warm-ups on two cards
  today. It is worth building only for what the items above leave, and the cost is the riskiest contract here (absolute
  addresses).

### (g) A server thread a card: a pipeline over two cards, about half its build (landed, not yet timed on cards)

The pipeline builds its two stages from two threads (#238), but one thread served both cards of a mesh pair. Metered on
the Qwen4 server's warm build (40 layers, 131,072 positions, chunks of 1,024, the cards' block choices pinned) on dummy
cards, that thread was busy for all of it: 94.8 and 77.0 s for the two cards of a 173.3 s build. Each card now has its
own (`burn_tt::mesh_pair`), and what both cards do is a job of card 0's that holds card 1 between two of its jobs.

| Build on two dummy cards | One thread | A thread a card |
|---|--:|--:|
| Qwen4, cold | 228.9 s | 135.3 s |
| Qwen4, warm (order: one, two, two, one) | 173.3, 168.1 s | 104.5, 89.4 s |
| Glimmer, two layers, warm (all, on a busy host) | 38.8, 8.9, 8.5, 7.5 s | 5.9, 10.4, 5.6, 5.5 s |

- Every trace's digest is the same either way, cold and warm, Glimmer's exchanges inside its captures included
  (`plan_models::glimmer_on_a_pair`).
- A slot of the pipeline costs the host what it did: both cards 471 and 526 us, from 511
  (`step388_layer_pipeline::what_a_slot_costs_the_host`).
- Cold, the two cards ask for the same products' blocks at once: one times a product, and the other waits for its answer
  (`tensor::ask`).
- A dummy card runs nothing, so the host's work is all these builds hold. On cards the thread's waits for a card overlap
  too, and measuring does not.

### (f) Traces streamed from host memory every replay: not to be built

It is bounded above, under "What the numbers say" item 6. It fails the step-time rule by 10-20x on every model
measured. See failed-approaches.

## How a change is accepted

- **Equal digests** (`TT_PROBE_TRACE_DIGEST=1`), before and after made with the same block choices: since 2026-12-08
  any change to `tt-kernels` or `tt-isa` starts a new choices file, and measuring again re-rolls near-ties, so pin
  the baseline's file with `TT_BLOCK_CHOICES=<file>` for the after run
  ([startup-cache.md](startup-cache.md) Phase 1):
  - on `step305_qwen4::the_first_four_layers_trace…` (card 0) and the whole model on two cards, against warm baseline
    runs;
  - plus Inkling on one card (`step278_inkling::the_model_traced_under_the_performance_contract…`) for the residency
    path on a second model.
- **Decode medians unchanged**, ABBA where under 3%:
  - `cargo xtask bench` on `traced_generation_stream_ceiling` (1.7B), `qwen35_traced_generation` and
    `inkling_traced_generation`;
  - Qwen4's `MEASURE` line in `silicon_tp_qwen4::the_whole_model…`.
- `step12_mnist` on card 0 for anything that changes what runs.
- `cargo xtask conformance --release` for burn-tt changes.
- ttsim gates for any new mover job shape ((a), (d)).
