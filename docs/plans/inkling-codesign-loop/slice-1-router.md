# Slice 1: a MoE visit's router as one joined op with an in-op fan-in (L0-L3 Contract Spec)

Status: **approved 2026-12-10** (owner), being built on `opt/slice-router`.
Plan: [inkling-codesign-loop.md](../inkling-codesign-loop.md) section 3. Branch when approved: `opt/slice-router`.

### L0-L3 Contract Spec: `router`

- **Dossier reference:** `dossier-2026-12-10` (dossiers.tsv rows 1-2; profiles `1796922099` one card, `1796921144`
  two), the per-op calibration `barrier-prune-calibration` (`1796931234`-`1796932776`: a kept barrier costs ~1.5 us), and the visit decomposition below.
- **General mechanism (ADRs 0001/0003/0004):** a **fan-in inside a joined op**: parts on several units produce one
  small result that a later part on one unit consumes, ordered by a declared credit (`CREDIT` / `WAIT_CREDIT`, both
  already in both movers) instead of a chip-wide barrier, with the consumer's input staying in its L1. Proved on a
  router (scores on several units, then activation, top-k, pick and normalisation on one); the same shape is every
  MoE router (Qwen4's softmax router the second workload), a decode head's greedy pick, and a norm's row statistic
  (the (c) generalisation: norms are 8.0 ms of spans). No shape, model name or format enters a generic path: the
  scores' producer is a tile op with an indexing map and a `NumericContract`, the tail is C2u's
  `PICK_NORMALIZE` / `PICK_RENORMALIZE`.
- **Numeric contract (ADRs 0005/0006):** performance contract, **bit for bit** the schedule it replaces. Every
  product `x_i W_ic` is rounded to F32 as today's `float_mul` rounds it (an SFPU multiply, then a separate add: no
  `SFPMAD` that skips the product's rounding), each column's sum folds its rows in today's order, and sigmoid, the
  bias add, top-k and the pick's normalisation are today's programs. Oracle: today's five-op composition, bit for
  bit, on ttsim and card 0; the model's 32 greedy tokens unchanged on both configurations.

#### Why the router, and not the whole visit (the evidence)

A MoE visit (one card, profile `1796922099`, Step(64), medians over 38 stamped visits) is 8 runs, ~340 us:

| Run | Units | Span us | Barrier | Control | What dominates |
|---|--:|--:|--:|--:|---|
| `rms_norm` | 36 | 16.9 | 2.3 | 2.6 | |
| `float_mul` (x's column broadcast) | 64-72 | 16.2 | 4.4 | 0.4 | a 1.18 MB copy |
| `float_mul` (x W, F32) | 64-96 | 16.1 | 3.7 | 2.9 | 1.18 MB written |
| column sum + sigmoid + bias | **4** | **54.5** | 1.7 | 3.1 | 288 KB a unit lands in 17 us, 72-tile fold 21 us |
| top-k + pick + normalisation | **1** | **51.1** | 1.0 | 3.8 | top-k ~10 us; the pick's data lands **24 us** after its reserve (ids and scores back from GDDR) |
| routed `gate` + `up` + chain | 96 | 102.0 | 15.7 | 12.0 | 51 us of bytes |
| glue chain | 64-96 | 21.5 | 4.5 | 2.3 | (its fold into `up` killed alone: -0.31%) |
| routed `down` | 72 | 57.5 | 6.7 | 11.7 | 25 us of bytes |

- **The router (runs 2-5) is 138 us a visit, 6.6 ms a step profiled** (two cards 147 us, 7.1 ms: the top-k run
  carries the id remap), against **~3 us of bytes** (1.18 MB of F32 weights at 470 GB/s). It is the visit's largest
  excess over its floor, and two of its runs are near-serial (4 units, 1 unit).
- **What a run boundary costs (the calibration, row 0):** `TT_BARRIER_PRUNE=0` puts back 1,701-1,821 barriers a
  decode trace one card (1,989-2,123 two) for +2.59 ms (+4.05%) / +3.08 ms (+4.44%): **~1.5 us a barrier**, the
  release meter's median latency (1.42 us), not the census's ~7 us an entry. Joining ops whose barrier is the only
  thing between them is worth ~1.5 us a run; the ~18 us an op is the ops' own work. A slice must remove work.
- **The rest of (a) is blocked by the join rule** (inkling-vertical-slice.md section 2: parts may depend only on
  the same unit). Every kept barrier in the visit has a cross-unit dependency (pruning already took the others):
  `gate`/`up` read the ids one unit wrote, `down` reads every unit's `h`, the exchange is an agent op. The joinable
  remainder is the glue (killed alone) and the remap: ~1 run a visit, ~0.3-0.5 ms, under the line.
- **(b) sparse barriers as local waits, everywhere:** S5's what-if on this capture (`perfloop.py whatif`: trace 1,
  3,049 runs, 1,556 sparse and 1,492 full kept barriers; each unit's measured work from `skew.tsv`, 591 unstamped
  runs imputed by signature): **0.74 ms** one card with no wait latency, 1.24 ms at 1.4 us a wait; two cards 0.63 /
  1.12 ms (profile time; split barriers already hide most of the latency in the shipped image). Every barrier as
  dependency waits: 0.91-1.69 / 0.82-1.61 ms. Its mechanism is edge
  credits (H4/X6), **killed for decode** (failed-approaches; retry only for prefill-only rules): not retried. The
  fan-in here is that mechanism used once, inside one op, where it removes whole runs rather than a barrier's wait.

#### Layer changes

- **L0 (`burn-tt`, `tt-models`):**
  - `burn-tt::fusion::chain`: a router pattern, one custom op (`"burn-tt:route"`): an F32 row-by-matrix product
    written as `mul(x^T, W).sum_dim(0)` (today's form in `inkling::route`) or a `float_matmul` (Qwen4's logits),
    then `sigmoid` (+ a bias row) or `softmax`, then `top_k_ids`, then C2u's `PICK_NORMALIZE` /
    `PICK_RENORMALIZE`. Where the shape is not taken (`route_fits`), the operations run as recorded (today's ops,
    never the host).
  - If burn-fusion cannot see across `top_k_ids`' custom op (C2u's stream saw it after it), fall back to a
    `burn_tt::route` entry point beside `burn_tt::top_k_ids`, called by `tt_models::moe` (manual fusion of a
    popular op; owner rule). The approval picks; the fuser is preferred.
  - Two cards: `TpEngine` runs it replicated, the card-local ids (`TpEngine::local_ids`) a part of the tail.
  - `tt-models`: no change on the fuser path; on the fallback, `inkling::route` and `moe::softmax_routing` call it.
- **L1 (`tt-kernels::tile_op`, `sfpu::reduce`):**
  - The scores' producer: an F32 row-by-matrix product folded per column in today's order (`reduce` over
    `Axis::Rows` with a column-broadcast multiplicand), then `ReduceThen` sigmoid and a bias row. Dealt by
    **face column** (16 columns, 8 units for 128 experts) if the gate shows it bit for bit and cheaper; else by tile
    column (4 units, today's deal).
  - The tail: C2u's `pick_normalize_rows` reading its scores and ids from the consumer unit's L1 (scratch slots)
    instead of from GDDR; top-k's program unchanged.
- **L2 (`tt-kernels` graph, barriers, residency):**
  - `graph::OpDesc::fan_in(from: units of parts p..q, to: one unit of part r, credit)`: the only cross-unit
    dependency a joined op may hold. `graph::submitted_conflict` accepts a later part's read of an earlier part's
    write only when a declared fan-in covers it; `barriers::check_parts` accepts the moves only from the declared
    producers' last writes to the consumer's L1, after the credit, and refuses everything else as today.
  - The scores and ids are scratch in L1 (`l1::Requirements`), never tensors: residency's plan is unchanged.
  - A credit word a fan-in, named in `barriers`' owner table (session-owned), reset by the op's own lists
    (state established explicitly, AGENTS.md).
- **L3 (`tt-kernels::session`, `tt-isa`, `tt-firmware`):**
  - `Session::route` emits: on each producer, its scores' `WRITE_L1` to the consumer's slot then `CREDIT`; on the
    consumer, `WAIT_CREDIT` (count = producers) before the tail's first read. Existing records: **no firmware
    change expected, no `mover.rs` change expected**.
  - If the L1 pick needs `INDEX_PICK` at a base not 64-byte aligned (C2u's note), that field is the only firmware
    change, budgeted at **<= 64 B in `dm_b`** (profile set 252 B least room today, bar 128; release 1,904, bar
    512), with `step172` / `step173` and the firmware lints with and without `profile`.
  - Program cache: no shape compiled into a program (C2r's lesson): the column fold's programs are per kind and
    valid rows, the tail's are C2u's.

#### Vertical-slice scope and structural gates

- **Micro-harness:** one layer's router on card 0 (`step3NN_route`: the real layer's `x`, `W`, bias at `t` 1, 5
  and 8), and on cards 0 and 1 for the replicated two-card form with local ids. ttsim first (new op, new in-op
  credit use), then card 0.
- **Second workload:** Qwen4's softmax router (`moe::softmax_routing`: `float_matmul` logits, softmax, top-k,
  renormalisation): `silicon_tp_qwen4`'s four layers bit for bit, and their step time not worse than 0.5%. Synthetic:
  F32 `[t, K] x [K, N]` sigmoid and softmax routers, `K` 256 / 2,304, `N` 64 / 128 / 256, `k` 2 / 8 / 16, `t` 1-8.
- **Structural gates (before the model ABBA):**
  1. Router runs a visit **4 -> 1** (Step(64): **-144 runs** a step on each configuration; the barrier probe's
     kept barriers -144, no new unplaced moves).
  2. Host syncs in the step: **0** (unchanged).
  3. Router span a visit (profile median) **<= 75 us** one card, **<= 80 us** two cards (from 138 / 147).
  4. Router GDDR bytes a visit **<= 1.25 MB** (`W`, `x`, ids and weights out), from ~3.5 MB (the product written
     and read back, the scores and ids written and read back).
  5. Bit for bit: ids and weights equal the five-op composition (specials: NaN, infinities, signed zeros,
     subnormals, ties, all-equal rows) on ttsim and card 0; the bench's greedy tokens unchanged on both
     configurations; two cards bit for bit one card's halves oracle (`silicon_tp_inkling`).
  6. Negative controls: an undeclared cross-unit part dependency refused at submission and at the capture's end;
     with the credit dropped (a probe) the consumer reads stale scores (ttsim shows the race or the check catches it).
  7. Program cache: the busiest unit's program bytes over the model's router shapes (`t` 1-40) and Qwen4's no more
     than the composition's (step323-style footprint test); the fullest unit stays under 68% decode / 83% prefill.
  8. `fw-size`: profile >= 128 B, release >= 512 B in every image.
- **Predicted end-to-end gain:** the router 138 -> 55-75 us a visit (147 -> 60-80 two cards). The calibration
  prices only a small part of it as barriers: 3 runs fewer a visit is 144 a step at ~1.5 us = **0.22 ms**. The
  rest is work the joined op does not do: the two `float_mul` runs' 2.36 MB round trip (~25 us of their 32 is not
  barrier), the pick's GDDR chain (~20 us of its 24), and the fold spread over twice the units (~10-20 us). Sum:
  -64 to -85 us a visit, x48, scaled by the bench's step over the profiled replay (~0.9). **-2.0 to -3.6 ms one card (3.1-5.6% of 64.09); -2.0 to -3.8 ms two cards (2.9-5.5% of
  69.28).**
- **Kill line:** under 1% end to end on both configurations after focused debugging (or any other configuration,
  the 56-token prefill or Qwen4's four layers over 0.5% worse): `SLICE_KILLED`, a failed-approaches row, the branch
  and its knobs deleted. Early stop: if the micro-harness's router stays over 110 us a visit after L1 (the fold),
  the slice's remaining layers cannot reach the line; stop and report.

#### Order of work on `opt/slice-router` (each commit gated structurally, not end to end)

1. L1: the scores' producer (product folded per column, sigmoid, bias) as one tile op; ttsim bit for bit against
   the composition; face-column deal measured against tile-column. (Removes 2 runs a visit on its own.)
2. L2: the fan-in declaration and both checks; `barriers` unit tests and ttsim negative controls.
3. L3 + tail: `Session::route` (producers, credit, consumer's top-k and pick from L1, two cards' local ids).
4. L0: the fusion pattern (or the entry point), refusals by name; conformance.
5. Micro-harness on card 0 and cards 0-1; secondary-cliff audit; then `$L abba` on both configurations, the
   56-token prefill, Qwen4's four layers.

#### Rollback and isolation

One branch, one worktree; one temporary knob for the ABBA (`TT_ROUTE_JOINED`), deleted with the landing or the
kill. Per-commit end-to-end gating suspended until step 5 (codesign skill, Phase 2).

#### Build log (2026-12-10)

- **L1 built** (`d8b85c7`): `Session::sum_products_rows`, the product folded into the in-order column sum
  (`sfpu::reduce::accumulate_products_in_order`, `roles_products`: per input two unpacks, `W`'s tile to `A_ROW`
  and the column's to `B_ROW`, the broadcast only into the face columns read). One job a tile column of `W` on 4
  units, the product never written. **Deviation:** the face-column deal is not built. Each unit already reads its
  column of `W` and all of `x`'s column tiles (288 + 288 KB), so a face split halves only `W`'s half: `x`'s column
  tiles, 4 KB a tile for 32 values, are the larger cost to remove first (measure on card 0). **Deviation:** `x`'s
  column copy (`copy_blocks`, 12 units) stays its own run: the only tile transpose is the mover's, and reading
  `x`'s rows into the scores' units needs a column broadcast per row the SFPU cannot do cheaply. So the router is
  3 runs, not 1; structural gate 1 reads "4 -> 3" until a column twin of the norm's output (a Phase B card)
  removes the copy.
- **L0 built** (`d8b85c7`): `fusion::chain::SUM_PRODUCTS` (`Mul(column, matrix)`, `SumDim(0)`). Qwen4's router
  takes its logits from a matmul, so this pattern is Inkling's (and any DeepSeek-style F32 router's); the second
  workload shares L3.
- **L3 built** (`f138a78`): `Session::top_k_pick_normalize`, one job on one unit, the pick reading the top-k's
  ids from its packed tile and the source's tiles from the gather's slots (depth-one blocks: the gather waits for
  the last block's pack, `RELEASED` 1). An explicit entry point (`burn_tt::top_k_pick_normalize`, beside
  `burn_tt::top_k_ids`), called by `tt_models::moe::sigmoid_routing` (select = scores + bias, source = scores)
  and `softmax_routing` (both the probabilities). Up to four rows (a decode step's token; a prefill chunk keeps
  the two ops).
- **L2 not built yet:** it removes at most the two barriers between the three runs (~3 us a visit, 0.14 ms a
  step); built after the silicon reading of L1 + L3.
- **ttsim** (`step324_route`): every joined op bit for bit its composition (special values; select and source
  apart and the same; 1-3 rows; ragged; two cards); negative controls caught (a reordered sum: 122 of 128 sums
  differ; the pick's scale first: 4 of 8 weights). A traced token's router 6 parts against 8 (Inkling), the
  softmax tail 3 against 4. step323 and step279 pass.
- **Card 0** (`1796943440`): `step324_route::products` and `::tail` bit for bit, both controls caught. Eager host time
  of the scores op 5,050 us against 85 us composed (host time only: the composition returns before the card is done).
- **Early stop (2026-12-10).** Profiled one card, same commit `11465b4`, Step(64), medians over 23-24 stamped visits:

  | Router run | Off (`1796944004`) | On (`1796943505`) |
  |---|--:|--:|
  | x's column copy (64 units) | 21.6 | 21.6 |
  | `x W` in F32 (64-96 units) | ~16 (unstamped here; 16.1 in `1796922099`) | joined |
  | column sum + sigmoid + bias (4 units) | 54.1 (kernels 23.8, data 20.9) | **87.7** (kernels 44.1, data 34.3) |
  | top-k + pick + normalisation (1 unit) | 50.1 (kernels 9.4, data 31.6) | 47.3 (kernels 0.9, data 39.1) |
  | **a visit** | **~142** | **~157** |

  The router stays over 110 us after L1: the spec's early stop. Why the estimate missed: it priced the joined
  scores as the fold's run less the product's round trip, but the multiply and x's broadcast (~100 of ~450 SFPU
  instructions a tile, with its transposes) moved from 64-96 units onto the fold's 4, doubling its kernels (23.8 to
  44.1 us), and x's column tiles (32 values in 4 KB) doubled its reads (W 288 KB + x 288 KB a unit). The tail
  saves 3 us, not ~20: the pick no longer reads GDDR, but the one unit's gather still waits ~39 us for 29 KB.
- **What focused debugging could reach (not started; needs the owner):** the face-column deal (8 units, each half of
  W's columns: kernels ~22 us, W 144 KB a unit) and a READ_RUN flag reading only faces 0 and 2 of x's column tiles
  (a firmware change, step172/173: x 144 KB a unit) bring the scores run to ~30-40 us; the router to ~104 us a
  visit, -38 us x 48 = ~-1.6 ms a step (~2.5%) if the tail and copy stay as measured. The tail's 39 us of waiting
  for 29 KB is not understood; it would be diagnosed first.
- **Debugging pass (2026-12-10/11, the owner's go-ahead).** Card 0, eager micro-harness (`step324_route::products::the_one_op_s_time`,
  `::tail::the_tail_s_time` under `cargo xtask silicon --profile`: kernels + control + data, medians of 30), then traced:
  - **The scores op, chunked and batched** (`9df8171`): 24 tile rows a chunk, double-buffered (`Step::Kernel { half }`),
    the running sums raw in L1; four blocks a transpose. 73 us unchunked to 46.6 (chunks of 24); 12 gives 50.3, 8 gives
    56.7. With no reads at all it is 33.0 (push 30.3): the math floor is per tile (two unpacks, the handshakes, x's
    broadcast), not per column, so more units hardly help: the 8-way face split gives 49.6, and a 16-way split cannot
    write its outputs whole (alternate columns). Traced (`1796946157`): the scores run 61.8 us (from 87.7), the router
    ~131 us a visit against ~142 off.
  - **ABBA, one card** (`1796946770`-`1796947319`): -0.814 ms (-1.27%), spreads apart: the first reading over the line.
  - **The firmware face read is a dead end:** a unit's read rate is its entries' count (~0.33 us an entry), so reading
    x's faces 0 and 2 as 1 KB entries is slower than whole tiles.
  - **Span reads** (`span_reads`): a chunk's tiles grouped by channel, each run of consecutive slots one read of up to
    16 KiB, the unpacker addressed a tile (48 reads a chunk to ~16). 46.6 to 38.9 us; no x reads 35.9, no W 36.1, none
    32.8: the reads are now nearly hidden.
  - **The tail's pick:** 49 mover entries (8 index-column copies, 32 `INDEX_PICK`s, 8 picked-column copies), ~30 us of
    data. `INDEX_PICK` now takes `k` index columns over up to 32 consecutive source tiles in one entry
    (`dm::index_pick_flags`; old encodings unchanged; dm_b's profile image 80 bytes under its slot): the pick is one
    entry a group of 8 tiles. Pick alone 29.6 to 18.4 us of data, the joined tail 38.8 to 28.0. step323 (a new 16-tile
    case: two groups), step324, step237 (old encodings) and the mover gates step172/173 pass; card 0: step324's tail,
    step237.
  - **Left in the tail:** the normalisation is four one-tile kernels (sum, + eps, divide, x scale), ~4 us of handshakes
    each; one kernel would save ~12 us a visit.
- **ABBA with span reads and the one-entry pick** (`23279fd`; both arms carry the new pick, so the delta understates
  the slice against the loop's base): one card (BFP4) **-0.989 ms (-1.56%)**, 62.526 / 62.463 against 63.493 / 63.475,
  `1796948158`-`1796948694`; two cards (BFP8, `tp:0,1`) **-0.796 ms (-1.16%)**, 67.967 / 67.933 against 68.747 / 68.746,
  `1796948963`-`1796949830`. Spreads apart in both: the slice clears the kill line.
- **The 56-token prefill** (`TT_GEN_PREFILLS=10`, one card, `1796950219`-`1796950797`): 2,013.2 / 2,013.5 against
  2,049.4 / 2,049.4 ms, -36 ms (-1.77%): no regression.
- **Landed 2026-12-11** (`5c404aa`): the probes deleted (the gate's `probe_products_reversed` kept),
  `TT_ROUTE_JOINED` retired (on; `burn_tt::set_route_joined` stays for the gate's comparison, as C2u's). The
  failed-approaches row records what did not help. Not built: L2 (the barriers between the runs).
- **The full gate set on `5c404aa` passes** (2026-12-11): step278_inkling 12/12 (`1796951278`), silicon_tp_inkling 2/2 (`1796954852`), silicon_serve on two cards (`1796955975`), step12_mnist 8/8 (`1796957115`), Qwen4's four layers on two cards (`1796957131`) and Burn conformance (no unexpected result).
