# Inkling 2 Mini: the decode step's four measured gaps

Status: **in progress** (2026-11-27, card 1, branch `inkling-2-mini`).

Inkling 2 Mini's traced decode step, batch 1, the performance contract (BFP4 experts routed, BFP8 projections, BF16
tables and KV cache, an F32 router): **139.0 ms** host-timed (`1795774871`, `1795775412`; 150.2 ms a replay on the
card profiled, `1795775969`), after the residency region ([residency-region.md](residency-region.md)). The routed MoE's
results ([sparse-moe.md](../completed-plans/sparse-moe.md), "What is left") name four gaps; this plan takes them in
order, each measured before and after:

1. the router's clean-up (estimated 8-10 ms);
2. the routed products' bandwidth (~247 GB/s, half the card's rate);
3. fused attention (12-20 ms);
4. fusers for the small ops (30-45 ms: 4,683 ops under 40 us, 83 ms).

Each phase: measure, change, gate, ABBA, profile, commit; a phase its measurement says is not worth it is dropped,
saying why. Out of scope (stop and ask): two cards, a new numeric contract, residency / trace / session machinery,
changing what the model computes (router semantics, expert count), `cargo xtask conformance`.

**Reading a profile.** A profiled entry is the ops between two barriers, labelled by its ops joined with ` + `
(`silicon-operating-notes.md`, "A profiled run is the ops between two barriers"). Classes here are by a visit's op
sequence, not by an entry's first op.

## Phase 1: the router

### 1a. Where the router's 25.9 ms goes (`1795775969`, before)

One MoE visit's router, in the step's op order (visit at entries 64-74; 48 visits a step):

| Entries | What | us a visit |
|---|---|--:|
| 64-65 | the logits' operands: `x` as `[hidden, 1]` broadcast to `[hidden, experts]`, times the F32 router weight | 37.1 |
| 66 | the logits' F32 sum over `hidden` (4 units: Flex's order, one unit a column tile), sigmoid, the bias | 54.2 |
| 67 | top-k ids (one job, one unit) with the next gathers | 88.1 |
| 68 | the chosen scores and biased scores gathered, their sum | 115.7 |
| 69 | `min_dim` of the chosen biased scores, composed (argmin, argmax, gathers) | 78.5 |
| 70-73 | the mask below the `k`-th, the `[t, experts]` weights (expand, lower, divide, scale, mask) | 77.3 |
| 74 | `moe_experts` finding the ids again from the weights (top-k) | 88.2 |
| **all** | | **~539** (25.9 ms a step) |

The 25.9 ms of sparse-moe.md's "MoE: router" class is this sequence: the top-k twice (8.5 ms), the gathers and their
sum (5.6), the composed `min_dim` and the mask (7.5), the logits (4.4).

### 1b. The ids once, no `k`-th threshold

- [x] `tt_models::moe::Routing` (generic, any MoE): each token's `k` expert ids (ascending, I32 `[t, k]`) and their
  weights (`[t, k]`); `route` returns it, `moe_experts` takes it. The routed form reads the ids and weights as they
  are (no second top-k, no gather of `[t, experts]` weights); the dense form and the bank take `Routing::dense`
  (Burn's `scatter` of the weights into zeros: each weight added to an exact zero). No `k`-th threshold, so no
  `min_dim`: the weights are the chosen scores' gather over their sum, scaled, `[t, k]`, the same operations on the
  same values as the masked `[t, experts]` form at those columns. Gate `step278_inkling`: the routed experts read
  the router's ids (`topk/ids` does not run inside `moe_experts`).
- [x] **125.6 ms a step** (ABBA B / A / A / B: 125.57 / 139.04 / 139.00 / 125.59; `1795791567`, `1795792135`,
  `1795792673`, `1795793222`): **-13.4 ms (-9.7%)**, the same 24 greedy tokens. On the card 135.2 ms a replay
  (`1795793769`, from 150.2; 5,338 ops, from 5,603). The router is ~260 us a visit (12.5 ms a step): the logits'
  operands 37 us, their sum 54, the top-k with the gather after it 88, the rest of the gather and the sum 56, the
  normalisation's broadcasts and division ~25.

### 1c. A gather of several indices a row, one op

What was left of the gather (`scores.gather(1, ids)`, `[1, 128]` by `[1, 8]`) was Burn's staged gather: burn-tt
takes one index a row natively (`pick_columns`, the mover's `INDEX_PICK`), and for more stages the whole row once an
element and repacks it (~110 us a call, the "native repack" and "resident indexed copies" in entries 67-68).

- [x] `Session::pick_columns` takes `k` indices a row (`tt_kernels::index::pick_many_jobs`, up to 16, where one
  transfer batch holds the picks, `index::picks_fit`): `INDEX_PICK` reads column 0 of its index tile and writes
  column 0 of its output, so each index column is copied (`COPY_WORDS`, a face's rows a copy) to a tile of its own,
  picked from each source tile, and copied into its output column. No firmware change.
- [x] burn-tt: `float_gather` along the last dimension with `k` indices a row takes it (`pick_columns_native`).
  **A burn-tt routing change: needs `cargo xtask conformance`** (not run; listed under "Conformance").
- [x] Gate `step237_column_picks` (ttsim): bit for bit the host's indexing at 1-70 rows, 10-832 columns, 2-16
  indices a row with repeats, rank 3; a row too wide for one batch stays the staged gather, the same bits; a bad
  index in any column is `DOMAIN` (the negative control); a trace replays indices a top-k found on the card. Watched
  failing: each picked column written one column over fails both bit-for-bit tests. On the way: burn-tt's one-index
  scatter-add relied on the pick refusing more than one index a row; it now checks (a scatter-add of 2 a row in the
  gate, watched failing without the check).
- [x] Card 1: `step237` 5/5, `step278`'s routed-vs-dense (toy, pretrained) and toy traced-vs-eager (`1795796855`).
- [x] **122.5 ms a step** (ABBA B / A / A / B, A the ids-once tree: 122.50 / 125.59 / 125.53 / 122.51;
  `1795796855`, `1795798187`, `1795798713`, `1795799265`): **-3.05 ms**, the same tokens. On the card 131.7 ms a replay
  (`1795799810`), 5,314 ops. The router ~181 us a visit, **~8.7 ms a step** (from 25.9): the logits' operands 37 us,
  their sum 54, the top-k with the gather, the sum and the normalisation's broadcasts 67, the division ~17.

### 1d. The logits: not built

A native F32 row-by-matrix product in the reference's order would fold the logits' operands (the `[hidden, 1]`
broadcast to `[hidden, experts]`, 21.6 us, and the product, 15.6 us) into the sum (54.1 us): at most ~37 us a visit,
**~1.7 ms a step (1.3%)**, for a new SFPU op and its whole definition of done. The sum itself stays on 4 units: it is
Flex's sequential order down each column (`sfpu::reduce::accumulate_in_order`), so a column tile is one unit's, and
a split would change its bits and with them the routing. Dropped for now; the broadcast half is the generic
"broadcasts (expand)" cost phase 4 takes up.

### 1e. Phase 1 against its estimate

**139.0 -> 122.5 ms a step (-16.5 ms, -11.9%)**, the same tokens; the router 25.9 -> ~8.7 ms on the card. Estimated
8-10 ms: the estimate counted the second top-k (~4 ms) and `min_dim` (4.0 ms) but not the mask's `[t, experts]` ops
and Burn's staged gathers (~110 us each, three a visit before, one after 1b). Of the 25.9 ms, 1b removed the second
top-k, the threshold, the mask and two of the three gathers (13.4 ms); 1c the staged gather (3.05 ms). What is left:
the logits (4.4 ms, 1d) and the top-k with the normalisation (~3.2 ms).

- [x] Gates, card 1: `step278_inkling` (the routed MoE against dense, toy and pretrained; the toy traced against eager;
  the toy and the pretrained prelude against burn-flex; the whole model traced against HuggingFace, its top-1, top-5 and
  PCC identical to `1795711926`'s) (`1795794985`, `1795796855`); `step237` (`1795796855`); `step12_mnist`'s single-card
  tests 7/7, and the SmolLM2-1.7B and Qwen3.5-4B traced gates (cross-entropy's pick goes through the changed
  `pick_columns`) (`1795800928`); `step212_device_sampling` 3/3 (a sampled step's gather of `[1, k]` takes the pick
  where `k` <= 16) (`1795801910`). Their decode is greedy (`argmax`, no gather): untouched. ttsim: `step237`, `step61`, `step86`, `step279`; `tt-kernels` 366/366, `burn-tt`,
  `tt-models`.
- [x] Static: fmt, clippy (default and `tt-tests/silicon`), the silicon `--no-run` build, both ship checks.

## Phase 2: the routed products

### 2a. Why ~250 GB/s (`1795799810`, ops; `1795802009`, every entry, `TT_PROFILE_DETAIL=full`)

A visit's routed products (step entries 152-165, after phase 1), each on unit 0:

| Op | Units | us | barrier | kernels | control | data | B read |
|---|--:|--:|--:|--:|--:|--:|--:|
| `x` packed as a row (for `gate`) | 72 | ~10 | | | | | |
| `gate` `[1, 2304] @ 8 x [2304, 1152]` | 96 | 52.3 | 17.7 | 3.3 | 11.2 | 21.6 | 13.3 MB |
| `x` packed again (for `up`) | 72 | 5.5 | | | | | |
| `up` | 96 | 51.9 | 15.2 | 3.3 | 10.2 | 25.2 | 13.3 MB |
| the activation packed as a row (for `down`) | 96 | 8.6 | | | | | |
| `down` `[1, 9216] @ 8 x [1152, 2304]` | 72 | 68.8 | 16.2 | 2.3 | 9.2 | 40.5 | 13.3 MB |
| **a visit** | | **~197** (9.5 ms a step) | | | | | 39.8 MB |

The bytes at the card's ~470 GB/s are ~85 us a visit (4.1 ms a step). Where the rest goes, by entry on unit 0
(`gate`): its two indexed gathers 11.0 us (its 124 KB at ~11 GB/s), waiting for the kernel to free slots 9.6 us and
for its output 7.4 us, the kernel wait 3.3 us, then **17.1 us at the barrier** for the slowest unit. Across units a
routed op's work runs ~20 (fastest) to ~33 us (slowest); the math role on the slowest pushes for ~25 us of it at ~185
cycles a word (it waits on the engine). So a unit is bound by its own unpack and matrix work (~5 GB/s of BFP4 a unit),
not its reads, and each op pays its fixed costs (a pack, the launch, the barrier's wait for the slowest unit) once:
three ops and three packs a visit, `x` packed twice. The units: 96 for `gate`/`up`, the BF16 thin-stream count
(`THIN_STREAM_UNITS_BF16`, swept on the 1.7B's BF16 weights, where reads bind), and 72 for `down` (one output column
tile a unit: its `K` chain is one unit's).

### 2b. `gate` and `up` as one op: -1.0 ms, blocked by planned residency

- [x] Built (`c4ba976`, reverted in `da70208`): `Session::matmul_routed_many` (`x`'s row packed once, each product's
  jobs planned as its own for the same units into its columns of one result, `DramTensor::cols_view`; every job
  queued in one op: one launch, one barrier), `burn_tt::matmul_routed_pair` (two column views of that result; a
  custom op, no Burn method), Inkling's `gate` and `up` through it. Gate `step280` (ttsim and card 1, `1795803465`):
  each product's columns its own routed product's, bit for bit, columns and rows, FP32 / BF16 / BFP8 / BFP4, by
  column and interleaved, HiFi4 and Lo; through Burn the views read by an element-wise op as the products are;
  matrices of another shape or format refused; watched failing (every product planned from the first matrix).
- [x] **Measured: 122.50 -> 121.47 ms** a step (`1795804142`, the same tokens; one run, two outputs: the one-result
  form's bench did not run).
- [x] **Not kept:** with planned residency on, the toy model's trace reads stale data: `step278_inkling::the_toy_
  model_traces_as_it_runs_eagerly` fails nondeterministically (logits off by up to 2.19 against a largest of 1.56,
  `1795803465`, `1795804870`; a prompt that failed in one run passed in the next), with two outputs and with one, and
  passes with `TT_RESIDENCY=0` (`1795804060`). Two products' jobs in one op have no barrier between them; the
  residency plan's L1 placement and barrier pruning assume what that breaks. Residency is outside this goal's scope:
  **an open question for the owner** (failed-approaches.md, "Decode: weight layout, deal and placement").

### 2c. More units: refuted

- [x] `TT_THIN_STREAM_UNITS_BF16=120` with the pair: **123.45 ms** against 121.47 at 96 (`1795803499`,
  `1795804142`): every BF16/BFP product of the step on 120 units, the projections slower. For the routed products
  the count cannot help by arithmetic: `gate`/`up` are 288 output column tiles (3 a unit at 96; at 120 the slowest
  still takes 3), `down` 72 (a column a unit: its `K` chain is one unit's, and splitting it changes its order).

### 2d. Phase 2 against its target

**Dropped** at 122.5 ms. The target, within 10% of the card's read rate for the routed bytes (~94 us a visit), is out
of reach bit for bit: a unit's BFP4 unpack and matrix work (~5 GB/s a unit; `gate` ~25 us at 3 columns of 72 tiles)
and `down`'s 72-unit limit put the products' own floor near ~90 us a visit before any fixed cost, and the one lever
that removed fixed costs (2b, -1.0 ms) waits on residency. Of the estimate ("~247 GB/s, half the card's rate"): the
products read at ~550 GB/s while they read; the half is fixed costs (the barrier's wait for the slowest unit, the
launch, three packs) and per-unit compute.

## Conformance: burn-tt routing changes not yet run through `cargo xtask conformance`

| Phase | Change | Burn methods reached |
|---|---|---|
| 1c | a last-dimension gather with 2-16 indices a row runs one `pick_columns` (was the staged gather); the one-index scatter-add path checks its indices are one a row | `float_gather`, `int_gather`, `bool_gather` (all through `gather_native`, where the storage is 32-bit words), `float_scatter_add` |
