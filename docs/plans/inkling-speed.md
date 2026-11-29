# Inkling 2 Mini: the decode step's four measured gaps

Status: **done** (2026-11-27 to 2026-11-28, card 1, branch `inkling-2-mini`): **139.0 -> 85.2 ms a step** on `Tt`
(91.6 on `TtBackend`), the same tokens. Phase 1 -16.5 ms, phase 2 dropped, phase 3 -14.0, phase 4 -23.3 (see 4e).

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
  **A burn-tt routing change: run through `cargo xtask conformance`** (2026-11-29, ttsim; see "Conformance").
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

## Phase 3: attention

### 3a. Before (`1795799810`, a sliding layer's visit, step entries 119-134)

Inkling's attention core composed: `Q K^T` (11.6 us) and its stacking (6.9), the scale and bias (11.2), the mask's
broadcast and `mask_fill` (13.4), the row maximum and `max_pair` with the sink (`max_dim`, `lower`, `mask_where`:
27.7), seven broadcasts of the `[1, h, t, 1]` maximum and denominator (~70), `sub` and `exp` (23.4), the sum and the
sink's `exp` (21.8), the division (19.8), `P V` (6.7): ~194 us a visit, ~9.3 ms a step, 16 ops; the keys and values
cast to F32 and repeated for the groups before them.

### 3b. Attention with a bias and sinks, one op

- [x] `tt_kernels::attention::Softmax::BiasSink` (`attention_rows` with `Sinks`): a job a key/value head, its query
  rows' bias rows and sink logits read as its query rows are (the sinks as a column, or as a projection's row, each
  word copied into column 0), then on one unit: `Q K^T`, `MUL_SCALAR`, `ADD` the bias, `MASK_FILL`, the row maximum
  (unclamped), `LT` and `MASK_WHERE` (Burn's `max_pair`), `SUB_EXP`, the sum (unclamped), `SUB_EXP` of the sink,
  `ADD`, `DIV`, `P V`: each the op the composition runs, on the same values in the same order. Keys and values as they
  lie (a BF16 cache: the widened values' products, bit for bit). Generic: any model's per-row bias (relative
  positions, ALiBi) and attention sinks.
- [x] `burn_tt::attention_sinks` (a custom op beside `matmul_routed`; no Burn method) and
  `tt_models::attention_sinks::attention_sinks` (the composition, and the op where it applies: a decode step's rows,
  each key/value head's query rows folded into its job). Inkling's attention calls it.
- [x] Gate `step281_attention_sinks` (ttsim; card 1 with BF16 keys and values, which ttsim cannot make): bit for bit
  the composition, multi-head and grouped, `head_dim` 32-128, 1-3 position tiles, F32 and BF16 keys and values, the
  sinks as a row and a column; masked positions' keys and values NaN and infinite, dominant sinks, `-inf` sinks, a row
  with every position masked; the op ran (`attention/sinks`). Negative control: the composition without the sink term
  gives other bits for every head with a finite sink within reach of its maximum. Watched failing: the division by
  the sum without the sink term fails it. `step209` and `step273` (the clamped job, refactored) still pass.
- [x] Card 1: `step281`, `step209`, `step273`, `step278`'s toy traced against eager, the prelude against burn-flex,
  the whole model against HuggingFace (top-1, top-5 and PCC identical to `1795711926`'s) (`1795805872`,
  `1795807020`).
- [x] **108.5 ms a step** (ABBA B / A / A / B, A phase 2's tree: 108.49 / 122.49 / 122.52 / 108.45; `1795807020`,
  `1795808777`, `1795809317`, `1795809880`): **-14.0 ms (-11.5%)**, the same 24 tokens. On the card 116.6 ms a replay
  (`1795810421`, from 131.7), 4,402 ops (from 5,314); attention ~70 us a visit (a 1-unit 13 us entry and the 8-unit
  57 us job), ~3.4 ms a step, from ~9.3. Estimated 12-20 ms with the clips, bias and broadcasts around the core; the
  core alone gave 14.
- [x] Shared ops: the clamped job (SmolLM2-1.7B's and Qwen3.5-4B's attention) refactored, the same steps. Their gates
  (`step263`, `step269`) and `step12_mnist`'s single-card tests 7/7 on card 1 (`1795811524`); decode unchanged:
  SmolLM2-1.7B 7.778 / 8.186 / 8.698 ms at 32 / 128 / 256 tokens (`1795812432`; 7.758-7.797 / 8.188-8.219 /
  8.659-8.703 before), Qwen3.5-4B 33.475 / 34.001 (`1795813269`; 33.48-33.52 / 33.98-34.04).
- [x] Static: fmt, clippy (default and `tt-tests/silicon`), the silicon `--no-run` build, both ship checks;
  `tt-kernels` 366/366, `tt-models`. No Burn method routes differently (`burn_tt::attention_sinks` is a custom op; Burn's
  `attention` passes no sinks): nothing for conformance.

### 3c. Flash-decode's parking reason, revisited

Parked (2026-10-23) because splitting a head's positions over two units saved 19.7 us a layer at 512 positions and
cost 0.27 ms at 64-128, and it changes the sum's order. Inkling's step attends 64 positions (2 tiles): a job's
reads are a few KB, its time the fixed cost of its ~13 kernels, so a split adds an exchange and saves nothing. The
reason stands for this step; it is the same question for long contexts (the full-attention layers past 512
positions, where this job also stops fitting L1 and attention falls back to the composition).

## Phase 4: fusers

### 4a. Does the traced step run under `Fusion<TtBackend>`? It did not; now it does

The step ran on `TtBackend`: burn-fusion's chain fusers never saw it. Three custom ops (`burn_tt::top_k_ids`,
`matmul_routed`, `attention_sinks`: no Burn method) had no `Tt` form; `burn_tt::fusion::custom` registers each as a
custom operation in the fusion stream (its inputs read, its outputs made, the op run on the fused tensors' handles),
so Inkling's step builds and traces on `Tt` as on `TtBackend`.

- [x] Gates (card 1, `1795815861`): `step278_inkling::the_toy_model_traces_on_fusion_as_on_tt_backend` (the toy
  traced on `Tt` the same tokens and logits as on `TtBackend`), `the_model_traced_on_fusion_agrees_with_transformers`
  (top-1, top-5 and PCC identical to `1795711926`'s); `step281`'s fusion-stream test (the custom op among fused ops,
  bit for bit); `step12_mnist`'s single-card tests 7/7 (`1795820146`).
- [x] **Measured** (ABBA `Tt` / `TtBackend` in each run: `1795816965`, `1795817480`, `1795818516`, `1795819548`):
  **101.6 ms** on `Tt` against 108.5 on `TtBackend`, the same 24 tokens. What fuses today, a capture: `tt_sigmoid`
  2,352, `tt_mul_add` 672, `tt_add_rms_norm_scaled` 448.
- [x] **Re-attributed** (profiles `1795814691` on `Tt`, 109.9 ms a replay, against `1795810421`, 116.6): the 6.8 ms
  is not the fusers. It is one entry, the token's embedding: 7,342 us on `TtBackend`, 85 us on `Tt`. On `TtBackend`
  the generated `embedding` dispatch widened a half-precision table to F32 on every call (`float_compute_input` of
  the whole `[201024, 2304]` BF16 table: 955 MB read, 1.85 GB written), then selected the row; burn-fusion has no
  embedding of its own and runs Burn's default (`float_select`), which moves the BF16 rows as they lie
  (`SELECT_ROWS_BF16`). The fusers that ran are a wash: Burn's `softmax`, which reaches burn-fusion as its default five ops,
  costs ~0.7 ms more than `TtBackend`'s own (`max_dim + sub + exp + sum_dim + div` against the streamed softmax).

### 4a'. A half-precision embedding moves its rows (generic, `TtBackend`)

- [x] `xtask/src/gen_burn.rs`: `embedding` joins the `storage` ops (a lookup moves rows; it computes nothing), so
  `TtBackend` runs Burn's default `float_select` on the table as it is stored: a BF16 table's rows as they lie.
  Regenerated (`gen-burn-ops --check`). Closes the roadmap's "A BF16 embedding table's lookup widens the whole table"
  (2026-11-25). **A burn-tt routing change: run through `cargo xtask conformance`** (ttsim, 2026-11-29; the BF16 table only on silicon, see below).
- [x] Gate `step171_select_rows::a_bf16_embedding_moves_its_rows_without_a_cast` (ttsim; card 1, `1795821646`):
  Burn's `embedding` of a BF16 `[300, 96]` table runs one `select_rows`, no cast, a BF16 result bit for bit the
  host's rows. Watched failing on the old dispatch (`the table was cast`).
- [x] **101.0 ms on `TtBackend`** (ABBA B / A / A / B: 101.05 / 108.46 / 108.46 / 101.03; `1795824722`,
  `1795825771`, `1795826838`, `1795827886`): **-7.4 ms**, the same tokens; 110.6 ms a replay on the card
  (`1795828937`), the embedding 87 us.

### 4b. An L2 clip, one op (a reduce/norm fuser)

The step's QK-clips (`Inkling2LoopL2Clip`: `x min(t / (|x| + 1e-6), 1)`, `|x|` the L2 norm of a head's row) were nine
ops each on `Tt` (`clamp_max` as Burn's default composes it, `greater_elem` and `mask_fill`: burn-fusion has no
`clamp_max` of its own), 288 a step: 96 entries of ~57 us and 48 of
~84 us (two clips with a product), ~9.5 ms (`1795814691`).

- [x] `tt_kernels::sfpu::norm::Statistic::L2Clip { eps, scale, cap }`: the row statistic's kernel (`sfpu_rms`'s,
  now `tensor::sfpu_row_statistic`) with the clip's factor as its finish: the sum of squares in the row statistic's
  order, then `SQRT`, `ADD_SCALAR`, `RECIP`, `MUL_SCALAR`, `GT_S` and `MASK_FILL`'s programs (each the op's own body,
  on the same values; `ops::greater_fill_in_place`). `Session::l2_clip_factor`, `burn_tt::float_l2_clip` (the factor,
  then `float_mul`: the product stays the op it was).
- [x] burn-fusion: `chain::L2_CLIP`, a `ChainFuser` pattern over `x * x`, a last-axis `sum_dim`, `sqrt`, `+ eps`,
  `recip`, `* t`, `greater_elem(c)`, `mask_fill(c)` and the product with `x` (generic: any model's L2 clip or
  QK-norm-clip of that form). It runs fused only where the fill is the compared bound and the input applies
  (`l2_clip_applies`: F32, DRAM, a row the statistic fits), and otherwise runs the ops unfused.
- [x] Gates: the unit gate `sfpu::norm::the_l2_clip_factor_is_the_composed_ops_bit_for_bit` (the specification's
  model: the factor's programs against the composed ops' programs, 9 shapes, 4 `(eps, t)` pairs, specials; control:
  `CLAMP_MAX` differs only on NaN rows; watched failing with the clamp dropped and with `eps` doubled); `chain.rs`'s
  `an_l2_clip_is_one_match` (and its near misses); `step282_l2_clip` (ttsim; card 1, `1795821646`): bit for bit
  `TtBackend`'s lowered ops at a decode step's query and key heads, ragged widths, several tile rows, six thresholds,
  signed zeros, subnormals, NaN and infinity in a row; one `tt_l2_clip` and none of the nine ops; a sum over another
  axis and a kept factor run unfused and correct; `TtBackend`'s `clamp_max` (`CLAMP_MAX`, a NaN clamped to the
  bound) gives other bits exactly where the fused factor is a NaN. Watched failing with the kernel's scale x1.5.
- [x] **94.6 ms on `Tt`** (ABBA B / A / A / B: 94.60 / 101.64 / 101.66 / 94.67, the same runs as 4a'): **-7.0 ms**,
  the same 24 tokens. On the card 103.4 ms a replay (`1795828937`, from 109.9), 4,199 ops (from 4,277): the clips
  2.7 ms (192 entries of 14 us) and 1.9 (48 of two clips and a product, 39 us).
- [x] Card 1 (`1795821646`): `step282`, `step171`, `step195`, `step196`, `step281`, the toy traced on fusion, the
  model traced against transformers on `TtBackend` and on `Tt` (top-1, top-5, PCC as before), `step263` (Qwen3.5-4B)
  and `step269` (SmolLM2-1.7B), `step12_mnist`'s single-card tests 7/7: 38/38. Shared decode unchanged: SmolLM2-1.7B
  7.785 / 8.177 / 8.665 ms (`1795831057`), Qwen3.5-4B 33.467 / 34.011 (`1795831867`).
- [x] Static: fmt, clippy (default and `tt-tests/silicon`), both ship checks; `tt-kernels` 367/367, `burn-tt`.

### 4c. Long lanewise programs built for a decode row's rows (`TtBackend`, generic)

After 4b the experts' activation chain (`div_scalar`, `tanh`, `mul_scalar`, `sigmoid`, `mul`, again `div_scalar`,
`tanh`, `mul_scalar`, `mul`: two softcaps and the routing weights) was 47 entries of 106.7 us a step, 5.0 ms
(`1795828937`): kernels 52.6 us, push 66.0. A decode row is one row of a tile, but `tanh`, `div_scalar` and the other
long lanewise programs ran all four 8-row groups: `tanh` pushes 4,615 words a tile, 579 for its one row. The short
kinds were already built for their rows (`sfpu::ops::row_limited`, `step200`); the long ones were not, because
unrolled over 31 rows some do not fit a program slot (GELU 11,491 words, past `PROGRAM_MAX`'s 8,192).

- [x] `sfpu::ops::row_limited_at(kind, rows)`: the short kinds below 32 rows as before, and 16 long lanewise kinds
  (`RECIP`, `DIV_SCALAR`, `EXP`, `LOG`, `SQRT`, `RSQRT`, `LOG1P`, `EXPM1`, `TANH`, `ERF`, `GELU`, `SINH`, `COSH`,
  `ATANH`, `SIN`, `COS`) up to `LONG_ROWS` = 8 rows, where every one fits a slot. `code_for_rows`,
  `code_for_rows_as` and `tensor::eltwise_rows` (which sets the output's padding `Undefined`) use it. Each program
  is the kind's own body over the rows it computes: the same bits on those rows.
- [x] `SILU` qualified but was left out here: its `[1, 2048]` jobs are pinned in `golden/jobs_eltwise.txt`
  (`tile_op::golden::eltwise_jobs_are_pinned`, 2 of its 400 cases). Inkling has no lone `silu`. It joined after the
  owner approved the re-bless (4f).
- [x] Gates: `row_limited_programs_keep_the_computed_rows` (the specification's model: each limited program's
  computed rows equal the whole-tile program's, for every row count it is built for; above it, the whole tile
  equal) and `long_kinds_limited_fit_a_slot_and_push_less` (rows 1-8: fewer words than the whole tile, within
  `PROGRAM_MAX`; not limited at 9). Watched failing with the last row group dropped for the long kinds (`RECIP`,
  1 row, datum (0, 17)). `step200_row_limited_eltwise` with `tanh`, `div_scalar`, `exp`, `sqrt`, `recip`, `log` and
  GELU at 1, 3, 5, 8 and 17 rows, widths 2048 and 70, over NaN-primed L1 and `Dst`, against the model (ttsim; card 1,
  `1795833438`); watched failing with the long kinds built for a row fewer (`tanh` `[5, 2048]`, datum (4, 0): NaN).
- [x] **91.5 ms on `Tt`, 97.9 on `TtBackend`** (ABBA B / A / A / B, A = `c4fccda`: `Tt` 91.50 / 94.64 / 94.66 / 91.51,
  `TtBackend` 97.90 / 101.04 / 101.02 / 97.93; `1795836509`, `1795837556`, `1795838596`, `1795839648`): **-3.1 ms**
  on each, the same 24 tokens. On the card 100.2 ms a replay (`1795840706`, from 103.4), the same 4,199 ops: the
  activation chain 106.7 -> 70.3 us (kernels 52.6 -> 20.6, push 66.0 -> 29.6), -1.7 ms; the message gates' chain
  58.9 -> 52.5 us, -0.5 ms; the head's softcap (`div_scalar + tanh`) 664 -> 262 us, -0.4 ms; the rest from the
  convolutions' and residual softmaxes' `div_scalar` and `exp`.
- [x] Card 1 (`1795833438`): `step200`, `step196`, `step230`, `step282`, the toy traced on fusion, the model traced
  against transformers on `TtBackend` and on `Tt`, `step263` (Qwen3.5-4B), `step269` (SmolLM2-1.7B), `step12_mnist`'s
  single-card tests 7/7: 24/24. Shared decode: SmolLM2-1.7B 7.854 / 8.142 / 8.621 ms (`1795841749`, against 7.785 /
  8.177 / 8.665: +0.9%, -0.4%, -0.5%, single runs, within their spread), Qwen3.5-4B 33.336 / 33.827 (`1795842560`,
  against 33.467 / 34.011).
- [x] Static: fmt, clippy (default and `tt-tests/silicon`), both ship checks; `tt-kernels` 368/368.

### 4d. Broadcasts the kernels take, not copies (the model's composition, the same values)

After 4c, 451 entries a step were a lone `broadcast/expand` (11.3 us each, no kernel: row-gather and block-copy
lists), 5.1 ms, and more rode inside other entries (`1795840706`). They were the model's own `expand`s, each a copy:
the full-attention layers' dynamic key and value convolutions (each lag a narrow, an expand to a head's 128 columns
and a reshape, then a `cat`: ~29 jobs a decode call, 96 calls a step), the routed experts' weights
(`* wi.reshape([1, k, 1]).expand(..)`) and the router's normalisation (`/ sum.expand(..)`). `TtBackend`'s binary
kernels already broadcast a column (`sfpu::ops::Broadcast::Col`, `[rows, 1]` against `[rows, cols]`, any rank as its
stored matrix), and Burn hands a binary op its broadcast operand as it is.

Not a fuser: no op is fused or added, and a fuser could not see this one (the lags' expands meet their add through
a reshape that merges the heads and a `cat`). The model computes the same values with fewer copies:

- [x] `KvConv`: a decode row's taps at once, `heads + dynamic.flip([3]).swap_dims(2, 3).reshape([1, k, kh, 1])`, the
  static taps held by head (`[1, k, kh, head_dim]`, prepared once beside the rows), then one reshape back: the same
  sums (each tap plus its head's dynamic lag) as the cat of expanded lags, 4 jobs a call. A prompt (`t > 1`) keeps
  the per-lag form. The routed and the dense experts' weights and the router's normalisation broadcast implicitly.
- [x] Checked on ttsim (`Tt`, the decode shapes): the old and the new compositions give the same bits, and the
  implicit broadcasts the expanded ones (a scratch probe, not kept: it compares two compositions of one model, which the
  card gates below hold too). burn-flex: `tt-models`' Inkling tests, among them the prompt at once against its tokens one
  at a time.
- [x] Card 1 (`1795843662`): the toy traced against eager and on fusion against `TtBackend`, the routed experts
  against the dense form (toy and pretrained), the pretrained prelude against burn-flex, the model traced against
  transformers on `TtBackend` and on `Tt` (top-1, top-5, PCC as before), `step12_mnist`'s single-card tests 7/7:
  14/14. No shared op changed (SmolLM2 and Qwen3.5 untouched).
- [x] **85.2 ms on `Tt`, 91.6 on `TtBackend`** (ABBA B / A / A / B, A = `3137c10`: `Tt` 85.21 / 91.48 / 91.51 / 85.21,
  `TtBackend` 91.63 / 97.94 / 97.90 / 91.61; `1795846423`, `1795847436`, `1795848487`, `1795849542`): **-6.3 ms** on
  each, the same 24 tokens. On the card 93.3 ms a replay (`1795850562`, from 100.2), 3,625 entries (from 4,199): the
  lone broadcasts 451 -> 3 (-5.1 ms), and the entries that held one each lost it.

### 4e. Phase 4 against its estimate

**108.5 -> 85.2 ms on `Tt` (-23.3 ms, -21.5%); 108.5 -> 91.6 on `TtBackend` (-16.9)**, the same tokens throughout.
Estimated 30-45 ms (4,683 ops under 40 us, 83 ms). By part:

| Part | What | ms a step |
|---|---|---|
| 4a | the step on `Fusion<TtBackend>` (custom ops registered in the stream) | 0 by itself (its 6.9 ms against `TtBackend` was 4a') |
| 4a' | `TtBackend`'s BF16 embedding no longer widened a call (a `storage` op) | -7.4 (`TtBackend`; `Tt` already had it) |
| 4b | the QK L2 clips one fused op (`chain::L2_CLIP`, a reduce/norm fuser) | -7.0 (`Tt`) |
| 4c | long lanewise SFPU programs built for a decode row's rows (`row_limited_at`) | -3.1 (both) |
| 4d | the model's broadcasts left to the kernels, not copied | -6.3 (both) |

Of the parts, one is a fuser (4b, 7.0 ms). The estimate's premise, that fusing small ops removes most of their time,
holds only in part: an entry's floor is ~10 us (barrier, launch, gather and scatter lists; the median entry is 15.6
us), so fusing `n` ops into one saves at most `n - 1` floors, and an entry's reads stay. What is left
(`1795850562`, 93.3 ms a replay, 3,625 entries, 3,046 under 40 us for 52.2 ms):

- the attention residuals (`softmax(q S^T h^-1/2) S` over a few states, `h` = 2304): 120 entries of 77 us, 9.3 ms. One
  entry (`TT_PROFILE_DETAIL=full`, `1795802009`): `S`'s rows gathered transposed 18 us, the second product's padding
  filled 11 us, kernels 10 us, gaps 13 us. `TtBackend`'s native softmax gives 71 us: a softmax fuser alone is ~0.7 ms.
  The whole mix as one op is ~4-5 ms; it needs `attention::attention_rows` generalised (an unclamped softmax,
  fewer than 32 keys, values 72 tiles wide over several units): a roadmap item;
- element-wise chains: the experts' activation (48 x 64 us, 3.1 ms), the message gates (84 x 52 us, 4.4 ms, two
  products inside); B13b's generic SFPU chain engine would take ~2-3 ms of them (a fused chain keeps one entry's
  floor and its reads): a roadmap item, not built here;
- the short convolutions' `cat + mul + sum_dim + add + div_scalar` (151 x 32 us, 4.8 ms) and the router's scores
  (`sum_dim + sigmoid + add`, 48 x 54 us, 2.6 ms);
- products: lone `float_matmul` entries 14.6 ms (the head 3.8 ms at 390 GB/s; the rest ~17 us each, mostly the wait
  on the op before), the routed products 7.4 ms (phase 2's floor).

**The step now:** 85.2 ms on `Tt`, 91.6 on `TtBackend`, from 139.0 (-38.7%). The model runs on either; `Tt` is the
faster.

**Under both, each run logs one residency-planned capture refused and captured plainly** ("op N's transfer side
grows past a batch's room", `Session`'s transfer-side check), the same before and after each phase: the comparisons
hold. Residency machinery, out of this lane's scope: a roadmap item.

## A flaky gate (found on the way, not this lane's)

`step278_inkling::the_toy_model_runs_eagerly_on_the_card_as_on_flex` fails in about one process in seven (a
teacher-forced top-1 off burn-flex's at a margin under 0.01), with or without this lane's changes: 3 of 10 at
`02e6db1` (before phase 1), 1 of 12 at `24d5461`, 2 of 14 with the dense experts, 1 of 14 with the router's top-k by
a sort; 12 of 12 passed at `1e327cb` (inconclusive at this rate). Within one process the logits are the same bits
over 12 repeats, and after ~1 GB of GDDR filled with NaN, zeros or `1e30` and freed. A roadmap item.

### 4f. `SILU` on a decode row's rows (after the re-bless; Qwen3.5-4B, not Inkling)

Approved by the owner on the condition that the output stays what it was. Inkling has no lone `silu` (its experts'
activation is `softcap(g) sigmoid(g) softcap(u)`, `sigmoid` already row-limited), and SmolLM2-1.7B's MLP runs the fused
`tt_silu_mul` (already row-limited; its profile `1795880884` has no lone `silu`). Qwen3.5-4B has one: its DeltaNet's
convolution ends in `silu`, `tt_silu` on `Tt` (24 a step, `1795882847`).

- [x] `SILU` is `sfpu::ops::row_limited` at any row count below 32, as `SILU_MUL` (its program and one product more) already
  was: not a long kind, so not capped at `LONG_ROWS`.
- [x] The same output: `row_limited_programs_keep_the_computed_rows` (the specification's model, every row count and
  broadcast, the row past the last group not computed) and `step200_row_limited_eltwise` (`silu` at 1, 3, 5, 8, 17
  rows, widths 2048 and 70, NaN-primed; ttsim) hold the limited program to the whole-tile one bit for bit.
- [x] The re-bless (`TT_BLESS=1 cargo test -p tt-kernels --lib eltwise_jobs_are_pinned`): unblessed, only
  `eltwise_jobs_are_pinned` failed; blessed, only the two `SILU` `[1, 2048]` cases changed, their jobs' kernel words
  (the same outputs, placements and job counts; the L1 notes unchanged).
- [x] **Qwen3.5-4B -0.14 / -0.16 ms a decode step** (32- / 256-token prompts; ABBA B / A / A / B, A = `a1a5c8a`:
  33.239 / 33.370 / 33.336 / 33.193 and 33.735 / 33.889 / 33.851 / 33.687 ms; `1795883475`, `1795883768`,
  `1795884063`, `1795884357`): -0.4%, both B runs below both A runs.
- [x] Card 1 and the merged tree (main `c25f94c`): 68 gates pass, `1795884769`; Inkling 2 Mini 85.61 / 92.35 ms on
  `Tt` / `TtBackend` after the merge (`1795888077`; 85.61 / 92.03 again, `1795898084`), +0.40 / +0.41 against 85.21 /
  91.62 before it ([log](../learnings/performance-log.md#silu-on-a-decode-rows-rows-2026-11-28-card-1)).
- [x] **The merge's +0.4 ms, bisected and fixed:** main's `c8ec5e5` copied B's read table out of L1 every record; the
  table now lives in B's local data RAM, made once and read in place. Inkling 85.19 / 85.15 on `Tt`, 91.59 / 91.64 on
  `TtBackend` (`1795904760`, `1795906819`, against 85.61 / 92.07 at `c8ec5e5`, `1795905803`), the gather's tile read
  213.6 cycles (216.6 at `c8ec5e5`), 102 gates on card 1
  ([log](../learnings/performance-log.md#bs-read-table-read-in-place-the-merges-04-ms-back-2026-11-28-card-1)).

## Conformance: burn-tt routing changes run through `cargo xtask conformance`

**Run 2026-11-29 on ttsim, the tree with main `c25f94c` merged and B's read table fix (`7963128`):** both lanes match
their lists, no unexpected failure and no unexpected pass.
- Default (`--release`, `1795911541`): 3,025 run, 2,973 pass, 52 listed (24 `precision`, 23 `timeout`, 5 F64).
- `--fusion` (`1795912050`): 3,025 run, 2,970 pass, 55 listed (the same, and 3 `bug`).
- `expected-failures*.toml` unchanged.
- Not run: the silicon lanes, the only ones with `tensor_bf16` / `autodiff_bf16`. 4a′'s BF16 table path is reached
  there and by `step171_select_rows` on card 1, not by the ttsim lanes.


| Phase | Change | Burn methods reached |
|---|---|---|
| 1c | a last-dimension gather with 2-16 indices a row runs one `pick_columns` (was the staged gather); the one-index scatter-add path checks its indices are one a row | `float_gather`, `int_gather`, `bool_gather` (all through `gather_native`, where the storage is 32-bit words), `float_scatter_add` |
| 4a' | `embedding` is a `storage` op: `TtBackend` runs Burn's default `float_select` on the table as stored (a BF16 or F16 table no longer widened to F32 a call) | `module_embedding` (F32, BF16, F16 tables) |
| 4a, 4b | fusion only: `Tt` registers custom ops (`top_k_ids`, `matmul_routed`, `attention_sinks`: no Burn method) and the `tt_l2_clip` chain; conformance runs Burn's tests on `TtBackend` (and `--fusion`), where only a test composing the clip's nine ops would reach it | none directly; `--fusion` runs of `sum_dim`, `sqrt`, `recip`, `greater_elem`, `mask_fill` chains |
| 4c | `TtBackend`'s long lanewise ops (`exp`, `log`, `sqrt`, `recip`, `tanh`, the scalar division, GELU, `erf`, `sin`, `cos` and the others in `row_limited_at`) on a tile with 8 rows or fewer run only those rows; the padding is `Undefined` | `float_exp`, `float_log`, `float_sqrt`, `float_recip`, `float_tanh`, `float_div_scalar`, `float_log1p`, `float_erf`, `float_sin`, `float_cos`, `activation::gelu` and the others on small tensors |
| 4f | `TtBackend`'s `silu` on a tile with fewer than 32 rows runs only those rows; the padding is `Undefined` | `activation::silu` (`float_silu` where routed) on small tensors |

4d changes no burn-tt routing (`tt-models`' Inkling composition only): nothing for conformance.
