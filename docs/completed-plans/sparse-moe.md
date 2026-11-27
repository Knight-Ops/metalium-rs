# Sparse MoE: the routed experts only, chosen on the card, inside a trace

Status: **done** (2026-11-26, card 1, branch `inkling-2-mini`; follow-ups in the roadmap's "Mixture of experts,
generic" item). Promoted from the proposal
[moe-device-selected-expert-reads.md](../proposals/moe-device-selected-expert-reads.md); the roadmap's
"Mixture of experts, generic" item. First user: Inkling 2 Mini ([inkling-2-mini.md](../plans/inkling-2-mini.md)),
whose dense MoE is ~156 ms of a 324 ms step. Generic: Qwen3.6/3.8 need it, and sampling needs the top-k.

Out of scope here (stop and ask): fusers, `attention.rs`, encoded reads (`fast-reads`), two cards, host-side
BFP packing, `cargo xtask conformance` (card 0).

## What a routed MoE layer is

For a token `x` (`[1, hidden]`) and its router scores, the layer is
`sum over the chosen experts e, ascending: (w_e act(x gate_e, x up_e)) @ down_e`. The dense form computes every
expert and weights the unchosen zero; the routed form reads only the chosen experts' weights:

1. **ids** = the `k` best experts by `score + bias`, as I32 `[t, k]`, ascending (phase 1);
2. **gate/up**: `[1, hidden] @ [hidden, k ff]` whose `B` column blocks are the chosen experts' blocks of the layer's
   `[hidden, experts ff]` matrix (phase 2's record, columns);
3. the activation and the routing weights, elementwise on `[1, k ff]`;
4. **down**: `[1, k ff] @ [k ff, hidden]` whose `B` row blocks are the chosen experts' blocks of `[experts ff,
   hidden]` (phase 2's record, rows).

## Phase 0: the plan

- [x] This plan, the roadmap item pointed here.
- [x] B's code room measured before the record (`cargo xtask fw-size`, 2026-11-26): `dm_b` safe 43,600 of 52,224
  bytes (8,624 free), fast-reads 7,248 free, encoded-guard 6,936, **profile+encoded-guard 3,956** (the tightest).
  The record's expansion is `tt-isa` code shared with the host, out of the per-tile loops; its budget is ~1 KB.
- [x] Roadmap W4 checked: the top-k / top-p item is open and has no owner or branch (2026-11-26).

## Phase 1: top-k on the card

**Contract.** `top_k_ids(x, k)`: for each row of `x` (`[rows, n]`, F32), the column indices of its `k` largest
values as I32 `[rows, k]`, **in ascending index order**. The order is argmax's (`sfpu::select`): a total order on
`(key, index)`, every NaN above every number, `-0` equal to `+0`, and of equal keys the smaller index first. So the
chosen set is the first `k` of a stable descending sort (burn-tt's `sort`, `sfpu::sort`'s contract), and argmax is
`k = 1`. `k <= 16`, `k <= n`.

*Ties against burn-flex.* burn-flex's `argsort`/`topk_with_indices` sort with `sort_unstable_by`, so the members of
a tie at the `k`-th place are not defined there; the gate compares against burn-flex where the `k`-th and
`(k+1)`-th keys differ, and against the stable rule (the host oracle, and burn-tt's own sort) where they tie.

**The kernel** (`tt_kernels::sfpu::topk`), argmax's shape (a reduction kernel's roles, one body a tile, stored once
and repeated):

- *Accumulate* (each tile of the row): each lane keeps a list of its `k` best `(key, index)` pairs in `Dst`
  (`SPILL_ROW..`), sorted; the four row-0 groups' values of the tile are inserted in turn (a compare-exchange down
  the list). One vector carries tile rows `4g..4g + 3`, so a job is a group of four rows (jobs in parallel).
- *Finish*: `k` rounds over the lanes' lists; round `r` takes the best pair worse than round `r - 1`'s (a total
  order: no pair is taken twice, no state but the last pair), folded across the eight lanes of a lane row
  (`rotate_row`), which leaves the `k`-th best, `T`. Then `k` rounds in ascending index: round `r` takes the
  smallest index among the pairs at or above `T` greater than round `r - 1`'s, and writes it to column `r` of its
  row (each lane compares its own column with a counter in `Dst`, so every round is the same code, a loop).
- *Wide rows* (sampling's vocabularies): partials of runs of tiles on many units, each `k` candidates per row
  (keys in columns `0..k`, indices in `16..16 + k`), then one choice over them, as `argmax_row` folds.

- [x] 1a. The programs and the interpreter's oracle (`sfpu::interp`), held to the host rule over random rows, ties,
  NaN, infinities, signed zeros, subnormals, extremes and `k` in 1..=16 (`sfpu::topk`'s tests; widths 1-200, every
  row group of a tile row).
- [x] 1b. `Session::top_k_ids`, its jobs (`tensor::top_k_ids`: a job a row group of a tile row, each writing back
  only its four rows, one 256-byte run), refusals (`k`, dtype, width) as typed errors, padding declared
  (`tensor::TopKIds`: needs nothing, leaves undefined). Rows up to `32 x TOP_K_RUN_MAX` (1,024) columns.
- [x] 1c. Wide rows: partials over units (`tensor::top_k_partials`: each run's `k` best, keys in columns `0..k`,
  indices in `16..16 + k`, `topk::partial_finish`), levels of folds past `TOP_K_FAN_IN` (64) partials
  (`top_k_fold`), the choice (`top_k_choose`; `topk::accumulate_pairs` then the usual finish), each one op; the
  interpreter's oracle (`reference_wide`) held to the host rule, ties across runs and levels; ttsim widths 1,100,
  4,097, 65,601 (a level), silicon also 151,936 and 248,320; watched failing (a partial one round short, seen
  by rows whose `k` best lie in one run).
- [x] 1d. ttsim gate (`step279_topk`): the host's rule and burn-flex's (away from numeric ties and NaN, where
  burn-flex's `total_cmp` and unstable argsort define another order or none), widths 1-1,000, `k` 1/8/16, rows
  across row groups and tile rows (33), the ids chained into a gather and a reduction (bit for bit); watched
  failing (the rounds by key one short: every test fails); negative control (the `k`-th best lowered).
- [x] 1e. burn-tt: `burn_tt::top_k_ids` (a custom op beside `rms_norm`, `matmul_wide`: `None` off `TtBackend`, for
  the caller to compose); residency (`assert_native_model`: no download, nothing staged); `SMOKE` entry. Burn's
  `float_topk` is not routed through it: its contract is the values in descending order, and Burn's
  `topk_with_indices` is a sort's composition in its tensor API, not a backend method. No Burn method changed, so
  Burn's conformance suite does not reach it.
- [x] 1f. Silicon on card 1: `step279_topk` 4/4 (`1795702943`, release).
- [x] 1g. Inkling's router: `route` takes the ids (`inkling::top_k_ids`: the native op on the card, a sort's first
  `k` sorted elsewhere), gathers the chosen scores, normalises them over the `k` (as `transformers` does) and
  scatters them into `[t, experts]`. The routed form finds the ids again from those weights (the `k` positive
  ones), so `moe_experts` keeps its signature. (Since 2026-11-27 `route` returns the ids and their weights,
  `tt_models::moe::Routing`, and `moe_experts` takes them: [inkling-speed.md](../plans/inkling-speed.md).)

## Phase 2: the record

**`GATHER_INDEXED`** (`tt_isa::dm::record`, a new op, 6 entries): a `GATHER`'s header, `A` and `B`, then
`[idx_at, r, block, bound, mode, 0, 0, 0]`. The mover reads `v`, index `r` of the I32 tile at `idx_at` (the ids'
tile row 0, as `SELECT_ROWS` reads its indices), refuses `v >= bound` (`error::DOMAIN`) before any read, and expands
the `GATHER` with `B` moved by `v` blocks:

- `mode` 0, **columns** (gate/up): `B`'s first column `j0` becomes `v * block + j0`; the record's columns must lie in
  one block (`j0 + cols <= block`);
- `mode` 1, **rows** (down): `B`'s first tile row moves by `v * block` (its reference's `first` by `v * block * ct`);
  the record's `K` tiles must lie in one block.

Everything else is the `GATHER`'s: its checks, its reads (by column or interleaved, a span or tile by tile), its L1
slots. The host's `expand` reads every index as 0 (geometry), `expand_reads` the L1 reader. Both read modes: records
are never host-encoded (only plain reads outside records are, `DataMover::upload_form`), so a fast image expands it
on the card as a safe one does. Not with `GATHER_PREFETCH`, a transposed or a resident `B` (refused).

**As built** (2026-11-26): `record::indexed_gather` resolves the record into the `GATHER` its index makes, outside the
shared expansion (`expand_for`), whose code -- every model's gathers -- is unchanged: the host's `expand` and
`expand_reads` resolve it first, and the B mover resolves it in its own copy of the record after waiting for and
publishing the index (`run_record`, as `SELECT_ROWS`). B's image: +808 bytes safe, +788 in profile+encoded-guard
(3,168 left); `run_record` keeps the expansion inlined (10,660 bytes against 10,800). Two cheaper forms lost:
resolving inside `expand_for` by a recursive call (+832 bytes, but the expansion was outlined from `run_record`: the
layout every model's gathers run in moved) and by a local copy there (+2.5 KB: the compiler outlined `pad`). The
barrier analysis takes it as an indexed record (every block its index could name, `barriers::indexed`).

- [x] 2a. The encoding, its expansion and unit tests: the reads equal a `GATHER` of the moved `B` (columns and rows,
  interleaved and by column, every index, rows 0-31 of the index tile); refusals before any read (index at and past
  `bound`, negative, a block overrun, a moved block past `B`, transposed/resident/prefetched `B`, a stray word, an
  unknown mode, a zero block); unresolved, the sink's expansion refuses it (`OP`).
- [x] 2b. The mover: waits for the index's read and publishes it, then resolves the record in place (the stream cap
  then a `GATHER`'s). B's room re-measured in every feature set (above); firmware clippy in safe, profile, fast-reads,
  encoded-guard and encoded-guard+profile.
- [x] 2c. ttsim gate (`step280_routed_matmul`) with a negative control (an id at the block count, `u32::MAX`, or
  `0x8000_0000`: `DOMAIN`, code 11) on the mover's part alone (`Session::probe_gather_indexed`: in a product its kernel
  would wait for the refused reads, and on ttsim the tile wedges), before any silicon run; `step172`/`step173`/`step280`
  in safe, fast-reads and fast-reads+encoded-guard.
- [x] 2d. Silicon on card 1: `step280` 3/3 and `step279` 4/4 (`1795704795`); `step12_mnist`'s single-card tests 7/7
  (`1795704816`).

## Phase 3: the routed form

`moe_experts` keeps its signature; with the ids on the module's routing result it takes the routed form:

- a product over the layer's **whole** expert matrix (one tensor a matrix a layer, not chunks: the routed product
  names any expert), with the routed result's column runs cut at expert blocks, each `GATHER` rewritten to
  `GATHER_INDEXED` (block `r` of the result reads expert `ids[r]`), and the ids' tile read into a slot first;
- the products' `K` order is ascending in `FP32` partials under every schedule (`tile_op::matmul`), and a
  zero-weighted expert adds exact zeros, so the routed and dense forms agree bit for bit when their `K` chunks of
  `down` fall on expert blocks: the dense `down` takes the same chunking.

- [x] 3a. `Session::matmul_routed` (`tensor::matmul_routed`): `A` packed as a row, the plain product over `B`'s
  first `k` blocks (column runs cut at the blocks, `K` whole or streamed; rows: `K` streamed in chunks that divide a
  block), each `GATHER` then a `GATHER_INDEXED` of its block, each job first reading the ids' tile row into the
  arena's last tile slot, kept out of every layout while the jobs are planned (`l1::set_arena_end`) and noted as
  planned (so no read ahead lands on it). Gate `step280`: bit for bit the dense product (columns: the chosen
  blocks; rows: the dense row with zeros elsewhere), FP32/BF16/BFP8/BFP4, interleaved and by column, HiFi4 and Lo,
  ids rows 0/5/17; watched failing (the index's shift dropped: both fail). So a `K` streamed in chunks through L1
  halves is the whole chain's bits, and a zero block's terms are exact. burn-tt's side is with 3b.
- [x] 3b. Inkling: whole-matrix expert storage (`InklingConfig::expert_chunk` is every expert: one `DenseChunk` a
  layer; the BFP4 model loads in 251 s, its 1.36 GB F32 staging fitting experts first), the routed form
  (`burn_tt::matmul_routed`, one token's three products at a time, `moe_experts`' routed path on the card; the
  dense form behind `inkling::set_routed_experts(false)`). burn-tt: `matmul_routed` (Engine, both engines,
  the ttsim engine). Residency planning was off for the model's captures (`step278_inkling::traces_on`; on again
  since [residency-scaling.md](../plans/residency-scaling.md): 143.2 ms a step): it never
  planned them while the router sorted, and with the top-k on the card its planner takes minutes a capture
  (`docs/learnings/silicon-operating-notes.md`).
- [x] 3c. Card 1: routed bit for bit against dense (`step278_inkling`):
  `the_routed_experts_are_the_dense_form_bit_for_bit` (a toy's layers, F32/BFP8/BFP4, one and three tokens,
  `1795705232`) and `the_model_s_routed_experts_are_its_dense_form_bit_for_bit` (the pretrained model, BFP4,
  performance contract: a 12-token prompt in chunks of 8 and 4 and three decode steps, eager routed and dense the
  same logits at every prediction; the traced generator's the eager routed schedule's, bit for bit; loaded in
  251 s, traces built in 123 s, `1795708438`). The toy's eager and traced gates pass routed (`1795707...`).

## Phase 4: measure

- [x] Traced decode, BFP4 experts, batch 1, `--profile`, against 312.1 ms (`1795647097`); scoreboard and log rows
  (contract, conditions, run IDs); the op-class table below; what fusers and fused attention are now worth.

## Results (2026-11-26, card 1)

Inkling 2 Mini, release, card 1 (p150a), every tile, traced (`TracedGenerator`, steps attending to 64 positions,
prompt chunks of 8, capture reuse on, residency planning off), the performance contract with **BFP4 experts**
(whole matrices, routed), BFP8 projections, BF16 tables and KV cache, an F32 router.

**Decode, batch 1: 146.3 ms a step** host-timed (median of 23, 146.19-146.28; `1795710240`; 146.25 of 31 in the
quality gate's run, `1795711926`), from 312.1 dense (`1795647097`): **-53%**, the same greedy tokens. Quality
unchanged: top-1 92.19%, top-5 99.22% against HuggingFace, PCC 0.99969 against the emulated model (`1795711926`);
BFP8 experts eagerly 99.22% / 100%, PCC 0.99928 (`1795711926`); the reference-contract prelude's top-1 burn-flex's
at every position (`1795711926`). On the card 157.3 ms a replay (profile mode, median of 394,
`1795711095`; 5,529 ops, 158.6 ms of their spans), from 323.7. With the router's scatter still in it the step was
198.4 ms (`1795708998`): Burn's `scatter` composes one op an index on the card, ~45 ms of 212; the router now
masks below the `k`-th chosen score instead.

| Op class (the step, on the card) | Ops | ms | % |
|---|--:|--:|--:|
| other products (projections, gates, mixes, head) | 1,241 | 26.4 | 16.6 |
| MoE: router (logits, scores, top-k twice, gathers, normalisation, mask) | 384 | 25.9 | 16.3 |
| other elementwise and layout | 1,104 | 22.1 | 13.9 |
| norms and L2 clips | 812 | 18.7 | 11.8 |
| broadcasts (expand) | 1,006 | 13.7 | 8.7 |
| MoE: routed expert products (with what fused after them) | 144 | 11.5 | 7.3 |
| attention core and attention-residual mixes (products, softmax) | 120 | 9.2 | 5.8 |
| embedding lookup (widens the BF16 table) | 2 | 7.3 | 4.6 |
| short convolutions | 152 | 6.6 | 4.2 |
| MoE: activation chain (softcaps, sigmoid, routing weights) | 48 | 5.8 | 3.6 |
| message gates | 96 | 4.6 | 2.9 |
| attention: KV cache writes | 96 | 3.0 | 1.9 |
| concatenations | 180 | 2.9 | 1.9 |
| MoE: `A` packed as a row | 144 | 0.9 | 0.6 |
| **step (the stamped ops' spans)** | **5,529** | **158.6** | |

Classes by each fused op's first-named work (`ops.tsv`); the MoE's by label: `matmul_routed`, `topk/ids` and the
router's gathers, the softcap chain.

**What changed.** The MoE fell from ~190 ms (products 81.6, activation chains 74.2, top-k 20.3, scaling 10.9,
logits 2.7) to **44.1 ms**: the expert products read only the routed experts (1.77 GB in the 108 unfused products'
7.2 ms, ~247 GB/s; the dense form read 30.5 GB a step), and the activation chains run `[1, 8 x 1152]`, not
`[1, 36864]` four times. Predicted (the dense profile): ~156 ms off the step; measured: 165.1 ms off on the card
(323.7 to 158.6) and 165.8 host-timed, the dense router's sort and scaling (31 ms) gone with it.

**What is left, by measurement:**

- **The router: 25.9 ms** (2026-11-27: ~8.7 ms, the ids found once and handed to the experts, a gather of `k` indices
  a row one op; [inkling-speed.md](../plans/inkling-speed.md) phase 1), now the MoE's largest part: two top-k ops a visit (`route`'s, and `moe_experts` finding
  the ids again from the weights, which its signature carries: ~4 ms), `min_dim` composed by Burn's defaults
  (argmin, argmax, gathers: 4.0 ms), and ~10 small ops of `[1, 128]`. Passing the ids and their weights to the
  routed form, and a native `min_dim`, are worth ~8-10 ms; the router's F32 logits (an SFPU sum of `[2304, 128]`
  products, 2.7 ms) as one product, a little more.
- **Fusers: up to ~45 ms.** 4,683 of the step's 5,529 ops take under 40 us (median 14.4 us; 83.1 ms in all): the
  elementwise chains, broadcasts, norms, clips, convolutions and gates (72 ms in the classes above, ~3,300 ops). A
  fuser that runs each chain as one op keeps one op's floor (~10-15 us) and its arithmetic; folding the chains to a
  third as many ops bounds ~30-45 ms. (Out of this plan's scope.)
- **Fused attention: ~12-20 ms**, 8-13% of the step: the composed core and residual mixes (9.2 ms, 120 ops),
  the KV writes (3.0 ms) and the attention's share of the clips, bias and broadcasts.
- **The embedding lookup: 7.3 ms** a step (it widens the whole BF16 table; roadmap's burn-tt item).
- **The routed products** read at ~247 GB/s, half the card's rate: each is small (8 experts' blocks), on few units
  (`THIN_STREAM` counts); one op for the three products of a token, or more units a product, is the lever after
  the above. The bandwidth floor with routed BFP4 experts stays ~7 ms.

What a step of this model costs is now op count (as Qwen3.5's), not GDDR.
