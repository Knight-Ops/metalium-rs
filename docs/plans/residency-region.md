# Residency region: a nonzero region for Inkling 2 Mini

Status: **done** (2026-11-27, card 1, branch `inkling-2-mini`). The roadmap's "Inkling 2 Mini's residency
region is 0 bytes" item, found in [residency-scaling.md](residency-scaling.md) ("What the plan does for this model").
The region and its cap are [planned-l1-residency.md](../completed-plans/planned-l1-residency.md)'s (2h).

Out of scope (stop and ask): which tensors qualify, the rewrite rules, other trace or session machinery, fusers,
`attention.rs`, the router, two cards.

## Phases

- [x] 1a. What sets the cap: each captured op's need and the products' blocks against smaller arenas.
- [x] 1b. The products' +6.3 ms with residency on: explained (the profile's runs, not the products).
- [x] 2. A region that leaves the products their blocks, generic: where `DATA`'s top has too little room, the region
  goes above `DATA` (the trace arena, on by default), every layout as without a region.
- [x] 3. Gates on ttsim and card 1.
- [x] 4. Inkling, SmolLM2-1.7B and Qwen3.5-4B measured; the default by measurement.

## 1a. What sets the cap

`residency::cap` is `DATA.end` less the highest need of any op in the plan pass (`OpRecord::l1_need`: the lowest arena
end at which its layouts are the ones it has). Inkling 2 Mini's captures (`TT_DBG_PLANS`, a temporary log of every
`matmul::plan_floor` answer and every captured op's need, run `1795753539`, card 1; not committed), the ops needing more
than `DATA.end` less 96 KiB, over the step's and the chunk's plan passes and planned captures:

| Ops | Need | Short of `DATA.end` | What |
|--:|--:|--:|---|
| 768 | 1,048,576 | 0 | products whose staging `pipelining_pays` chose with both stagings' floors noted: the pipelined (`SlotsHalf`) plan of a `K`-whole block is laid out in half the arena, its floor `DATA.end` exactly |
| 4 | 1,047,424 | 1,152 | the embedding lookup's cast: its chunk sized to the arena |
| 480 | 1,040,384 | 8,192 | one-row products of `K` = 2-5 tiles into 2304 columns (`[1, k, 2304]`, TF32): the widest block that fits, 54 columns |
| 964 + 192 | 1,037,952 | 10,624 | `K`-whole products at `K` = 2304 (72 tiles) in blocks of 2 columns: `qkv`, the shared expert, the head, the routed experts, the chunk's `K`-blocked products |
| 96 | 1,029,632 | 18,944 | `[192, 16, 1024]` (attention's chunk products) |
| 12 | 997,504 | 51,072 | the head's soft cap (`div`, `tanh`, `mul` on the 201,024-wide logits): chunks sized to the arena |

**The products' floor is the probe's, not the layout's.** A `K`-whole block of 2 columns at `K` = 2304 needs
`DATA.base + 4160 ((kt + 1)(nc + 1) - 1)` = 1,037,952 as `matmul::plan_floor` probes it, `A` unpacked (`kt` = 72 slots).
The decode products run a packed `A` (`tensor::packed_a_slots`: 3 slots), so the layout that runs needs ~751 KB; the
choice of 2 columns is what a smaller arena changes: past 10,624 bytes of region every one of them narrows to 1 column
(`R16k` ... `R110k` probes: `[1, 72, 1]`). The same holds for the 1.7B at `K` = 2048 (2h-i), whose floor leaves 110,464
bytes, more than the 96 KiB ceiling; at `K` = 2304 it leaves 10,624.

**Every high need is a choice sized from the arena** (the widest block, the largest chunk), not a layout that must be
that large.

## 1b. The +6.3 ms on products: the profile's runs

The residency-scaling profiles (`1795711095` off, `1795720978` on) class each profiled entry by its first op. An entry is
a **run**: the ops between two barriers that barrier pruning (`barriers.rs`) kept, its label the ops' labels joined by
`+`. With residency on, the dropped writes (2,502 a step) remove GDDR dependencies, 99 barriers go, and the activation
chain's and the message gates' SFPU ops join the run of the product before them:

| Run (Step(64), per replay) | Off: runs, ms | On: runs, ms |
|---|--:|--:|
| `float_matmul` alone | 422, 10.12 | 376, 9.17 |
| `matmul_routed` alone | 84, 5.70 | 48, 3.25 |
| `float_matmul + float_tanh + float_matmul` | 96, 2.88 | 0 |
| `float_tanh + float_neg + float_add_scalar + float_mul + float_mul + float_add` | 88, 4.21 | 0 |
| `float_matmul + float_tanh + float_matmul + float_tanh + float_neg + float_add_scalar + float_mul + float_mul` | 0 | 96, 6.01 |
| `matmul_routed + float_div_scalar + float_tanh + float_mul_scalar + sigmoid + float_mul` | 12, 1.60 | 48, 6.26 |

A product alone takes what it took (`float_matmul`: 24.0 against 24.4 us a run; `matmul_routed`: 67.9 against 67.7 us):
the products are not slower. The +4.1 and +2.2 ms on the product classes are elementwise ops counted under the product
whose run they joined, and the -7.9 ms on the activation chain is the same ops leaving that class. Recorded in
[the operating notes](../learnings/silicon-operating-notes.md).

## 2. Where `DATA`'s top has no room, the region goes above `DATA`

A region that leaves the products their blocks needs either choices not sized from the arena (a block chosen as in the
whole arena and kept where its layout, `A` packed, fits below the region; and the arena-sized chunks of the cast and
the soft cap) or a region outside `DATA`. The second existed:
[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8, P3 (`Session::set_trace_arena`, opt-in
`TT_TRACE_ARENA=1`, on the list of knobs to delete): a capture's region at the top of the trace arena
(`tt_isa::l1::TRACE_ARENA`: `DATA`, the 88 KiB capture-only arena and the program slots, which a trace's kernels never
run from), every layout planned in `DATA` as outside a capture but the products' `B` rings, which reached past `DATA` up
to the region. It had changed nothing on the 1.7B (16.78 against 16.78 ms, 2026-10-23), whose region fits at `DATA`'s
top. On Inkling it is the region: both captures plan in 96 KiB (`budget 98304`, run `1795756896`,
`TT_PROBE_RESIDENCY_GRAPHS`) and nothing narrows.

**The rule, now the default** (`Session::plan_of`, `begin_capture`):
- A plan pass is laid out as before: the whole of `DATA`, no region.
- The region at `DATA`'s top takes `min(cap, 96 KiB)`, as before (2h). **Where that is less than 96 KiB** and the trace
  arena is allowed (on by default; `TT_TRACE_ARENA=0` at open, `Session::set_trace_arena(false)` turn it off), the region
  goes **above `DATA`** instead: 96 KiB at the top of the trace arena (`0x11E000..0x136000`). Its planned capture plans
  in the whole of `DATA`, every layout as in its plan pass, and its movers may name the trace arena.
- **The `B` rings stay in `DATA`** (P3 moved them up to the region): every layout of a planned capture above `DATA` is its
  plan pass's. The rings' extra room had bought nothing on the 1.7B (P3) nor on Inkling (139.0 ms either way, below).
- A later plan pass keeps a held capture's region (2h-ii, `planned_base`); above `DATA` that is the whole of `DATA` again.
- A fixed region (`TT_RESIDENCY_REGION`, `set_l1_region`) stays at `DATA`'s top, as before.

So a model with room for the whole region at `DATA`'s top (the 1.7B, Qwen3.5-4B: their `K` = 2048 and 2560 products
leave more than 96 KiB) is laid out and planned exactly as before; one without (Inkling 2 Mini) keeps 96 KiB above it.

**Gates.** `step222` `a_capture_in_the_trace_arena_replays_as_the_ops_run_fresh` now takes both sides of the rule on one
layer (a `K` = 1024 product, ~96 KiB of room): with a 192 KiB ceiling the region goes above `DATA`, every op's `l1_top`
at or below `DATA.end`; with a 32 KiB one it stays at `DATA`'s top, the ops below it; each bit for bit as the layer runs
fresh. **Watched failing** with the region always above `DATA` (the 32 KiB case's assertion). P3's control (the movers'
host containment left at `DATA`) no longer fails: with the rings in `DATA` no gather names the trace arena. `step219`'s
cap test, `step221` and `step222`'s poison test pin the trace arena off, as P3 left them.

## 3. Gates

On the final code:
- **ttsim:** `step197`, `step217`, `step219`, `step220`, `step221`, `step222`, `step228` (24 passed, 5 silicon only),
  `step187`, `step193`, `step205`, `step214`, `step216`, `step218` (36 passed, 15 silicon only); `tt-kernels` unit tests
  366 of 366.
- **Card 1** (`1795777084`, 41 of 41): the residency gates above (28); `step278_inkling`'s toy gates, routed-against-dense
  gate and `the_model_s_routed_experts_are_its_dense_form_bit_for_bit` (the model traced bit for bit its eager schedule,
  the region above `DATA`); `step12_mnist`'s seven single-card tests; `step263_qwen35_traced`
  `traced_generation_equals_the_eager_one_and_agrees_with_flex`; `step269` `smollm2_1_7b_agrees_with_huggingface_smoke`.
  `step278`'s model gate with residency off (`TT_RESIDENCY=0`, `1795778655`). On the P3 build before the rule: 39 of 39
  (`1795760591`), the model gate with residency off (`1795761278`), `step263` and `step269` (`1795761736`).
- fmt, clippy (both feature sets), the silicon build (`--no-run`), `check-no-sim-in-ship`, `check-no-flex-in-backend`.

## Results

**A fixed region on Inkling** (`TT_RESIDENCY_REGION=<bytes>`: both passes keep it at `DATA`'s top, every op planned
below it; BFP4 experts, routed, traced, batch 1, performance contract; release, card 1, every tile, steps attending to
64 positions, chunks of 8, capture reuse on; one process a run; the same tokens in every row):

| Region | Decode, median of 23 (p10-p90) | Run |
|--:|--:|---|
| 0 (the cap, before) | 143.12 ms (143.08-143.14) | `1795753539` |
| 16 KiB | 144.92 (144.83-145.02) | `1795754098` |
| 32 KiB | 142.95 (142.82-143.01) | `1795754652` |
| 64 KiB | 140.08 (139.98-140.20) | `1795755225` |
| 96 KiB | 139.56 (139.46-139.65) | `1795755781` |

Past 10,624 bytes every `K`-whole product narrows to a column a block; the region's residents pay for that from 32 KiB.

**96 KiB above `DATA` against the region at `DATA`'s top (0 bytes here), ABBA by process** (same conditions, the same
tokens in all eight):

| Region | Run | Decode, median of 23 (p10-p90) |
|---|---|--:|
| P3 (rings past `DATA`), above | `1795757530` | 139.04 ms (138.97-139.13) |
| P3, above | `1795758068` | 139.02 (138.91-139.11) |
| at `DATA`'s top, 0 | `1795756979` | 143.14 (143.09-143.26) |
| at `DATA`'s top, 0 | `1795758605` | 143.15 (143.08-143.21) |
| rings in `DATA`, above | `1795768287` | 139.04 (138.95-139.12) |
| rings in `DATA`, above | `1795769897` | 139.08 (138.94-139.14) |
| at `DATA`'s top, 0 | `1795768818` | 143.15 (143.11-143.21) |
| at `DATA`'s top, 0 | `1795769352` | 143.12 (143.07-143.18) |

**-4.1 ms a step (-2.9%): 139.0 ms**; the default since, with nothing set: 139.05 / 138.99 ms (`1795774871`,
`1795775412`). On the card (profile mode, median of 394 replays): **150.2 ms** a replay (`1795775969`, the rule; P3
the same, `1795759175`; 5,603 runs, 151.9 ms of spans) against 153.8 (`1795720978`, region 0, 5,430 runs, 155.2 ms). The runs
regroup again (residents change which barriers stand), so an op-class table compares different groupings; the runs
whose grouping held: RMSNorm alone 289 runs 4.90 -> 245 runs 3.72 ms, a broadcast's row gather 563 runs 5.85 -> 4.72,
attention (`qk`, scale, softmax, `pv`) 120 runs 9.23 -> 8.69, the shared expert's activation chain 96 runs 6.01 -> 5.54.
GDDR free after the traces: 9.33 GB (fullest channel 1.153 GB) against 9.38 (1.158) at region 0 (`1795757530`,
`1795758605`): 44 MB more held. The whole test (load, build, 4 + 24 tokens) took 537 s against 545-551 s.

**SmolLM2-1.7B** (`TT_GEN_MODEL=smollm2-1.7b-instruct cargo xtask bench --filter silicon_bench_models::traced_generation`,
`TT_GEN_FLEX_SAMPLES=1`; card 1, every tile, performance contract, 512-position cache; ms, medians of 9):

| Region | Run | Decode step, 32 / 128 / 256 tokens | First token, 32 / 128 / 256 | Programs restored at 128 |
|---|---|--:|--:|--:|
| at `DATA`'s top (off) | `1795764648` | 7.775 / 8.202 / 8.695 | 18.52 / 27.06 / 44.36 | 1.24 MB |
| at `DATA`'s top (off) | `1795765455` | 7.797 / 8.188 / 8.659 | 18.44 / 27.18 / 44.13 | 1.19 MB |
| at `DATA`'s top (off) | `1795772064` | 7.773 / 8.203 / 8.692 | 18.42 / 28.22 / 44.13 | 2.08 MB |
| P3, above | `1795763828` | 7.781 / 8.207 / 8.703 | 18.43 / 27.48 / 44.18 | 1.73 MB |
| P3, above | `1795766270` | 7.791 / 8.219 / 8.672 | 18.36 / 27.64 / 44.17 | 1.54 MB |
| rings in `DATA`, above | `1795770433` | 7.758 / 8.212 / 8.679 | 18.43 / 28.27 / 44.24 | 2.19 MB |
| **the rule** (at `DATA`'s top) | `1795772908` | 7.758 / 8.195 / 8.677 | 18.43 / 27.48 / 44.08 | 1.29 MB |

The decode step is the same in every row. The 128-token prompt's first token moves with the programs a generation
restores from GDDR (the traces' programs do not all fit the cache), which differs from process to process: 27.06-28.22
ms at `DATA`'s top alone, every configuration inside that spread. The rule keeps the 1.7B's region where it was.

**Qwen3.5-4B** (`silicon_bench_models::qwen35_traced_generation`, card 1; ms):

| Region | Run | Build | Prefill, 32 / 256 tokens | Decode step, 32 / 256 |
|---|---|--:|--:|--:|
| at `DATA`'s top (off) | `1795767351` | 116.9 s | 401.7 / 3213.0 | 33.48 / 34.00 |
| at `DATA`'s top (off) | `1795767620` | 116.3 s | 401.6 / 3213.2 | 33.52 / 34.01 |
| P3, above | `1795767080` | 116.3 s | 401.6 / 3214.7 | 33.48 / 34.04 |
| P3, above | `1795767888` | 116.3 s | 401.5 / 3213.2 | 33.47 / 33.98 |
| **the rule** (at `DATA`'s top) | `1795773755` | 117.3 s | 401.8 / 3213.6 | 33.50 / 33.99 |
| **the rule** (at `DATA`'s top) | `1795774025` | 116.5 s | 401.7 / 3213.3 | 33.48 / 33.99 |

## Report

- **Why Inkling's region was 0:** its `K` = 2304 products' 2-column blocks leave 10,624 bytes of `DATA` (their probe
  charges `A` unpacked), their pipelined plans none, and the embedding cast and the head's soft cap, sized from the arena,
  little more. The cap (2h) takes only what leaves every op's layout, so 0.
- **The +6.3 ms on products with residency on** was the profile's grouping: barriers go with the dropped writes and the
  elementwise ops join the products' runs. A product alone is as fast as before.
- **A region at `DATA`'s top** narrows the products: worse at 16 KiB, better from 32 KiB, 139.56 ms at 96 KiB.
- **Above `DATA`** (the trace arena), nothing narrows: **139.0 ms against 143.1** (-4.1 ms, -2.9%), the same tokens,
  traced bit for bit; 150.2 ms a replay on the card against 153.8. The default now where `DATA`'s top has too little
  room. P3's `B` rings past `DATA` bought nothing here either and are retired; the rings stay in `DATA`.
- **SmolLM2-1.7B and Qwen3.5-4B** have room at `DATA`'s top and keep their region there, laid out as before: decode and
  prefill unchanged (the 1.7B's 128-token first token spreads 27.1-28.3 ms from process to process).
- **Next** (roadmap): choices sized from the arena by their probe rather than their layout, and widths chosen by time.
