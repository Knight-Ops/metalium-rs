# Residency region: a nonzero region for Inkling 2 Mini

Status: **in progress** (2026-11-27, card 1, branch `inkling-2-mini`). The roadmap's "Inkling 2 Mini's residency
region is 0 bytes" item, found in [residency-scaling.md](residency-scaling.md) ("What the plan does for this model").
The region and its cap are [planned-l1-residency.md](../completed-plans/planned-l1-residency.md)'s (2h).

Out of scope (stop and ask): which tensors qualify, the rewrite rules, other trace or session machinery, fusers,
`attention.rs`, the router, two cards.

## Phases

- [x] 1a. What sets the cap: each captured op's need and the products' blocks against smaller arenas.
- [x] 1b. The products' +6.3 ms with residency on: explained (the profile's runs, not the products).
- [x] 2. A region that leaves the products their blocks, generic: the trace arena (P3) on by default.
- [ ] 3. Gates on ttsim and card 1.
- [ ] 4. Inkling, SmolLM2-1.7B and Qwen3.5-4B measured; the default by measurement.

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

## Results

**A fixed region on Inkling** (`TT_RESIDENCY_REGION=<bytes>`: both passes keep it, every op planned below it; BFP4,
routed, traced, batch 1, performance contract; release, card 1, every tile, chunks of 8, capture reuse on; one process a
run; the same tokens in every row):

| Region | Decode, median of 23 (p10-p90) | Run |
|--:|--:|---|
| 0 (the cap, today) | 143.12 ms (143.08-143.14) | `1795753539` |
| 16 KiB | 144.92 (144.83-145.02) | `1795754098` |
| 32 KiB | 142.95 (142.82-143.01) | `1795754652` |
| 64 KiB | 140.08 (139.98-140.20) | `1795755225` |
| 96 KiB | 139.56 (139.46-139.65) | `1795755781` |
| the trace arena, 96 KiB above `DATA` | **139.01** (138.88-139.07) | `1795756896` |

**The trace arena against the region at `DATA`'s top, ABBA by process** (same conditions; the same tokens in all four):

| Trace arena | Run | Decode, median of 23 (p10-p90) |
|---|---|--:|
| off (region 0) | `1795756979` | 143.14 ms (143.09-143.26) |
| on (96 KiB) | `1795757530` | **139.04 ms** (138.97-139.13) |
| on (96 KiB) | `1795758068` | **139.02 ms** (138.91-139.11) |
| off (region 0) | `1795758605` | 143.15 ms (143.08-143.21) |

**-4.1 ms a step (-2.9%)**, 139.0 ms. On the card (profile mode, median of 394 replays): **150.2 ms** a replay
(`1795759175`, 5,603 runs, 151.9 ms of spans) against 153.8 (`1795720978`, region 0, 5,430 runs, 155.2 ms). The runs
regroup again (residents change which barriers stand), so an op-class table compares different groupings; the runs
whose grouping held: RMSNorm alone 289 runs 4.90 -> 245 runs 3.72 ms, a broadcast's row gather 563 runs 5.85 -> 4.72,
attention (`qk`, scale, softmax, `pv`) 120 runs 9.23 -> 8.69, the shared expert's activation chain 96 runs 6.01 -> 5.54.
GDDR free after the traces: 9.33 GB (fullest channel 1.153 GB) against 9.38 (1.158) at region 0 (`1795757530`, `1795758605`): 44 MB more held. The whole test (load, build, 4 + 24 tokens) took 537 s on against 545-551 s off.

Past 10,624 bytes every `K`-whole product narrows to a column a block; the region's residents pay for that from 32 KiB.

## 2. The region above `DATA`: the trace arena

A region that leaves the products their blocks needs either choices not sized from the arena (a block chosen as in the
whole arena and kept where its layout, `A` packed, fits below the region; the arena-sized chunks of the cast and the
soft cap too) or a region outside `DATA`. The second exists:
[decode-to-bandwidth.md](../completed-plans/decode-to-bandwidth.md) Phase 8, P3 (`Session::set_trace_arena`): in a
capture the persistent region moves to the top of the trace arena (`tt_isa::l1::TRACE_ARENA`: `DATA`, the 88 KiB
capture-only arena and the program slots, which a trace's kernels never run from), only the products' `B` rings reach
past `DATA` (up to the region's base), and every other layout, block width and run length plans in `DATA` as outside a
capture. The region narrows no op, so the budget is `min(96 KiB, the room above DATA)`, whatever the products need.

P3 was opt-in (`TT_TRACE_ARENA=1`) and listed for deletion: on the 1.7B, whose products leave 110,464 bytes, it changed
nothing (16.78 against 16.78 ms, 2026-10-23). On Inkling it is the region: both captures plan in 96 KiB (`budget 98304`,
run `1795756896`, `TT_PROBE_RESIDENCY_GRAPHS`), and nothing narrows.

**Now on by default** (`Session::open`: `TT_TRACE_ARENA=0` turns it off), so every planned capture keeps its region
above `DATA`; a fixed region (`TT_RESIDENCY_REGION`, `set_l1_region`) stays at `DATA`'s top as before. The gates that
test a region inside `DATA` pin it off (`step219`'s cap test, `step221`, `step222`'s poison test, as P3 left them). No
new code path: the trace arena's gates (`step222` `a_capture_in_the_trace_arena_replays_as_the_ops_run_fresh`) are P3's.
