# Residency scaling: the planner on large captures, and what residency is worth for Inkling

Status: **done** (2026-11-26, card 1, branch `residency-scaling`). The roadmap's "Planned residency's planner
on large captures" item; found in [sparse-moe.md](../completed-plans/sparse-moe.md) (the operating notes' "Planned L1
residency's planner does not scale"). The planner is [planned-l1-residency.md](../completed-plans/planned-l1-residency.md)'s.

Out of scope (stop and ask): what residency plans (region size, which tensors qualify, rewrite rules), other trace or
session machinery, fusers, `attention.rs`, two cards, `cargo xtask conformance`.

## What was slow

`Plan::make_rows` makes up to four plans (pinned to the period and not, leaving out what holds the region longest or
what spares least a byte); each, `make_inner`, fits every candidate class first-fit (`assign`) and, while the region is
over the budget, leaves out the worst class and fits again. Three costs multiply:

- **`assign` is quadratic in the classes**: each class is tested against every placed class's lifetimes, and each
  candidate offset against every conflict.
- **One class a fit**: a toy Inkling decode capture leaves out ~500-8,100 classes a plan, each a whole fit.
- **Every class's cost each time**: the worst is found by recomputing every class's bytes (`bytes_a_unit`: every
  use's tiles into maps) on every iteration.

## The fix (exact)

The plan is the same plan, field for field:

- **A class's cost is its own**, so leaving out the worst of what is left, one at a time, takes the classes in one
  order fixed at the start (ties as the index broke them). It is sorted once.
- **A fit's region is at least the bytes of the classes live at any one op** (they meet pairwise, so first fit puts
  them in disjoint ranges). While that bound, kept under each leaving out by a segment tree of range additions, is
  over the budget no fit can fit, and the class is left out without one. The first count whose fit fits is the plan,
  as before.
- **`first_fit`** finds a class's conflicts through buckets of 64 ops (each placed class in the buckets its lifetimes
  touch) and its offset by the conflicts sorted by start with their ends' running maximum: the same lowest candidate.
- Each class's bytes and lifetimes once a plan.

The old planner stays, test-only, as `Plan::make_rows_reference`.

## Phases

- [x] 1a. Recorded graphs: `TT_PROBE_RESIDENCY_GRAPHS=<dir>` writes each graph `make_rows` plans, with its budget and
  row delivery (`Graph::write_text`), and prints the plan's time; `residency::tests::bench_recorded_graphs` replays
  them host-only (`TT_RESIDENCY_GRAPHS`; `TT_RESIDENCY_REFERENCE` the old planner, `TT_RESIDENCY_COMPARE` both,
  plan for plan; `TT_PROBE_RESIDENCY_STATS` each pass's classes and fits).
- [x] 1b. Baselines (old planner) below.
- [x] 2a. The fix; old against new on random graphs (`the_planner_is_its_reference_plan_for_plan`: 120 graphs x 7
  budgets x 3 row deliveries, field for field; watched failing: the leaving-out order's tie broken the other way, the
  sweep's comparison off by one).
- [x] 2b. Old against new on every recorded graph, plan for plan: against the reference itself (`TT_RESIDENCY_COMPARE`) on
  the toy Inkling's step (twice), SmolLM2-1.7B's six, Qwen3.5-4B's four, the real Inkling's step (2,162 s) and the toy
  Inkling's chunk of 8 (10,613 s); and against the **certified reference**
  (`TT_RESIDENCY_CERTIFY`, `Plan::make_rows_certified`) on all 16, the Inkling captures of 27,000-39,000 ops among them,
  which take the reference itself hours (one class left out a quadratic fit: over 35 min on the first before it was
  stopped). The certified reference is the reference's code -- its selection loop and its first fit as they are -- with
  a class's bytes read once and a fit skipped only where the bytes live at one op exceed the budget (a lower bound on any
  fit's region; every fit it makes asserts it); it equals the reference on the random graphs and on the 11 graphs the
  reference finishes. The certified reference takes 0.1-16.5 s a graph.
- [x] 3. Gates: the residency gates (`step197`, `step217`, `step219`, `step220`, `step221`, `step222`, `step228`) on ttsim
  and card 1 (28 of 28, `1795722082`); `step278_inkling` with residency on (`1795718387`, `1795722125`) and off
  (`TT_RESIDENCY=0`, `1795722188`); `step12_mnist`'s single-card tests on card 1 (7 of 7, `1795722125`).
- [x] 4. Inkling with residency on and off (ABBA, profiles; on by default now); Qwen3.5-4B's trace build before and
  after.

## Results

**The planner, host-only, on recorded graphs** (`bench_recorded_graphs`, release, this machine; the old planner is the
reference, `TT_RESIDENCY_REFERENCE`; each new plan equal to the old, field for field):

| Graph (capture) | Ops | Tensors | Old | New |
|---|--:|--:|--:|--:|
| Inkling, toy, decode step (routed) | 12,822 | 12,344 | **675.8 s** (488 + 481 + 8,107 + 7,544 fits) | **0.21 s** (one fit a pass) |
| SmolLM2-1.7B, 6 captures | 471-748 | 700-789 | 0.55-2.46 s (8.3 s in all) | 0.03-0.10 s (0.43 s) |
| Qwen3.5-4B, 4 captures | 1,912 / 1,916 / 5,503 / 8,575 | 2,322-8,512 | 18.4 / 20.1 / 198.7 / 530.1 s (in the card's build) | 0.13 / 0.13 / 0.42 / 0.76 s |
| Inkling, toy, chunks of 8 and 16 (routed) | 27,601 / 38,795 | 27,157 / 38,389 | **10,613 s** on the first (2.9 h, the same plan); the second: certified equal, the reference over 6 h and running | 1.07 / 2.11 s |
| Inkling 2 Mini, BFP4, step and chunk of 8 | 12,346 / 27,710 | 14,650 / 30,723 | **2,162 s** on the step (36 min, the same plan); the chunk: certified equal, the reference over 6 h and running (budget 0: every class left out, a quadratic fit each) | 0.43 / 2.09 s |

`Plan::check` takes 0.000-0.029 s on each. The new planner fits once a pass on every recorded graph: the live-bytes
bound reaches the budget at exactly the count whose fit fits.

**Qwen3.5-4B's trace build** (`step263_qwen35_traced::traced_generation_equals_the_eager_one_and_agrees_with_flex`,
card 1): **905.1 s with the old planner, 767 s of it planning** (four captures: 18.4, 20.1, 198.7, 530.1 s;
`1795716028`). The roadmap's 644-1,487 s builds were this planner. **With the new planner: 139.6 s, planning 3.2 s**
(0.21, 0.22, 1.06, 1.72 s; the same tokens and decode steps, `1795717959`): -85%.

**Inkling 2 Mini with residency on and off** (BFP4 experts, routed, traced, batch 1, performance contract; release,
card 1, every tile, steps attending to 64 positions, chunks of 8, capture reuse on; one process a run, ABBA):

| Residency | Run | Decode, median of 23 (p10-p90) | GDDR free after the traces (fullest channel, all) |
|---|---|--:|--:|
| off | `1795719064` | 146.26 ms (146.20-146.31) | 1.148 / 9.29 GB |
| on | `1795719446` | **143.13 ms** (143.06-143.17) | 1.158 / 9.38 GB |
| on | `1795719993` | **143.23 ms** (143.18-144.94) | 1.158 / 9.38 GB |
| off | `1795720545` | 146.23 ms (146.15-146.28) | 1.148 / 9.29 GB |

**Residency on: 143.2 ms a step, -3.1 ms (-2.1%)**, the same tokens; traced bit for bit its eager schedule
(`step278_inkling::the_model_s_routed_experts_are_its_dense_form_bit_for_bit`, `1795718387`). Its captures plan in
0.83 s (the step, 12,346 ops) and 4.4 s (the chunk of 8, 27,710 ops); the traces build in 287 s against ~120 s (a planned
capture runs its step twice). **The default for the model's traces is now on** (`step278_inkling::traces_on` no longer turns
it off). The toy model: 109 ms a step against ~160.

On the card (profile mode, median of 394 replays): **153.8 ms** a replay with residency (`1795720978`, 5,430 ops, 155.2 ms
of spans) against 157.3 without (`1795711095`, 5,529 ops, 158.6 ms):

| Op class | Off (ms) | On (ms) | |
|---|--:|--:|--:|
| other products (projections, gates, mixes, head) | 26.4 | 30.5 | +4.1 |
| MoE: router | 25.9 | 25.9 | 0 |
| other elementwise and layout | 22.1 | 20.9 | -1.2 |
| norms and L2 clips | 18.7 | 18.1 | -0.6 |
| broadcasts | 13.7 | 13.7 | 0 |
| MoE: routed expert products | 11.5 | 13.7 | +2.2 |
| attention core and residual mixes | 9.2 | 9.2 | 0 |
| short convolutions | 6.6 | 6.3 | -0.3 |
| MoE: activation chain, message gates | 10.4 | 2.5 | -7.9 |
| the rest (KV writes, concatenations, lookup, packing) | 14.1 | 14.1 | 0 |
| **step (spans)** | **158.6** | **155.2** | **-3.4** |

(Planned, the activation chain's and the message gates' ops are grouped with their neighbours under other labels: 43
ops where 144 were, so their -7.9 ms is spread over the other classes' changes.)

**What the plan does for this model: it holds nothing resident.** The budget of both captures' plans is **0**: some
products' layouts need the whole arena (`l1_need` = `DATA.end`, `matmul gather`, the widest block that fits as
`matmul::plan_floor` probes it), and the region takes only what is left above every op's need
([planned-l1-residency.md](../completed-plans/planned-l1-residency.md) 2h). What the planned capture gains is its
**dropped writes**: 2,502 of the step's 14,650 tensors (3,458 of the chunk's 30,723) are made and never read, every write a
plain move, and are written nowhere (2g): 99 ops fewer, the elementwise chains faster. The products are slower (+6.3 ms)
and that is not explained here. Net: 3.4 ms shorter on the card, 3.1 host-timed, so the default is on; holding this
model's intermediates in L1 needs a region its widest products leave room for (roadmap; what residency plans is
outside this plan).

**Qwen3.5-4B** (`step263`, card 1): the trace build 905.1 s -> **139.6 s**, the same tokens and decode steps
(`1795716028`, `1795717959`).
