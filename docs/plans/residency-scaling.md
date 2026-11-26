# Residency scaling: the planner on large captures, and what residency is worth for Inkling

Status: **active** (opened 2026-11-26, card 1, branch `residency-scaling`). The roadmap's "Planned residency's planner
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
- [x] 2b. Old against new on every recorded graph, plan for plan (`TT_RESIDENCY_COMPARE`): the toy Inkling's,
  SmolLM2-1.7B's six, Qwen3.5-4B's four.
- [ ] 3. Gates: the residency gates on ttsim and card 1, `step278_inkling` with residency on and off, `step12_mnist`'s
  single-card tests on card 1.
- [ ] 4. Inkling with residency on and off; Qwen3.5-4B's trace build before and after.

## Results

**The planner, host-only, on recorded graphs** (`bench_recorded_graphs`, release, this machine; the old planner is the
reference, `TT_RESIDENCY_REFERENCE`; each new plan equal to the old, field for field):

| Graph (capture) | Ops | Tensors | Old | New |
|---|--:|--:|--:|--:|
| Inkling, toy, decode step (routed) | 12,822 | 12,344 | **675.8 s** (488 + 481 + 8,107 + 7,544 fits) | **0.21 s** (one fit a pass) |
| SmolLM2-1.7B, 6 captures | 471-748 | 700-789 | 0.55-2.46 s (8.3 s in all) | 0.03-0.10 s (0.43 s) |
| Qwen3.5-4B, 4 captures | 1,912 / 1,916 / 5,503 / 8,575 | 2,322-8,512 | 18.4 / 20.1 / 198.7 / 530.1 s (in the card's build) | 0.13 / 0.13 / 0.42 / 0.76 s |

`Plan::check` takes 0.000-0.029 s on each. The new planner fits once a pass on every recorded graph: the live-bytes
bound reaches the budget at exactly the count whose fit fits.

**Qwen3.5-4B's trace build** (`step263_qwen35_traced::traced_generation_equals_the_eager_one_and_agrees_with_flex`,
card 1): **905.1 s with the old planner, 767 s of it planning** (four captures: 18.4, 20.1, 198.7, 530.1 s;
`1795716028`). The roadmap's 644-1,487 s builds were this planner. **With the new planner: 139.6 s, planning 3.2 s**
(0.21, 0.22, 1.06, 1.72 s; the same tokens and decode steps, `1795717959`): -85%.
