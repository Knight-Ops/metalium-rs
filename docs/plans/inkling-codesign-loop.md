# Inkling 2 Mini: the co-design loop (loop 2)

The second Inkling loop. The greedy loop ([inkling-loop.md](inkling-loop.md)) stopped on 2026-12-10 with the step at
**64.11 ms one card (BFP4) / 69.29 ms two cards (BFP8)**, from 79.69 / 90.58. Its stall dossier (inkling-loop.md 1.7)
found that 84% / 80% of the step is not the weight stream, and that host syncs, exchanges and unit imbalance together
cost under 2 ms. The rest is the op count: ~3,100 ops a step at ~18 us each. This loop alternates co-design slices
(`codesign-optimization`, Regime 3) with short greedy sweeps (`optimization`, Regime 1). Every slice needs the owner's
sign-off on its L0-L3 Contract Spec before code is written.

Numbers are in the performance contract (ADR 0006): BFP4 experts on one card, BFP8 on two over `tp:0,1`, with
bit-equivalent schedules only (ADR 0005). Anything that changes arithmetic order is a contract lever, outside the loop.

## Tracking: the files and the tool

| What | Where | Who writes it |
|---|---|---|
| State, ceiling queue, slices, cards, approvals | this file, sections 1-5 | the loop session, at every step |
| Every silicon run (bench, ABBA arm, probe, profile, gate) | [runs.tsv](inkling-codesign-loop/runs.tsv) | `perfloop.py`, automatically |
| One row per configuration per stall dossier | [dossiers.tsv](inkling-codesign-loop/dossiers.tsv) | `perfloop.py dossier`, automatically |
| Workload: bench, configurations, floors, probes, op classes, gate sets | [loop.toml](inkling-codesign-loop/loop.toml) | edit when the workload changes |
| Pinned block choices (`TT_BLOCK_CHOICES`) | [blocks.tsv](inkling-codesign-loop/blocks.tsv) | copied from the greedy loop's pin; do not change mid-comparison |
| Run logs, dossier markdown | `target/perfloop/<label>/` | `perfloop.py` (not committed) |
| Scoreboard, run history, failures, roadmap | `docs/learnings/performance-scoreboard.md`, `performance-log.md`, `failed-approaches.md`, `docs/plans/roadmap.md` | the loop session, at landings and kills (AGENTS.md) |

The tool is `.agents/skills/optimization/scripts/perfloop.py`. It uses only the standard library and is generic: the
workload lives in `loop.toml`. Run it from the root of the checkout or worktree under test:

```bash
L="python3 -I .agents/skills/optimization/scripts/perfloop.py --loop docs/plans/inkling-codesign-loop"
$L status                                   # the last runs and dossiers
$L run <label> [--config one|two] [--env K=V] [--profile]
$L abba <label> --a "TT_X=0" --b "TT_X=1"    # B A A B on each configuration, verdict against the 1% kill line
$L dossier <label>                          # the probe bundle, both configurations; writes dossier.md and dossiers.tsv
$L reduce-profile <profile>/chip0           # class table and counters of one profile, no cards
$L gates light|full [--only NAME]           # the gate sets in loop.toml
$L fw-size                                  # least room per set against the 128 / 512 B bars
```

Every command that touches a card holds `/mnt/nvme/tt-cards.lock` for its whole duration. It resets both cards first
and after any failed run, and drives silicon only through `cargo xtask bench` or `cargo xtask silicon --release`.
Every run is appended to `runs.tsv` with its git SHA, plus `+dirty` if the tree had uncommitted changes. **Bucket C**
in this loop is defined so it can be computed: barrier% plus control% of the stamped spans of the profiled `Step(64)`
trace. The exit rule uses it.

## 1. State

Update this block at every step. It is the first thing a resumed session reads.

- **Phase:** A, step 1 (pick a ceiling, draft the first L0-L3 Contract Spec).
- **Working branch:** `inkling-loop`. Slices branch from it as `opt/slice-<slug>` and merge back into it.
- **Baseline:** 64.087 ms one card (`1796920567`), 69.276 ms two cards (`1796919699`). Code at `20d5481`.
- **Last dossier:** `2026-12-10` (inkling-loop.md 1.7; dossiers.tsv rows 1-2). Gap ratio 7.3x / 7.2x; bucket C
  29.7% / 27.8%. Not converged.
- **Tool check:** `perfloop.py run` on card 0 with `TT_SPACE_REPORT=1`: 64.110 ms (`1796929004`), the baseline unchanged.
- **Open approval:** none yet.
- **Kept changes since the last full gate set:** 0 (C2u's full set is outstanding from the greedy loop: run it with
  the first landing).

## 2. Ceiling queue (Phase A candidates, ranked)

Each row needs a bound from measurements before a spec is drafted. Re-rank after every dossier.

| # | Ceiling | Evidence | Bound now | Status |
|---|---|---|---|---|
| 0 | **Calibrate the per-op cost** before the first spec | Census rule of thumb: 100 entries out ≈ 0.7 ms (~7 us an entry, barrier + control). `TT_BARRIER_PRUNE=0` puts back ~2,000 pruned barriers: an ABBA of it measures the cost of a merged op on today's tree | - | open (measurement, no code) |
| 1 | **Dispatch density: `OpDesc::join` across a layer's ops** (generic: any decoder) | ~3,100 ops at ~18 us; 33% of spans in ops under 20 us; small element-wise ops free -14.0% / -11.9% | upper: ops removed x calibrated cost | open, after 0 |
| 1a | ...its first proof: **one MoE visit as one joined op** (inkling-vertical-slice.md: L2 built, `gate`+`up` joined and kept) | router, routed, exchange: 8.1 / 13.1 ms of spans | the visit's ops at the per-op cost (~3-4 ops a visit x 38-48 visits) | open, the proving slice |
| 2 | **Sparse barriers as local waits** (A2 of decode-small-ops, not built for the dense models: 0.03-0.07 ms) | 1,190-1,556 sparse barriers a decode trace on Inkling, against 125-174 on the dense models | re-run S5's what-if on Inkling first | open, needs its what-if |
| 3 | **L0 fusion flushes** (`burn-tt::fusion` cutting clusters at norms, views, custom ops) | `tt_chain` and `rms_norm` cannot be freed by the probe; chains plus products with small ops ~6-8 ms of spans | the free-op bound, -14.0% / -11.9% (all small ops) | open |
| - | ~~Barriers with no data dependency~~ | Already pruned by default (`TT_BARRIER_PRUNE`, decode-small-ops A1, 2026-10-26). The probe's "unneeded" 1,700-1,800 are the ones pruning merges away (5,134 lowered ops become ~3,100) | 0 | done before this loop |
| - | Program cache | Space report (`1796929004`, one card): the fullest unit holds 166 KB of its 240 KB program cache in the decode traces (68%) and 204 KB in the prefill chunks (83%). The greedy loop's C2r first refused at capture with a full cache | - | a gate: a slice must not compile shapes into programs |
| - | Firmware headroom | `fw-size`: profile set 252 B least room (role_t1), release 1,904 B. Only a gate: needed only when a spec's L3 grows firmware | - | a gate, not a ceiling |

## 3. Slices (Phase A)

One row per slice. Each slice links its spec, its approval and its structural-gate results.

| Slice | Spec | Approved | Branch | Structural gates (target / measured) | Secondary-cliff audit | E2E one / two | State |
|---|---|---|---|---|---|---|---|

## 4. Cards (Phase B)

At most 3-5 cards after each landed slice. Stop Phase B after 2 consecutive kills.

| Card | After slice | Prediction | ABBA one / two (runs) | Gates | Keep / kill |
|---|---|---|---|---|---|

## 5. Approvals and decisions

| Date | What | Decision (owner) |
|---|---|---|
| 2026-12-09 | Kill line | 1% end to end, rank cards by ROI (not the skill's 3%) |
| 2026-12-09 | Gates | Light per card (the op's own gate, the ABBA on both configurations, toy tests); full set every 3 kept changes, daily, and before merging. Qwen3.5-4B and SmolLM2-1.7B are not must-run |
| 2026-12-10 | Loop 2 | Two-tier loop (Phase A slices with spec sign-off, Phase B sweeps); this file and perfloop.py track it |
