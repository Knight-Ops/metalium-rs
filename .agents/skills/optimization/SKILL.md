---
name: optimization
description: Tactical performance optimization and bottleneck triage workflow for metalium-rs. Use for measuring silicon profiles, decomposing hardware floor vs. local waste vs. structural tax, running Regime 1 greedy single-change tuning, running Regime 2 synthetic ablations, and detecting when greedy tuning has stalled and must escalate to codesign-optimization.
---

# Tactical Optimization & Triage Playbook

Use this workflow as the **default entry point** for any workload (dense or MoE decoders, hybrid attention/recurrence, looped blocks, vision/diffusion, training, or single-op kernels). Never optimize for one model's shapes or one storage format when a general mechanism applies (ADRs 0001, 0003, 0004).

This skill executes **Regime 1 (Greedy Tuning)** and **Regime 2 (Synthetic Ablation)**, and enforces the **Convergence vs. Escalation Gate** into `codesign-optimization` when structural ceilings dominate.

Read on demand:
- `references/metalium-probes-and-gates.md`: `cargo xtask` commands, probe variables, verification gates.
- `references/perfloop.md`: the runner and ledger for a series of silicon A/Bs, and the protocol that keeps card time short.

---

## Core Principle

Greedy hill-climbing (**measure → fix top bottleneck → verify → repeat**) works only while time is dominated by **local waste inside a fixed execution model**. It stalls once the limiter shifts to **overlapped critical paths** (shadowed gains) or **inter-layer contracts** (barriers, L1 residency/layout handoffs, dispatch granularity, host-device syncs, or numeric/format boundaries).

**Hard rule:** Running out of `> 1%` single-variable wins is **not** proof of convergence. You may only declare `CONVERGED` if measured wall time is close to the hardware floor **and** structural tax is low; otherwise you must run synthetic ablations and escalate via `STALLED_NEEDS_CODESIGN`.

---

## Phase 0: Pre-Flight (Before Writing Code)

1. **Check prior art first.** Read `docs/learnings/failed-approaches.md` and `docs/learnings/performance-scoreboard.md`.
   - If an idea was previously killed, do **not** retry it unless its **"retry only if"** condition is now demonstrably true.
2. **State the numeric contract (ADRs 0005, 0006, 0008).** Every measurement and target must name its contract:
   - *Reference* (bit-exact default for conformance/training) or *Performance* (deterministic inference default).
   - Under the *reference* contract, schedules choose **only** among bit-equivalent options.
   - Under the *performance* contract (ADR 0008), summation order, split-K, fidelity, chunk size and card count may change bits. The change must stay deterministic, within the op's derived error bound against an independent oracle, and above the model's recorded top-1/top-5 and PCC thresholds.
3. **Compute the hardware floor (Bucket A).** Derive the theoretical minimum time for the target span from unavoidable bytes moved and compute ops against measured card ceilings (`crates/tt-models/reference/roofline.py`, `docs/learnings/performance-scoreboard.md`):
   - **Memory floor:** minimum unavoidable weight/state/KV/activation bytes ÷ sustainable GDDR6 read/write or Ethernet bandwidth.
   - **Compute floor:** unavoidable FLOPs ÷ measured Matrix Unit / SFPU rate under the stated fidelity.
   - Record the **Roofline Gap Ratio** = `measured_wall_time / max(memory_floor, compute_floor)`.
4. **Write a hypothesis card before coding.** Record:
   - **Target span & workload** (plus a second/synthetic shape to prove generality).
   - **Numeric contract.**
   - **Predicted end-to-end gain** (derived from measured breakdown, not intuition).
   - **Kill line**: a change lands at `≥ 1%` end to end on its target; a regression `> 0.5%` elsewhere does not land. Rank candidates by predicted ms × confidence over effort.

---

## Phase 1: Measure & Decompose

Never optimize from intuition, debug builds, or `ttsim` timings. Measure on **release silicon** with output validation enabled.

1. **Capture an attributed profile** using the single built-in profile mode (`TT_PROFILE=<dir>` / `cargo xtask bench|silicon --profile` — ADR 0002). Do **not** build one-off per-benchmark timers; extend `profile_mode` if a diagnostic is missing.
   Read it with `cargo xtask profile` (`ls`, `show latest`, `top latest --trace <t>`, `op latest <op> --trace <t>`), not with `awk` or Python; which command answers which question is in `docs/learnings/profiling.md`. Heed `WARNING: partial`.
2. **Decompose wall time into three buckets:**
   - **Bucket A — Hardware Floor:** unavoidable weight/state/KV/activation movement or FPU/SFPU math at sustainable card rate.
   - **Bucket B — Local Kernel/Dataflow Waste:** underutilized bandwidth or math inside individual ops (small read entries, poor K-blocking, suboptimal core distribution, unpack/pack/SFPU stalls, uncoalesced gathers).
   - **Bucket C — Structural Tax:** cross-boundary friction—inter-op barriers, host/firmware dispatch, tiny standalone ops (norms, gates, RoPE, residual adds, layout/format casts), DRAM spills between producer and consumer, per-replay list reloads, host-device syncs, or multi-card exchange syncs.
3. **Record structural counters alongside wall time:**
   - Total dispatched ops per step, global barriers per step, host-device syncs inside the step, and achieved vs. sustainable DRAM/Ethernet bandwidth on the heaviest op class.

---

## Phase 2: Classify the Bottleneck Regime

| Regime | Diagnostic Signature | Required Strategy |
| :--- | :--- | :--- |
| **1. Uncoupled (Serial Waste)** | Bucket B dominates inside one or a few heavy ops; no hidden async partner masks the change; boundary layouts stay unchanged. | **Greedy Loop (Phase 3A).** Isolate, tune one lever, verify on silicon, keep or kill. |
| **2. Shadowed (Parallel Masking)** | Compute (`TRISC0/1/2`) and data movement (`BRISC`/`NCRISC`, prefetch, or `E1` links) overlap asynchronously; a real local speedup yields `~0%` E2E gain, OR non-barrier time is far above Bucket A for unclear reasons. | **Synthetic Ablation (Phase 3B).** Make suspected subsystems artificially free to expose true headroom. |
| **3. Coupled Valley (Structural Cliff)** | Any of the **Four Escalation Triggers** below fire. | **Stop greedy tuning.** Run Phase 3B ablations if not yet captured, emit a **Stall Dossier**, and hand off to `codesign-optimization`. |

### The Four Escalation Triggers (Mandatory Handoff to `codesign-optimization`)

Escalate out of this skill when **any** of these is true:

1. **Structural Tax ≥ 25% of step time:** Barriers, dispatch, small ops, or boundary reshards dominate; making individual GEMMs faster barely moves wall time.
2. **Local win regresses E2E:** E.g., L1-sharding or fusing an op speeds it up in isolation, yet total time worsens due to DRAM spills, resharding, program-cache thrashing, or lost prefetch overlap at its boundaries.
3. **Small ops pay full barrier + DRAM round-trip costs:** Standalone elementwise/norm/routing/residual ops move tiny tensors but incur full per-op fixed cost (~2.5–10 µs each), requiring fused epilogues/prologues or persistent L1-resident subgraphs.
4. **Workload control flow breaks static op-by-op execution:** Dynamic routing/gathers (e.g., MoE top-k), multi-stream residuals, repeated/looped block passes, host-resident lookups, or non-native low-bit formats where op-by-op dispatch or host syncs destroy the hardware ceiling.

---

## Phase 3: Execute (Regimes 1 & 2 Only)

### Phase 3A — Regime 1: Greedy Hill-Climbing Loop

1. Isolate the bottleneck in a focused microbenchmark or single-op silicon gate first, then confirm on the end-to-end workload.
2. Change **one** variable at a time without altering cross-layer L0–L3 contracts. A card may reach into
   `tt-kernels` (an op's jobs, a session method, a tensor helper) beside `burn-tt` or the model, provided it runs
   the `tt-kernels` tests in `references/metalium-probes-and-gates.md`. A firmware or `tt-isa` change needs its own gates
   there (ttsim first) and its rationale in the PR.
3. Compare before/after using `cargo xtask bench-diff` (non-overlapping `p10..p90` spreads = real movement) or interleaved **ABBA** runs for small deltas (`< 3%`) to rule out thermal/window drift.
4. Apply the kill line ruthlessly: land if it clears the bar without regressing other regimes (e.g., batch-1 vs. batched vs. prefill); otherwise kill and delete.

### Phase 3B — Regime 2: Synthetic Ablation Protocol

Before writing fusion code—and **mandatory before declaring a stall**—make one subsystem artificially free to bound true headroom:

1. **Weight/DRAM reads free:** Skip streamed reads (`TT_PROBE_STREAM=skip` or `TT_CONTRACT_PIPELINE_SKIP=...`) to expose the non-weight floor. If wall time barely drops, DRAM bandwidth is **not** your current bottleneck.
2. **Small ops free:** Omit candidate op classes (`TT_PROBE_FREE_OPS=<labels>`) to measure the **upper bound** on fusing or eliminating them.
3. **Barrier & pipeline stalls:** Inspect `TT_PROFILE_DETAIL=pipeline` (`pipeline.tsv`, `nc.tsv`) and `TT_PROBE_BARRIERS=<dir>` to separate B gather-issue stalls, DRAM latency waits, T0/T2 backpressure, and NC write waits.
4. **Memory footprint / L1 pressure:** Run `TT_SPACE_REPORT=1` to see whether L1 caps are forcing smaller blocks or spills.
5. **Re-rank:** Only tune a subsystem locally if its synthetic removal yields a delta above the kill line **without** changing cross-layer contracts. If two overlapped paths are balanced or the removed bucket spans cross-layer boundaries, escalate to `codesign-optimization`.

---

## Phase 4: Keep, Kill, and Convergence/Escalation Gate

Every optimization cycle must end in one of **four explicit terminal states**:

| Terminal State | Conditions | Required Actions |
| :--- | :--- | :--- |
| **`LANDED`** | Cleared E2E kill line, passed correctness/conformance/firmware gates, no regression `> 0.5%` on other regimes. | Remove temp probes (or promote to `profile_mode`, ADR 0002). Update `docs/learnings/performance-scoreboard.md` in place and append to `docs/learnings/performance-log.md`. |
| **`KILLED`** | Missed kill line or regressed another regime, and another Regime 1 candidate remains. | Append row to `docs/learnings/failed-approaches.md` (tried, measured, why dropped, **"retry only if"**, run IDs). **Delete the opt-in knob and code in the same commit.** |
| **`CONVERGED`** | No Regime 1 candidate clears the bar **AND** `Roofline Gap Ratio ≤ 1.8×` **AND** `Bucket C < 20%` **AND** none of the Four Escalation Triggers fire. | Update the scoreboard and exit the loop cleanly. |
| **`STALLED_NEEDS_CODESIGN`** | No Regime 1 candidate clears the bar, **BUT** `Roofline Gap Ratio > 1.8×` **OR** `Bucket C ≥ 25%` **OR** any Escalation Trigger fires. | **Do NOT claim performance is maxed out.** Run all four Phase 3B synthetic ablations, emit a **Stall Dossier** (schema in `../codesign-optimization/references/codesign-templates-and-gates.md`), and hand off to `codesign-optimization`. |
