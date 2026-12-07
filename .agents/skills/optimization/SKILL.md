---
name: optimization
description: Systematic performance optimization workflow for spatial accelerator kernels, dataflow graphs, firmware, and model workloads in metalium-rs. Use whenever diagnosing bottlenecks, planning speedups, deciding between greedy single-change tuning and multi-layer co-design, running synthetic ablations, or evaluating whether an optimization is worth landing or killing.
---

# Performance Optimization Playbook

Use this workflow for **any** workload (dense or MoE decoders, hybrid attention/recurrence, looped blocks, vision/diffusion, training, or single-op kernels). Never optimize for one model's shapes or one storage format when a general mechanism applies (ADRs 0001, 0003, 0004).

For exact `cargo xtask` commands, probe env vars, and verification gates, read `references/metalium-probes-and-gates.md` on demand.

---

## Core Principle

Greedy hill-climbing (**measure → fix top bottleneck → verify → repeat**) works only while time is dominated by **local waste inside a fixed execution model**. It stalls or regresses once the limiter shifts to **overlapped critical paths** (shadowed gains) or **inter-layer contracts** (barriers, L1 residency/layout handoffs, dispatch granularity, or numeric/format boundaries).

Your job before writing code is to **classify which regime you are in**, because each regime has a different winning move.

---

## Phase 0: Pre-Flight (Before Writing Code)

1. **Check prior art first.** Read `docs/learnings/failed-approaches.md` and `docs/learnings/performance-scoreboard.md`.
   - If the idea was previously killed, do **not** retry it unless its **"retry only if"** condition is now demonstrably true. A valid revisit is a new hypothesis with fresh predictions, not a silent reopening.
2. **State the numeric contract (ADRs 0005 & 0006).** Every measurement and target must name its contract:
   - *Reference* (bit-exact default for conformance/training) or *Performance* (deterministic inference default).
   - Inside a contract, schedules may choose **only** among bit-equivalent options. Order-changing levers (e.g., split-K, lower fidelity, packer L1 accumulation, new quantization) require an explicit named contract and accuracy/oracle gate.
3. **Compute the hardware floor.** Derive the theoretical minimum time for the target span from bytes moved and compute ops against measured card ceilings (`crates/tt-models/reference/roofline.py`, `docs/learnings/performance-scoreboard.md`):
   - **Memory floor:** minimum unavoidable weight/state/cache/activation bytes ÷ sustainable GDDR6 read/write or Ethernet bandwidth.
   - **Compute floor:** unavoidable FLOPs ÷ measured Matrix Unit / SFPU rate under the stated fidelity.
   - If current performance is already close to the floor under the active contract, schedule tweaks have no headroom—only reducing bytes moved, changing batching/amortization, or changing the numeric contract can move the needle.
4. **Write a hypothesis card before coding.** Record:
   - **Target span & workload** (and a second/synthetic shape to prove generality).
   - **Numeric contract.**
   - **Predicted end-to-end gain** (derived from measured breakdown, not intuition).
   - **Kill line** (default repo bar: `< 3%` end-to-end goes to backlog unless it unblocks a coupled plan; any default regression `> 0.5%` does not land).

---

## Phase 1: Measure & Decompose

Never optimize from intuition, debug builds, or `ttsim` timings. Measure on **release silicon** with output validation enabled.

1. **Capture an attributed profile** using the single built-in profile mode (`TT_PROFILE=<dir>` / `cargo xtask bench|silicon --profile` — ADR 0002). Do **not** build one-off per-benchmark timers; extend `profile_mode` if a diagnostic is missing.
2. **Decompose wall time into three buckets:**
   - **Bucket A — Hardware Floor:** unavoidable weight/state/KV/activation movement or FPU/SFPU math at sustainable card rate.
   - **Bucket B — Local Kernel/Dataflow Waste:** underutilized bandwidth or math inside individual ops (small read entries, poor K-blocking, suboptimal core distribution, unpack/pack/SFPU stalls, uncoalesced gathers).
   - **Bucket C — Structural Tax:** cross-boundary friction—inter-op barriers, host/firmware dispatch, tiny standalone ops (norms, gates, RoPE, residual adds, layout/format casts), DRAM spills between producer and consumer, per-replay list reloads, or multi-card exchange syncs.

---

## Phase 2: Classify the Bottleneck Regime

Use the three-bucket breakdown to pick **one** regime:

| Regime | Diagnostic Signature | Why Naive Greedy Fails | Required Strategy |
| :--- | :--- | :--- | :--- |
| **1. Uncoupled (Serial Waste)** | Bucket B dominates inside one or a few heavy ops; no hidden async partner masks the change; boundary layouts stay unchanged. | *(It doesn't—greedy works well here.)* | **Greedy Loop.** Isolate, tune one lever, verify on silicon, keep or kill. |
| **2. Shadowed (Parallel Masking)** | Compute (`TRISC0/1/2`) and data movement (`BRISC`/`NCRISC`, prefetch, or `E1` links) overlap asynchronously. A real local improvement yields **~0% end-to-end gain**. | You discard a genuinely necessary optimization because the slower overlapped side hid it. | **Synthetic Ablation.** Stub out the suspected limiter to expose true headroom before keeping or killing. |
| **3. Coupled Valley (Structural Cliff)** | Any of the **Four Co-Design Triggers** below fire. | Improving one layer alone produces **0% gain or a regression** because adjacent layers still enforce the old contract. | **Vertical-Slice Co-Design.** Prove the coupled contract on one representative block before generalizing across the stack. |

### The Four Triggers to Leave the Greedy Loop (Regime 3)

Switch to coupled co-design when **any** of these is true:

1. **Structural Tax ≥ 25–30% of step time:** Barriers, dispatch, small ops, or boundary reshards dominate; making individual GEMMs faster barely moves wall time.
2. **A proven local win regresses end-to-end time:** E.g., L1-sharding or fusing an op speeds it up in isolation, yet total time worsens due to DRAM spills, resharding, program-cache thrashing, or lost prefetch overlap at its boundaries.
3. **Small ops are paying full barrier + DRAM round-trip costs:** Standalone elementwise/norm/routing/residual ops move tiny tensors but incur full per-op fixed cost (~2.5–10 µs each). They only pay off when co-designed as fused epilogues/prologues or persistent L1-resident subgraphs—**and** when fusion removes real bytes or a large block of op/barrier count, not just one isolated op.
4. **Workload control flow breaks static op-by-op execution:** Dynamic routing/gathers, multi-stream residuals, repeated/looped block passes, host-resident lookups, or non-native low-bit formats where host-driven op-by-op dispatch or separate dequant passes destroy the hardware ceiling.

---

## Phase 3: Execute by Regime

### Regime 1 — Greedy Hill-Climbing Loop

1. Isolate the bottleneck in a focused microbenchmark or single-op silicon gate first, then confirm on the end-to-end workload.
2. Change **one** variable at a time.
3. Compare before/after using `cargo xtask bench-diff` (non-overlapping `p10..p90` spreads = real movement) or interleaved **ABBA** runs for small deltas (`< 3%`) to rule out thermal/window drift.
4. Apply the kill line ruthlessly: land if it clears the bar without regressing other regimes (e.g., batch-1 vs. batched vs. prefill); otherwise kill and delete.

### Regime 2 — Synthetic Ablation Protocol

When a change looks flat or you are unsure whether compute, DRAM, NoC, barriers, or small ops actually gate the critical path, **make one subsystem artificially free** and measure the delta:

1. **Weight/DRAM reads free:** Skip streamed reads (`TT_PROBE_STREAM=skip` or `TT_CONTRACT_PIPELINE_SKIP=...`) to expose the non-weight floor. If wall time barely drops, DRAM bandwidth is **not** your current bottleneck.
2. **Small ops free:** Omit candidate op classes (`TT_PROBE_FREE_OPS=<labels>`) to measure the **upper bound** on fusing or eliminating them before writing a single line of fusion code.
3. **Barrier & pipeline stalls:** Inspect `TT_PROFILE_DETAIL=pipeline` (`pipeline.tsv`, `nc.tsv`) and `TT_PROBE_BARRIERS=<dir>` to separate B gather-issue stalls, DRAM latency waits, T0/T2 backpressure, and NC write waits.
4. **Memory footprint / L1 pressure:** Run `TT_SPACE_REPORT=1` to see whether L1 caps are forcing smaller blocks or spills before tuning tile sizes.
5. **Re-rank:** Only invest in optimizing the subsystem whose synthetic removal yields a delta larger than your target gain. If two overlapped paths are balanced (e.g., both compute and reads sit near the critical path), treat them as **Regime 3** and co-design both together.

### Regime 3 — Vertical-Slice Co-Design Gate

Never jump from a failed greedy tweak into a speculative full-stack rewrite. Gate every multi-layer change with a **vertical slice**:

1. **Prove headroom ≥ 1.5×–2× (or ≥ 15–20% end-to-end on a mature workload).** Combine your roofline floor (Phase 0) and synthetic ablation upper bound (Regime 2). Do not incur multi-layer complexity for marginal headroom.
2. **Map the minimal cross-layer contract across the IR stack (ADR 0003):**
   - **L0 (`burn-tt`):** Graph capture, trace boundaries, op routing, shared-state/multi-card topology.
   - **L1 (`tt-kernels::tile_op`):** Tile-generic op description, indexing maps, iterator kinds, numeric contract (never format- or op-hardcoded).
   - **L2 (`tt-kernels` graph/residency/channels):** Cross-op L1 lifetimes (`l1::Requirements`), sharding/multicast agreements, credit/barrier placement, epilogue/prologue fusion boundaries.
   - **L3 (`tt-kernels::session`, `tt-isa`, `tt-firmware`):** Mover records, `code::Code`/fused `.ttinsn`, program-cache budget, `dm_b`/`dm_nc`/`role_t0..2`/`eth_e1` dispatch and code-size headroom (`cargo xtask fw-size`).
3. **Build one narrow, end-to-end vertical slice first.** Implement the coupled contract for **one representative block or subgraph pattern** and run it on silicon with full numerical validation—before refactoring global allocators, IR passes, or every op.
   - Watch for secondary cliffs the slice can expose: program-cache growth (variant explosion), L1 fragmentation, firmware code-size/icache pressure, or multi-card synchronization overhead.
4. **Evaluate against the kill line.** Measure the slice end-to-end on silicon. If the real speedup falls short of the prediction, diagnose why (new shadowed limiter? unanticipated spill or cache miss?) or kill the architecture before paying the generalization cost.
5. **Generalize only the proven contracts.** Lift **only** the minimal ABI/IR abstractions the vertical slice actually required into L1/L2/L3 so every architecture and format (`TileFormat` edge attribute, ADR 0004) benefits. Validate on a second/synthetic shape.
6. **Drop back to Regime 1.** Once the new execution model lands, resume fast greedy hill-climbing on the higher plateau.

---

## Phase 4: Keep, Kill, and Record Discipline

Every optimization attempt ends in one of two clean states—**never** leave dead experiments or speculative env knobs behind:

### If It Wins
1. Remove temporary probe scaffolding (or promote generally useful diagnostics into `profile_mode` behind the `profile` feature, ADR 0002).
2. Run the required correctness, firmware, conformance, and regression gates (see `references/metalium-probes-and-gates.md`).
3. Update `docs/learnings/performance-scoreboard.md` **in place** (with hardware conditions, numeric contract, and run IDs).
4. Append the before/after breakdown, run IDs, and methodology to `docs/learnings/performance-log.md`.

### If It Loses or Is Killed
1. Add a row to `docs/learnings/failed-approaches.md` stating: what was tried, measured result, why dropped, **"retry only if"** condition, and evidence/run IDs.
2. **Delete the opt-in knob and its code in the same commit.** The ledger entry and git history are the record—never keep losing knobs alive "just in case."
