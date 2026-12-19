# The fixed cost of a trace run in decode

**Status: draft** (2026-12-19, branch `perrun/plan` from main `65a6345c`). Phase 1: analysis and plan only.
No card time, no code. Owner approved the lane on 2026-12-19. Each lever below has its own gate before it is built.

A traced decode step is a chain of **runs**. A run is the ops between two kept barriers (`barriers.rs` prunes the
rest). On each unit a run is one or more PAIRs:
- B runs the reader section: `LAUNCH`, `RELEASED`, CB reserve, gathers, CB push, `KERNEL_WAIT`.
- T0/T1/T2 unpack, compute and pack.
- NC runs the writer section: CB wait, scatters, CB pop.
- The run ends in a `BARRIER`: an atomic increment to unit 0's counter, then unit 0's multicast release.

This plan breaks down what a run costs outside moving its bytes and ranks the levers that would cut it.

**Contract.** Every number here is from the performance contract
([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md)). None of the levers changes arithmetic
or order, so each one holds bit for bit under both contracts.

## 1. Inputs

| Model | Profile | Configuration | Step |
|---|---|---|---|
| Inkling 2 Mini decode | `1797655780` (main `3ffaa689`) | Two cards, BFP8, `Step(64)`, card 0 | 2,450 runs a step (4,737 captured ops). 62.5 ms on the card profiled; **56.7 ms host-timed unprofiled**. Floor ~8.84 ms |
| Qwen4 decode, 4-layer proxy | `1797630001` (`TT_QWEN4_LAYERS=4`) | One card (card 0), `Step(64)` | 258 runs, 8.57 ms on the card. Whole model on two cards: 57.5-58.7 ms against a 6.61 ms floor |

- **Inkling coverage.** The profile window covers 795 Inkling runs. Their mean span is 25.1 µs; the whole step's is
  25.5 µs. Inkling figures for a whole step are the covered sums × 2,450 / 795 = ×3.08.
- **No whole-model Qwen4 profile exists.** `prof40` was queued but never ran (`prof40.out`: "Terminated").
- **Qwen4 runs a step, estimated at 2,460 a card.** The proxy has 13 runs that happen once a step: the select/cast
  and masks at the start; the final norm, the head (one 1,449 µs product) and argmax at the end. That leaves
  245 runs for 4 layers (3 DeltaNet + 1 attention). Forty layers scale that by 10: 2,450 + 13 = 2,460.
  - The last whole-model count was 3,209 entries a card, on `c68c980` (qwen4-loop §1.4). Fusion has merged runs
    since then.
- **Copies.** Data copied to `/mnt/nvme/metalium-rs/target/session-2026-12-19-perrun/`. The scripts are in its
  `scripts/`:

  | Script | What it computes |
  |---|---|
  | `phases.py`, `mdtables.py` | Phase tables |
  | `medians.py` | Smallest runs |
  | `skew.py` | Release latency and imbalance |
  | `lastunit.py` | How the last unit's work ends |
  | `exposed.py` | What split barriers leave exposed |
  | `pairs.py` | Pairs a run |
  | `levera.py` | Lever A what-if |
  | `whatif.py` | perfloop's barrier what-if |

**Caveats that apply to every table.**
- **The profile image has no split barriers.** `SPLIT_BUILT = !IS_NC && !STAMPS`. It also pays for its stamps.
  - 62.5 − 56.7 = 5.8 ms a step: ~2.0 ms is split barriers (measured −2.0 ms, 2026-12-09) and ~3.8 ms is stamp cost.
  - A profile's barrier and control phases therefore overstate the shipped image.
- **About 1,454 stamps a replay are unmatched** and land in "data". Stamped phases are lower bounds; "data" is an
  upper bound.
- **Only unit 0 stamps phases.** The per-unit work and wait figures come from `skew.tsv`.

## 2. The decomposition

### 2.1 What each phase is

Each phase below is described from code (`mover.rs`, `dataflow.rs`, `corpus.rs`, `profile_mode::Classes::see`).
"Critical" means on the chain that sets the run's span on the last unit to arrive.

| Phase (`ops.tsv`) | Core | What it covers | Critical? |
|---|---|---|---|
| barrier | B | `BARRIER` entry: `noc::wait(TXN)` + fence, atomic increment on NoC0 to unit 0's counter, the wait for the release. On unit 0: counting arrivals, ack wait, the multicast `release()`. | Yes. The release latency (§2.3) and the last unit's own prologue |
| pair start | B | `begin_pair`: NC's mailbox checked idle, `dataflow::initialize`, NC's OP/LEN/OFFSET/SEQ posted with fences | Hidden under the split barrier for a run's first pair. Exposed for each later pair (§2.5) |
| fetch | B | The reader chunk's wait (usually the read-ahead landing) | As pair start |
| launch, poke | B | Roles' generation word and pokes (`launch`); roles then poll, read the descriptor, write config, load the MOP (`run_once`) | As pair start. The role prelude overlaps B's first reads |
| CB | B | CB reserve (a slot free), and push/pop, each after `noc::wait(TXN)` (reads landed) | Mostly data latency and back-pressure, not fixed control |
| kernels | B waits on T0/T1/T2 | `KERNEL_WAIT` / `await_roles`: three acks polled with a fence and a pump each turn | No (§2.4): NC's drain outlasts it in 97-100% of runs |
| read-ahead | B | `fetch_ahead`: the next pair's first reader chunk issued | No: under NC's drain |
| writer | B waits on NC | `finish_pair`: B polls NC's DONE (`poll.tick`, `pump(PUMP_TURN)`). NC sees T2's pushes, issues writes on NoC1, waits for their acks, pops, then writes ERROR and DONE with fences | **Yes**: the last unit's work ends here in 97% (Inkling) / 100% (Qwen4) of runs |
| data | — | The span minus every stamped phase: gather/scatter issue entries (~0.33 µs each), read and write latency, the run loop, unmatched stamps | Partly |

### 2.2 Per phase, µs a run (unit 0, profile image)

**Inkling, 795 covered runs, means**

| Runs | n | Span | Barrier | Kernels | CB | Writer | Launch | Pair start | Fetch | Read-ahead | Data | Outside data | Pairs a run | GB/s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| span < 10 µs | 174 | 8.95 | 2.72 | 0.36 | 0.70 | 1.60 | 0.12 | 0.14 | 0.16 | 0.37 | 2.78 | 6.18 | 1.17 | 36 |
| 10-20 µs | 338 | 14.58 | 2.56 | 1.34 | 1.22 | 1.97 | 0.31 | 0.18 | 0.26 | 0.49 | 6.19 | 8.39 | 1.75 | 65 |
| 20-50 µs | 199 | 32.00 | 4.39 | 3.97 | 2.57 | 2.64 | 0.56 | 0.29 | 0.41 | 0.79 | 16.34 | 15.66 | 2.54 | 52 |
| 50-100 µs | 64 | 62.93 | 2.53 | 7.75 | 11.19 | 2.93 | 0.92 | 0.27 | 0.89 | 0.71 | 35.69 | 27.23 | 2.23 | 183 |
| ≥ 100 µs | 20 | 153.98 | 11.94 | 3.13 | 2.76 | 1.31 | 0.27 | 0.23 | 0.35 | 0.64 | 133.33 | 20.64 | 1.95 | 325 |
| 1 unit | 104 | 28.16 | 0.98 | 2.62 | 2.34 | 0.89 | 0.41 | 0.19 | 0.26 | 0.52 | 19.95 | 8.20 | 1.82 | 5 |
| 2-16 units | 147 | 23.38 | 1.92 | 3.42 | 1.66 | 4.02 | 0.42 | 0.26 | 0.34 | 0.67 | 10.66 | 12.72 | 2.48 | 23 |
| 17-64 units | 298 | 17.17 | 4.16 | 1.99 | 1.42 | 1.66 | 0.33 | 0.21 | 0.29 | 0.56 | 6.52 | 10.64 | 1.83 | 52 |
| 65-120 units | 246 | 34.47 | 4.03 | 2.01 | 3.68 | 2.05 | 0.40 | 0.18 | 0.40 | 0.50 | 21.10 | 13.37 | 1.56 | 246 |
| **all** | 795 | 25.11 | 3.29 | 2.34 | 2.28 | 2.12 | 0.38 | 0.21 | 0.33 | 0.56 | 13.56 | **11.55** | 1.86 | 123 |

**Inkling, ms a step** (×3.08). Span 61.5:

| Phase | ms a step |
|---|--:|
| barrier | 8.06 |
| kernels | 5.74 |
| CB | 5.60 |
| writer | 5.19 |
| read-ahead | 1.37 |
| launch | 0.92 |
| fetch | 0.81 |
| pair start | 0.51 |
| prefetch | 0.09 |
| data | 33.2 |

- Outside data is 11.55 µs a run in the profile image.
- Less ~0.8 µs a run that split barriers hide, that is **~10.7 µs a run shipped**, the figure this lane started from.
- Of that, the stamp cost (~1.5 µs a run) is spread across phases and "data".

**The smallest Inkling runs** (span < 10 µs, one read a unit), medians in µs. Span 9.3:

| Phase | µs |
|---|--:|
| barrier | 1.80 |
| kernels | 0.83 |
| launch | 0.30 |
| CB | 1.08 |
| pair start | 0.12 |
| fetch | 0.14 |
| read-ahead | 0.33 |
| writer | 1.23 |
| data | 3.35 |

- **Transfer-only runs (196)** take 9.6 µs: barrier 3.2, writer 1.07, CB 0.35, data 3.0.
- **On other units** (`skew.tsv`):
  - A unit with **zero bytes** in the run still works **5.8 µs** (an SFPU gather) or **10.9 µs** (a matmul gather)
    from release seen to arrival.
  - Units with 1-5 KB work a median **6.6 µs** (p10 4.0).
- **That is the per-run floor on a unit: ~4-6 µs of pair mechanics plus ~1.4 µs of release.**

**Qwen4 proxy, 258 runs, means (µs)**

| Runs | n | Span | Barrier | Kernels | CB | Writer | Launch | Pair start | Fetch | Read-ahead | Data | Outside data | Pairs a run | GB/s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| span < 10 µs | 51 | 7.50 | 2.32 | 0.31 | 0.70 | 1.31 | 0.08 | 0.14 | 0.16 | 0.32 | 2.17 | 5.33 | 1.08 | 4 |
| 10-20 µs | 107 | 13.45 | 3.48 | 1.06 | 1.54 | 1.39 | 0.30 | 0.17 | 0.26 | 0.42 | 4.85 | 8.59 | 1.35 | 35 |
| 20-50 µs | 54 | 33.25 | 3.90 | 4.44 | 3.66 | 2.93 | 1.02 | 0.36 | 0.46 | 0.86 | 15.09 | 18.16 | 2.81 | 112 |
| 50-100 µs | 41 | 66.73 | 4.35 | 10.84 | 6.45 | 3.74 | 2.29 | 0.69 | 1.26 | 1.67 | 33.60 | 33.13 | 5.54 | 101 |
| ≥ 100 µs | 5 | 455.13 | 70.02 | 2.82 | 64.10 | 7.28 | 0.60 | 0.18 | 8.46 | 0.58 | 300.45 | 154.68 | 1.20 | 272 |
| 1 unit | 12 | 33.09 | 0.99 | 4.82 | 2.57 | 1.95 | 0.64 | 0.26 | 0.27 | 0.58 | 18.48 | 14.61 | 2.00 | 2 |
| 2-16 units | 34 | 25.22 | 1.72 | 4.66 | 2.68 | 2.04 | 1.02 | 0.28 | 0.37 | 0.68 | 11.81 | 13.40 | 2.26 | 50 |
| 17-64 units | 60 | 41.80 | 4.82 | 3.01 | 3.55 | 2.88 | 1.07 | 0.32 | 0.62 | 0.82 | 24.57 | 17.24 | 2.55 | 63 |
| 65-120 units | 152 | 32.01 | 5.73 | 2.84 | 4.26 | 1.96 | 0.53 | 0.28 | 0.66 | 0.65 | 14.65 | 17.36 | 2.17 | 195 |
| **all** | 258 | 33.44 | 4.77 | 3.21 | 3.81 | 2.19 | 0.73 | 0.29 | 0.60 | 0.69 | 16.76 | 16.68 | 2.26 | 133 |

- **Proxy totals, ms:** span 8.63, barrier 1.23, kernels 0.83, CB 0.98, writer 0.56, launch 0.19, fetch 0.15
  (0.04 of it the head's 39 µs), read-ahead 0.18, pair start 0.07, data 4.33.
- **Medians, µs:** span 15.4, barrier 2.78, kernels 1.37, CB 1.99, writer 1.43.
- **Whole-model estimate:** ×~9.5 a step for everything but the head.

### 2.3 The barrier: release latency and imbalance

From `skew.tsv`, per run on every unit:

- **Release latency.** Taken as the shortest wait over the run's units: the time from the last arrival to the
  release being seen.
  - Inkling: median **1.41 µs** (p10 0.97, p90 1.57). About 0.99 µs for single-unit runs, ~1.5 µs for runs on more
    than 16 units. 1.09 ms over the covered runs, **~3.4 ms a step**.
  - Qwen4: median **1.40 µs**.
  - The 2026-12-09 release meter (P0b, one card, BFP4, 2,979 runs) splits it per run as follows. Only the first
    three parts are the firmware's to cut; the flight is the NoC's.

    | Part | µs a run |
    |---|--:|
    | Multicast issue | ~0.36 |
    | Ack wait | ~0.08 |
    | Poll lags | ~0.07 |
    | Flight | ~0.38 |
    | The last unit's arrival round trip | ~0.27 |

- **Imbalance:** the slowest unit's work minus the median unit's, **2.96 ms covered (~9.1 ms a step on Inkling)**.
  - The span is about the slowest unit's work plus 1.4 µs.
  - Imbalance is work, not fixed cost. Sparse sync for prefill was bounded on that ground, and decode is the same
    (§4).

### 2.4 The critical path of a run (shipped image)

The run's span follows this chain on the last unit to arrive. Each step names its core and its measured µs.

| # | Step | Core | µs |
|---|---|---|---|
| 1 | Release seen | B | — |
| 2 | Pair start, fetch, launch, role prelude | B, roles | **Off the path**: run under the previous barrier by split barriers (`dm::split_early`). `exposed.py` leaves 0.022 ms covered (0.07 ms a step, Inkling) and 0.045 ms on the Qwen4 proxy (0.039 of it the head) exposed past the release |
| 3 | CB reserve, gather issue | B | ~0.33 an entry |
| 4 | First reads land (GDDR read latency, or L1 for resident operands) | — | ~1 |
| 5 | Unpack, compute and pack the last batch | T0 → T1 → T2 | ~0.8 for tiny runs |
| 6 | NC sees T2's push, issues its writes on NoC1, waits for their acks, pops, writes ERROR and DONE with fences | NC | — |
| 7 | B sees DONE in `finish_pair`, after up to one `pump` and a `poll.tick` | B | — |
| 8 | B returns from `pair_call`, dispatches the `BARRIER` entry (`noc::wait(TXN)`, `publish`), issues its atomic | B | — |
| 9 | Unit 0 sees the count, waits for the last release's acks, issues the multicast; the multicast flies; the unit sees it | — | ~1.4 |

- **Steps 7-8 are the handoff from NC's last ack to B's arrival.** The 2026-12-09 meter put the last unit's "drain"
  (`BARRIER` entry to arrival issued) at **0.345 µs a run** in the profile image: 0.777 ms over 2,252 runs.
  - The DONE poll lag before it is not metered.
  - In the shipped image the arrival does not wait for its own acknowledgement: split `ARRIVE` skips
    `noc::wait(BARRIER_TXN)` except on unit 0.
- **The kernels' tail is not on the path (`lastunit.py`).** On the last unit the run's work ended in a writer wait in
  **97% of Inkling runs** (median 1.52 µs, 1.86 ms covered) and **100% of Qwen4 runs** (median 1.91 µs, 0.67 ms).
  So the roles' acks, `await_roles` and the read-ahead all finish before NC's drain does.

### 2.5 Inside a run: pairs after the first

- A run of several ops is several pairs on a unit. **Pairs a run (`pairs.py`): Inkling 1.86, Qwen4 2.26.**
  - That is 0.86 × 2,450 ≈ **2,120 pair boundaries a step after a run's first** on Inkling, and
    1.26 × 2,460 ≈ **3,100** on Qwen4.
  - The per-pair pair-start stamps (~0.115 µs each) match the kernel-list counts, so unit 0 runs them all.
- **At each boundary B waits for NC's DONE before the next `begin_pair`.** `begin_pair` refuses a busy NC, and
  `dataflow::initialize` zeroes the counters that NC's pops still use. B then runs the next pair's start, fetch and
  launch on the path, because no barrier is pending to hide them under.
- **Per boundary, from the runs' aggregates.** The writer phase grows with pairs:
  - Inkling: (1,684 − 795 × 1.30) / 687 = **0.95 µs a boundary**. The next pair's control (start + fetch + launch)
    is **0.49 µs**.
  - Qwen4: **0.42 µs** of writer a boundary against **0.65 µs** of control.
  - These are regressions on per-run sums. The pipeline detail (§6) measures them per boundary.

## 3. Levers, ranked

Each per-run saving δ is worth δ × runs a step, because every run pays its critical path once. The what-if confirms
that near-ties between units do not reduce it: `levera.py` lowers every unit that ended in a writer wait by δ, and
the slowest unit's saving equals δ in all but a handful of runs.

**The 1% line** (owner, 2026-12-09) is 0.57 ms on Inkling (56.7 ms) and 0.58 ms on Qwen4.

| # | Lever | µs a run (evidence) | Inkling ms a step | Qwen4 ms a step | Conflicts with |
|---|---|---|--:|--:|---|
| **A** | **NC arrives at the barrier itself** | δ = DONE handoff + B's `BARRIER` dispatch. Profile image ≥ 0.345 (meter) + poll lag; shipped estimated 0.20-0.35 | **0.48-0.83** (0.9-1.5%); 1.2-1.6 at the profile-image δ | **0.49-0.86** (0.9-1.5%) | None of the other lanes' files but `mover.rs` |
| **H** | **Pair overlap inside a run**: B starts pair k+1 (start, fetch, launch, CB reserve) while NC drains pair k | min(writer a boundary, next control) = 0.49 (Inkling), 0.42 (Qwen4) | ceiling 1.04, est. **0.5-1.0** | ceiling 1.31, est. **0.65-1.3** | `dataflow.rs` counters (roles), the Qwen4 session's role-runner change |
| **B** | **P0b again: the release multicast's registers precomputed once a list** | Net 0.19-0.235 (P0b's 0.56-0.70 ms over 2,979 runs, calibrated to split's hiding) | **0.46-0.58** (0.8-1.0%) | **0.46-0.58** (0.8-1.0%) | None |
| — | F3 (writers' drain off the path where the next op reads none of it) | Already bounded: 9-27% of decode ops; Qwen4 dump 130 of 584 | 0.45-0.59 pro rata (2026-12-09) | similar | Overlaps A: where F3 applies, A saves nothing |
| — | Split barrier leftovers | 0.03 a run exposed | 0.07 | ~0.1 | — (not a lever) |

**Expected stack:** A + B + H ≈ **1.4-2.4 ms a step** (2.5-4.2%) on Inkling and **1.6-2.7 ms** on Qwen4.

- All three are generic: per run, per pair, per barrier. None depends on a model.
- Read-in-place (§5) removes up to 14% of runs, which scales each lever down by as much.
- How many runs a step needs at all, and the run-count levers ranked against these, is §9.

### A. NC arrives at the barrier itself

- **What changes.** The unit's arrival comes from NC, issued on NoC1, as soon as NC's last write acks are in.
  - NC already waits for them before DONE: a write then an atomic is not ordered on the NoC, so the ack wait stays.
  - B stops arriving at that barrier. It publishes "reader done" in its own L1 after `KERNEL_WAIT`.
  - NC arrives once it has seen that flag (a local L1 poll through a fence) and its own acks.
  - Steps 7-8 of §2.4 leave the critical path: the DONE poll lag, the pair's return and the `BARRIER` entry's
    dispatch.
  - B, freed earlier, still waits for NC's DONE before `begin_pair`, and runs the next run's early entries under
    the release as today. The window between DONE and the release shrinks by about the DONE lag, so split barriers
    hide about what they hide today.
- **Firmware:**
  - NC's main loop (`firmware_main`, the NC path): after a pair's writer section marked "arrives" and its acks,
    poll B's reader-done word, then `AtomicIncrement` on NoC1 under NC's own ID, then ERROR and DONE.
  - B:
    - `exec`'s `Barrier`: a marked barrier skips the arrival and only waits (the `arrive = false` form already
      exists: the wait-only `BARRIER`).
    - `pair_call` / `finish_pair`: publish reader-done; split `ARRIVE` handling.
    - Unit 0 still coordinates. It counts NC arrivals into its own counter: NC's atomic to its own tile's L1 over
      NoC1.
    - The arrival target is unchanged: one arrival a unit.
- **Host (`tt-kernels`).** Capture marks each kept barrier whose preceding pair ends the unit's run:
  - the `PAIR_CALL` gets an "NC arrives" bit;
  - the `BARRIER` becomes `arrive = false` on B;
  - units without a pair in the run (a transfer-free or reader-only unit) keep B's arrival.
  - Replay, catch-up and wait-only barriers do not change.
- **Rules:**
  - NC stays write-only on NoC1. Its atomics already exist (F2 credits; `op::CREDIT` from NC goes out on the NIU its
    writes use).
  - The SYS-1419 endpoint ownership is per GDDR channel and is not touched: the counter is L1.
  - The order "acks, then atomic" is the credit rule (operating notes, "What orders a credit after its data").
  - Error path: NC must not arrive after an error or abort. A failed pair keeps today's path, so the host resets the
    tile and the barrier is never reached.
- **Image room:**
  - `dm_nc`: about +150-250 bytes, from 1,520 bytes free in the profile image.
  - `dm_b`: about neutral (it trades an arrival for a flag).
  - Check with `cargo xtask fw-size`.
- **Risks:**
  - NC's L0 cache needs a fence on its poll of B's flag (L1 polls need fences).
  - The release meter must stay valid: the arrival is now stamped on NC.
  - The pipeline/NC log must learn the arrival record.
- **Kill line.** The meter (§6) must show, on the last unit, a median NC-ack → B-arrival of at least **0.23 µs**
  in the shipped-equivalent (0.57 ms / 2,450 runs). Otherwise stop before building.

### H. Pair overlap inside a run

- **What changes.** At a pair boundary with no barrier, B starts the next pair without waiting for NC's DONE:
  - `begin_pair` stops refusing a busy NC;
  - the NC post is held, as split barriers already hold NC's SEQ (`NC_SEQ`, `settle`);
  - the next pair's fetch, launch and CB reserve run;
  - B waits for DONE only before its first gather, and before releasing NC's post.
  - Where the next pair reads none of what this pair wrote on the unit (the `unread` analysis that F3 uses,
    `barriers::Analysis::unread`), the gathers may also run under the drain. That part is later and optional.
- **Firmware:**
  - `dataflow::initialize` splits: zero the reader-side (B → T0) counters at the pair start, and the output-side
    (T2 → NC) counters when NC is posted.
  - T2 must not reserve output before that reset. It cannot anyway, as long as B's gathers wait for DONE: T0 has no
    input.
  - `begin_pair`, `finish_pair` (a deferred wait), `pair_call`, and the split `settle` logic (two deferred things to
    order).
- **Host:**
  - Check that consecutive pairs' CBs do not alias in L1 while NC still reads them. Today they may, since nothing
    needs them not to.
  - Otherwise plan the output CB of pair k and the input CB of pair k+1 apart (`l1::Requirements`).
  - A capture bit says which boundaries may overlap.
- **Risks:**
  - The counters are shared with the role runner, which the Qwen4 session is changing (runtime shape arguments in
    `corpus.rs`, `mailbox::loops`).
  - The role images have 252-536 bytes of room in the profile build.
  - **Sequence H after that change lands.**
  - The per-boundary numbers are regressions (§2.5): meter first.
- **Relation to F3.** F3's "full design" put the next entry's control under the drain at *barriers* and was bounded
  at 0.45-0.59 ms pro rata on Inkling. H applies the same idea at the **pair boundaries inside runs**, which F3 did
  not count and where no split barrier hides anything today.

### B. P0b again: a cheaper release

- **Why reopen it.** Killed on its bound on 2026-12-09, at 0.56-0.70 ms against a 0.75 ms line. Since then the owner
  lowered the line to 1%, and Inkling's step fell to 56.7 ms.
  - Per run the net is unchanged: 0.19-0.235 µs. Over 2,450 runs that is 0.46-0.58 ms, **0.81-1.02%**: at the line,
    not over it.
  - It re-qualifies only with A or H. Under split barriers, the release that A shortens is still what hides the next
    run's first pair, so A does not shrink B's share.
- **Changes:**
  - `release()` (`mover.rs`): the rectangles' NIU register words computed once a list (or once a session: the
    session's rectangles are fixed) into a small table, then written straight to the command buffer.
  - The failed-approaches row's retry condition says: rerun the release meter first (§6).
  - `dm_b`: +100-200 bytes, from 7,768 bytes free (safe) and 1,496 (profile).

### Considered and not proposed

| Idea | Why not |
|---|---|
| **The last arriver releases** (the atomic's return value names the last unit, which multicasts itself) | Replaces a one-way flight plus unit 0's detect lag (~0.06 µs) with the arrival's round trip (~0.27): slower by construction |
| **Faster role acks / deferred `KERNEL_WAIT`** | Off the critical path in 97-100% of runs (§2.4) |
| **Read-ahead / fetch** | Under NC's drain. Fetch beyond the read-ahead is 0.81 ms a step on Inkling, mostly the first pair's (hidden by split). The Qwen4 head's single 39 µs fetch is once a step |
| **Sparse sync / edge credits in decode** (perfloop's barrier what-if on the Qwen4 proxy, dump `barriers-1.tsv` of `probe2-qwen4-barriers`, 258 runs, 173 sparse / 84 full kept) | Modelled 8.555 ms against 8.566 measured. Sparse barriers as waits −0.163 ms (1.9%) only if a wait cost what a release does (1.4 µs). A credited handoff measures 1.81 µs, which leaves ~0.06 ms (0.7%). H4/X6 lost on decode in 2026-11 already |
| **Write-ack and read latency** (steps 4 and 6) | The largest fixed parts of a run's path. They belong to residency: activations that stay in L1 turn GDDR round trips into L1 ones, the residency lane's work, not this plan's |
| **Fewer runs** | Fusion and read-in-place: other lanes' work |

## 4. What the measurements say about the ~10.7 µs

- **Truly fixed control, shipped, ~1-1.5 µs a run:** the first pair's start, fetch and launch (~0.8 µs, hidden by
  split), and the DONE handoff plus `BARRIER` dispatch (~0.2-0.35 µs, lever A).
- **Release latency, ~1.4 µs a run:** about 0.5 µs of it firmware (lever B), the rest NoC flight and the arrival.
- **Data latency counted as control, ~1.1-2.3 µs a run:** CB waits for reads landing and for back-pressure. It is not
  fixed. L1 residency and fewer GDDR round trips cut it.
- **NC's drain, ~1.2-1.9 µs a run on the last unit:** write issue, the GDDR write ack and the pop. The ack wait
  stays: a write is not ordered before an atomic. F3 removes it only where the next op does not read the output
  (9-27% of decode ops).
- **Pairs after the first, ~0.9-1.3 µs each:** a serial drain-then-start (lever H).
- **Imbalance, ~3.7 µs a run on Inkling:** the slowest unit's work. Not fixed cost; no sync scheme recovers it,
  because decode's dependencies are real (§3).

So the levers this plan can build reach about **1.4-2.7 ms a step** on each model. The rest of the gap to the floors
(Inkling 56.7 vs 8.84; Qwen4 57.5-58.7 vs 6.61) is data latency, imbalance and run count. That is residency's,
read-in-place's and fusion's work.

## 5. Interactions with the other sessions

**Qwen4 ("deltanet-state-l1-ngram-hiding"): runtime shape arguments in the role runner and `mailbox::loops`.**
- A and B touch neither the role runner nor the mailbox loop format.
- H touches `dataflow.rs`'s counters, which the roles share. **Sequence H after that change lands.** Its role-image
  room is the binding constraint.
- If runtime arguments add work to `run_once` at launch, it hides under the split barrier like the rest of the
  prelude. But at pair boundaries inside a run it is on the path, which adds to H's value.

**Inkling ("Inkling 2 Mini performance loop"): "test before read" in `dm_b`** (dead attention blocks predicated by a
per-replay word; routed-only expert reads via a zero tile).
- Both lanes edit `mover.rs`. Theirs is in the entry/gather path, A's and B's in `pair_call`, `finish_pair`, `exec`'s
  `Barrier` and `release`. Merges should be mechanical.
- **Image room** is the shared budget: `dm_b` profile 1,496 bytes free. A is about neutral on `dm_b`, B costs
  +100-200, and their predication will cost something. Measure `fw-size` on the merged tree before each lands.
- Predication skips reads and leaves runs and pairs in place. A predicated-empty unit still pays the 4-6 µs pair
  floor (§2.2). So predication raises the share of fixed cost and leaves the ms these levers save unchanged.

**Read-in-place (owner, 2026-12-19, "make read-in-place general"; design in compute-bound-prefill.md on
`qwen4-sections`).**
- Runs made only of copies: **14%** of decode runs on both models (108 of 795 Inkling, 36 of 258 Qwen4; 1.15 and
  0.48 ms of span).
- Movement pairs: 203 of 1,482 and 62 of 584.
- Those may become views. A and B lose up to 14% of their value, H up to ~11-14%.
- Nothing conflicts in code.

**Messages sent:** none. Every fact used here came from code, docs or the copied profiles.

## 6. The first card experiment: meter A before building it

**No code change: the meters exist.** Run on card 0, one card, the Qwen4 4-layer proxy (the cheapest whole-decode
profile at hand):

```bash
/mnt/nvme/tt-lock.sh 0
TT_QWEN4_LAYERS=4 TT_PROFILE_DETAIL=release  cargo xtask silicon --release --profile --device 0 \
  --filter silicon_bench_models::qwen4_traced_generation
TT_QWEN4_LAYERS=4 TT_PROFILE_DETAIL=pipeline cargo xtask silicon --release --profile --device 0 \
  --filter silicon_bench_models::qwen4_traced_generation
```

1. **Release detail** (`release.tsv`): on the last unit, per run, the drain (`BARRIER` entry to arrival issued) and
   the arrival. With the ops stamps, B's `WRITER_WAIT` end to its arrival issue: δ_B.
   - It also re-measures B's parts: unit 0's multicast issue, ack wait and detect lag, a run at today's step.
2. **Pipeline detail** (`nc.tsv`, `pipeline.tsv`): NC's last record (its pop after the drain) on the last unit,
   against B's `WRITER_WAIT` end, on the tile clock both share: the DONE handoff lag.
   - The same run gives H's numbers: each pair boundary's NC drain and B's next-pair control, per boundary instead
     of the §2.5 regressions.
3. **Shipped-equivalent δ** = handoff lag + δ_B − the stamps inside that interval: WRITER_WAIT end, the `BARRIER`
   entry stamps, `release_mark(ISSUE)`, ~4-5 stamps. Cost one stamp from `fw-size`'s inlined stamp size, or from
   two Qwen4 proxy runs with and without `--profile`: their difference ÷ stamps a replay.
4. **Decision.** Build A if the median shipped-equivalent δ on the last unit is ≥ 0.23 µs (≥ 1% of a step at 2,450
   runs). Build H if the median per-boundary min(drain, next control) × boundaries ≥ 1%. Otherwise record the kill in
   failed-approaches with the meter's runs.

Card time: two runs of about 20 min each. The 4-layer proxy took 1,223 s with the profile. Inkling's two-card
profile is not needed for the decision: the per-run δ is a firmware path, the same on both models.

## 7. Gates per lever

All levers:
- `cargo xtask fw-size` on the merged tree.
- The firmware lint, with and without `--features profile`:

  ```bash
  cargo clippy --manifest-path crates/tt-firmware/Cargo.toml \
    --target riscv32im-unknown-none-elf --bins --lib -- -D warnings
  ```

- Host `cargo fmt`, clippy, and `cargo test -p tt-kernels`.

| Lever | ttsim first | Card 0 |
|---|---|---|
| **A** | A new gate: a two-pair run with an NC arrival, NC's atomic counted, B's wait-only barrier released, the next run's reads seeing the previous run's writes byte for byte. Negative control: NC arriving before its acks (a forged entry through `enqueue_raw`) must not pass the read check | step172 and step173 (`mover.rs` changed); step218 (NC's L1 writes and NoC1 multicasts; reads of peers' windows); step274 (many senders' NoC1 multicasts); step208 (barrier release); step242 (credits from NC, the same ordering rule); step12_mnist, single-card tests; the profile gates `silicon_profile_mode::*` (the release meter's arrival moves to NC); the Inkling and Qwen4 decode benches A/B with output validation. Two cards for Inkling's bench only |
| **H** | A gate with a two-pair run whose second pair reads the first's output on the same unit (the RAW case must wait), one where it does not (it may overlap), and aliasing CBs refused by the host | As A, plus the role-runner gates the Qwen4 session names for its change |
| **B** | The existing release gates on ttsim (step208's 8 units) | step208, step172/173, the profile release gate, decode benches |

**Bench conditions** for every A/B: release, output validated, warmups and medians, ABBA per the optimization skill,
the performance contract stated. Inkling on two cards (BFP8), Qwen4 on two cards.

## 8. What this plan could not determine

| Unknown | Why | How to get it |
|---|---|---|
| The **shipped-image δ for A** | The profile image has no split barriers and stamps on the path, and the DONE poll lag was never metered | §6 |
| **H's per-boundary drain and control** | Taken from regressions on per-run sums (`ops.tsv` aggregates a run's pairs) | §6's pipeline run |
| **Qwen4's whole-model run count and per-run figures** | `prof40` never ran. Scaled from the 4-layer proxy, one card; the shipped decode runs on two | A `prof40` |
| **P0b's parts today** | The release meter is from 2026-12-09 (one card, BFP4, 2,979 runs) | §6's release run refreshes them |
| **Whether consecutive pairs' CBs alias in L1** | Matters for H. Not checked against the L1 planner's placement | Read at implementation |
| **How much of "data" is stamps** | 1,454 unmatched stamps a replay land there | — |

## 9. Run count by cause (phase 2, 2026-12-19)

The levers in §3 cut what each run costs. This section asks how many runs a step needs at all. It ranks the
run-count levers (read-in-place, glue fusion) against A, B and H.

### 9.1 Sources

| Model | Source | Runs | Spans |
|---|---|---|---|
| Inkling 2 Mini | `cargo xtask plan` on dummy cards, `TT_SECTIONS=1`, at the profile's configuration (main `65a6345c`, `TT_TOPOLOGY=tp:0,1`, BFP8, `Step(64)`, `--blocks none`) | **2,450**: one for one with profile `1797655780`'s runs (labels and lists all equal on the 795 covered) | Covered runs: the profile's own. The rest: the median of the same op's covered spans, scaled so the step sums to the card's 62.5 ms (×0.79) |
| Qwen4 | The 4-layer proxy `1797630001` (all 258 runs covered). Per-layer figures use its 245 layer runs (runs 7-251) | — | ×10 for 40 layers. Qwen4 on main has no sections, so this table is by kind and by pattern |

Each op has a kind:
- **Product:** a product of any kind, attention's products, the delta rule.
- **Norm:** `rms_norm`, `tt_l2_clip`.
- **Reduce:** mean or sum over a dimension, softmax, top-k, argmax.
- **Gather:** select, scatter, mask fill.
- **Copy:** expand, reshape, cat, repeat, flip, the conv state shift.
- **Element-wise:** everything else.

A run takes the kind of its highest-ranked op, in this order: exchange, product, norm, reduce, gather, element-wise,
copy. "Copy" therefore means a run made only of copies. The scripts are `allruns.py` and `runkinds.py` in the
session's `scripts/`.

### 9.2 Inkling 2 Mini: 2,450 runs a step, 48 layer visits (51 a visit)

| Kind | Runs | % | A visit | Ops | Span ms | Removed by read-in-place | Left |
|---|--:|--:|--:|--:|--:|--:|--:|
| Product | 1,225 | 50% | 25.5 | 2,775 (1,505 of them products) | 47.4 | 0 | 1,225 |
| Exchange (TP) | 48 | 2% | 1.0 | 48 | 0.7 | 0 | 48 |
| Norm (`rms_norm`, `tt_l2_clip`) | 604 | 25% | 12.6 | 1,118 | 8.3 | 0 | 604 |
| Element-wise | 202 | 8% | 4.2 | 406 | 2.8 | 0 | 202 |
| Reduce | 3 | 0% | — | 3 | 0.2 | 0 | 3 |
| Copy only | 368 | 15% | 7.7 | 387 | 3.1 | R1: 6. **R3 (`cat` as views): 362** | 0 |
| **All** | 2,450 | | 51 | 4,737 | 62.5 | 368 | 2,082 |

**By section:**

| Section | Runs | Product | Norm | Element-wise | Copy | Exchange |
|---|--:|--:|--:|--:|--:|--:|
| attn.in | 572 | 266 | 187 | 0 | 119 | 0 |
| attn.qkv | 435 | 116 | 191 | 32 | 96 | 0 |
| mlp.in | 360 | 144 | 144 | 0 | 72 | 0 |
| experts | 264 | 168 | 0 | 48 | 0 | 48 |
| attn.bias | 192 | 144 | 48 | 0 | 0 | 0 |
| router | 144 | 144 | 0 | 0 | 0 | 0 |
| attn.conv | 96 | 0 | 0 | 48 | 48 | 0 |
| attn.out | 96 | 48 | 0 | 48 | 0 | 0 |
| attn.scores | 96 | 96 | 0 | 0 | 0 | 0 |
| messages, kv_write, mlp.out, norm, head, final, none | 195 | 99 | 34 | 26 | 34 | 0 |

**A looped visit** (runs 523-560 of the plan), 38 runs:

| Section | Runs | What they are |
|---|--:|---|
| attn.in | 4 | The attention residual over earlier layers: a `cat` of the layer outputs, the query product with its softmax on one unit, the mix product, an `rms_norm` |
| attn.qkv | 9 | q, k and v each their own product, l2 clip, conv shift and `cat`; then the norm and the cache scatter |
| attn.kv_write | 1 | |
| attn.bias | 4 | Products on 2-13 units |
| attn.scores | 2 | |
| attn.out | 2 | |
| attn.conv | 2 | |
| mlp.in | 5 | The same residual mix as attn.in, plus a second norm |
| router | 3 | |
| experts | 6 | Including the TP exchange |

Earlier visits carry more `attn.in` products (`float_matmul + tt_chain + float_matmul + float_tanh + ...`).

### 9.3 Qwen4: ~61 runs a layer (245 in 4 layers; 3 DeltaNet + 1 attention)

| Kind | Runs (4 layers) | A layer | Span ms (4 layers) | Removed by read-in-place | Left |
|---|--:|--:|--:|--:|--:|
| Product | 68 | 17 | 3.49 | 0 | 68 |
| Reduce | 44 | 11 | 1.33 | 0 | 44 |
| Element-wise | 88 | 22 | 1.35 | 0 | 88 |
| Norm | 13 | 3.3 | 0.21 | 0 | 13 |
| Copy only | 32 | 8 | 0.37 | **R1: 29** (reshape, expand), R3: 3 | 0 |
| **All** | 245 | 61 | 6.76 | 32 | 213 |

- **Most labels are glue, from the hyper-connections** (`qwen4/hyper.rs`).
- Every block read is a grouped RMSNorm composed from Burn primitives (`GroupedNorm::forward` below 32 rows):
  a reshape, `x·x`, `mean_dim`, `add_scalar`, `sqrt`, `recip`, `mul`, a reshape back, `mul` by `1 + w`.
- The mix that follows adds `silu`/`sigmoid` around two small products, a `mean_dim` over the streams, and the
  injection weights.
- In the trace that is runs of `float_mean_dim` alone (19 in 4 layers), the norm chain (12), `float_mul` alone (44)
  and `float_reshape` alone (27). They are separate runs because each reshape or reduction moves data between units.

### 9.4 Which runs go, and what is left

Per removed run, a step saves that run's fixed cost but not its work. The smallest runs' outside-data cost is 6.2 µs
on Inkling and 5.3 on Qwen4 (§2.2, profile image), so about **5-6 µs shipped**. The removed runs' own spans cap
it.

| Lever | Inkling runs | Inkling ms a step | Qwen4 runs a step (×10) | Qwen4 ms a step |
|---|--:|--:|--:|--:|
| R1, zero strides and tile-aligned views | 6 | ~0.03 | **~290** | **1.5-1.7** (spans cap 3.5) |
| R2, row-tile records (select by index, non-aligned relayouts) | 0 whole runs; entries inside runs only | ~0 for run count | 0 | ~0 for run count |
| R3, `cat` as a list of views | **362** | **1.8-2.2** (spans cap 3.1) | ~30 | 0.15-0.18 |
| Copy ops inside runs that stay (pairs, not runs) | 222 | 0.1-0.2 (H's per-pair cost) | ~180 | 0.1-0.2 |
| M1, adjacent element-wise/norm runs on the same units | 12 | 0.06 | ~80 | 0.4-0.5 |
| **M2, each chain of glue runs between two products fused into one run** (Q7's chain fusion with the reductions and broadcasts inside one op, on as few units as decode's `[1, hidden]` needs) | **−248** (809 glue runs in 561 chains, 1.44 a chain) | **1.2-1.5** | **~−1,080** (145 glue in 37 chains a 4-layer block, 3.9 a chain) | **5.4-6.5** |
| What is left after R1-R3 and M2 | **1,834** (38 a visit): 1,273 product/exchange + 561 glue | | **~1,060** (26 a layer): 17 product + 9 glue a layer | |

- **R1 and R2 do little for Inkling's decode.** Its copies are `cat`s (R3); its expands are already folded into
  products' lists.
- **For Qwen4, R1 plus the hyper-connection glue are the run-count levers.** A native grouped `rms_norm` would turn
  each composed norm's ~5 runs (`mean_dim`, the chain, `mul`, reshape, `mul`) into one or two. Inkling's
  `rms_norm` already is that op.
- **M2 is an upper bound.** It assumes a fuser takes reductions and broadcasts inside one op, which today's chain
  fuser does only for row sums (`chain::SUM_ROWS`). The barriers between glue runs exist because their data crosses
  units.

### 9.5 Against a GPU decoder

A GPU decoder runs about 10-20 kernels a layer (fused QKV, norm in the residual add, fused activations, grouped
experts). That figure is from the coordinator's brief, not measured here. Per layer visit, the gap comes from:

| Cause | Inkling runs a visit | Qwen4 runs a layer | A GPU stack's answer | Here |
|---|--:|--:|---|---|
| Products, one per weight read, dependent chains | 25.5 (31 products) | 17 | About the same count, but q/k/v and gate/up as one GEMM each, and experts grouped | Products sharing an input as one op is a fuser's job (Inkling's q/k/v chain: 9 runs a visit, ~3 as one product with a per-head epilogue: −6 a visit, −290 a step, ~1.5 ms) |
| Norms as their own runs | 12.6 | 3.3 (+ the composed ones in reduce/element-wise) | Fused into the residual add or the next GEMM's prologue | A norm's row reduction spans units, so it ends in a barrier. Folding `1/rms` into the next product's epilogue (gamma into the weights) is an order change: performance contract only (ADR 0008) |
| Copies | 7.7 | 8 | None: strided views | R1-R3 |
| Element-wise and reduce glue | 4.2 | 33 | Epilogues and fused kernels | M2 (Q7) |
| TP exchange | 1 | 1 | All-reduce kernel | Same |

**Ranking against §3** (ms a step, estimates):

| Model | 1st | 2nd | 3rd | Then |
|---|---|---|---|---|
| **Inkling** | R3 1.8-2.2 | A + B + H 1.4-2.4 | M2 1.2-1.5 | Fused q/k/v ~1.5 |
| **Qwen4** | **M2 (hyper-connection glue fused, or a native grouped norm) 5.4-6.5** | R1 1.5-1.7 | A + B + H 1.6-2.7 | — |

- Every run removed also removes its share of A and B. After R and M2, A and B on Qwen4 shrink to ~43% of §3's
  figures (1,060 runs), and on Inkling to ~75% (1,834).
- H is about pairs, not runs, and keeps most of its value where fusion leaves the pairs inside runs.

## 10. Decode's bytes: how fast the product runs move them (phase 2, 2026-12-19)

**The question.** Inkling's step reads 8.27 GB a card (the sectioned plan's `gddr_read`), about 225 GB/s over its
data phases against the card's 487. Is the movement itself 2x slow, and what would ~400 GB/s save?

**Method** (`bw.py`, `bw2.py` in the session's `scripts/`):
- **Bytes:** a run's own reads are `read_bytes − ahead_bytes` (what it moves in its own span).
- **Steady rate:** the median of its own-units' GB/s over the middle eighths 1-5 of its span (`tails.tsv`).
- **Stream time:** the bytes at that steady rate.
- **Fixed:** the rest of the span (latency, ramp, kernels, barrier).
- **Tail:** eighths 6-7 under the steady rate.
- **Scaling to a step:**
  - Inkling: each covered run counts for its kind's runs in the plan (39 runs of kinds never covered are left
    out, the head among them).
  - Qwen4: the proxy's layer runs ×10.

### 10.1 Product runs, ms a step

**Inkling (card 0)**

| Product runs | Runs | GB | Span ms | Stream ms | Steady GB/s | Fixed ms | Gap to 400 GB/s, ms | Gap to 450, ms | Tail ms |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ≥ 4 MB own reads | 118 | 3.97 | 11.86 | 10.61 | **374** | 1.26 | **0.91** | 1.79 | 0.42 |
| < 4 MB | 1,094 | 0.55 | 29.06 | — | (28: latency, not rate) | — | — | — | — |

**Qwen4 (proxy ×10, one card)**

| Product runs | Runs | GB | Span ms | Stream ms | Steady GB/s | Fixed ms | Gap to 400 GB/s, ms | Gap to 450, ms | Tail ms |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ≥ 4 MB | 211 | 2.85 | 14.41 | 9.83 | **290** | 4.59 | **2.92** | 3.55 | 2.24 |
| < 4 MB | 520 | 0.81 | 22.35 | — | (33: latency) | — | — | — | — |

**By own reads a run** (covered runs, span-based GB/s):

| Own MB a run | Inkling GB/s | Inkling KB a unit | Qwen4 GB/s | Qwen4 KB a unit |
|---|--:|--:|--:|--:|
| < 0.25 | 2 | 4 | 3 | 1 |
| 0.25-1 | 15 | 13 | 12 | 11 |
| 1-4 | 35 | 19 | 52 | 40 |
| 4-16 | 175 | 78 | 158 | 149 |
| ≥ 16 | 352 (450 over the data phase) | 458 | 235-385 | 197-5,800 |

**A fit over the runs on ≥ 64 units with ≥ 1 MB:**
- Inkling: span = 39 µs + 2.00 µs/MB, a steady **500 GB/s**.
- Qwen4: span = 26 µs + 2.56 µs/MB, **390 GB/s**.

So the streaming rate is near the card's. What is slow is everything around the stream.

### 10.2 What limits each case

| Case | Steady | Limit | Evidence |
|---|--:|---|---|
| **Inkling's routed experts**, `matmul_routed + tt_chain` (column spread), 96 units, 52.6 MB, 48 runs a step, 7.4 ms | 355 GB/s, flat in every eighth | **B's per-entry cost.** 1.23 KB an entry (one BFP8 tile), 444 entries a unit × ~0.33 µs ≈ the 155 µs span | The scoreboard's unit read rate (`1796009645`): ~0.33 µs an entry at any size or depth. A 1,152 B entry holds a unit to 3.0-3.5 GB/s, 335-409 card-wide on 120 units; 4,608 B gives 420-484 on 64 units |
| Inkling's streamed experts (`streamed matmul gather`, 72 units) | 427-432 | At the ceiling | 11.2 KB an entry, 33 a unit |
| **The Inkling head**: one `float_matmul` on 88 units, **1.88 GB** a card, not covered by the profile | — | **The bytes.** 4.06 B a weight on 201,024 × 2,304: F32 (`inkling::precision_plan`'s `unembed` rule; its comment says the checkpoint's BF16 table is read with an F32 result) | The plan's row 2445. At ~430 GB/s it is ~4.4 ms of the step. Replicated on both cards |
| Qwen4's routed experts on 64 units (`streamed matmul gather` + two products) | 240 | **The deal's tail**: units at work fall 64 → 48 → 16 over the last half of the span | `tails.tsv` working units |
| Qwen4 `float_matmul` on 96 units | 365 (474 in the first half) | The tail: 96 → 42 units in the last two eighths | Same |
| **Qwen4's router**, `row_products` on **8 units** | 115 | **Unit count**: 8 units × ~14 GB/s | 40 runs a step, 1.5 ms |
| Channels | — | **Not binding.** The busiest channel against the mean over runs ≥ 4 MB: Qwen4 1.00, Inkling 1.13-1.15 | `channels.tsv`. The SYS-1419 ownership (NoC0 reads, port by channel) shows in the port split, not in channel load |
| NC/B handoffs inside big runs | — | **Small.** Kernels 2-5 µs and writer 0.2-1.6 µs against 70-155 µs spans | `ops.tsv` |

### 10.3 What reaching ~400 GB/s would save

| Lever | Inkling ms a step | Qwen4 ms a step | Change |
|---|--:|--:|---|
| **Inkling's head as the BF16 table it was loaded from** (or BFP8, under ADR 0008's agreement thresholds) | **~2.2** (0.94 GB less); BFP8 ~3.2 | — (Qwen4's head is BFP8 already, 0.56 GB at 385 GB/s) | Check first that the card run reads F32: the head run is outside the profile's window. The `unembed` rule is `Format::F32` |
| The head split across the two cards (vocabulary halves; tables are cut in pieces already, `unembed_parts`) | ~half the head's time again (1.1-2.2) | Per card, if replicated | A TP gather of the logits halves |
| **Larger entries for the routed experts' column-spread gather** (one entry for several tiles of a unit's column, R2's row-tile record serves it, or a contiguous column-block layout) | **0.8 (to 400) - 1.5 (to 450)** | — | Bit for bit (same bytes into the same slots) |
| Tails: deals that end together (routed experts by units' loads, the column deal) | 0.4 | **2.2** | Schedule only |
| Qwen4's router products on more than 8 units | — | **~1.1** | Bit for bit if the sum order per column stays (`sum_products_lanes`) |
| Rate to 400 on the rest of the big runs | ~0.1 | ~1.5 | — |
| **Total, the big runs to ~400 GB/s** | **~1.3** (+2.2-3.2 with the head) | **~5.2** | |

**Small product runs are not a bandwidth problem.**
- Inkling has 1,094 a step reading 0.55 GB in 29 ms; Qwen4 has 520 reading 0.81 GB in 22 ms. At 400 GB/s those
  bytes take 1.4 / 2.0 ms.
- The rest, ~25 µs a run, is fixed cost, read latency, entry issue (7-25 entries a unit) and the pairs inside the
  run. That is §3 (A, B, H) and §9 (fewer runs), and L1 residency for the activations they read.

**The best this stack has done before:**
- Products over their own spans reached **462 GB/s** (90% of 512) on the 1.7B decode (F32/BF16 weights,
  2026-11-07) and **402 GB/s** at BFP8 (D0, 2026-11-26).
- A weight's consecutive tiles as `READ_RUN` records reached **487-489 GB/s** (`silicon_probe_decode_stream`,
  `1792261878`).
- Inkling's streamed experts already run at 427-432.
- The config that got there: large entries (≥ 4.6 KB), one column block a unit, every unit to the end of the span.

So the 2x is mostly not movement. On Inkling the movement levers are the head's format (~2-3 ms) and the experts'
entry size (~1-1.5 ms). On Qwen4 they are tails and the router's unit count (~3-5 ms). The rest of decode's
"slow bytes" is the fixed cost of small runs.

## 11. Small product runs: where the 25-39 µs goes (phase 2, 2026-12-19)

§10's headline: product runs under 4 MB take ~29 ms of Inkling's step (1,094 runs, 0.55 GB) and ~22 ms of Qwen4's
(520 runs, 0.81 GB). That is ~25-39 µs a run, against §3's ~11 µs of run overhead.

**Sources:**
- Profiles `1797655780` and `1797630001`, `ops.tsv`: Ops detail, each run's slowest unit, medians over samples.
- The summaries' products and push tables.
- `ops.tsv`'s phases partition the span: barrier, control (launch, CB, poke), B's pair start, fetch and
  read-ahead, data, kernels and writer. In Ops detail, data is the span less the rest: B's reads and gathers,
  including waits for credit.
- T1's push time lies inside data and kernels.

### 11.1 The span by phase

Small weight-product runs (no attention or delta rule), mean µs a run:

| Runs | n | Pairs | Units | Entries a unit | Span | Barrier | Control | B start (pair start, fetch, read-ahead) | Data | Kernels (drain after B's last entry) | Writer (NC's write and acks) | T1 pushing (inside data + kernels) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Inkling, one pair | 95 | 1.0 | 71 | 4.3 | **15.5** | 5.7 | 1.1 | 0.8 | 5.4 | 1.6 | 1.0 | 4.1 |
| Inkling, 2+ pairs | 235 | 2.7 | 21 | 26.6 | **28.8** | 3.0 | 2.9 | 1.5 | 14.8 | 4.1 | 2.4 | 12.9 |
| Qwen4, one pair | 9 | 1.0 | 120 | 1.1 | **19.8** | 4.8 | 1.4 | 0.6 | 11.1 | 1.3 | 0.7 | 13.9 |
| Qwen4, 2+ pairs | 26 | 4.5 | 36 | 6.3 | **42.9** | 2.1 | 7.1 | 2.9 | 20.8 | 6.4 | 2.8 | 19.4 |

**Fit over Inkling's 330 runs:** span = 12.0 µs + 0.16 µs × entries a unit + **5.4 µs × pairs**.

**What the parts are:**

| Part | Size | Evidence |
|---|---|---|
| **Run overhead** (barrier, control, B start) | ~7.5 µs (one pair); §3's levers | The barrier includes waiting for the slowest unit |
| **First-read latency** | **~2 µs** | 72-unit runs reading 4 entries a unit (4.2 KB, nothing read ahead): data 3.4 µs, span 9.8 |
| **K loop** | **0.11-0.17 µs a BFP8 tile a unit** (6-10 GB/s a unit) even with the weights in L1 | Read-ahead runs: `tt_l2_clip + float_matmul` on 32 units, 76 tiles a unit, the slowest unit pushes 8.5 µs; `float_matmul` on 96 units, 13.3 µs. T1 pushes at 90-340 cycles a word against the runner's 3.3, so it is not push-bound: it waits on a full FIFO behind unpack and math. On few units the K loop is the span |
| **Pipeline drain** (kernels after B's last entry) | 1.3-6.4 µs | Grows with pairs |
| **Writer** | 0.7-2.8 µs | — |
| **Each extra pair** | **~5.4 µs** | The fit. These are the glue ops already fused into the product's run (M2's and H's ground) |
| **Profile image cost** | ~2.3 µs a run of the above | Stamps ~1.5 µs a run and no split barriers ~0.8 µs a run (§2): shipped spans are that much shorter |

**The largest single class is products on few units**, whose output is one to four column tiles:

| Model | Runs on ≤ 8 units a step | Time | Share of small-product time |
|---|--:|--:|---|
| Inkling | **456** | **13.5 ms** | Almost half of the 29 ms |
| Qwen4 | **240** | **7.0 ms** | — |

Inkling's few-unit runs:

| Run | Units | Runs a step | µs a run | ms a step | What it is |
|---|--:|--:|--:|--:|---|
| `float_matmul + tt_softmax` | 1 | 120 | 36.8 | 4.4 | `attention_residual`'s scores: the query against the block states, K = 2,304 on one unit, 72 F32 tiles (0.32 MB) |
| `row_products + sigmoid + float_add` (the router) | 4 | 48 | 50.7 | 2.4 | 128 experts = 4 column tiles, 2.41 MB F32 |
| `topk/pick_normalize + matmul_routed ×2` | 1 | 48 | 42.3 | 2.0 | — |
| Controller down products | 2-3 | 96 | 18 | 1.7 | — |
| `tt_l2_clip + float_select + float_matmul` (bias) | 2 | 48 | 35.4 | 1.7 | — |

Qwen4's few-unit runs:

| Run | Units | Runs a step | µs a run | ms a step | What it is |
|---|--:|--:|--:|--:|---|
| Hyper-connection `input_mix_weight_down` | 8 | 90 | 43 | 3.9 | Width 8,192 to the low rank, 2.63 MB |
| Router `row_products` | 8 | 40 | 38.5 | 1.5 | — |
| `shared_expert_gate` | 1 | 40 | 26 | 1.05 | One F32 column |

**Lever S, skinny products spread over units (split K).**
- It reads the reduction dimension on many units and sums the partials.
- That sum crosses units. Today it costs a run (about 12 µs), unless the partials are reduced inside the run.
- Estimate, each few-unit run held to a many-unit run's span (15 µs + 5 µs a further pair + bytes at 400 GB/s):
  - Inkling: **1.1-4.5 ms**.
  - Qwen4: **0-1.2 ms**.
  - The low ends charge the extra reduction run.
- Overlap: Qwen4's router is also §10's 1.1 ms. Count it once.
- Contract: a split K changes the sum order, so it is performance contract only (ADR 0008). The exception is a
  fixed partial order that reproduces today's, which `row_products`'s F32 router sums would need under the
  reference contract.

### 11.2 Horizontal merges: products that could share a run

**Qwen already merges.** Qwen3.5/Qwen4 concatenate at load (`Qwen35::prepared`): `q|k|v`; the linear attention's
`in_proj` (qkv, z, b, a); and the MLPs' `gate|up`.

**Inkling does not merge.** Its products per visit, with their A operand:

| Visit kind (visits a step) | Products and their A | Runs today | Merge |
|---|---|---|---|
| Sliding, ungated (19) | `wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `gate_attn`, all from **the same normed h** (`q_in = k_in = v_in`) | q 24.8 µs (96 units), k 23.0 (32 units), v 19.2 (32), r 12.3 (13). `gate_attn` already rides the attention's run | **Concatenate q\|k\|v\|r at load**: one product on 96 units. −3 runs a visit, and k\|v's K loop spread from 32 units to 96 |
| Gated (24) and full (8; 4 of them gated) | q, k, v from different inputs (message gates; `attn_queries` mixes). `wr_du` and `gate_attn` still from `q_in` | As above | **q\|r concatenated** (same A) in every visit. k and v **issued together** with q (below) |
| Gated (24): the four message gates | Each gate is: `z = [rms(x); rms(m_i)]`, then `down`, then `forget\|gain` from z. The three attention gates take **different A** (each `m_i`) and are independent chains | 5 runs a gate: rms+rms 19.5 µs, rms 14.1, cat 8.7, down 17.9 (3 units), F\|G + tanh chain 37.0 (72 units). So 15 runs for three gates | **Issue the three chains together**: 5 runs instead of 15 |
| Every visit: the router | `gate` from `flat` (F32 `row_products`) | 4 units, 50.7 µs | Nothing shares its A: lever S |

**Issuing independent chains together needs no concatenation.**
- A run already holds independent products on the same units as successive pairs. The F|G pair of each gate is
  one run today.
- Today's runs follow program order: the q clip, which needs a barrier, sits before the k product.
- Reordering the model code (all of a level's products first, then their epilogues), or a capture-time list
  scheduler that hoists ops by dependency level, puts k and v in q's run and the three gates' chains in step.
- A removed run saves its overhead: ~7.5 µs in the profile image, ~5-6 µs shipped. The pairs stay.
- Concatenation saves the same runs, and also spreads the smaller matrices over the large one's units.

**Estimates, ms a step** (5-8 µs a removed run, pairs kept):

| Merge | Runs a step | Inkling ms | Qwen4 ms | Blocks and notes |
|---|--:|--:|--:|---|
| Inkling q\|k\|v\|r concatenated (19 ungated sliding visits) | −57 | 0.3-0.5 (+0.3-0.4 from k\|v on 96 units) | — | Formats: all four are `stored`, so none blocks. **Dtypes:** q and r are cast to F32 after the product, k and v are not. A merged product emits one dtype, so emit F32 and cast k\|v down. Check that the packer's rounding equals the cast's, else performance contract only. Epilogues differ by column range (q: scale and per-head clip; k: conv and clip; v: conv and unit norm; r: scale and the rel clip); after a column split they stay separate ops, as today |
| Inkling q\|r (the other 29 visits) and k, v issued with q | −29 −58 | 0.4-0.7 | — | As above |
| Inkling: the three attention gates' chains issued together | −240 (−168 net of R3's `cat` runs) | **0.8-1.3** | — | None: no weight changes. The mlp gate has no partner |
| Qwen4: `shared_expert_gate` (one F32 column, 1 unit, 26 µs, A = x) issued with the router or the shared expert | −40 | — | **0.8-1.0** | Concatenating it into the shared `gate\|up` is blocked by format (F32 against the shared expert's BFP8). Merging into the router's `row_products` (both F32, A = h, `[hidden, experts + 1]`) changes its arithmetic from the Matrix Unit's F32 to the SFPU's: performance contract. Issuing it earlier needs neither |
| Qwen4: the hyper-connection `inject` with `down` (both A = xn) | 0 | — | ~0.1 (a pair) | `inject` already shares a run with the streams' mean |
| **Total** | | **~1.5-2.9** | **~0.8-1.1** | |

### 11.3 All levers, ms a step

Estimates. Overlapping rows are noted; do not add them blindly.

| Lever | § | Inkling | Qwen4 | Contract | Overlaps |
|---|---|--:|--:|---|---|
| M2: glue chains between products as one run | 9 | 1.2-1.5 | **5.4-6.5** | Bit for bit (Q7's chain fuser) | Removes pairs H and S would count |
| S: skinny products over many units (split K) | 11.1 | **1.1-4.5** | 0-1.2 | Performance, unless the order is kept | Qwen4's router with §10 |
| Head stored as loaded (BF16, not F32) | 10 | **~2.2** | — | Bit for bit | **In flight** (`fix/inkling-bf16-tables`) |
| Merges: issue independent chains together, concatenate same-A weights | 11.2 | **1.5-2.9** | 0.8-1.1 | Bit for bit (issue order); concatenation per the dtype note | The gates' `cat` runs with R3 |
| R3: `cat` as a list of views | 9 | 1.8-2.2 | 0.15-0.18 | Bit for bit | Above |
| A + B + H: run and pair overhead in firmware | 3 | 1.4-2.4 | 1.6-2.7 | Bit for bit | Shrinks as runs go (§9) |
| Qwen4's tails: deals that end together | 10 | 0.4 | **2.2** | Schedule only | — |
| R1: zero strides and tile-aligned views | 9 | 0.03 | 1.5-1.7 | Bit for bit | — |
| Big runs' rate to 400 GB/s | 10 | ~0.1 | 1.5 | — | — |
| Routed experts' larger read entries | 10 | 0.8-1.5 | — | Bit for bit | R2's row-tile record |
| Qwen4's router on more units | 10 | — | 1.1 | As S | S |

**The order this suggests:**
- **Inkling:**
  1. The head (in flight).
  2. Merges and issue order, and R3, together: ~3-4 ms, bit for bit, mostly model code and the capture.
  3. S on `attention_residual`'s one-unit scores (120 runs, 4.4 ms).
  4. A + B + H.
  5. M2.
  6. The experts' entries.
- **Qwen4:**
  1. M2 (the hyper-connection glue).
  2. Tails.
  3. A + B + H.
  4. R1.
  5. The rate to 400.
  6. S on the hyper-connection's `down` and the router.
  7. The shared gate's issue order.

## 12. A structural floor for decode: weights streamed, activations handed on (phase 2, 2026-12-19)

**The idea.** In decode, weights do not depend on activations. Only the activation rows (a few KB) form the
dependency chain. The structure:
- Every unit streams the weights of its next several ops into L1 continuously.
- The activation hops between units on credits.
- Its floor is max(bytes ÷ ~450 GB/s, the chain's hops × the handoff + the compute that must follow each hop).

All figures are host estimates from the profiles and plans above.

### 12.1 The two terms

**The chain today is the run count.**
- In the Qwen4 dump (`levels.py` over `barriers-1.tsv`), the longest chain of dependent runs equals the kept runs:
  258 levels for 258 runs. Every kept barrier is on the critical path under today's per-unit program order.
- Today's chain is therefore **~61 hops a Qwen4 layer and ~51 an Inkling visit**.
- After M2 and R3 (§9) it is ~26 a layer and ~38 a visit.
- The plan has no op-level dependency graph (`step_64.json` rows carry no inputs). The dump has only cross-unit
  edges, so an order-free chain cannot be computed from the data at hand.

**The irreducible chain, counted from the model code.** One hop is a reduction or an all-gather that crosses units.

| Inkling visit (gated) | Hops |
|---|--:|
| Block-residual mix: scores, then softmax and mix | 2 |
| Three message gates in parallel: rms, `down`, `forget\|gain` | 3 |
| Input norm | 1 |
| q\|k\|v\|r product | 1 |
| Clips | 1 |
| K/V write | 1 |
| Bias | 2 |
| Attention: QK, softmax, PV | 3 |
| `o` | 1 |
| Residual norm | 1 |
| MLP mix | 2 |
| MLP gate | 3 |
| MLP norm | 1 |
| Router and top-k | 2 |
| Experts: `gate\|up`, `down`, combine | 3 |
| The cards' exchange | 1 |
| **Total** | **~28** (~22 ungated) |

| Qwen4 layer | Hops |
|---|--:|
| Hyper read: norm, `down`, `up`, mean | 4 |
| Mixer: `in_proj`, conv/norm, delta rule (or attention's 3), `o` | ~5 |
| MLP hyper read | 4 |
| Router | 2 |
| Experts | 3 |
| Exchange | 1 |
| **Total** | **~19** |

**What a hop costs.**
- A credited handoff: **1.81 µs** (H8, `1793200301`, 64-byte page).
- A barrier on the same units: **2.66 µs**.
- An activation row is 4.6 KB (Inkling BF16 `[1, 2,304]`), written by NC into the consumer's L1: 2-3 µs a hop.
- §3's NC→B pair handoff inside a run (writer wait 1.0-2.4 µs) is the same order.

**Compute that must follow each hop.**
- A product cannot start its K loop before its activation lands, even with the weights in L1.
- A unit's slice costs ~90 cycles a tile (T8, dataflow-compiler.md) to 0.11-0.17 µs a BFP8 tile (§11, the push
  stamps), so 0.07-0.17 µs a tile.
- **Inkling:** ~132 MB a visit a card over 120 units ≈ 1,000 tiles a unit, so 70-170 µs a visit is on the chain.
- **Qwen4:** ~84 MB a layer a card, 46-112 µs a layer.

**The floors, ms a step.** The two terms overlap, so the floor is the larger.

| Model | Bytes a card | Bytes ÷ 450 GB/s | Chain: hops × 2-3 µs | Chain: K loops after arrival | Chain total | **Floor** |
|---|---|--:|--:|--:|--:|--:|
| Inkling, today's bytes | 8.27 GB (plan) | 18.4 | 48 visits × ~25 → 2.4-3.6 | 3.4-8.2 | 5.8-11.8 | **18.4** |
| Inkling, head as BF16 (in flight) | 7.33 GB | 16.3 | same | same | 5.8-11.8 | **16.3** |
| Inkling, the cards splitting the weights rather than each reading them (the step's quoted floor 8.84 ms at 512 GB/s ≈ 4.5 GB) | ~4.5 GB | 10.0 | 2.4-3.6 | 1.9-4.5 | 4.3-8.1 | **~10** |
| Qwen4, whole model, two cards (floor 6.61 ms at 512 ≈ 3.4 GB a card) | ~3.4 GB | 7.5 | 40 × 19 → 1.5-2.3 | 1.8-4.5 | 3.3-6.8 | **~7.5** |

- **On these numbers the structure is bytes-bound, not latency-bound,** even at 3 µs a hop and the slow K loop.
- **Open question this raises for Inkling.** Card 0 reads full-size `wq` (9.16 MB a visit) and 79 MB of experts a
  visit, more than the eight selected experts' 67.7 MB at BFP8. So the two cards appear to read the same weights.
  Splitting them is worth up to ~6 ms of floor. To check in the TP plan before a structural build.

### 12.2 What exists today: cross-run weight prefetch

**It exists, one pair deep.**
- B issues the next pair's first reader chunk ahead (`READ_AHEAD`, `ahead_bytes`).
- Busy units prefetch the next job's `B` (the "busy-unit prefetch", fixed and adopted 2026-10-21).
- Capacity is not the limit: the second ring and the trace arena gave nothing (`TT_PREFETCH_SECOND`, failed-approaches).

**How much of the weights it already covers:**
- **Inkling:** 556 of the covered window's 613 MB of products' `B` is read ahead (91%). Routed experts are not
  counted as `B`, and their ids come from the router, so they cannot be read ahead today.
- **Qwen4:** 95 of 800 MB (12%; the 558 MB head is not read ahead).

**What more prefetch would hide in small product runs:**

| Model | Small product runs a step | Time | Weights already read ahead | Weights read in their own spans | Upper bound on what more prefetch hides | T1 pushing (the K loop) inside them |
|---|--:|--:|--:|--:|--:|--:|
| Inkling | 1,046 | 28.5 ms | **1.30 GB (70%)** | 0.55 GB | **≤ 6.1 ms** | 11.7 ms |
| Qwen4 | 350 | 12.9 ms | 0.05 GB | 0.74 GB | **≤ 3.0 ms** | 6.3 ms |

- The bound counts each read at first-read latency (2 µs) plus bytes at 10 GB/s a unit, capped by the data phase.
- It is an upper bound: the first chunk is often read ahead already.
- **Prefetch is not what small products wait on.** Inkling's small products already have 70% of their weights in
  L1 and still take 28.5 ms. They wait on the K loop after the activation arrives, and on per-run and per-pair
  fixed costs (§11).

### 12.3 The gap

| Step | Inkling (two cards) | Qwen4 (two cards) |
|---|--:|--:|
| Today, host-timed | 56.7 ms | 57.5-58.7 ms |
| Every incremental lever in §3 and §9-§11 (~15-20 ms each, overlaps removed roughly) | **~37-42 ms** | **~38-43 ms** |
| Structural floor, today's bytes | 16-18 ms | ~7.5 ms |
| Structural floor, weights split across the cards | **~10 ms** | ~7.5 ms |

**Plainly: the incremental path stalls near ~40 ms.** The structural floor is ~8-10 ms per model (16-18 ms on
Inkling if both cards keep reading the same weights). The 4-5x between them is per-op fixed cost and the
activation chain serialised behind whole runs:
- ~2,450 runs × (7.5 µs overhead + ~5 µs a further pair);
- few-unit K loops.

It is not bandwidth.

**Earlier attempts and why they stopped. None tested this structure:**
- **H4 / X6, edge credits instead of barriers** (deleted 2026-11-28):
  - 1.7B +0.03-0.06 ms; 1.7B batch 32 +10%; Qwen3.5-4B decode +0.5%.
  - Credits replaced barriers but kept every op's pairs, launches and CB setup. Per-op fixed cost stayed, and a
    credit costs 0.7x a barrier.
- **Megakernels row** (dataflow-compiler.md, external research): "our traces already have no launch gaps, so
  their gains are mostly ours already (H4)". That verdict, and H4/H5/H10's "barriers, small ops and idle units do
  not bind", is **scoped to the 1.7B** (tile-sized entries, 64-96 units, few ops a layer; the review's own words).
  Inkling and Qwen4 run 2,450 runs a step where the 1.7B ran a few hundred. The retry condition holds.
- **H5, spatial pipelining** (F6.4): +0.17-0.23 ms at batch 1, because reads beside the slowest units slowed them.
  It moved ops to units, not weights ahead of activations.
- **K-chain handoff between two units** (`TT_STREAM_HANDOFF`): GDDR-bound.
- **Layer sub-traces and folded layers:** trace size, not structure.

### 12.4 The smallest experiment

**A chain of dependent M = 1 products as one persistent list a unit, against today's trace of the same chain.**

**Setup.** N = 8 products of 2,304 × 2,304 BFP8, each A the previous output: 45 MB, 0.1 ms at 450 GB/s. Then a
second form with a norm between each (one more reduction hop).

**The persistent form, per unit:**
- **B streams** every product's weight slice into an L1 ring, independent of activations.
- **The math waits** on an activation credit, runs its slice (N split: each unit owns columns), and NC multicasts
  its output columns to every unit.
- **A counter** (a barrier-shaped arrival count, 2.66 µs measured) gates the next product.
- **Predicted:** max(0.1 ms bytes, 8 × (2-3 µs hop + ~1 µs K loop at 10 tiles a unit)) ≈ 24-32 µs chain.
  Bytes-bound at ~100 µs.
- **Today's trace:** 8 runs × ~25-40 µs ≈ 0.2-0.3 ms.

**Gates:**
1. ttsim for correctness. Same bits as the trace, with each unit's sum order unchanged. A negative control:
   withhold one credit and the chain must stall, refused by name.
2. Card 0 for time, as an `all` job: hand-made lists are first-silicon entries under the lock rules.

**Kill:**
- The chain takes more than 1.3x the larger term.
- Or a hop costs more than 5 µs. Then 25 hops a visit would put Inkling's chain above its bytes.

**Next if it holds.** One Inkling ungated sliding visit's attention half (mix, norm, q|k|v|r, clips, `o`) in the
same form.

### 12.5 Status of the experiment (2026-12-19)

**Built:** gate `step370_persistent_chain`, branch `perrun/chain` (`25629f03`), `tt_kernels::persistent`
(`#[doc(hidden)]`). No firmware, `mover.rs` or kernel-code change.

**The "one launch" form:** each unit's 8 hops are one PAIR packet, one LAUNCH, 8 kernel batches of the existing
streaming scheduler.
- B gathers the hop's weight slice, waits on a release word (`WAIT_CREDIT`), and copies its own output row into the
  next packed activation row.
- The kernel is the decode product's (K whole in Dst, ascending).
- NC multicasts its row to the other units (`WRITE_L1_MCAST`, NoC #1, rectangles from the session's units) and
  credits the coordinator.
- The coordinator counts the arrivals and multicasts the release.

**Variants:**
- Weights loaded up front, the load timed apart from the chain.
- Weights streamed one hop ahead into a 2-slot L1 ring: this is the form a real layer needs, and the bytes term is
  measured on it. The existing records suffice.
- Pairs with credits (H4's form): reported, never deciding.
- A no-handoff probe for each one-launch form, so the per-hop kill is on the handoff alone.

**ttsim (6 of 6 pass):**
- x_8 equals today's traced products bit for bit at 8 units, at 33 units, and at the silicon shape (2,304², 72
  units, 8 hops).
- Withheld arrival: typed stalls on the coordinator (31 of 32) and on every B (3 of 4), then a clean cancel.
- Raw faults refused on the tile (RANGE, ALIGNMENT).
- ttsim cannot pack BF16 results, so it runs F32 activations. Silicon asserts BF16 bit equality.

**Not as planned:** each unit runs a whole column (K = 72 tiles), not ~10 tiles. This form's predicted chain is
~80-122 µs, against §12.4's 24-32. The gate prints both. ~10 tiles a unit needs K split plus a reduction hop.

**Silicon:** card 0, an `all` job (first-silicon hand-made lists). Results follow here.

### 12.6 First card measure (2026-12-19, card 0, runs `1797692193`, `1797692246`)

- **Control passed on silicon:** 31/32 at the coordinator, 3/4 at every B. The run was held, cancelled and
  recovered, and the next chain ran to today's bits.
- **Timing.** Every form's x_8 is bit for bit today's.

  | Form | µs a chain | µs a hop |
  |---|--:|--:|
  | Today's trace (8 runs, nothing pruned) | 171.1 | 21.4 |
  | One launch, weights up front | 1,701 | 213 |
  | One launch, weights streamed (2-slot ring) | 1,706 | 213 |
  | Pairs with credits (does not decide) | 1,724 | 215 |
  | Up front, no handoff (compute only) | **30.5** | **3.8** |
  | Streamed, no handoff (compute only) | **112.4** | 14.1 |

  The up-front load alone takes 180 µs (265 GB/s).
- **The bytes and compute terms hold:**
  - With weights streamed, the compute-only chain runs at the bytes term: 112 µs against 106, about 425 GB/s on
    72 units.
  - With weights in L1, a hop's 72-tile K loop takes 3.8 µs (~0.053 µs a tile, under §11's 0.11-0.17).
- **The handoff as built does not hold:** ~200 µs a hop.
  - Every unit multicasts its row slice to the whole grid: 72 path-reserved multicasts over overlapping
    rectangles a hop.
  - They appear to serialise at ~2.8 µs each. This is a hypothesis, not yet measured directly.
- **The kill line fires on this handoff, not yet on the structure.**
- **Next:** an all-gather through the coordinator. Each unit sends one unicast `WRITE_L1` of its slice plus a
  credit; the coordinator sends one multicast of the whole row with the release. Predicted ~4-6 µs a hop. The
  kill line is unchanged.

**Verdict on design 1, and the one retry (coordinator, 2026-12-19):**
- **The kill line fired on handoff design 1:** 72 concurrent grid multicasts, ~200 µs a hop.
- **The structure's terms held:** streamed compute 112 µs against the 106 µs bytes term, and 3.8 µs a hop with
  the weights in L1.
- **One retry, design 2, under the same kill line and decided by that run.** No third design unless design 2's
  own probes point at a specific new cause.
- **The card job also measures:**
  - one unit's grid multicast alone, then 8, 24 and 72 at once: is design 1's cost linear in concurrency, as
    the serialisation hypothesis says?
  - design 2's gather (72 unicasts converging on the coordinator, its incast) apart from its release multicast;
  - design 2b, a two-level gather (per-row gatherers, then the coordinator), in case the incast serialises too.
- **At model scale:** today's trace pays 21.4 µs a hop on this chain, and the structure's compute floor is
  3.8-14 µs a hop. **§12's decode floor stands only if the handoff gets to a few µs.** At ~25 hops a visit, every
  µs of handoff adds ~1.2 ms to an Inkling step.

### 12.7 The retry: gather to root (2026-12-19, card 0, runs `1797704693`, `1797704771`, `1797704822`)

Controls pass for designs 1, 2 and 2b: held, cancelled and recovered on silicon. Every form's bits equal today's.

| Form | µs a chain | Handoff µs a hop (chain − compute) ÷ 8 | Of it: gather | Of it: row multicast and release | Kill line |
|---|--:|--:|--:|--:|---|
| Today's trace (8 runs) | 171.0 | — | — | — | — |
| Compute only, up front / streamed | 30.0 / 112.0 | — | — | — | — |
| Design 1, up front / streamed (reference) | 1,687 / 1,799 | 207 / 211 | — | — | KILL |
| **Design 2, up front** | **85.9** | **6.99** | 4.73 | 2.26 | chain holds (≤ 138); **handoff > 5: KILL** |
| **Design 2, streamed** | **124.9** | 1.62 | 2.48 | −0.86 | **holds both** |
| Design 2b, up front | 91.2 | 7.65 | 5.79 | 1.86 | chain holds; handoff KILL |
| Design 2b, streamed | 127.7 | 1.96 | 1.72 | 0.25 | holds both |

**The serialisation hypothesis is confirmed.**

| Senders multicasting at once | µs a round | Against one sender |
|--:|--:|--:|
| 1 | 2.96 | x1.0 |
| 8 | 14.8 | x5.0 |
| 24 | 51.6 | x17.4 |
| 72 | 233.4 | x78.7 |

It is linear at ~3 µs a sender. Design 1 is in failed-approaches.

**What it means:**

- **The handoff's latency is ~7 µs a hop** (design 2, weights up front, where nothing hides it).
  - The gather's incast takes 4.7 µs: 72 unicasts and credits into one tile.
  - The whole-row multicast and its release take 2.3 µs.
  - The two-level gather (2b) does not help: 5.8 µs of gather. The extra level costs more than the incast it
    splits.
  - Against §12.4's 5 µs line this fires. §12's floor assumed 2-3 µs a hop.
- **With weights streamed, the form a real layer needs, the chain is bytes-bound and both terms hold.**
  - 124.9 µs against the 106 µs bytes term and the 112 µs compute-only stream (382 GB/s of weights on 72 units).
  - The handoff left past the stream is 1.6 µs a hop.
  - That is 1.37x faster than today's trace of the same 8 products. Today's trace already reads ahead, and this
    toy has only 8 runs.
- **At model scale.** The chain term with a 7 µs hop is ~25 hops × (7 + 2-4 µs K loop) ≈ 225-275 µs a visit,
  10.8-13.2 ms a step on Inkling (48 visits). The bytes term is 16.3 ms a card (7.33 GB at 450 GB/s), or ~10 ms
  if the cards split the weights.
  - The structure's floor is therefore **~11-16 ms on Inkling and ~8-10 ms on Qwen4**: still 3.5-5x below
    today's ~57 ms, and below the incremental path's ~40.
  - With split weights, Inkling is chain-bound at ~11-13 ms until a hop gets to a few µs.
- **Verdict under the agreed rule:**
  - The streamed variants (2 and 2b) hold both kill criteria.
  - The up-front variants hold the chain line and fail the 5 µs handoff line (7.0 / 7.65 µs).
  - The structure is not killed. Its handoff is measured at ~7 µs, not 2-3.
  - No third handoff design: design 2's probes name the incast (4.7 µs) as the cost, and 2b already tried the
    obvious split.

**Paused (2026-12-19, owner direction: Inkling on hold, prefill first).** Record: PRs #103 (docs) and #104 (draft,
the experiment). The floor stands at **~11-16 ms on Inkling and ~8-10 ms on Qwen4**.

**Next step when resumed:**
- Build the ungated Inkling attention half (mix, norm, q|k|v|r, clips, `o`) as a persistent chain. It needs:
  - hops other than products (norms, attention);
  - per-hop layouts;
  - K split across units.
- Bring the handoff's incast from 4.7 µs to a few µs a hop. Design 2's gather into one tile sets today's ~7 µs.
