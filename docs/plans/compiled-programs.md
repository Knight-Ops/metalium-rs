# Plan: Direct L2/L3 compiled programs and verified megakernel synthesis

**Goal.** Compile specialized, near-roofline programs directly to Blackhole L2/L3 primitives—starting with a practical
proof of concept over today's safe mover/role firmware, then integrating specialized compiled fast paths cleanly into
the stack, and finally (only if justified by measured ceilings) supporting verified single-dispatch megakernels—while
keeping Burn + `TileOp` as the shippable general backend, ground-truth oracle, and fallback.

Context: [architecture.md](../guide/architecture.md), [dataflow-compiler.md](../learnings/dataflow-compiler.md),
[tt-metal-comparison.md](../learnings/tt-metal-comparison.md),
[performance-scoreboard.md](../learnings/performance-scoreboard.md), [glimmer-read-overlap.md](glimmer-read-overlap.md),
[prefill.md](prefill.md), [failed-approaches.md](../learnings/failed-approaches.md), and
[silicon-operating-notes.md](../learnings/silicon-operating-notes.md).

### What we adopt vs. reject

From Tenstorrent's "intercepting future, more intelligent models" paradigm (small model-specific micro-compilers built
directly against low-level hardware control rather than waiting for a universal heuristic planner):

- **Adopted.** Removing unnecessary abstraction ceilings on hot workloads; compact, specialized micro-compilers (on the
  order of ~1k–2k lines) targeting exact model shapes, L1 allocations, DRAM endpoints, and NoC routing; heterogeneous
  core teams (dedicated reader/sender hubs beside compute teams); and automated agent-driven synthesize -> verify ->
  profile loops.
- **Rejected.** Unmerged "shelved worlds" that fork the driver or firmware per model; abandoning `ttsim`, typed hardware
  hazards, or exact/bounded numerical oracles in favor of eval-only validation; and treating NoC hangs as acceptable
  SLA blips (unsafe on 1–2 card p150 workstations, where a bad NoC access can lock up a card or reboot the host).

### Binding contracts preserved

- [ADR 0001](../adr/0001-llm-support-is-generic-across-architectures-not-model-specific.md): core LLM machinery in
  `tt-kernels` and `burn-tt` stays generic, with no model names, shapes, or formats in shared passes.
- [ADR 0003](../adr/0003-a-tile-level-dataflow-compiler-below-burn.md): the native-Rust tile-level dataflow compiler
  remains the general lowering stack below Burn.
- [ADR 0005](../adr/0005-every-op-has-a-numeric-contract-schedules-choose-only-among-bit-equivalent-options.md),
  [ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md), and
  [ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md): reference stays bit-exact,
  performance stays deterministic and held to derived error bounds and base-model agreement thresholds.
- Zero host arithmetic fallback in `burn-tt`, `ttsim` before silicon, and `cargo xtask check-no-sim-in-ship` /
  `check-no-flex-in-backend` clean at every phase.

---

## Where it stands

Measured gaps from the [scoreboard](../learnings/performance-scoreboard.md) and
[glimmer-read-overlap.md](glimmer-read-overlap.md):

| Workload | Ours | Gap / Ceiling | What binds |
|---|---|---|---|
| GEMM `[2048,8192] @ [8192,2048]` (BF16 HiFi4 / BF16 HiFi2 / BF16 × BFP8 LoFi) | 69 / 72 / 101 TFLOPS; compiled 115 / 179 / 242 | level to 1.15x behind tt-metal (117 / 204 / 270) | the gap between kernels; the result (section 1.3) |
| GEMM `[2048,2048] @ [2048,16384]` (BF16 HiFi2 / BF16 × BFP8 LoFi) | 72 / 106 TFLOPS; compiled 144 / 202 | ahead of tt-metal (122 / 183) when compiled | the senders' cycle |
| Muse Glimmer 1.5 decode round (4 users, 8 drafted, 2 cards, *P*) | 68.0 ms (`1798462886`) | 46% of 31.4 ms memory floor (2.2x ratio) | weight reads and compute run largely serially across ops |
| SmolLM2-1.7B batch-1 decode (*P*, 1 card) | 7.54–7.58 ms | 2.7 ms in 152 small ops + 1.67 ms in barriers (of 7.66 ms profiled) | op dispatch boundaries and cross-op barriers |

Three concrete architectural ceilings produce these gaps today:

1. **Burn op-by-op entry (`burn-tt` / `burn-fusion`).** Pattern matching splits at reshapes and unmatched ops; cross-op
   schedules cannot span attention, norms, and matmuls.
2. **Uniform-op submission (`Session::submit_jobs_on`, `linked_groups`).** `crates/tt-kernels/src/session/linking.rs`
   expects uniform chunk counts across linked units and op-level barriers between ops.
3. **Fixed resident interpreter (`dm_b`, `dm_nc`, `role_t0..t2`).** B pays ~194–385 cycles per mover record, `SKIP_IF`
   cannot skip `PAIR_CALL` or `TILIZE`, T0/T2 do not run `.ttinsn`, and there is no on-chip cross-layer control flow or
   dynamic work-stealing.

---

## Phase 1: Practical proof of concept (direct L2/L3 escape hatch, zero firmware changes)

**Goal.** Prove with silicon numbers that a small, agent-synthesized Rust micro-compiler emitting checked L2/L3
artifacts directly into `Session` beats the generic path while preserving 100% of existing safety guarantees.

### 1.1 Direct L2/L3 submission API: built

`tt_kernels::compiled::CompiledProgram` and `Session::submit_compiled` ([matmul.md](../guide/matmul.md#compiled-programs)). Before any tile is touched, a program's L1 plans, mover lists, role programs,
tiles and multicast trees are checked, and its credits are run to the end on the host over the lists themselves: a program declares no channel graph beside them, so the two
cannot disagree. Units with different jobs, some of them without a kernel, queue as one op. `step510`'s forged programs are its negative controls.

Left for Phase 2: declared padding of a result, and a contract tag in `burn-tt`.

### 1.2 Tight verification and profiling harness for synthesis

Every compiled-program candidate runs through one standard 4-stage loop:

1. **Host static checks** (milliseconds): those of 1.1.
2. **`ttsim` equivalence gate** (seconds): compare against the generic `Session` / Burn oracle, plus planted negative
   controls (dropped credit, swapped strip, wrong stride).
3. **Silicon equivalence + A/B/B/A timing:** `cargo xtask bench --release` (median after warmup) plus
   `cargo xtask profile` decomposition (hardware floor vs. local waste vs. structural tax).
4. **Model-level agreement** (when replacing a model subgraph): teacher-forced top-1, top-5, and logit PCC under
   [ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md).

### 1.3 Practical Test A — Specialized prefill GEMM micro-compiler

`compiled::Gemm` cuts a product over units that compute and units that only read and multicast. On `[2048,8192] @ [8192,2048]` it reaches 126 TFLOPS in BF16 HiFi2 and 181 in BF16 × BFP8 LoFi, 1.75-1.8x the
session's product, and misses both lines, 150 and 220
([log](../learnings/performance-log.md#dense-products-compiled-whole-fed-by-units-of-their-own-2027-01-01-card-1)).

- **What binds.** A unit's whole strip of `A` has to arrive before its first subblock is done, and a sender takes 5.6 us a chunk where the bytes take 2.1. Neither is the kernel (202 and 340 in L1) or GDDR.
- **`K` outermost meets both.** `compiled::Rotated` ([matmul.md](../guide/matmul.md#a-product-that-goes-round-the-grid)) keeps every unit's sums in L1 and reads nothing in front of the product: 179 TFLOPS in
  BF16 HiFi2 and 242 in BF16 × BFP8 LoFi ([log](../learnings/performance-log.md#a-dense-product-whose-operands-go-round-the-grid-2027-01-02-card-1)).
- **Target:** 90% of what binds first, the Matrix Unit on all 120 units or GDDR at 512 GB/s. With full blocks, a BF16 `A` and a BF16 result it is at 45% of the Matrix Unit at LoFi, 73% at HiFi2 and 84% at HiFi4.
- [ ] **`A` in BFP8** halves `A`'s bytes and lets 20 chunks fit where 40 did: 57% at LoFi, 76% at HiFi2, 86% at HiFi4 ([log](../learnings/performance-log.md#a-rotated-products-result-rounded-by-the-packer-and-what-its-kernels-take-alone-2027-01-02-card-1)). Needed first: what it does to a model's answers, and who packs such an `A`.
- [ ] **Programs and command lists**, and what a chunk costs inside the kernels: with nothing read, sent or written LoFi still takes 173 us of its 224, for 127 of pairs ([log](../learnings/performance-log.md#a-rotated-products-result-rounded-by-the-packer-and-what-its-kernels-take-alone-2027-01-02-card-1)).
- [ ] **The traffic**, the result among it: 50 us of the 224, of which the waits are 6 at most.
- [ ] **Inference traces do not use it.** Training captures do (`Rotated::pays`). In a prompt it is worth 2% on SmolLM2-1.7B and under 1% on Qwen4's
  first four layers ([log](../learnings/performance-log.md#wide-rotated-products-and-what-rotated-products-give-a-prompt-2027-01-02-card-1)): their time goes to attention's reads and to the experts.

### 1.4 Practical Test B — Multi-op decoder subgraph (Muse Glimmer or SmolLM2-1.7B)

- **Target:** A multi-op boundary that `burn-fusion` + `TileOp` cannot cross today:
  - Primary: **Muse Glimmer 1.5's single decoder layer** (overlapping `o` / `gate|up` / `down` weight streams across
    attention and norms with explicit L1 residency and zero intermediate GDDR round-trips; coordinates with
    [glimmer-read-overlap.md](glimmer-read-overlap.md)).
  - Optional 1-card warm-up: **SmolLM2-1.7B's non-matmul glue + barrier chain**.
- **Wiring:** Integrate through `burn-tt`'s `ops::card_op::card_op_or` (`crates/burn-tt/src/ops/card_op.rs`) so
  non-matching shapes or contracts fall back cleanly to the generic Burn composition, and the generic path acts as the
  live oracle.
- **Success / kill line:** **>= 15% speedup** on the targeted 4-layer benchmark and **>= 5% end-to-end** on the whole
  model, preserving recorded teacher-forced top-1/top-5/PCC and greedy/sampled tokens-per-round (Glimmer: 3.78 greedy /
  3.36 sampled).

---

## Phase 2: Full adoption of the good ideas (production compiled fast-path layer)

Enter Phase 2 once Phase 1 clears its kill lines. Turn the escape hatch into a permanent, clean architectural layer that
scales to future, more intelligent coding models without violating ADR 0001 or ADR 0003.

### 2.1 Architectural contract and crate boundary

- Author NEW `docs/adr/0013-verified-compiled-programs-as-fast-paths.md` codifying the two-tier model:
  - `tt-kernels` and `burn-tt` stay 100% generic (no model names or shapes in core passes, honoring ADR 0001/0003).
  - Model- or shape-specialized micro-compilers live in isolated modules (inside `tt-models` or an opt-in NEW
    `crates/tt-compiled/Cargo.toml` crate classified in `xtask/src/ship.rs`, with `[lints] workspace = true`, ceilings
    in `xtask/quality-ratchet.toml`, and — if feature-gated — a line in `xtask/src/features.rs`) and register builders
    in a generic `CompiledCatalog` keyed by subgraph signature, tensor shapes, edge formats, grid geometry, and
    `burn_tt::Numerics` contract.
  - **Mandatory oracle rule:** Every registered compiled fast path must have an automated equivalence test against the
    generic Burn / `TileOp` implementation; no compiled path may exist without a live generic fallback and oracle.

### 2.2 L2 graph subgraph matching and replacement

- Promote `crates/tt-kernels/src/graph.rs` from passive description and checking to an active L2 rewrite pass during
  trace capture (`crates/tt-kernels/src/session/plan.rs`):
  - Match canonical subgraphs (dense prefill GEMM, MoE route + experts + combine, full decoder block, attention +
    head-prep) against `CompiledCatalog`.
  - Verify tensor declarations (`Declared`), live GDDR extents (`LiveExtents` in
    `crates/tt-kernels/src/residency/verify.rs`), and residency compatibility.
  - Splice the single `CompiledProgram` node into the capture so `barriers` and `residency` stay globally sound.

### 2.3 Automated agent synthesis and verification workflow (`cargo xtask synth`)

Build NEW `xtask/src/synth.rs` as the reusable "intercepting the edge" harness so any coding agent can optimize a
subgraph end-to-end without manual kernel review bottlenecks:

- **Export:** Dump a captured L2 subgraph's exact shapes, formats, numeric contract, theoretical hardware floor (GDDR,
  Matrix Unit, Ethernet), and golden reference tensors.
- **Verify (tiered automated gate):**
  1. Static safety: `l1::check`, `channel::Graph::check`, `dm::check_pair`, `ttinsn::validate`, grid/multicast rules,
     `cargo xtask check-no-sim-in-ship`, and `cargo xtask check-no-flex-in-backend`.
  2. `ttsim` equivalence plus planted negative controls.
  3. Silicon equivalence on edge cases (signed zeros, subnormals, NaNs, infinities, extremes, ragged padding) plus
     held-out prompt/length model agreement (anti-eval-overfitting).
  4. Silicon A/B/B/A median benchmark (**>= 1% end-to-end gain** to keep, matching the roadmap rule) plus
     `cargo xtask profile` report plus a multi-thousand-replay soak test to catch rare stalls or di/dt non-determinism.

### 2.4 Parameterized artifact caching and upstream promotion

- Serialize validated `CompiledProgram` templates (parameterized by tensor base addresses and ARC-discovered live tile
  coordinates) in `crates/tt-kernels/src/plan_store.rs` and `crates/tt-kernels/src/trace_snapshot.rs` so startup pays
  near-zero compilation cost and schedules cleanly onto any valid harvested 120-tile card.
- Compact shared per-unit command and program streams to shrink trace footprints (closing the roadmap's 1.5 GB vs.
  56–70 MB gap).
- **Promotion rule:** Whenever a specialized micro-compiler discovers a general dataflow win (e.g., dedicated-hub
  multicast, multi-chunk prefetch rings, zero-copy L1 handoffs), upstream the pattern into `tile_op` passes so every
  model benefits automatically.

---

## Phase 3: The "perfect implementation" (verified single-dispatch megakernels)

**Strict gated entry criterion.** Do **not** start Phase 3 until Phase 1/2 profiles prove that **>= 15% of the
remaining gap to the hardware roofline** is trapped inside the resident interpreter itself: B's record-expansion
overhead, cross-op barriers/trace boundaries, T0/T2 push rate, or lack of on-chip data-dependent control flow (such as
dynamic MoE expert routing/skipping or on-chip speculative draft/verify).

### 3.1 Remove the T0/T2 push ceiling

- Extend `crates/tt-isa/src/ttinsn.rs`, `crates/tt-firmware/src/corpus.rs` (where `Thread::INDEX != 1` is enforced;
  `crates/tt-firmware/src/fused.rs` is already thread-agnostic), and the host-side checks in
  `crates/tt-kernels/src/code.rs` and `crates/tt-kernels/src/session/programs.rs` so validated `.ttinsn` code runs on
  all three Tensix roles (not T1 only).
- Preserve `validate` + `execute` round-trip verification, mutation tests, and per-run instruction-cache invalidation.
- Update `AGENTS.md` and `docs/guide/kernel-fusion.md` only once gated on both `ttsim` and silicon.

### 3.2 Verified control-flow target for B and NC

Remove the flat-list ceiling on B and NC without permitting unchecked arbitrary firmware:

- Define a closed, statically verifiable control-flow IR / verified RV32IM subset in NEW
  `crates/tt-isa/src/megakernel.rs` and wire its runner under `crates/tt-firmware/src/mover/`, generalizing
  `tt_isa::ttinsn::validate`.
- Support counted loops, stride/index arithmetic over declared tensor descriptors, conditional dispatch on L1 masks
  (skipping empty MoE expert pages including `PAIR_CALL` and `TILIZE`), direct cross-core credit waits/signals, and
  pipelined role launches—all inside one dispatch.
- **Hard safety invariants enforced at host validation time (and re-verified by `ttsim` before silicon):**
  - Every NoC coordinate is proven inside the ARC-discovered live grid; every multicast rectangle is non-overlapping
    and live-grid-only.
  - Every L1 read/write address is statically bounded inside the unit's declared `TRACE_ARENA` window; mailboxes and
    firmware regions are unreachable.
  - Every GDDR transfer obeys `DramChannel::owns` (one NoC per endpoint) and in-flight limits.
  - Every loop is statically bounded or guarded by a watchdog deadline in diagnostic/`ttsim` runs; zero compressed, FP,
    `fence.i`, `ebreak`, or `ecall` instructions (matching the existing build-time instruction gate).
  - Image sizes checked via `cargo xtask fw-size`, and firmware linted with and without `--features profile`.

### 3.3 Single-dispatch persistent layer and whole-model megakernels

- Launch an entire decoder layer—or an entire multi-layer decode step / speculative round—as one `CALL` / single
  dispatch across heterogeneous persistent core teams (DRAM bank/row readers, attention/KV teams, MoE expert teams,
  reduction hubs) synchronized purely by lock-free L1 credit rings.
- Zero global barriers between ops inside the megakernel; zero host round-trips per step; weights for the next op/layer
  streamed continuously under the current op's compute.
- Extend `channel::Kind` (`crates/tt-kernels/src/channel.rs`) with `Ethernet` (over `eth_e1`) so 2-card pipeline and
  tensor-parallel models overlap inter-card exchanges inside the same single-dispatch megakernel.

### 3.4 "World-as-a-module" evolution loop

- Instead of Tenstorrent's unmerged "shelved worlds," each specialized model megakernel is a versioned, isolated
  generator module behind the stable `CompiledProgram` / megakernel verifier ABI.
- As stronger coding models arrive, re-running `cargo xtask synth` regenerates a better micro-compiler against the same
  spec, generic Burn oracle, and roofline scorecard. If the new generator passes all static, `ttsim`, silicon accuracy,
  and soak gates and beats the incumbent by **>= 1% end-to-end**, it swaps in cleanly with zero changes to
  `tt-device`, `tt-kmd`, `tt-firmware`, or `burn-tt`.
- Hardware resilience: keep `TT_STALL_DUMP=1`, `ttsim` watchdog gates, and session tile-reset recovery
  (`crates/tt-kernels/src/session/recovery.rs`) mandatory so experimental synthesized megakernels fail loudly and
  recover cleanly on a 1–2 card workstation.

---

## Verification matrix

| Phase | Required checks |
|---|---|
| Every phase | `cargo fmt --all --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo clippy --workspace --all-targets --features tt-tests/silicon -- -D warnings`; `cargo xtask sim`; `cargo test --doc --workspace`; `cargo xtask check-features`; `cargo xtask check-no-sim-in-ship`; `cargo xtask check-no-flex-in-backend`; `cargo xtask check-quality` |
| Phase 1 | `cargo xtask silicon --release --device 0 --filter step510_compiled_gemm`; `cargo xtask bench --release --profile` (A/B/B/A against baseline); Glimmer 4-layer + whole-model transcript/agreement gate |
| Phase 2 | `cargo xtask conformance --release` (if `burn-tt` routing touched); `cargo xtask silicon --release --device 0 --filter step12_mnist`; `cargo xtask synth` end-to-end dry run + multi-thousand-replay soak |
| Phase 3 | Firmware clippy (`--target riscv32im-unknown-none-elf --bins --lib -- -D warnings`, with and without `--features profile`); `cargo xtask fw-size`; `cargo test -p tt-tests --test step172_encoded_reads --test step173_mover_differential`; `ttinsn` / `megakernel` mutation tests; silicon isolated gates before whole-model runs |

---

## Done when

### Phase 1
- [ ] `CompiledProgram` and `Session::submit_compiled` landed with full static checks, ARC grid/multicast legality,
      trace capture, `OpDesc`, and profile integration.
- [ ] Heterogeneous linked-team queuing works without host deadlock (covered by a `ttsim` gate + negative control).
- [ ] (its bound clears both lines) Practical Test A clears its kill line on silicon (>= 150 TFLOPS BF16 HiFi2 / >= 220 TFLOPS BF16 × BFP8 LoFi on
      `[2048,8192] @ [8192,2048]`) or records its binding profile in [performance-log.md](../learnings/performance-log.md)
      and [failed-approaches.md](../learnings/failed-approaches.md).
- [ ] Practical Test B clears its kill line (>= 15% on 4-layer, >= 5% whole-model, agreement preserved) or records its
      bound and outcome.

### Phase 2
- [ ] `docs/adr/0013-verified-compiled-programs-as-fast-paths.md` (new) accepted and `CompiledCatalog` active in
      `graph.rs` / `session/plan.rs` with mandatory generic-oracle tests.
- [ ] `cargo xtask synth` automates export -> static checks -> `ttsim` -> silicon edge/agreement -> A/B/B/A bench +
      profile -> soak.
- [ ] Parameterized templates cached in `plan_store.rs` / `trace_snapshot.rs`, and proven general patterns promoted into
      `tile_op`.

### Phase 3 (only if gated by Phase 1/2 profiles)
- [ ] Measured proof recorded that >= 15% of the remaining roofline gap sits in the resident interpreter.
- [ ] Validated `.ttinsn` extended to T0 and T2 with `ttsim` and silicon gates.
- [ ] Verified B/NC control-flow target landed with all safety invariants statically enforced and mutation-tested.
- [ ] At least one single-dispatch persistent megakernel (with `Ethernet` channel support for 2-card models where
      applicable) clears all oracle, soak, and >= 1% end-to-end gain gates.

When finished, move lasting architecture and usage documentation into the guides and crate READMEs, and delete this
plan file.
