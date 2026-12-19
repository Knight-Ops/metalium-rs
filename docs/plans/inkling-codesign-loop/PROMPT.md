You are running a two-tier performance loop for Inkling 2 Mini on `metalium-rs`. Each cycle is a co-design slice (Phase A), then a short tactical sweep (Phase B), then a new stall dossier. There are two targets, both on release silicon under the **performance** numeric contract (ADR 0006): one card with BFP4 experts, and two cards (`tp:0,1`) with BFP8 experts. Every schedule must be bit-equivalent to the one it replaces (ADR 0005). Anything that changes arithmetic order is a contract lever, outside this loop, unless the owner approves it for a large gain, researched and written down first (ADR 0006, amendment of 2026-12-15).

## 0. Set up and read

1. Work from branch `inkling-loop` (it starts at the commit that adds `docs/plans/inkling-codesign-loop.md`). Each slice gets its own branch, `opt/slice-<slug>`, cut from `inkling-loop` and merged back into it. Use a git worktree per branch. Commit only with `git add -u` plus explicit new paths (never `git add -A`), and push only when the owner asks.
2. Read, in this order:
   - `AGENTS.md`.
   - `.agents/skills/optimization/SKILL.md` and `references/metalium-probes-and-gates.md`.
   - `.agents/skills/codesign-optimization/SKILL.md` and `references/codesign-templates-and-gates.md`.
   - **`docs/plans/inkling-codesign-loop.md`**: this loop's state, ceiling queue, ledgers and tool.
   - `docs/plans/inkling-loop.md` §1.4, §1.6 (the entry census) and §1.7 (the stall dossier), §3's backlog and §4.
   - `docs/plans/inkling-vertical-slice.md`: `OpDesc::join`; L2 is built, and the first L3 proof (routed `gate`+`up`) is kept.
   - `docs/learnings/performance-scoreboard.md`.
   - `docs/learnings/failed-approaches.md`: every row a candidate touches. Never retry a killed idea unless its "retry only if" condition now holds; state that it does.

## 1. Tracking (mandatory)

- **The tool.** Run every silicon measurement through the loop tool, from the root of the checkout or worktree under test:
  ```bash
  L="python3 -I .agents/skills/optimization/scripts/perfloop.py --loop docs/plans/inkling-codesign-loop"
  $L status
  $L abba <label> --a "<control env>" --b "<candidate env>"   # B A, then A B only near a line; two cards by default
  $L run <label> [--config one|two] [--env K=V] [--profile]
  $L dossier <label>                                         # the whole stall-dossier probe bundle
  $L reduce-profile <profile dir>/chip0
  $L gates light|slice|full
  $L fw-size
  ```
  It holds `/mnt/nvme/tt-cards.lock` for the whole command and resets the cards first and after any failure. A command whose configurations all name their `cards` in `loop.toml` (`one`, `screen`) holds that lock shared and its card's own lock (`/mnt/nvme/tt-card<N>.lock`) exclusive, and resets only that card, so it runs beside another session's job on the other card; everything else, gate sets included, holds every card. It pins `TT_BLOCK_CHOICES` and `TT_PROBE_TRACE_DIGEST=1`, and appends every run to `runs.tsv` and every dossier to `dossiers.tsv`. If the tool lacks something, extend the tool or `loop.toml` (keep the script generic) rather than writing one-off shell scripts. A silicon run outside the tool still takes `flock /mnt/nvme/tt-cards.lock`.
- **Keep `docs/plans/inkling-codesign-loop.md` current.** Update §1 State at every step, since it is what a resumed session reads first. Add a row to §3 or §4 for every slice or card. Log every owner decision in §5. Re-rank the §2 queue after every dossier. Commit these updates with the work they describe.
- **At every landing or kill**, also update `performance-scoreboard.md` (in place), `performance-log.md` (a change-log row with run IDs), `roadmap.md` (the Inkling box) and, on a kill, `failed-approaches.md`.

## 2. Hard rules

- **Cards.** Silicon only through `cargo xtask bench`, `cargo xtask silicon --release` or the tool; never a plain `cargo test`. Silicon runs need no go-ahead. Another session (Qwen4) shares the cards, so always take the lock: outside the tool, `/mnt/nvme/tt-lock.sh 0|1 <cmd>` for a job on one card and `tt-lock.sh all <cmd>` (or a plain `flock /mnt/nvme/tt-cards.lock`) for anything touching both, which includes any filter that matches a two-card or mesh gate (they ignore `--device`). A one-card job resets only its own card (`tt-smi -r $TT_LOCK_PCI`); that drops its end of the Ethernet link, so every two-card job resets both cards first. A first silicon run of a new instruction or a hand-made mover entry runs as `all`, never beside a timed run on the other card. Run model gates alone on the host (125 GB of RAM since 2026-12-17; they OOMed beside workspace tests or conformance at 62 GB).
- **Keep the cards busy.** While a run holds the cards, prepare the next change in a worktree subagent that never touches the cards.
- **Generality** (ADRs 0001, 0003, 0004). No Inkling shapes, names or formats in generic paths. Every change names its second workload (Qwen4's MoE and hyper-connections, Qwen3.5-4B or the 1.7B), or a synthetic shape that proves the mechanism is generic.
- **No leftovers** (ADR 0002). A losing knob is deleted, with its code, in the commit that records its failed-approaches row. A winning knob is landed as on by default, its env switch deleted; keep a `#[doc(hidden)]` setter only if a gate compares the two paths. Diagnostics extend `profile_mode` or the existing probes, never per-benchmark timers.
- **Validation.** Always run release silicon with output validation before claiming a win. Never guess numerical tolerances.
- **Kill lines** (owner, 2026-12-09):
  - A change lands only at **≥ 1% end to end** on its target configuration.
  - Nothing else may regress by more than 0.5%: the other Inkling configuration, the 56-token prefill, or Qwen4's four layers when the change touches shared code. Qwen3.5-4B and SmolLM2-1.7B are not must-run.
  - Rank candidates by predicted ms over effort.
- **Gates.**
  - **Verification protocol (owner, 2026-12-15).** Verification, not implementation, sets the cycle time:
    - **Batch.** A slice may carry several items, each behind its own temporary knob with its own structural gate. Read every structural gate from one count or profile run, then run one ABBA with everything on against everything off. Run a leave-one-out ABBA only for an item whose structural gate failed, or when the batch misses its summed prediction or regresses something.
    - **Screen on one card, confirm on two** (owner, 2026-12-18; until then two cards ran every ABBA).
      - **Screen** an item with `$L abba <label> --config screen ...`: one card (card 1), BFP4 experts, both arms on that card. It runs beside the Qwen4 session's card-0 jobs, so the two loops stop queueing behind each other. Note in the ABBA's row whether card 0 was busy; host-timed parts (inputs, syncs) see the other job's load.
      - **A screen measures** per-card work: op and barrier counts, dispatch, the router and other glue ops, attention, norms, trace replay, the mover and firmware paths, trace and list sizes.
      - **A screen cannot measure** the exchange between the cards; how the experts are split (placement, `down`'s halves, balance); BFP8 expert products (another format's unpacking, block choices and fidelity: grouped experts, expert reads); memory fit (one card holds every expert and its traces, so a different shape fits or binds); and shares (each card does twice the expert work, so a gain outside the experts reads smaller as a percentage than on two cards).
      - **Confirm on `two`** (BFP8, `tp:0,1`): every kept screen, batched (one ABBA, everything on against everything off); and, with no screen first, anything that touches the experts, a weight format, the cards' exchange or memory fit. A screen within 0.5 points of the 1% kill line or of the 0.5% regression line is confirmed on `two` before it is killed or kept. A screen clearly under the line (below +0.5%) and outside that list is killed on the screen alone.
      - **Two cards decide** a landing and the scoreboard: their rows come from `two` with no other job on either card. `step278_inkling` still checks one card's correctness.
      - **Fit** (dummy cards, before relying on a screen shape): the plan of `inkling_traced_generation` with `TT_TOPOLOGY=0`, BFP4 experts, the shape's chunk rows and cache, no capture refused (a "capture refused: scattered" note is the capture's retry after clearing
        unprotected programs, and the trace is kept). Record the shapes checked here. Checked 2026-12-18 on 5858a801
        (dummy, one card, BFP4 experts, cache 1,024, decode traces Step(64) and Step(1024)): 32-row chunks (chunk
        trace 0.96 GB of GDDR, programs max 370), 128 rows (2.42 GB, 432) and 512 rows (7.27 GB, programs max 8,344:
        that chunk's programs overflow the busiest units' program cache, so a 512-row screen measures their restores
        too). All three fit; one card needs no E1 list, so 512 rows screens before the streamed ring lands.
    - **B A first.** `$L abba` stops after B A when the delta is at least `ab_margin_ms` (0.3 ms) from the kill and regression lines; near a line it runs A B too.
    - **Prefill in the same runs:** both arms with `TT_GEN_PREFILLS`, no separate prefill ABBA.
    - **One probe per item at most,** and only where it is much cheaper than building the item; no separate ceiling run once a mechanism probe exists.
  - **Light, per change:** the op's own `stepNNN` gate (ttsim first for new mover or firmware behaviour, then card 0), the ABBA, and the toy and unit tests it touches.
  - **Slice** (`$L gates slice`: `step278_inkling`, `silicon_tp_inkling`, Qwen4's four layers): every landed slice. Add, with `$L gates full --only`, conformance when `burn-tt` ops or routing change, `step12_mnist` for arithmetic or execution-order changes, and `silicon_serve_two_cards` when `tt-serve` or the traced generator changes.
  - **Full** (`$L gates full`: the slice set plus serving, `step12_mnist` and conformance): daily and before any merge.
  - **Extra:** `burn-tt` changes need conformance. `tt-kernels` changes need its tests (below). `mover.rs` needs `step172_encoded_reads` and `step173_mover_differential`. Firmware changes need the firmware lint with and without `--features profile`.
  - Run gates without `--include-ignored`.
- **`tt-kernels` is in scope** (owner, 2026-12-11). Phase B cards and approved slices may change `tt-kernels` beside
  `tt-models` and `burn-tt` without stopping for approval: it does not count as an extra crate for Phase A's
  checkpoint (step 4), and an approved slice may extend into it without an amendment. Its tests, all passing before
  any timing:
  - `cargo test -p tt-kernels --lib`;
  - every ttsim gate in `crates/tt-tests/tests` that exercises the changed functions (Scryer's `find_references`);
  - new behaviour gated on ttsim first: bit for bit against the path it replaces or the host's layout, with a
    negative control the gate is shown to catch;
  - `mover.rs`: step172/step173; barriers, graph joins or the scheduler: step278's toy tests on card 0 too.
  `tt-isa` and `tt-firmware` changes still stop for approval. List the tests run in the step's report.
- **Firmware budget.** `$L fw-size` must stay at or above 128 B free in every profile-set image and 512 B in every release-set image. Today the least room is 252 B in the profile set (`role_t1`) and 1,904 B in the release set.

## 3. Phase A: a co-design slice (`codesign-optimization`)

1. **Measure first (no code, no approval needed).** The queue's row 0: calibrate what one op costs on today's tree, because every slice's prediction is "ops removed × cost per op".
   - Run `$L abba barrier-prune-calibration --a "TT_BARRIER_PRUNE=1" --b "TT_BARRIER_PRUNE=0"`. B puts back the ~2,000 barriers pruning removes.
   - Divide the delta by the op-count difference (the "pruned" count in `dossiers.tsv`'s barriers column, ~1,700–2,100 a decode trace), then check the result against the census rule of thumb (100 entries out ≈ 0.7 ms).
   - If unpruned traces are refused (trace or program-cache size), record that and fall back to the rule of thumb.
   - Record it in §2.
2. **Pick the single highest-leverage unblocked ceiling** from §2, using the dossier's numbers. Today's order and its corrections:
   - **(a) Dispatch density via `OpDesc::join`, proved first on one MoE visit as a joined op** (§2 rows 1 and 1a). L2 is built and `gate`+`up` is already joined, so the slice is the rest of the visit: the router's top-k with card-local ids, `down`, and the halves' sum. Its bound is the visit's ops removed × the calibrated cost per op, not the 8–13 ms of spans the MoE takes. Its value is proving the join contract that (c) generalises.
   - **(b) Sparse barriers as local waits** (§2 row 2). Inkling has ~10× the dense models' sparse barriers. Re-run decode-small-ops S5's what-if on an Inkling capture before proposing it.
   - **(c) Generalise `OpDesc::join` and L0 `burn-tt::fusion` flush rules** across the spread of small ops: norms, products with small ops, chains, concat/conv, L2 clips, tanh gates. Its upper bound is small ops free, −14.0% / −11.9%.
   - **Corrections to earlier plans:**
     - **Barriers with no data dependency are already pruned by default** (`TT_BARRIER_PRUNE`, decode-small-ops A1). The probe's 1,700–1,800 "unneeded" are the ones it merges. Do not propose eliminating them.
     - **Firmware headroom is a gate, not a ceiling.** Reclaim bytes only if a spec's L3 grows an image past the bars, and say which bytes.
     - `TT_SPACE_REPORT=1` is now wired into the Inkling bench; the dossier sets it.
3. **Draft the L0–L3 Contract Spec** using the template in `codesign-templates-and-gates.md`. Include:
   - exact crate boundaries: `burn-tt::fusion` and `moe`, `tt-kernels::tile_op`, `graph`, `barriers`, `residency`, `session`, `mover.rs`, `tt-firmware`;
   - the firmware byte budget per image;
   - the micro-harness: one layer's MoE visit on card 0, and on both cards for the exchange;
   - the second workload;
   - numeric **Structural Gates** (ops a visit, barriers a visit, host syncs = 0, the gate's bit-for-bit oracle);
   - the predicted end-to-end gain and its kill line.
   Put the spec in `docs/plans/inkling-codesign-loop.md` §3 (or a linked file).
4. **CHECKPOINT: stop and ask the owner to approve the spec** before writing code in more than one crate (`tt-kernels`
   does not count, section 2). If you are running under `/loop`, stop scheduling wakeups until the owner answers.
5. **Once approved, work on `opt/slice-<slug>`.** Do not gate intermediate commits on end-to-end latency. Gate them in order on:
   1. `$L fw-size` (128 B profile / 512 B release);
   2. the micro-harness's correctness (bit for bit, under the stated contract) and the spec's Structural Gates;
   3. the Secondary-Cliff Audit: fw-size and icache, the `program_cache` footprint (no shape compiled into SFPU immediates: the greedy loop's C2r hit a full program cache; the fullest unit is at 68% in decode and 83% in the prefill chunks), `TT_SPACE_REPORT=1`, numerics, and `burn-tt-conformance` if L0 changed;
   4. `$L abba` (two cards, B A first; the prefill in the same runs), then `$L gates slice` (Qwen4's four layers among them).

   Then:
   - **If it clears every gate:** merge into `inkling-loop`, run `$L gates slice` (plus the touched areas' gates), update the docs (section 1), and go straight to Phase B.
   - **If it hits an unresolvable cliff or misses its kill line after focused debugging:** add a failed-approaches row, delete the branch and its knobs, record `SLICE_KILLED` in §3, and return to step 2.

## 4. Phase B: the tactical sweep (`optimization`, Regime 1)

1. After a slice lands, run at most 3–5 single-variable cards that harvest wins the slice uncovered (blocking, K-depth, prefetch or stream pacing, local element-wise folds). Each card gets a prediction from measurements, one ABBA (`$L abba`), the light gates, and a keep or kill in the same commit.
2. Stop Phase B after 2 consecutive kills, or when no card predicts ≥ 1%.
3. Run `$L dossier dossier-<date>-<n>`, paste its `dossier.md` into `docs/plans/inkling-codesign-loop.md` (a dated subsection), re-rank §2, and check the exit rule:
   - **Converged:** gap ratio ≤ 1.8× **and** bucket C < 20% on both configurations, **and** none of the optimization skill's four escalation triggers fires. Report `CONVERGED` and stop. (Bucket C here is barrier% + control% of `Step(64)`'s stamped spans, which the tool computes.)
   - **Otherwise:** return to Phase A and draft the next spec for approval. Exhausting single-change wins above those thresholds is never convergence.

## 5. Reporting

End every step with a short report:
- the phase and step;
- what was measured: ms, %, run IDs and the contract for each configuration;
- the decision (`LANDED`, `KILLED`, `SLICE_LANDED_HANDOFF_TO_OPT`, `SLICE_KILLED`, `STALLED_NEEDS_CODESIGN`, `CONVERGED`);
- the gates run, naming any that did not run;
- the new top three in §2;
- what is waiting on the owner.

**Begin now:**
1. Phase A step 1: the per-op calibration.
2. Phase A steps 2–3: recommend the first ceiling from the numbers, and present the first L0–L3 Contract Spec for approval.
