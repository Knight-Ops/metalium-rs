You are running the Qwen4-35B-A3B performance loop on `metalium-rs`. The target is decode on two cards (`tp:0,1`, BFP8
experts dealt by id), batch 1, on release silicon under the **performance** numeric contract (ADR 0006); the 56-token
prefill is measured in the same runs. Every schedule must be bit-equivalent to the one it replaces (ADR 0005); a change
of arithmetic order is a contract lever, outside this loop.

## 0. Scope and set up

- **Scope (owner, 2026-12-15):** only what Inkling's loop does not share, so the two loops never touch the same code:
  the Gated DeltaNet's recurrence (`qwen35::GatedDeltaNet`, second workload Qwen3.5-4B) and the PLE n-gram path
  (`qwen4::ple`, the generator's host rows; ADR 0007). A fix found in shared code is handed to the Inkling session (it
  owns C2', C2r, the slices) or, when it asks, made here and given to it as one commit to cherry-pick.
- Work from branch `qwen4-chunk` (or a branch cut from it), one worktree per branch. Read `AGENTS.md`,
  `.agents/skills/optimization/SKILL.md`, `docs/plans/qwen4-loop.md` (section 6 is this loop's state; sections 1-5
  the 2026-12-09 measurements), `docs/learnings/failed-approaches.md` rows the change touches.

## 1. Tracking (the same tool as Inkling's)

```bash
L="python3 -I .agents/skills/optimization/scripts/perfloop.py --loop docs/plans/qwen4-codesign-loop"
$L status
$L abba <label> --a "<control env>" --b "<candidate env>"   # B A, then A B only near a line; two cards
$L run <label> [--config two|l4] [--env K=V] [--profile]
$L dossier <label>
$L gates light|slice|full [--only NAME]
```

It holds `/mnt/nvme/tt-cards.lock` for the whole command (shared with the Inkling session), resets both cards first
and after a failure, pins `TT_BLOCK_CHOICES`, `TT_PROBE_TRACE_DIGEST=1` and `TT_GEN_PREFILLS=3`, and appends every run
to `runs.tsv`. Extend the tool or `loop.toml`, never a one-off script. Keep `qwen4-loop.md` section 6 current; at a
landing or kill update `performance-scoreboard.md`, `performance-log.md`, `roadmap.md` and, on a kill,
`failed-approaches.md`.

## 2. Verification protocol (the same as Inkling's, owner 2026-12-15)

Verification, not implementation, sets the cycle time.

- **Batch.** A slice may carry several items, each behind its own temporary knob with its own structural gate (its
  `stepNNN`, op counts from one count or profile run). One ABBA with everything on against everything off; a
  leave-one-out ABBA only for an item whose structural gate failed, or when the batch misses its summed prediction or
  regresses something.
- **Two cards decide.** `two` is the default configuration. `l4` (the first four layers on card 0) is a correctness
  and first-look proxy, never a decision.
- **B A first.** `$L abba` stops after B A when the delta is at least `ab_margin_ms` (0.3 ms) from the kill and
  regression lines; near a line it runs A B too. An A/A pair is not needed: B3/B4 and B5/B6 agree within 0.1 ms.
- **Prefill in the same runs** (`TT_GEN_PREFILLS=3` in every run): no separate prefill ABBA.
- **One probe per item at most**, and only where it is much cheaper than building the item.
- **Kill lines:** a change lands at **>= 1%** on its target (decode, or the prefill for a prefill item); nothing else
  regresses by more than 0.5% (the other of decode and prefill; Qwen3.5-4B decode for a DeltaNet change, one B A run
  pair on card 0). A losing knob is deleted with its code in the commit that records its failed-approaches row; a
  winning one lands on by default, its env switch deleted (a `#[doc(hidden)]` setter only where a gate compares paths).

## 3. Gates

- **Light, per change:** the op's own `stepNNN` (ttsim first for new mover or firmware behaviour, with a negative
  control; then card 0), the ABBA, and `$L gates light` (`step305_qwen4`).
- **Slice** (`$L gates slice`: `step305_qwen4`, Qwen4's four layers on two cards, `step263_qwen35_traced`,
  `step260_qwen35`): every landed slice. Add with `$L gates full --only` conformance when `burn-tt` ops or routing
  change, `step12_mnist` for arithmetic or execution order, `inkling_step278` when shared `tt-kernels` code changes.
- **Full** (`$L gates full`: adds the whole model against HuggingFace, `silicon_tp_qwen4`, ~2 h): daily and before a
  merge.
- **Extra:** `mover.rs` needs `step172_encoded_reads` and `step173_mover_differential`; firmware needs its lint with and
  without `--features profile`. Gates run without `--include-ignored`. Model gates run alone on the host.
