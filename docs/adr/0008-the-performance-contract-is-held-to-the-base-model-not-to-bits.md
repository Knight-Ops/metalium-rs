---
number: 8
title: "The performance contract is held to the base model's outputs, not to bit-exact operations"
status: "accepted"
amends: 6
affected_paths:
  - "AGENTS.md"
  - "docs/adr/0005-every-op-has-a-numeric-contract-schedules-choose-only-among-bit-equivalent-options.md"
  - "docs/adr/0006-two-numeric-contracts-reference-and-performance.md"
  - "docs/plans/inkling-codesign-loop/slice-9-grouped-experts.md"
---

# 8. The performance contract is held to the base model's outputs, not to bit-exact operations

## Context
ADR 0006 made the performance contract the inference default. Inside it, ADR 0005's rule still held: each op matched
its own specification model bit for bit, and a schedule chose only among bit-equivalent options. Its amendment of
2026-12-15 allowed a change of arithmetic, but only one at a time, with the owner's approval and a written case.

Prefill on Inkling 2 Mini and Qwen4 is unusable. An 8,000-token prompt takes minutes, where a tt-metal runtime for
the same model on one P150 takes ~2 s. The faster forms change how sums are ordered and split:
- grouped experts summed per expert, then combined (slice 9);
- flash-style attention (slice 8);
- split-K;
- approximate `exp`.

Each of these needs a separate case under the bit-exact rule.

The owner decided on 2026-12-16, approving slice 9: drop the bit-for-bit exactness; "all we really want is that it
does not diverge dramatically from the base model."

## Decision
**Under the performance contract, an op's result is no longer required to equal any specification model bit for
bit,** and a schedule may change results. Specifically, these may change the bits, without a per-change approval:
- an op's arithmetic: summation order, split-K, block combines, fidelity, approximations;
- a schedule's choice of it;
- the chunk size, batch or card count.

**What it is held to instead**, the bar a change must meet to land:
1. **The base model.**
   - Each model's teacher-forced top-1/top-5 token agreement and logit PCC against Hugging Face (or burn-flex, its
     CPU oracle, holding the same weights) stay above recorded thresholds.
   - The thresholds are set from a run of the model under the reference contract, with a stated margin, never
     guessed. They are recorded beside the gate.
   - A change that falls under them does not land.
2. **Each op's own error bound.**
   - A new or changed op is still gated against an independent oracle (burn-flex, f64, or the specification models),
     with a negative control.
   - The tolerance is derived from the formats and the order of operations (AGENTS.md: never guess tolerances), not
     equality.
3. **Run-to-run determinism.**
   - The same build, inputs and configuration give the same tokens. No unordered atomics or races decide a sum.
   - This keeps regressions catchable by token digests and A/B runs comparable. Chunk size, batch and card count may
     change the bits.

**The reference contract is unchanged**: bit for bit, ADR 0005's rule, the default for conformance and the training
gates (the MNIST golden). Training keeps it until a fine-tuning contract is stated.

## Consequences
- **The amendment of 2026-12-15 to ADR 0006 is superseded** for the performance contract. Arithmetic changes no longer
  need a per-change approval; they need the bar above.
- **Existing gates that compare the performance contract bit for bit** are re-stated with derived tolerances when a
  change first breaks them, not before. The prime example is two cards against the one-card oracle
  (`silicon_tp_inkling`, `silicon_tp_qwen4`).
- **Token digests remain as regression evidence**, not as correctness. A change that moves them records the new
  digest and the model-level agreement beside it.
- **Failed-approaches rows killed or blocked only because they changed bits** under the performance contract are open
  again. They still need the 1% kill line.
- **The performance-loop rule "schedules choose among bit-equivalent options"** applies to the reference contract only.
