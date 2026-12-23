---
number: 9
title: "Sparse attention gathers its chosen keys; no step reads or masks the whole cache"
status: "accepted"
affected_paths:
  - "crates/tt-models/src/chosen_keys.rs"
  - "crates/tt-models/src/qwen4/qsa.rs"
  - "crates/burn-tt/src/ops/chosen.rs"
  - "crates/tt-kernels/src/wide_top_k.rs"
  - "crates/tt-kernels/src/sfpu/choose_ids.rs"
  - "crates/tt-isa/src/compact.rs"
---

# 9. Sparse attention gathers its chosen keys

## Context
Qwen4's attention reads at most 2,048 chosen tokens and a few recent ones, whatever the context. Our decode step did not:
- it chose with one kernel that holds the whole row of scores in `Dst`, which ends at 6,144 groups (24,576 positions);
- past that it fell back to a tournament of sorts, over 1,000 device operations a step at 131,072 positions;
- it turned the choice into a mask as long as the cache, then read the whole cache under it.

A served token took 65 ms at 24,576 positions and 320 ms at 131,072. Raising the kernel's limit would have moved the cliff,
not removed it: `Dst` has a fixed size.

Other systems choose *indices* and read only those rows: tt-metal streams a top-k of any length and gathers the chosen
blocks into a small cache, vLLM and SGLang pass the attention a list of rows. A cost that grows with the context is left
only in the scoring.

The owner asked (2026-12-23) for a design that does not depend on a custom op being made to fit the context, and that
other models can use.

## Decision
**A query of a sparse attention names the blocks it reads, and only their rows are read.** Three general pieces, none of
which knows the model or has a longest context:

1. **`burn_tt::wide_top_k_ids`**: the ids of a row's `k` best scores, `k` to 2,047, over a row of any length. A row is cut
   into segments that fit `Dst`; each keeps its own `k` best, in order; the survivors are a row again, until one segment
   is left. A longer row is more jobs side by side, and one more level each time it grows `fan_in(k)`-fold.
2. **`burn_tt::select_blocks`**: the rows of a table that a list of block ids names, each block one read a face.
3. **`tt_models::chosen_keys::ChosenKeys`**: the two put together for one query over a KV cache in either layout, with the
   query's own unfinished block and the mask of the few gathered rows it must not see.

A model supplies the scores, nothing else.

**The limit of a kernel is a segment's size, never an op's.** An op whose work grows with the context splits it. New ops
follow this: a refusal by name at some context, or a slower path past it, is not an acceptable end state.

## Consequences
- The choice is exactly one stable sort's (any NaN above every number, `-0` equal to `+0`, of equals the earliest), at any
  number of levels: the order is total, and segments keep theirs.
- The attention sums the terms the masked attention sums, in the same order, without the zeros between them. Its bits may
  differ from the masked form's; the performance contract allows that (ADR 0008).
- **A prompt chunk still masks the whole cache.** Its rows each choose for themselves, so gathering would read
  `rows x chosen` keys, more than the one cache they share once `rows` passes the context over the chosen count.
- The GDDR a context needs is unchanged: the cache itself still grows with it.

How to use it for another model: [sparse-attention.md](../learnings/sparse-attention.md).
