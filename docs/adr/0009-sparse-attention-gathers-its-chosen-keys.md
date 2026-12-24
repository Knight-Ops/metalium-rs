---
number: 9
title: "Sparse attention gathers its chosen keys; no step reads or masks the whole cache"
status: "accepted"
affected_paths:
  - "crates/tt-models/src/chosen_keys.rs"
  - "crates/tt-models/src/qwen4/qsa.rs"
  - "crates/burn-tt/src/ops/chosen.rs"
  - "crates/burn-tt/src/ops/block_cache.rs"
  - "crates/tt-kernels/src/block_cache.rs"
  - "crates/tt-kernels/src/chosen_attention.rs"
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

A prompt was read the same way, a chunk of rows under a mask of the whole cache: at 131,072 positions one attention layer of a
1,024-row chunk took some 285 ms more than at 9,216.

## Decision
**A query of a sparse attention names the blocks it reads, and only their rows are read,** a decode step's one query and each
row of a prompt chunk alike. The general pieces, none of which knows the model or has a longest context:

1. **`burn_tt::wide_top_k_ids`**: the ids of a row's `k` best scores, `k` to 2,047, over a row of any length. A row is cut
   into segments that fit `Dst`; each keeps its own `k` best, in order; the survivors are a row again, until one segment
   is left. A longer row is more jobs side by side, and one more level each time it grows `fan_in(k)`-fold.
2. **`burn_tt::select_blocks`**: the rows of a table that a list of block ids names, each block one read a face.
3. **A cache laid by block** (`CacheLayout::Blocks`, `burn_tt::write_block_cache`, `burn_tt::take_blocks`): `block` positions of
   a head are one tile, so a chosen block is one read of the card's memory, not 16 pieces of 128 bytes.
4. **`burn_tt::attention_chosen`**: a chunk's rows, each over its own blocks. A unit takes a row, reads its blocks, attends
   and moves on: the rows' gathered keys are never all held.
5. **`tt_models::chosen_keys::ChosenKeys`**: these put together for a pass's queries, with each query's own unfinished block and
   the mask of the few rows it must not see.

A model supplies the scores, nothing else.

**The limit of a kernel is a segment's size, never an op's.** An op whose work grows with the context splits it. New ops
follow this: a refusal by name at some context, or a slower path past it, is not an acceptable end state.

## Consequences
- The choice is exactly one stable sort's (any NaN above every number, `-0` equal to `+0`, of equals the earliest), at any
  number of levels: the order is total, and segments keep theirs.
- The attention sums the terms the masked attention sums, in the same order, without the zeros between them. Its bits may
  differ from the masked form's; the performance contract allows that (ADR 0008).
- **A chunk reads `rows x chosen` keys, more than the one cache its rows share, and is faster for it.** This record first
  held that a chunk had to mask the cache for that reason. It was wrong: the reads are whole tiles from every channel at once,
  and the products over 2,080 keys a row are fewer than those over 131,072.
- A chunk's attention costs the same at any context, so it loses to the dense attention at short ones: a pass that attends to
  few enough positions that every block is chosen copies the prefix out as rows and attends densely, and a model lays a cache by
  block only from the length where that pays (Qwen4: 16,384 positions). This chooses the faster of two forms that both work at
  any length; it is not a limit.
- A cache is laid by block only where it is long enough to be chosen from and `block x head_dim` is one tile (1,024 values).
  Any other keeps its layout, and its chunks the mask.
- Under the reference contract a chunk masks the cache: the op sums a row's keys in runs.
- The GDDR a context needs is unchanged: the cache itself still grows with it.

How to use it for another model: [sparse-attention.md](../learnings/sparse-attention.md).
