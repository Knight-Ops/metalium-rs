# Slice 3: a message gate's `cat` read by its product (L0-L3 Contract Spec)

Status: **drafted 2026-12-12, waiting for the owner's approval.** Plan: [inkling-codesign-loop.md](../inkling-codesign-loop.md)
sections 2 (row N6) and 3. Branch when approved: `opt/slice-gate-cat`.

### L0-L3 Contract Spec: `gate-cat`

- **Dossier reference:** `dossier-2026-12-11b` (section 6; profile `1797031326` one card). Slice 2's profile
  (`1797025339`, the same code) puts a lone `float_cat | native repack` (10-15 us, 64 units, a full barrier) between
  each message gate's two norms and its `z D` product: 92 stamped a step. The bound: each one-row cat on the last
  dimension handed back from a cache, not made (`TT_PROBE_CACHE=lastcat`, a timing-only hook on `probe/n456`, never
  merged): one card **56.057 against 58.086 ms, -2.03 ms (-3.49%)** (`1797033526` against `1797033090`); two cards **61.581 against
  63.578 ms, -2.00 ms (-3.14%)** (`1797034338` against `1797034000`).
- **General mechanism (ADRs 0001/0003/0004):** a one-row product whose `A` is a concatenation on the last dimension
  reads its packed `A` from the pieces' own packed twins, so the concatenation is never made.
  1. **`tt-kernels`:** a one-row product's packed `A` given as pieces: `[(twin, rows)]`, each piece a one-row
     result's packed twin (`[K_i / 32, 32]`, `Session::packed_twin`), concatenated by rows into the `[K / 32, 32]`
     packed `A` the product reads today. Where a piece's rows meet a tile boundary of the whole that is not one of
     its own, the unit reads face-row runs (up to 16 rows, 1 KB a face) in place of a tile, so the packed `A` in L1
     is the one the cat's twin gives, word for word. `Session::matmul_dram_*` gains the pieces as an `A` source;
     everything after the read (the streamed `B`, the prefetch, the product's jobs) is unchanged.
  2. **`burn-tt`:** a fuser on the fusion stream (`fusion::custom`'s pattern style): `float_cat` on the last
     dimension of one-row F32 or BF16 pieces, each with `cols % 32 == 0`, followed by a `float_matmul` that reads
     the cat's result as `lhs`, which nothing after it reads, runs as the product with `A` from the pieces. Anything
     else (more rows, a piece without a twin, the result read elsewhere) runs as the two ops. No model name, shape or
     format: any `cat([a, b], -1) @ W` of rows (a gate's or a mixer's input made of two normed streams).
  3. **`tt-models`:** none. `Gate::forward` keeps `z = cat([rms(x), rms(m)]) D`.
- **Numeric contract (ADRs 0005/0006):** performance contract, **bit for bit**: the product reads the same `A` words
  in the same K order (no arithmetic changes), so the result is the cat's product. Oracle: the composition (cat, then
  the product) on ttsim, word for word; the model's 32 greedy tokens unchanged on both configurations.

#### Why this one (the evidence)

The dossier after slice 2 (section 6) puts small ops at -9.4% / -7.7% free, and the classes left are norms (8.31 ms,
516), lone products, routed, cats and convolutions. Measured bounds of the new rows (one card, timing only,
`probe/n456`, control `1797033090` at 58.086 ms):

| Row | Left out | Step | Bound | Mechanism |
|---|---|--:|--:|---|
| N6 | the gates' one-row cats | 56.057 | **-2.03 ms (-3.49%)** | this slice: what it reaches is the bound (the cat gone, the product the same) |
| N4 | one-tile long-K products (as if free) | 54.136 | -3.95 ms (-6.8%) | upper bound only: the mix scores are push-bound on one unit, and a bit-for-bit K chain does not spread the pushing; what is reachable needs its own bound |
| N5 | the router's column copy | 57.219 | -0.87 ms (-1.49%) | an SFPU row-to-column step in `sum_products_rows` |

N6's 92 cats removed for 2.03 ms is ~22 us an op, B2's rate for an op in front of a product (the cat is the last
boundary between the gate's norms and its `z D`).

#### Layer changes

- **L0 (`burn-tt`):** `fusion::custom` (or a new `fusion::cat_product`): the pattern above, its own fused-count
  label (`tt_cat_product`), and the server call. A temporary knob for the A/B: `TT_CAT_PRODUCT` (deleted at landing
  or kill, ADR 0002).
- **L1 (`tt-kernels`):** `Session::matmul_dram_inner`'s packed-`A` source as pieces (`PackedA::Pieces`), the
  unit's `A` gather built from each piece's twin (tile reads where a piece's tiles are the whole's, face-row runs at
  the seams); the twin rule unchanged (a piece without a twin: the fuser does not fuse).
- **L2-L3 (`tt-isa`, firmware):** none. Reads only: the B mover's existing `READ` entries, no new op.

#### Vertical-slice scope and structural gates

- **Micro-harness:** a new `stepNNN_cat_product` (ttsim): two one-row F32 results with twins (`K_i` 64-2,304 columns,
  seams on and off a tile boundary: 2,304 + 2,304, 1,024 + 2,048, 1,056 + 1,024), a product against a BFP8 and an F32
  `B` (N 64-512), word for word against cat then product; BF16 pieces; the negative control a probe that shifts the
  second piece by one row, which the bits must catch. `cargo test -p tt-kernels --lib`, step312 and step204 (packed
  rows), step172/173 only if the mover's lists change.
- **Burn:** the fuser's unit tests (matched and unmatched: three pieces, a piece read again, two rows, a cat on
  another dimension); Burn conformance (a fusion rule changes).
- **Model:** step278's toy tests on card 0 (traced on fusion as on `TtBackend`, bit for bit); the bench's 32 tokens
  on both configurations.
- **Second workload:** Qwen3.5-4B decode (no one-row last-dimension cat before a product: unchanged ops, its step not
  worse than 0.5%). Qwen4's four layers (correctness). No other model here has the pattern; the toy test is the
  generality check.
- **Structural gates (before the model ABBA):**
  1. Decode trace (Step(64)), one card: lone `float_cat | native repack` ops **92 -> 0**; `tt_cat_product` fused
     96 a step (4 gates x 24 visits).
  2. Ops a step (stamped) **2,808 -> <= 2,720**; the lowered decode trace 4,517 -> <= 4,425.
  3. Bit for bit: the micro-harness word for word; tokens unchanged on both configurations; two cards bit for bit
     one card's halves oracle (`silicon_tp_inkling`).
  4. Program cache: the fullest unit under 230 of 240 KB (217.7 today); the product's program unchanged.
  5. `fw-size`: unchanged.
- **Predicted end-to-end gain:** the bound less the seam reads (a gate's `A` ~20 reads in place of 5 on the
  product's two units, ~1 us): **-1.6 to -2.0 ms one card (2.8-3.4% of 58.06); -1.6 to -2.0 ms two cards (2.5-3.1% of 63.52).**
- **Kill line:** under 1% end to end on both configurations (or the 56-token prefill, Qwen4's four layers or
  Qwen3.5-4B over 0.5% worse): `SLICE_KILLED`, a failed-approaches row, the knob and its code deleted.

#### Order of work on `opt/slice-gate-cat`

1. `tt-kernels`: pieces as a packed-`A` source; the micro-harness and its negative control on ttsim; the crate's
   unit tests.
2. `burn-tt`: the fuser behind `TT_CAT_PRODUCT`; its unit tests; Burn conformance.
3. Structural gates 1-4 from a profile; then the ABBA on both configurations, the 56-token prefill, Qwen4's four
   layers, Qwen3.5-4B.
4. Land (knob deleted) or kill; the full gate set.

#### Rollback and isolation

One branch, one worktree, one temporary knob (`TT_CAT_PRODUCT`). The probe hooks (`probe/n456`) are never merged and
are deleted with the slice.

#### Not in this slice

N4 (the long-K one-unit products: the mixes' scores, the gate's `z D`) needs its own bound of what is reachable
bit for bit: the scores op is push-bound (24 us of pushing on one unit), which a K chain does not spread. N5 (the
router's column) and N3 (reused slots behind full barriers) stay in section 2.
