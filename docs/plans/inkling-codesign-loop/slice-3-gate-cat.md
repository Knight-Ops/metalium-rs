# Slice 3: a message gate's `cat` read by its product (L0-L3 Contract Spec)

Status: **approved 2026-12-12; killed 2026-12-12** (`SLICE_KILLED`: -0.31% one card, -0.30% two; see Results). Plan: [inkling-codesign-loop.md](../inkling-codesign-loop.md)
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

#### Results (2026-12-12): `SLICE_KILLED`

Built as specified on `opt/slice-gate-cat` (`7783a99`, never merged; the code stays there):
`tensor::packed_pieces_reads` / `Session::matmul_dram_cat_as` (`tt-kernels`), `fusion::cat_product` behind
`TT_CAT_PRODUCT` (`burn-tt`), gates `step325_cat_product` (ttsim, and BF16 pieces on card 0) and
`step326_fused_cat_product`. Bit for bit everywhere; Burn conformance unchanged.

| Gate | Target | Measured |
|---|---|---|
| Micro-harness, word for word; control caught | yes | met: ttsim, card 0 `1797045005` |
| Lone `float_cat \| native repack` a step | 92 -> 0 | 92 -> 6 stamped (~8-12 with the unstamped): profile `1797045386` |
| Ops a step | 2,808 -> <= 2,720 | **2,720** (met) |
| Toy model on fusion as on `TtBackend` | bit for bit | met, card 0 `1797045239` |
| End to end, one card (BFP4) | -1.6 to -2.0 ms | **-0.180 ms (-0.31%)**: 57.904 / 57.907 against 58.102 / 58.070 (`1797046482`-`1797047007`) |
| End to end, two cards (BFP8) | -1.6 to -2.0 ms | **-0.189 ms (-0.30%)**: 63.356 / 63.263 against 63.459 / 63.537 (`1797047183`-`1797048068`) |

Not run (moot once under the line): the 56-token prefill, Qwen3.5-4B, Qwen4's four layers, the program-cache and
`fw-size` gates.

**Why it missed the bound** (profiles `1797045386` against `1797031326`, Step(64), one card):

- The cats it removed were 92 x 12.35 us = **1.14 ms** of spans; 6 stay.
- The gate's product became **slower**: `float_matmul` 92 x 32.61 us (3.00 ms) -> `cat_matmul` 86 x 39.39 us (3.39 ms),
  +6.8 us each, where the spec assumed ~1 us. The second piece begins at packed row 72, mid-tile: every tile after the
  seam reads face-row runs (~22 reads for the gate's `A` against 5 tiles), on the product's two units' critical path.
  The `lastcat` bound handed the cat back as one aligned packed row, so it paid none of this.
- Covered spans 55.31 -> 55.11 ms (-0.19 ms), which is the ABBA's delta.

**Found on the way:**

- A BF16 twin's rows are 32 bytes, so a BF16 piece beginning an odd packed row into the concatenation reads 32 bytes
  off GDDR's 64-byte alignment. The host's check refused it before the card saw it (`Mover(Invalid(4))`, `ALIGNMENT`,
  `1797044812`); the branch refuses such pieces (`tensor::pieces_congruent`).
- About 6-10 gates a step stay unfused. The gates that share `unit(h)` put the cat in the block of the norm that made
  its other piece (another independent block keeps burn-fusion exploring), and the fuser takes only a block that
  begins with the cat. Letting it pass over up to two leading ops recovered every gate in a toy, but holding a fuser
  open on every block's first op changes burn-fusion's exploration stream-wide: ready-when-closed lost another
  graph's chain (block merges refused), not-ready lost a gate. Reverted (failed-approaches).
- `step285_element_wise_chains` had failed since C2r (`3d5fc30`): `SOFTMAX` holds a block open on a last-dim
  `max_dim`, so `exp(x - max)` without the sum ran as three ops. Fixed on `inkling-loop` (`33ffc0d`): the DAG fuser
  passes over that one op while `SOFTMAX` is on.

**Cleanup:** `TT_CAT_PRODUCT` and its code never reach `inkling-loop`. The `probe-n456` worktree is removed; the branch
`probe/n456` (never merged) is kept, not deleted as Rollback says, because its hooks also bound rows N4 and N5, which
are still open.

**Retry when** the pieces' producers can write into one packed row of the concatenation (each norm's twin a slice of
a joint `[K / 32, 32]` row, allocated before the norms): the product then reads 5 aligned tiles and the cat costs
nothing, the `lastcat` bound's shape. That moves the work to allocation and to the producers (`tt-kernels` twins,
`burn-tt` fusion seeing the cat before its pieces' norms run): a new spec.
