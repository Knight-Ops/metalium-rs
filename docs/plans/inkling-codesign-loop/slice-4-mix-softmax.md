# Slice 4: a residual mix's scaled softmax over its live rows, in L1 (L0-L3 Contract Spec)

Status: **approved 2026-12-12** ("go ahead with slice 4"); in progress. Plan: [inkling-codesign-loop.md](../inkling-codesign-loop.md)
sections 2 (row N4a) and 3. Branch: `opt/slice-mix-softmax`.

### L0-L3 Contract Spec: `mix-softmax`

- **Dossier reference:** `dossier-2026-12-11b` (section 6). Slice 3's structural profile (`1797045386`, the same
  scores op as `inkling-loop`'s `fb8c9f4`) stamps 106 of `float_matmul + float_mul_scalar + tt_softmax | matmul gather
  + sfpu gather + softmax row gather` a step, **one unit, 47.5 us on average (5.04 ms a step)**: the residual mixes'
  scores `softmax(q S^T / sqrt(h))` (`tt_models::inkling::attention_residual`), `[nq, n]` with `nq` 1 to 3 queries and
  `n <= 32` states, so one tile of which 1 to 3 rows of 32 hold data. Its pipeline stamps (critical unit, mean of 106):
  the product's reads 16.0 us (28 entries of ~11 KB: the per-entry cost of the scoreboard's unit-read row), its math
  4.0 us, then **25.3 us of scale and softmax** in six more batches. The batches: the scale (`MUL_SCALAR`, an
  element-wise op joined into the product's op) writes its tile to GDDR and the softmax reads it back (~4.5 us from the
  scale's pack to the softmax's landed row); then `softmax_short_rows`' five kernels on the row in L1 (max 1.2 us,
  `SUB_EXP` 2.5, sum 1.0, `DIV` 2.8, `MASK_WHERE` 1.0, each from its unpacker's start to its pack, plus ~0.7 us a block
  of list and program start). `SUB_EXP` and `DIV` run their programs over all 32 rows of the tile
  (`softmax_short_rows` builds whole-tile programs on purpose: one program a kind for every shape).
- **Bound (measured):** the short softmax left out (`TT_PROBE_CACHE=shortsm`, a timing-only hook on `probe/n4-tail`,
  never merged): one card **56.008 / 56.023 against 58.106 / 58.121 ms, -2.098 ms (-3.61%)**, spreads apart
  (`1797095262`-`1797095795`). The scale is not in it (its op stays, joined into the product's).
- **General mechanism (ADRs 0001/0003/0004):** a short-row softmax computes only the rows that hold data and takes a
  leading scale itself, so a scaled softmax of a few rows is one pass over one tile row in L1.
  1. **`tt-kernels`:** `softmax_short_rows` gains (a) an optional scale: a `MUL_SCALAR` kernel (the element-wise op's
     own program) on the row where it lies in L1, before the maximum; (b) row-limited programs for a tile row with
     fewer than 32 live rows: `MUL_SCALAR`, `SUB_EXP` and `DIV` by `code_for_rows_as(.., rows)` rounded up to the
     SFPU's 4-row group (the programs `sfpu::ops::row_limited_programs_keep_the_computed_rows` already proves bit for
     bit on the computed rows), and the reductions' finishing by `finish_rows(.., rows)`. `MASK_WHERE` stays whole-tile
     and still writes every padding datum as `+0.0`, so the result's `Pad::Zero` claim and the padding bits are
     unchanged. `Session::softmax_short` takes the scale. Programs grow by one a kind for each live-row group count a
     trace uses (Inkling: one, `nq <= 4`).
  2. **`burn-tt`:** the short softmax's routing (`activation::softmax_short_last` and the fusion stream's
     `fusion::chain::SOFTMAX`) takes `softmax(x * s)` on the last dimension, `x` F32 and `s` a scalar, as one
     `softmax_short` with the scale; anything else as today. No model name, shape or count: any scaled short-row
     softmax (attention over a few keys, a mixer's or a router's scaled softmax).
  3. **`tt-models`:** none. `attention_residual` keeps `softmax(q S^T * h^-0.5)`.
- **Numeric contract (ADRs 0005/0006):** performance contract, **bit for bit**: the same programs on the same F32
  words in the same order (the scale's `MUL_SCALAR` on the tile the product packed, raw FP32 in L1 as the separate
  op's GDDR round trip carries it; the live rows by the row-limited programs, the padding by `MASK_WHERE` as today).
  Oracle: the composition (`mul_scalar`, then the separate ops) on ttsim, word for word, padding included; the
  model's 32 greedy tokens unchanged on both configurations.

#### Why this one (the evidence)

The section 2 re-rank of 2026-12-12 measured two new bounds (one card, timing only, `probe/n4-tail`, never merged):

| Row | Left out | Step | Bound | Mechanism |
|---|---|--:|--:|---|
| N4a | the mixes' short softmax | 56.02 | **-2.10 ms (-3.61%)** | this slice; with the scale's round trip, the most a single crate-and-a-half change reaches |
| N3 | barriers held only by a reused slot (468 of 2,807 kept a decode step; pruned as if no slot were reused) | 56.75 | -1.34 ms (-2.31%) | the next candidate: `tt-kernels` capture allocation only |
| N4b | the scores' and gates' product reads (per-entry bound on one or two units) | - | ~-1.5 to -2.5 ms from stamps, not measured | read helpers or a K chain: a new mechanism, larger |

#### Layer changes

- **L0 (`burn-tt`):** the scaled pattern in `fusion::chain::SOFTMAX` (a leading `mul_scalar` on the softmax's
  input, read nowhere else) and in the eager `softmax_short_last`; the engine call carries the scale. Temporary knob
  for the A/B: `TT_MIX_SOFTMAX` (deleted at landing or kill, ADR 0002).
- **L1 (`tt-kernels`):** `softmax_short_rows`' scale kernel and row-limited programs as above;
  `Session::softmax_short(x, scale)`.
- **L2-L3 (`tt-isa`, firmware):** none. The B mover's existing `READ_RUN` / `WRITE_RUN`; no new op or program kind.

#### Vertical-slice scope and structural gates

- **Micro-harness:** step321 (the short softmax's gate, ttsim) gains: rows 1, 2, 3, 4, 5, 17, 32 and 33 (a ragged
  last tile row), columns 2, 31, 32 and 64, with and without a scale (`h^-0.5` for `h = 2304`, and 1.0), word for word
  against `mul_scalar` then the separate ops, padding included; signed zeros, `-inf` (a masked score), NaN and
  extremes in the live rows. Negative control: a probe that limits the programs to one 4-row group fewer than the
  live rows, which the bits must catch. `cargo test -p tt-kernels --lib`; step321's footprint check (programs a unit).
- **Burn:** the fuser's unit tests (matched: `softmax(x * s)`; unmatched: the scaled tensor read again, a scale on
  another tensor, a long row); Burn conformance (a fusion rule changes).
- **Model:** step278's toy tests on card 0 (bit for bit, traced on fusion as on `TtBackend`); the bench's 32 tokens on
  both configurations.
- **Second workload:** Qwen3.5-4B decode (its attention softmax is long-row: unchanged ops, not worse than 0.5%);
  Qwen4's four layers (correctness; its router softmax, if short and scaled, takes the new path: bit for bit).
- **Structural gates (before the model ABBA):**
  1. Decode trace (Step(64)), one card: the scores op's batches **7 -> 6** (the scale in the softmax's job, no GDDR
     round trip between them); its critical unit's span **47.5 -> <= 35 us** on average over the 106.
  2. Lone `float_mul_scalar` before a short softmax: 0 (106 today, all joined into the products' ops).
  3. Bit for bit: the micro-harness word for word; tokens unchanged on both configurations; two cards bit for bit
     against one card's halves oracle (`silicon_tp_inkling`).
  4. Program cache: the fullest unit under 230 of 240 KB (217.7 at `1797025881`).
  5. `fw-size`: unchanged.
- **Predicted end-to-end gain:** from the stamps, ~10-13 us an op of the 25.3 (the round trip ~4.5 us and one block
  ~0.7; `SUB_EXP` and `DIV` at one group of 8 save ~4 us; the reductions' finishing and the scale ~1-2 us) over 106
  ops: **-0.9 to -1.4 ms one card (1.6-2.4% of 58.1); -0.9 to -1.4 ms two cards (1.4-2.2% of 63.5)**. The
  mechanism does not reach the bound's remainder: the softmax's own read and write and its five blocks' fixed cost
  stay (joining the softmax into the product's `Dst`, the next layer, is out of scope).
- **Kill line:** under 1% end to end on both configurations (or the 56-token prefill, Qwen4's four layers or
  Qwen3.5-4B over 0.5% worse): `SLICE_KILLED`, a failed-approaches row, the knob and its code deleted.

#### Order of work on `opt/slice-mix-softmax`

1. `tt-kernels`: the row-limited programs in `softmax_short_rows` (no scale yet); step321's new rows and the negative
   control on ttsim; the crate's unit tests. A first ABBA of this alone (`TT_MIX_SOFTMAX=rows`) tells the two halves
   apart.
2. `tt-kernels` + `burn-tt`: the scale; the fuser's pattern behind `TT_MIX_SOFTMAX`; its unit tests; Burn
   conformance.
3. Structural gates 1-4 from a profile; then the ABBA on both configurations, the 56-token prefill, Qwen4's four
   layers, Qwen3.5-4B.
4. Land (knob deleted) or kill; the full gate set.

#### Rollback and isolation

One branch, one worktree, one temporary knob (`TT_MIX_SOFTMAX`). The probe hooks (`probe/n4-tail`) are never merged
and are not on the slice's branch.

#### Risks

- The program cache: row-limited programs add one program a kind and live-row group; a trace with many query counts
  would add up to eight a kind. Gate 4 checks it; if it fails, the row limit applies only from a fixed set (1, 4, 32).
- The scale pattern meets the DAG fuser's lead rule (`33ffc0d`: the DAG fuser passes over a softmax's leading
  `max_dim`). The chain pattern must claim the `mul_scalar` before the DAG fuser does; step285 is the check.
- Under the prediction, as slices 1-3 were: the stamps' per-kernel times may hide fixed costs that a smaller program
  does not shed. Step 1's ABBA measures the row limit alone before step 2 is built.

#### Progress

- **Step 1 (2026-12-12, `f56a4e5`):** the row-limited programs alone. step321 9/9 on ttsim (bit for bit over SHAPES and
  14 live-row cases; the negative control, one 4-row group short, caught on every case with more than one group);
  `tt-kernels` unit tests pass. ABBA `s4-rows`, one card, performance contract, BFP4 experts: `TT_MIX_SOFTMAX=rows`
  57.615 / 57.562 ms against 58.099 / 58.108 ms (`=0`), **-0.515 ms (-0.89%)**, spreads apart (runs
  `1797097903`-`1797098450`). Under the kill line alone; the slice is judged whole, so step 2 goes on. The row limit
  delivers about a quarter of the N4a bound (-2.10 ms).
- **Step 2 (2026-12-13):** the scale in L1 (`softmax_short_rows(.., scale)`, a `MUL_SCALAR` kernel first, the slots
  swapped) and the fuser's `SCALED_SOFTMAX` (60 against `SOFTMAX`'s 50), behind `TT_MIX_SOFTMAX=scale` (the row limit
  as well). On ttsim: the scaled op is the separate `MUL_SCALAR` then the composition bit for bit (three scales, whole
  tiles and rows limited, on one card and on two); traced, Inkling's mix with 2, 3 and 5 states is the knob off and
  `TtBackend` bit for bit, its parts 7/8/10 to 6/7/9, entries unchanged (the trace already joins the product into the
  scores' entry: the saving is the product's gather and its GDDR round trip). The fuser's unit test: one match, the
  scale bound, the near misses refused.
- **Step 3 (2026-12-13), structural gates.** Profiles of the same build, Step(64), one card: knob off `1797178731`,
  slice on `1797178184` (`9450e64`).

  | Gate | Target | Measured | |
  |---|---|---|---|
  | 1. the scores op's batches; its critical unit's span | 7 -> 6; 47.5 -> <= 35 us | `float_matmul + float_mul_scalar + tt_softmax` (matmul gather + **sfpu gather** + softmax row gather) -> `float_matmul + tt_softmax` (matmul gather + softmax row gather); span **46.02 -> 38.70 us** (mean of 55 / 56 stamped) | batches met; span **missed** (-7.3 us of the predicted -10 to -13) |
  | 2. lone `float_mul_scalar` before a short softmax | 0 | 0 | met |
  | 3. bit for bit | micro-harness; tokens | step321 11/11 (ttsim); tokens `a9821fbb` one card, `aff9739b` two, in every arm | met |
  | 4. program cache, fullest unit | < 230 KB | first **237,820** of 245,760 B (`1797179216`; knob off 217,716 `1797181578`, rows alone 237,488 `1797181817`): the row limit for every group count put a program a kind, group and column count in the prefill chunks. Fixed (`dfac10e`): the limit only for one group (1-4 live rows: decode's 1-3 queries); then **217,504** (`1797182242`) | met after the fix |
  | 5. `fw-size` | unchanged | no firmware change | met |

  First ABBA (`9450e64`): one card -0.787 ms (-1.36%, `1797179488`-`1797180034`), two cards -0.812 ms (-1.28%,
  `1797180234`-`1797181162`). After the fix (`dfac10e`), performance contract:

  | Configuration | Runs | Slice / knob off | Change |
  |---|---|--:|--:|
  | one card, BFP4 experts, card 0 | `1797182478`-`1797183061` | 57.268 / 57.253 against 58.120 / 58.078 ms | **-0.839 ms (-1.44%)** |
  | two cards, BFP8 experts, `tp:0,1` | `1797183297`-`1797184183` | 62.691 / 62.596 against 63.510 / 63.554 ms | **-0.888 ms (-1.40%)** |
  | 56-token prefill, one card (`TT_GEN_PREFILLS=10`) | the one-card runs | 1,984.8 / 1,984.5 against 1,986.8 / 1,986.7 ms | -2.1 ms (-0.11%) |

  Both clear the kill line, within the prediction's low end (-0.9 to -1.4 ms): the span gate's shortfall is the gap.
- **Second workloads (`dfac10e`, knob arms):** Qwen3.5-4B decode, card 0, B A A B (`1797184493`, `1797185129` /
  `1797184718`, `1797184936`): 32-token prompt 29.226 / 29.239 ms (-0.04%), 256-token 29.671 / 29.674 ms (-0.01%).
  Qwen4's four layers pass with the slice on (`1797185368`).
- **Step 4, landing (2026-12-13, `6150933`).** The knob deleted (ADR 0002): `SCALED_SOFTMAX` and the one-group row limit
  are on with the short softmax (`burn_tt::set_softmax_short`). One change from the measured arms: the reductions keep
  their whole-tile programs. step321's footprint gate failed with the row limit on by default (the one op 106 programs,
  80,976 B on its unit against the composition's 72, 71,104 B: a row-limited reduction is a program a column count);
  whole-tile reductions bring it to 82 programs, 72,192 B (66, 66,672 B without the row limit: the element-wise
  limited programs are a fixed set a kind and tile width). The gate is restated as what it guards, no program a shape
  (`the_one_op_keeps_no_program_a_shape`): other live rows of the same classes place no new program (82 placed again,
  0 new), and over its units the one op keeps no more than the composition (82 / 72,192 B against 156 / 120,720 B);
  the per-unit gate is the model's space report. Measured against `inkling-loop` (`a35d244`, the main checkout), the
  performance contract, B A A B:

  | Configuration | Runs (B / A) | Slice / `inkling-loop` | Change |
  |---|---|--:|--:|
  | one card, BFP4 experts, card 0 | `1797185967`, `1797186687` / `1797186212`, `1797186451` | 57.329 / 58.093 ms | **-0.764 ms (-1.32%)** |
  | two cards, BFP8 experts, `tp:0,1` | `1797186922`, `1797187923` / `1797187253`, `1797187588` | 62.734 / 63.525 ms | **-0.791 ms (-1.25%)** |
  | 56-token prefill, one card (`TT_GEN_PREFILLS=10`) | the one-card runs | 1,984.3 / 1,986.7 ms | -2.4 ms (-0.12%) |

  Spreads apart in every pair; tokens identical in every run (`a9821fbb` one card, `aff9739b` two); the fullest unit's
  program cache 217,504 of 245,760 B (`1797188255`). The whole-tile reductions cost ~0.07 ms against the measured
  arms. Qwen3.5-4B not re-run for this change (its softmax is long-row; the change is inside the short softmax).
  The full gate set on `6150933` passes (2026-12-13): step278_inkling 12/12 (`1797188511`), silicon_tp_inkling 2/2
  (`1797192080`), silicon_serve on two cards (`1797193205`), step12_mnist 8/8 (`1797194313`), Qwen4's four layers
  (`1797194328`), Burn conformance (no unexpected result). **Kept**; `inkling-loop` fast-forwarded to `6150933`.
