# Qwen4's hyper-connections in a prefill chunk: one pass a read, one op a write

**Status:** spec, batch 1 to be built (2026-12-19). It targets the four hyper-connection sections as a whole, not
step by step. **Contract:** performance (ADR 0006/0008). Batch 1 keeps today's arithmetic as far as it goes (one
exception, (a)'s division, see there). Batch 2 changes roundings and is held to Qwen4's agreement thresholds.

## What it costs today

The source is the dummy plan `cs-c256-l2048`: main `64b37a96`, `tp:0,1`, 40 layers, `Chunk{256,2048}`, steps 64,
`--blocks none`, `TT_SECTIONS=1`, card 0's chunk trace. The chunk is estimated at 303.6 ms.

| Section | Ops | Est. | GDDR read | GDDR write |
|---|--:|--:|--:|--:|
| `attn.in` + `mlp.in` (a block's read, 80 a chunk) | 1,200 | 50.0 ms | 16.4 GB | 4.8 GB |
| `attn.out` + `mlp.out` (a block's write, 80 a chunk) | 720 | 11.1 ms | 2.6 GB | 1.6 GB |
| **Together** | 1,920 | **61.1 ms (20.1%)** | 19.0 GB | 6.4 GB |

The residual is 4 streams of 2,048 features. At 256 rows a stream set `x` is `[256, 8192]` F32, 8.4 MB. The
low-rank width `R` is 256 (`QWEN4_35B_A3B.hc_lowrank`). The arithmetic is F32 (`hyper.rs`: "computed in F32, as the
reference's F32 model does"): the activations `x`, `xn`, `m` are F32. The products' weights are BFP8 in the plan
(its block questions' route is `Fp32 x Bfp8`), so `down`'s 8192 × 256 weight is 2.2 MB.

**One read, as planned** (`attn.in`, 15 ops, ~625 µs):

| Step (`hyper.rs`) | Ops | Est. | Read | Note |
|---|--:|--:|--:|---|
| `GroupedNorm::forward`, sliced: per stream `x²`, mean, `rsqrt`, scale | 9 | ~139 µs | 36 MB | four column slices, each a pass |
| `Tensor::cat(normed, 2)` | 1 | 37 µs | 6.4 MB | a repack that grows with rows |
| `* (1 + w)` (the `add_scalar(1.0)` runs on every call) | 1 | 59 µs | 17 MB | |
| `down(xn) / S`, `silu` (K-block product, 64 units) | 1 | **189 µs** | **88 MB** | `A` (`xn`, 8.4 MB F32) read once per output column tile (×8), `B` (2.2 MB BFP8) once per row tile (×8) |
| `up(m)` (R → 8192) | 1 | 51 µs | 12 MB | writes 8.4 MB |
| `sigmoid(up) * xn` | 1 | 98 µs | 26 MB | writes 16.8 MB |
| Mean of the 4 slices, `/S`, `inject(xn)`, `sigmoid`, `*2` | 1 | 51 µs | 19 MB | `inject` is fused here, across 120 units |

**One write** (`attn.out`, 9 ops, ~133 µs): `y * w_s` for each of 4 streams (4 SFPU ops plus 4 tiny repacks of
`w`'s column), `Tensor::cat(injection, 2)` (28 µs, 8.4 MB written) and `x + …` (59 µs).

A floor for the pair, at about 300 GB/s a card: one read moves `x` once (8.4 MB) and the weights once (~4.5 MB BFP8),
and writes 2.1 MB, so about 50–60 µs. One write reads `x` and `y` and writes `x`, about 19 MB, so about
65 µs. That is ~12 ms a chunk for all 160, against 61 ms today.

## The steps: two batches by contract

Each step's prediction comes from the op rows above, scaled per row to 1,024-row chunks, where prefill is heading. Each
batch is then checked by one sectioned dummy plan at the same conditions.

### Batch 1: today's arithmetic as far as it goes

1. **(b0), replaced by R3 (`docs/plans/operand-reuse.md`, dense products read each operand once).**
   - **Today:** `down` is `[rows, 8192] × [8192, 256]`, `A` F32 and `B` BFP8. `K` does not fit one chunk, so with no
     block answer (the dummy plans' `--blocks none`, the bench's `TT_MATMUL_BLOCK=auto`) it takes `Schedule::KBlocks`:
     one output tile a job, `K` in blocks, partials through GDDR. `A` (8.4 MB) is read once per output column tile
     (×8), and `B` (2.2 MB) once per output row tile (×rows / 32). Modelled: 8.4 × 8 + 2.2 × 8 = 85 MB against the
     plan's 88.1.
   - **The excess is `A`'s, and it is not hyper's alone:** `deltanet.in` (A × ~65 column groups) and `deltanet.out`
     (A × ~22) re-read `A` the same way. That is the R3 item, whose options are a BF16 `A` (ADR 0006's inference
     default), `A` read once and shared across its column groups, and split-`K` for `K ≫ N` like `down`. It is
     priced there, not here.
2. **(a) The norm as one op, its scale computed at load. Built; card checks pending.**
   - **What exists:** `115e73e3` (branch `grouped-norm`) is built and gated on ttsim (`step359`, smoke entry):
     - `Session::grouped_rms_norm` runs `row_statistic_apply`'s programs over each 2,048-column group of a tile row.
       It reads the group where it lies (`READ_RUN` from the group's first tile), with gamma's tiles under the group.
     - `burn_tt::grouped_rms_norm` is the model-level hook (card, mesh, two cards, ttsim engine).
     - `GroupedNorm::forward` takes it first, at **any row count**, so prefill as well as decode. Groups that aren't
       whole tiles return `None`, logged once.
   - **Left to do:**
     1. **`1 + w` at load:** today `forward` computes `weight.add_scalar(1.0)` on every call, one SFPU op a read, 80 a
        chunk, ~21 µs each by the op term. Fold it into the stored scale once: `GroupedNorm` keeps `scale = 1 + w`,
        set when the weights are loaded or quantized (`storage_plan`), and `forward` reads it.
     2. **Bring the branch to main** (it's on `65a6345c`).
     3. **The held card checks:** `step359`, step12 reduced and `step305_qwen4` on card 0.
   - **Bits:** the hook divides by the root, where main's composition multiplies by the reciprocal. `115e73e3`
     changed the composition to divide too, so card and host agree bit for bit. Against today's main it is a
     rounding change inside the norm, under the performance contract, held to Qwen4's agreement thresholds with
     batch 1's run.
   - **Predicted** (pricing with ~0.20 µs a read and 21 µs an op): 11 ops a read become 1, so −210 µs of op time a
     read, and the slices' reads go. About **−17 to −20 ms a 256-row chunk**; per row, about the same at 1,024.
3. **(c) `down` and `inject` as one product: dropped.** By time it gains nothing: `inject` is already fused into the
   120-unit mean op, and the merged product reads `xn` in one-tile entries either way (census `auto-picks.md`).
4. **(d) The write as one op, with no `cat`.** `x'[:, s·H + h] = x[:, s·H + h] + w[:, s] · y[:, h]` for the 4 streams.
   - **Today:** 9 ops a write: 4 one-column repacks of `w`, 4 products `y · w_s` (each writes 2.1 MB), the `cat`
     (8.4 MB) and the add.
   - **As one element-wise op over `x`'s `[t, S·H]` tiles,** each output tile column `c` needs two operands that
     aren't plain broadcasts:
     - `y`'s tile column `c mod (H/32)`: `y` repeated `S` times across the columns, a **column-periodic** read.
       `READ_RUN` already reads by period (`tt_isa::dm::record`).
     - `w`'s column `c div (H/32)`, broadcast across the tile's 32 columns. With `w` laid so stream `s` sits in
       column 0 of tile column `s` (one small repack of `[t, S]` to `[t, 32·S]`, the four tiny repacks merged into
       one), this is a **column-block** read: tile column `c div (H/32)`, broadcast from column 0, which the
       unpacker's column broadcast already does.
   - **The change:** both are views over a split column dimension, `[t, S, H/32]`.
     - `y`'s strides are `(row, 0, 1)`; `w`'s are `(row, 1, 0)` with the column broadcast.
     - This extends R1's `Strided` views (#107), which today take a zero stride on a whole dimension, to a column
       dimension split in two.
     - The element-wise op reads each with `READ_RUN` by period or by block, and `x + w ⊙ y` becomes one fused op of
       two operations.
   - **Bits:** the same products and the same sum as today's `y · w_s` then add, in the same order, so it is bit
     for bit against the composition.
   - **Gate:**
     - a ttsim gate against the composition, bit for bit, at Qwen4's widths and at ragged rows;
     - negative controls: `w`'s columns swapped, and `y`'s period off by one tile;
     - smoke entry; step12 on card 0.
   - **Predicted:** 9 ops → 2 (the `w` repack and the fused write): −147 µs of op time a write, and ~25 MB moved
     against ~50. About **−12 to −14 ms a 256-row chunk** (80 writes).

**Batch 1 by time** (a and d): about −30 to −34 ms a 256-row chunk, against ~−41 to −46 in the census's ranking with
the merged product. On the card, expect less: the census's own figures are a model.

### Batch 2: a rounding change, with its agreement run

5. **(b) `xn` in BF16 for the products** (the weights are BFP8 already). This halves `A`, the operand the products
   re-read. It is gated by Qwen4's agreement thresholds on two cards (shared with #114's agreement run) and by the
   op's derived bound against burn-flex in F32. It folds into R3's option (1), a BF16 `A` for every dense projection.

### Held: (e)

6. **(e) `up` with `sigmoid`, the gate by `xn` and the streams' mean in its epilogue.** This is a new epilogue kind
   (a second operand read by the output's tile, a sum across N-blocks), predicted at about −10 ms at 256 rows. It is
   decided from batch 1's measured numbers.

### Per row

| | ms a row, 256-row chunks | ms a row, 1,024-row chunks | an 8,192-token prefill at 1,024 rows |
|---|--:|--:|--:|
| Today | 0.239 (61.1 ms a chunk) | ~0.25 (`down`'s re-read grows with rows) | ~2.0 s |
| After batch 1 (a, c, d) | ~0.15 | ~0.16 | ~1.3 s |
| After batch 1 and R3's fix for `down`'s `A` | ~0.11 | ~0.085 | ~0.7 s |
| Floor (one pass a read, one op a write) | ~0.045 | ~0.04 | ~0.33 s |

Hyper-connections alone are therefore about 2.0 s of an 8k prefill today, two thirds of M2's 3 s. Batch 1 brings them
to ~1.3 s, and R3's `down` to ~0.7 s.

## Gates

- **Same bits** where the contract doesn't change, against today's composition on the dummy device (digests) and
  ttsim:
  - (a)'s norm against the sliced norm;
  - (c)'s fused product against the two products;
  - (d)'s write against the `cat`.
- **(b) and (e):** the op's derived bound against burn-flex in F32, and the model's agreement thresholds on two
  cards.
- **Negative controls:**
  - a stream's scale off by one group in (a);
  - `w`'s columns swapped in (d);
  - the mean's divisor dropped in (e).
- A sectioned dummy plan per step: the section's ms and GDDR bytes against the table above.
- On the cards, the batch together: a 4-layer screen on card 0 first, then one whole-model 8k run on two cards.

## Open

- Whether `inject`'s 4-column product inside the fused mean op is well placed at 1,024-row chunks. Read it from the
  c1024 plans.
- Decode: a decode step's hyper read is 1 row. Steps (a), (b) and (d) apply unchanged. Step (e)'s epilogue matters
  less there.
