# Qwen4's hyper-connections in a prefill chunk: one pass a read, one op a write

**Status:** spec, not built (2026-12-19). It targets the four hyper-connection sections as a whole, not step by
step. **Contract:** performance (ADR 0006/0008). Steps (b) and (e) change roundings and are held to Qwen4's recorded
agreement thresholds against the base model.

## What it costs today

The source is the dummy plan `cs-c256-l2048`: main `64b37a96`, `tp:0,1`, 40 layers, `Chunk{256,2048}`, steps 64,
`--blocks none`, `TT_SECTIONS=1`, card 0's chunk trace. The chunk is estimated at 303.6 ms.

| Section | Ops | Est. | GDDR read | GDDR write |
|---|--:|--:|--:|--:|
| `attn.in` + `mlp.in` (a block's read, 80 a chunk) | 1,200 | 50.0 ms | 16.4 GB | 4.8 GB |
| `attn.out` + `mlp.out` (a block's write, 80 a chunk) | 720 | 11.1 ms | 2.6 GB | 1.6 GB |
| **Together** | 1,920 | **61.1 ms (20.1%)** | 19.0 GB | 6.4 GB |

The residual is 4 streams of 2,048 features. At 256 rows a stream set `x` is `[256, 8192]` F32, 8.4 MB. The
low-rank width `R` is 256 (`QWEN4_35B_A3B.hc_lowrank`), and the weights are F32 (`hyper.rs`: "computed in F32, as the
reference's F32 model does").

**One read, as planned** (`attn.in`, 15 ops, ~625 µs):

| Step (`hyper.rs`) | Ops | Est. | Read | Note |
|---|--:|--:|--:|---|
| `GroupedNorm::forward`, sliced: per stream `x²`, mean, `rsqrt`, scale | 9 | ~139 µs | 36 MB | four column slices, each a pass |
| `Tensor::cat(normed, 2)` | 1 | 37 µs | 6.4 MB | a repack that grows with rows |
| `* (1 + w)` (the `add_scalar(1.0)` runs on every call) | 1 | 59 µs | 17 MB | |
| `down(xn) / S`, `silu` (K-block product, 64 units) | 1 | **189 µs** | **88 MB** | `B` (8192×256 F32, 8.4 MB) re-read per 32-row block |
| `up(m)` (R → 8192) | 1 | 51 µs | 12 MB | writes 8.4 MB |
| `sigmoid(up) * xn` | 1 | 98 µs | 26 MB | writes 16.8 MB |
| Mean of the 4 slices, `/S`, `inject(xn)`, `sigmoid`, `*2` | 1 | 51 µs | 19 MB | `inject` is fused here, across 120 units |

**One write** (`attn.out`, 9 ops, ~133 µs): `y * w_s` for each of 4 streams (4 SFPU ops plus 4 tiny repacks of
`w`'s column), `Tensor::cat(injection, 2)` (28 µs, 8.4 MB written) and `x + …` (59 µs).

A floor for the pair, at about 300 GB/s a card: one read moves `x` once (8.4 MB) and the weights once (~17 MB F32,
~8.5 MB BF16), and writes 2.1 MB, so about 60–90 µs. One write reads `x` and `y` and writes `x`, about 19 MB, so about
65 µs. That is ~12 ms a chunk for all 160, against 61 ms today.

## The steps, each priced by its own dummy plan once built

Each step's prediction comes from the op rows above. Each is then checked by a sectioned dummy plan at the same
conditions, after the T-S plans in the queue. Step (e) is the big one, and the steps are built together, not landed
one by one.

1. **(a) The norm as one op, its scale computed at load.**
   - Grouped RMSNorm (branch `grouped-norm`, `115e73e3`, gate `step359`: one op normalising each group of a row and
     scaling it) on the prefill path as well as decode.
   - `1 + w` is computed once at load, not by an `add_scalar` every call.
   - Removes 11 ops (the slices, the `cat` and the scale's separate pass) for one pass that reads 8.4 MB and writes
     8.4 MB.
   - **Predicted:** ~235 → ~55 µs a read, **−14 ms** a chunk. Card checks for `115e73e3` are held under the owner's
     direction on small wins (step359, step12, step305); they come back with this batch.
2. **(b) `xn` rounded once to BF16 for the products.**
   - `down`, `up`'s gate and `inject` read `xn` as `A`. Rounded once at the norm's pack, `A` halves.
   - The weights go to BF16 at load, which also halves the 8.4 MB `B` that `down` re-reads per block.
   - **Predicted:** `down` 189 → ~60 µs with (c), **−10 ms**.
   - **Contract:** a rounding change. Gated by Qwen4's agreement thresholds (`silicon_tp_qwen4`'s whole-model check
     against HuggingFace) and by the op's derived error bound against an F32 oracle (burn-flex).
3. **(c) `down` and `inject` as one product.**
   - Both read `xn` with K = 8192. As one product of N = 256 + 4 columns, `xn` is read once.
   - The review's claim that `inject` runs on one unit does not hold in this plan: it is fused into the 120-unit mean
     op.
   - The gain is the second read of `xn` and the separate epilogue. **Predicted: −2 to −3 ms.**
   - `B` held resident a unit, as #99 holds a page's `A`, is the alternative to (b)'s BF16 weights for the
     re-read. Take whichever the contract allows.
4. **(d) The write as one op, with no `cat`.**
   - `x[:, s·H:(s+1)·H] += w[:, s] · y` for the 4 streams as one element-wise op.
   - `y` is read as a row broadcast and `w`'s column `s` as a column broadcast, which R1's broadcast views (#107)
     already give an element-wise op. `x` is written in place, or once.
   - Removes 8 ops and the 8.4 MB `cat`. **Predicted:** ~133 → ~65 µs a write, **−5.5 ms**.
5. **(e) `up` with its epilogue: `sigmoid`, the gate by `xn` and the streams' mean in the product's pack.**
   - `mixed = Σ_s sigmoid(up(m))_s · xn_s / S` is written straight from the product, `[256, 2048]`.
   - This drops the 8.4 MB `up` output, the 16.8 MB `sigmoid·xn` pair and the mean's pass.
   - It needs a product epilogue that reads a second operand (`xn`) by the output's own tile and sums across N-blocks
     of 2,048 columns into one output block. That is a new epilogue kind, so it needs an L1–L3 sign-off before it is
     built.
   - **Predicted:** ~200 → ~70 µs a read, **−10 ms**.

**Together:** about −40 ms of the 61 (to ~21 ms). That is ~13% of the chunk's 303.6 ms and roughly half the floor
gap. The rest is (e)'s epilogue cost and the norm pass, which only a fused read op (norm, `down`/`inject`, `up`, mean in
one op) would remove. That one stays out of scope until (a)–(e) are measured.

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
