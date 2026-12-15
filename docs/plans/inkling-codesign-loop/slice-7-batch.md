# Slice 7: batched (N6, N4c, DSpark's chunk path)

Status: **landed in part 2026-12-15**: the fresh start kept, the chunk plan's re-split and N6 killed, N4c not built.
The owner waived the spec's sign-off ("just go ahead and measure it, implementing it if it passes the required
gates", 2026-12-15). First slice under the batched verification protocol ([inkling-codesign-loop.md](../inkling-codesign-loop.md)
section 5): one two-card B A A B with every item on against every item off, leave-one-out where the batch missed.

## Items

| Item | What | Crates | Knob (deleted) | Structural gate |
|---|---|---|---|---|
| Fresh start (DSpark priority) | A decoder with recurrent state starts a prompt in its own pass (`FixedShapeDecoder::has_fresh_state`, `fresh_state`, `chunk_continued_with`); the traced generator captures `Key::Fresh` once and replays it before a prompt's first chunk; Inkling's chunk trace no longer zeroes its 192 convolution states by a mask on the chunk's start | `tt-models` | `TT_SLICE7_FRESH` | `inkling::a_prompt_started_apart_is_the_chunk_that_resets_bit_for_bit` (flex, control: continued chunks over a dirty cache differ); tokens identical |
| Chunk plan re-split (DSpark priority) | `Session::apply_plan` re-splits a depth-1 transfer whose plan rewrite outgrew `TRANSFER_SIDE_MAX` (the probe: `row gather list`, ops 3856/3868, 40 writes fanned to 8 holders = 320), so the prefill chunk's planned capture is not refused | `tt-kernels` | `TT_SLICE7_RESPLIT` | refusal gone (`planned capture was refused` 1 -> 0); unit test of the split |
| N6 (the message gates' cats) | Slice 3's cat product (the product reads its concatenated `A` from the pieces' packed twins), the second piece laid from the next tile (`PackedRow::gap`): whole-tile reads, no seam | `tt-kernels`, `burn-tt` | `TT_CAT_PRODUCT` | `step330_cat_product` bit for bit the joined product on ttsim (control caught); the gates' cats 95 -> 4 |
| N4c (the scores' reads) | Not built: the scores already read their runs by column (channel runs, kept 2026-12-10); no cheap mechanism beyond one unit's read rate | - | - | - |

## Results (2026-12-15, two cards, performance contract, BFP8 experts)

Bounds first: N6 after slice 6, the cats left out (`TT_PROBE_CACHE=lastcat`): -1.693 ms (-2.80%), B A `1797311883` /
`1797312268`. The refusal probe (`1797311537`): the two transfers above.

| Run | Decode (ms) | 56-token prefill (ms) | Runs |
|---|--:|--:|---|
| Batch: all on (B) against all off (A) | 59.865 against 60.391: **-0.526 (-0.87%)**, apart | 2,121.2 against 2,203.6: **-82 (-3.74%)** | `1797314130`-`1797315003` |
| Leave-one-out: re-split on (B) against off (A) | +0.066 (+0.11%), overlap | 2,121.0 against 2,084.0: **+37 (+1.8%)** | `1797316071`-`1797316932` |
| Landing candidate: the fresh start alone | 60.400 against 60.317: +0.083 (+0.14%), overlap | 2,082.8 against 2,203.5: **-120.7 (-5.48%)** | `1797317561`-`1797318451` |

Tokens identical in every run (`aff9739b`). Profile with everything on (`1797315378`): `cat_matmul` 20.9 us a gate
against the plain product's 19.3; the gates' `float_cat | native repack` 10-14 us each gone.

**Decisions:**
- **Fresh start: kept** (landed `bbe91e8`, knob deleted). Prefill -5.48% alone, decode unchanged; a verify
  chunk (DSpark) no longer pays the resets.
- **Re-split: killed** (+1.8% prefill): the chunk's plan fans writes out to every holder and loses. Failed-approaches row.
- **N6: killed** (-0.87% decode, under the 1% line; nothing left to trim but 1.6 us a product). Failed-approaches row.
- N6's and the re-split's code stays on `opt/slice-7-killed` (`51c78d7`), never merged.

Gates (at the landing commit, the knob deleted): the `slice` set passed, step278_inkling 12/12 (run 1797318861),
silicon_tp_inkling 2/2 (1797322376), qwen4_four_layers 1/1 (1797323488); and silicon_serve_two_cards 1/1 (1797323722),
since the traced generator changed. Not run: step12_mnist and conformance (no arithmetic, routing or burn-tt change);
one-card timing (two cards decide).
