# Qwen4's full-attention layers in prefill: Inkling's flash op, and the QSA indexer measured first

**Status:** spec, not built (2026-12-19). It adopts the flash attention the owner approved for Qwen4 on 2026-12-15
("Qwen4 adopts it, QSA needs its arbitrary-mask path"), reusing R0's op (`burn_tt` `attention_partials`, Inkling's
flash) instead of a new one. **Contract:** performance (ADR 0008). Flash changes the softmax's summation order, so it is
held to Qwen4's agreement thresholds; the reference contract keeps the composition.

## 1. What runs today

Card numbers (layer screen `1797719367`, 8,192 tokens, 128-row chunks, an 8,320-position cache, card 0; projected 11%
above the measured 47.76 s, so approximate):
- a full-attention layer takes ~2,171 ms of the prefill;
- a DeltaNet layer takes ~1,018 ms;
- so at most ~1.15 s a layer is attention-specific, ~11 s over the ten layers.

**The core is a composition.**
- `GatedAttention::forward_fixed` (`qwen35.rs` ~519-588) calls Burn's `attention(q, k, v, mask)`, with the query's
  groups folded into the rows: `q` is `[1, 2, 8·t, 256]` and the mask `[1, 1, 8·t, len]` (QSA's skipped keys OR'd in,
  `qwen4/model.rs` ~1006-1015).
- burn-tt's `attention` (`ops.rs` ~6342) takes its fused form only for a one-row mask (`attention_rows`), so a chunk
  composes it. That is seven ops: `qk`, scale and mask fill, a four-op softmax, then `pv`.
- `attention_partials` and #111's named refusal are reached only from Inkling's `attention_sinks`. Qwen4 never calls
  them, so nothing was printed.

**Its cost follows the whole cache, every chunk.**
- The run had one chunk trace, `Chunk{128, 8320}` (`TT_GEN_PREFIXES` empty), so every chunk attends to all 8,320
  positions.
- Per layer and chunk at 128 rows:
  - the scores, `[2, 1024, 8320]` F32: 68 MB;
  - the mask, `[1, 1, 1024, 8320]` (a bool stored as F32 tiles): 34 MB;
  - QSA's skip, 4.3 MB before its 8× repeat.
- About 1.2 GB is moved a layer a chunk by the attention ops and the mask's repeat and OR.

**The QSA indexer** runs on every chunk once the cache passes `dense_limit` (2,051), so at 8,320 it runs on all 64
chunks, the first included:
- `[512, 2080]` scores;
- ~10 ops on `[128, 2080]` (`chosen`);
- `kth_largest`'s sorts: three of 1,024 and one of 544 a layer a chunk (`qsa.rs` ~238, `SORT_AXIS`);
- the `[1024, 8320]` mask built from them.

At a 2,048 cache the indexer doesn't run (no rows in `cs-c256-l2048`'s `attn.index`), so no plan has priced it at 8k.
The c256/l4096 plan priced it at ~+10 ms for ten layers. But it put topk at 1.85 ms in all, while sorts measured
2.15–2.5 ms **each** on the card before `d8ff868`. Unpriced, the sorts are the prime suspect for the part of the
~1.15 s that the core doesn't explain.

## 2. The change

1. **Measure first, on one card** (the few-layer screen, #123, `TT_GEN_LAYERS`):
   - one full-attention layer at 8,192 tokens, sectioned (`TT_SECTIONS=1`);
   - `attn.core` against `attn.index`, the sorts on their own.
   - This splits the ~1.15 s by cause before either fix is built. If the indexer's sorts dominate, they come first:
     a top-k by `kth_largest` over 2,080 groups needs no full sort.
2. **The flash op for the core**, through R0's `attention_partials`:
   - **Mask:** QSA's mask passed as `[1, 1, t, len]`, which the op already takes. That drops the 8× repeat.
   - **A bias-free, sink-free variant:** the op requires an F32 bias `[b, kv, m, l]`, and a zero bias would be a
     68 MB read. A `-inf` sink already works.
   - **Length block:** `FixedShapeDecoder::length_block` returns 256 for Qwen4, as Inkling's does, so the cache
     becomes 8,448 in 33 flash blocks. At 8,320 it would be 65 blocks of 128, whose partials are twice the scores'
     size at `dv` = 256.
   - **A switch by length** in `forward_fixed` (shared with Qwen3.5, which keeps the composition). The gated output
     needs nothing: it applies after.
   - **L1 fit at `head_dim` = 256:** checked on ttsim. A refusal is named (#111).
3. **Gates:**
   - the op against the composition on ttsim, within its derived bound (flash reorders the sum), with QSA's mask;
   - negative control: the mask's rows shifted by one must fail;
   - `step305_qwen4`;
   - Qwen4's agreement run (top-1, top-5, PCC), never loosened.

## 3. Predicted, at 8k

The basis is Inkling's card gain from R0 (its full layers 2,258 → 1,251 ms), scaled by the scores' size, and the
traffic.

| | a layer a chunk | an 8k prefill (10 layers, 64 chunks) |
|---|--:|--:|
| Upper (Inkling's gain per visit, scaled to Qwen4's 68 MB scores) | ~10 ms | ~6 s |
| Lower (traffic: at GQA 8:1, `head_dim` 256 and 32-row jobs each tile re-reads the cache's K/V, ~545 MB a layer a chunk; ~200 small ops of per-block combine at 33 blocks) | ~2–4 ms | ~1.5–2.5 s |

Against 47.76 s, that is −3% to −13%. The indexer's share is not in it, and §2.1 measures it.

## 4. Order

1. The sectioned one-layer screen: a card measurement, no code.
2. Whichever of the indexer's sorts or the core dominates: a top-k without a full sort, or the flash adoption.
3. The other.

This is ahead of #122's (d) (−12 to −14 ms a 256-row chunk), because at 8k the attention layers are ~40% of the
prefill.
