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
The c256/l4096 plan priced it at ~+10 ms for ten layers (topk 1.85 ms in all). The sorts measured 2.15–2.5 ms
**each** on the card *before* `d8ff868` (2026-12-17, on main). That commit made a sort one op a stage, and decode after
8,000 tokens went from 18.14 to 11.68 ms for one layer's three sorts (`1797524959`). So a 1,024-wide sort costs about
**0.35 ms** now. Four a visit is ~1.4 ms, ~0.9 s over an 8k prefill's 640 visits: real, but less than the core's
traffic (~1.2 GB a visit on each card; attention is replicated on both cards, so the wall is one card's, ~2.7 ms at
450 GB/s, ~1.7 s at 8k). Neither explains the ~18 ms a visit, so the screen (§2.1) measures it.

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
   - **A run-time live-block count, part of the design from the start** (§5 (b)). A chunk's key blocks past its last
     query row contribute nothing. The op takes a count, written with the chunk's inputs from its position, and blocks
     at or past it are skipped by the mover (no K/V reads) and by the kernel (no partial; the combine sees a −∞ max).
     That halves the core on average, with no extra traces.
     - **It goes in the shared op, not in Qwen4's call:** `attention_partials` already takes an optional list of block
       indices (`blocks`, Inkling's sliding-window visits).
     - **Inkling gains too:** its full-attention layers pass `None`, so they also attend to every block of the cache
       on every chunk.
     - **For an index list,** entries past the count are skipped the same way.
     - **Gate:** the count at 0, 1, a middle block and every block, against the op without it, bit for bit (a skipped
       block's partial is exactly the masked one's contribution: none). Negative control: a count one block short must
       fail.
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

## 5. On paper: two levers the screen will rank

**(a) The `k`-th value without a full sort.**
- **What it needs:** `chosen` needs each row's `budget/compress` = 512th largest group score, of 2,080 groups
  (`kth_largest`, `qsa.rs` ~238). That is the value only: ties are resolved after it, by position (`tied`, `cumsum`,
  `earliest`). The 512th largest *value* is unique, so any exact selection returns the same bits as the sort.
- **Today:** parts of 1,024 each keep their top 512 by sort (`topk`), and the survivors are sorted again. That is
  three 1,024-wide sorts and one 544-wide a visit, ~1.4 ms.
- **A threshold search:** the scores are ≥ 0 or −1 (incomplete groups), so their F32 bit patterns order like
  integers. Bisect the 32 bits of the threshold: each step is one fused op, `count(x >= candidate)` per row over
  `[128, 2080]`. That is 32 small ops, ~0.7 ms at 21 µs an op: about half today's cost, bit for bit.
- **One selection op,** if the screen says it matters: a row tile's 2,080 scores (32 rows × 2,080 × 4 B = 266 KB)
  fit a unit's L1, so the bisection runs inside one kernel. That is ~0.05–0.1 ms a visit, saving ~1.3 ms, ~0.85 s at
  8k.
- No new op is needed for the threshold form. The single op is a new op with its gate.
- **Built (2026-12-20): the single op** (`burn_tt::leave_out`), which also cuts the ties: decode -17.1% and 8k prefill
  -4.2% on four layers ([log](../learnings/performance-log.md#qwen4-35b-a3b-the-key-groups-a-query-leaves-out-chosen-by-one-op-four-layers-kept-2026-12-20-card-0)).

**(b) Keys past the current position.**
- **Today:** one trace, `Chunk{128, 8320}`, attends to all 8,320 positions on every chunk. On average about half are
  past the chunk's last row and fully masked, but the composition computes and reads them all: scores, mask, softmax
  and `pv`.
- **The composition can't skip them:** each op spans the row.
- **The flash form can.** Its key blocks are independent until the combine, so a block whose first position is past
  the chunk's last query row contributes nothing.
  - Skipping it at run time needs the chunk's position as a run-time value the mover reads: a "live blocks" count
    written with the chunk's inputs.
  - A block past it is skipped by the mover (no K/V reads) and by the kernel (no partial). That is the same mechanism
    as Inkling's unused expert pages (R1's predication), which needs a mover-side skip and a kernel skip.
  - No extra traces are needed.
- **Saves:** about half the core: ~1.5–3 ms a visit if the core is ~3–6 ms, ~1–2 s at 8k.
- **The indexer gains little:** its scores over groups past the position could skip in the same way (a K-limited
  product, ~0.1–0.3 ms a visit), but the sorts or the selection run over a fixed width.

**Order** (decided by the screen): if `attn.core` dominates, flash first, then (b) on top of it, which roughly halves
what remains. If `attn.index` dominates, (a)'s threshold form first: cheap, no new op.
