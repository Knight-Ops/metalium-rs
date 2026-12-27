# Inkling 2 Mini: attention by head over two cards

An unscheduled design; nothing of it is built. On two cards Inkling deals only its routed experts. Every attention
projection is read whole on both cards at each of the 48 layer visits, and each card holds the whole KV cache. Dealing
attention by head, as the Llama family already does ([two cards](../guide/multi-card.md)), lowers the bytes a decode step
must read.

## What it is worth

Per visit at BFP8, and how it would split:

| Weight | Shape | MB a visit | Split |
|---|---|--:|---|
| `wq_du`, `gate_attn` | [3072, 2304] | 7.52 each | columns by query head (12 a card) |
| `wk_dv`, `wv_dv` | [1024, 2304] | 2.51 each | columns by key/value head (4 a card, serving that card's 12 query heads) |
| `wo_ud` | [2304, 3072] | 7.52 | rows by query head |
| `wr_du` (relative position) | [384, 2304] | 0.94 | columns by head |
| `attn_sink_proj`, `weight_proj` | small | 0.06 and less | columns by head |
| controllers, router, norms | | about 2.5 | replicated |

Predictions, none measured:

- **Decode:** 0.69 GB less a card a step. The floor at 487 GB/s goes from 8.71 to 7.30 ms, paid for with one more
  exchange a visit (+0.13 ms). At the data rate the step reached when this was estimated, about 5% of a 56.7 ms step.
- **KV cache:** halved on each card.
- **Prefill:** about 12% of a 128-row chunk, more at long context, where the bias and the scores grow with the length.

**Stop if** decode gains under 1%, prefill loses over 1%, or the model leaves its agreement thresholds.

## What must be built

`TpEngine` already has these by head: products, RoPE, a cache's row writes, decode attention, a chunk's composed attention,
and row-parallel `o` with one exchange. Inkling's attention also needs per-card forms of:

1. a row op over whole heads of a split tensor (`l2_clip` of `q` and `k`, `unit` of `v`);
2. a per-column vector dealt like its weight (`q`'s clip scale);
3. the short convolutions on `k` and `v`, their state placed by heads, including the full layers' dynamic taps;
4. the scatter that stores `k` and `v` into a cache placed by heads;
5. the banded position bias, and attention with a bias and sinks (refused by name for a cache placed by heads);
6. **row-parallel products over more than 32 rows** of `A`, since Inkling prefills in longer chunks. The partials cross as
   whole tiles: 1.18 MB a card a visit at 128 rows, about 1.5 ms a chunk. Every dense model would gain from this one.

Then `Inkling::place_split`, composed with `place_experts`. Everything after `wo` stays replicated.

**Checks:** each form bit for bit against one card on the dual-chip simulator, with a head-placed tensor read by an op that
has no form as the refused case; a toy model in the `TT_ROW_PARALLEL=halves` order; `silicon_tp_inkling`'s two gates; a
prefill at long context, whose composition reads the cache by a repack, which a head-placed cache refuses.
