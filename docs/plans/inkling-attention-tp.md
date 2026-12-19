# Inkling 2 Mini: attention by head over the two cards

Status: **spec, 2026-12-19, not built.** Build after routed-only reads ([compute-bound-prefill.md](compute-bound-prefill.md),
"Decode's byte list"). Owner: the Inkling session. Gates `step364`, `step365`, and `silicon_tp_inkling`'s two.

## Why

Inkling on two cards today deals only its routed experts by id (`Inkling::place_experts`,
[tensor-parallelism.md](tensor-parallelism.md) T5). Everything else is replicated: each card reads the whole of
every attention projection on every visit and holds the whole KV cache. Decode is bytes-bound. A step reads 8.27 GB a
card today against a floor of 4.24 GB (profile `1797655780`). This change lowers the floor itself:
`roofline.py`'s `moe_decode` assumes the rest replicated.

Per visit, at BFP8 (`roofline.py`'s `inkling()` shapes; 48 visits a step):

| Weight | Shape | MB a visit | Split |
|---|---|--:|---|
| `wq_du` | [3072, 2304] | 7.52 | columns by query head (12 a card) |
| `gate_attn` | [3072, 2304] | 7.52 | columns by query head |
| `wk_dv`, `wv_dv` | [1024, 2304] each | 2.51 each | columns by key/value head (4 a card; a card's 12 query heads are its 4 groups) |
| `wo_ud` | [2304, 3072] | 7.52 | rows by query head (row-parallel, the Megatron layout) |
| `wr_du` (relative position) | [384, 2304] | 0.94 | columns by head (16 a head) |
| `attn_sink_proj` | [24, 2304] | 0.06 | columns by head |
| the full layers' `weight_proj` (dynamic conv taps) | [32, 2304] | small | columns by key/value head (4 taps a head) |
| controllers, router, norms | | ~2.5 | replicated (small) |

**Prediction (big-bet rule):**
- **Decode bytes:** −0.69 GB a card a step. The floor at 487 GB/s goes from 8.71 to 7.30 ms (from 7.27 before one
  more Ethernet round a visit, +0.13 ms). At today's measured data rate (~225 GB/s) that is ~3.1 ms of the 56.7 ms
  step (~5%).
- **KV cache a card:** halved, 0.20 → 0.10 GB at 1k context and 0.44 → 0.22 GB at 8k (−0.45 ms of floor at 8k). Half
  the cache's GDDR is freed for chunks.
- **Prefill:** the per-head work halves on each card. At 128 rows and cache 1,024 the per-head sections are attn.bias
  78.8, attn.scores 65.4 and attn.qkv 54.6 ms of an 848 ms chunk (profile `1797655780`), so ~−100 ms a chunk (~−12%),
  more at long context, where the bias and scores grow with `n`.
- **Chunk-size wall:** at 8k context `broadcast/expand` (38%) and reshapes (24%) of 1.36M entries a row are mostly
  attention-shaped (`[heads, t, n]`). Halving them per card should take the row ceiling from ~370 toward ~500 rows
  (an estimate; a plan measures it, S4).
- **Kill line:** decode under 1% faster (ABBA, same build), prefill slower by more than 1%, or the model outside its
  agreement thresholds (ADR 0008). The row-parallel `wo` changes the summation order, so on the performance contract
  the result is held to the base model, not to bits. The BFP4 gate keeps bits against its one-card oracle run in the
  same halves order (`TT_ROW_PARALLEL=halves`).

## What already exists

The engine ([`burn_tt::tp`](../../crates/burn-tt/src/tp.rs), T4 items 13a and 14) runs the 1.7B's decode with
**attention by head**:
- `q`, `k` and `v` are dealt by head (`place_split_units`).
- The KV cache is placed by heads (`place_heads`).
- These run on each card's heads with no exchange: RoPE, the cache's cast and row writes, decode attention
  (`attention_rows_into`), and a chunk's composed attention (scores held as each card's valid rows).
- `o` is row-parallel: one exchange of F32 partials, and the halves are added on both cards, card 0's first.
- Element-wise ops on alike splits stay split.
- Any other op reading a split or head-placed buffer is **refused by name**.

Inkling's attention uses ops the 1.7B does not, so most of the work is giving those ops per-card forms.

## What Inkling's attention runs (decode, `inkling.rs` `Attention::forward`, sections `attn.qkv` .. `attn.out`)

| Step | Op | Per-card form today? |
|---|---|---|
| `q = project(x, wq) * q_l2_clip.scale` | product, element-wise | product yes; the scale's own split (a per-column vector dealt like `wq`) is new |
| `l2_clip(q)` per head, `log_scaled` (`tau`) | row reduction over a head's 128 columns; element-wise | **new**: a row op over whole heads on a split tensor |
| `k = k_sconv(project(x, wk))`, the same for `v` | the short-conv window (`cat([state, x])`), `conv_state_shift`, taps product-sum; the full layers' dynamic taps from `weight_proj` | **new**: depthwise and channel-local, so each card convolves its own channels, with its state placed by heads |
| `l2_clip(k)`, `unit(v)` per head | row reductions over whole heads | **new** (as `l2_clip(q)`) |
| `kv.store(k, v)` | `float_cast + float_scatter_nd` into the slot | **new**: a scatter into a cache placed by heads (the 1.7B's row writes are the model) |
| the position bias (slice 10's band: Toeplitz product, `select`) | per head, `[heads, t, n]` | **new**: per-head data, so it splits by head with no exchange |
| `attention/sinks` (the flash form with sinks, `attention_sinks.rs`) | per head | **new**: as `attention_rows_into`, each card its heads |
| `gate_attn`: `sigmoid(project(x, gate_attn)) * context` | product split by head; element-wise on alike splits | yes, once both are split alike |
| `project(context, wo)` | row-parallel product, one partial exchange | yes (`RowParts`), **at most 32 rows of `A`** (below) |
| `attn_sconv` (after `wo`, over hidden) | replicated | yes (after the sum) |

So a visit gains one exchange, `wo`'s partials (one F32 row a card in decode). Its `A` is read where it lies. The
attention's inputs (`attn.in`: the block residual's mix, message gates and norms) and everything after `wo` stay
replicated.

## Prefill: chunks over 32 rows

A row-parallel product refuses more than 32 rows of `A` today (tensor-parallelism.md, open item "Prompt chunks over 32
rows"), and Inkling prefills in 128-row chunks. Lifting it needs two things:
- The partials as whole tiles: 17–32 rows already are.
- The chunk's attention by head.

A 128-row chunk's `wo` partials are 128 x 2304 x 4 B = 1.18 MB a card a visit, 57 MB a chunk. Over a link at ~37 GB/s
that is ~1.5 ms of an ~850 ms chunk. The exchange list must hold a chunk trace's 48 extra exchanges (E1's list:
1,024 pieces, 512 entries; check in S0).

## Phases

- [ ] **S0 (host):**
  - Catalogue every op of the decode `Step` and the `Chunk { c: 128 }` trace that reads a per-head tensor (a
    `TT_SECTIONS=1` plan, sections `attn.qkv`, `attn.kv_write`, `attn.bias`, `attn.scores`, `attn.out`).
  - Mark each op as covered by the engine's split forms or new. This table becomes the S1 list.
  - Count the chunk trace's exchanges against E1's list capacity.
- [ ] **S1 (burn-tt `tp`, tt-kernels where needed): per-card forms** for the new ops above:
  - a row op over whole heads (`l2_clip`, `unit`);
  - the short convolution on channels placed by heads, its state included;
  - the scatter into a cache placed by heads;
  - the banded position bias and `attention/sinks` on each card's heads;
  - per-column vectors dealt like their weight.

  Gate `step364` (ttsim dual chip): each form bit for bit against one card. The negative control is a head-placed
  tensor read by an op without a split form, refused by name. A mismatched split (key/value heads not aligned with
  their query groups) is also refused.
- [ ] **S2 (tt-models): `Inkling::place_split`.**
  - Attention by head and `wo` by rows; the KV cache, conv states and the dynamic taps placed by heads.
  - It composes with `place_experts`.

  Gate `step365` (ttsim dual chip, `TOY`): a decode step and a 32-row chunk, bit for bit against `TtBackend`'s
  one-card oracle in the halves order.
- [ ] **S3 (burn-tt `tp`): row-parallel products over more than 32 rows,** and the composed chunk attention's per-card
  form at Inkling's shapes. `step365` grows a 128-row chunk. The open item in tensor-parallelism.md closes here, for
  every model.
- [ ] **S4 (silicon, both cards):**
  - `silicon_tp_inkling`'s BFP8 agreement (the thresholds) and BFP4 bit for bit (the halves oracle).
  - Decode ABBA against main.
  - The 8k prefill at bench8k's conditions against M2.
  - A plan at cache 8,320 for entries a row and the chunk ceiling.
  - Trace GDDR a card.
  - Record the result in the scoreboard and log, with the contract stated.

## Risks and checks

- **Head alignment:** each card holds 12 query heads and their 4 key/value heads. `place_split_units` with units of a
  group (3 x 128 columns) for `q`/`gate_attn` and a head (128) for `k`/`v` gives that, as the 1.7B's units do.
- **The busiest card:** the attention split is even, unlike the experts (5.06 of 8 blocks a visit on the busier card),
  so it does not change which card is the busiest.
- **Prefill's long-context composition** (the cache read by a `repack`) is refused for a head-placed cache today
  (tensor-parallelism.md, "The other readers of a cache split by heads"). Inkling's banded bias and flash path must not
  meet it. S0 checks which path a chunk at cache 8,320 takes.
- **Numerics:** the attention itself is per head and unchanged. Only `wo`'s `K` order changes, two halves summed card
  0's first, as the 1.7B and the experts' `down` already do.
