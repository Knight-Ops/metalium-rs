# Sparse attention over a long cache: how to use it for a model

For a model whose attention reads a chosen few of the cache's positions (Qwen4's QSA today). The decision and its reasons
are [ADR 0009](../adr/0009-sparse-attention-gathers-its-chosen-keys.md). The code is `tt_models::chosen_keys`.

## What a model supplies

A score for each block of the cache and query, `[t, blocks]`, F32, higher is better. A block is 2, 4, 8 or 16 positions that start at a
multiple of its size. How the scores are made is the model's own; in Qwen4 it is a product of the query with a cached key a
group (`QsaIndexer::scores`).

## The decode step

```rust
// Once a step. `visible`: how many positions the query sees, `[1]`, on the card.
let step = ChosenKeys::new(visible, len, block, k);

// In each layer:
let write = cache.step_write_rows(position, len);         // a write with no mask as long as the cache
let keys = write.write(cache_k, new_k);                    // first, so the query's own block holds its key
let values = write.write(cache_v, new_v);
let ids = step.choose(scores);                             // [1, _]: the k best blocks, and the query's own
let k = step.gather(write.layout(), keys.clone(), &ids);   // [1, kv_heads, step.rows(), head_dim]
let v = step.gather(write.layout(), values.clone(), &ids);
attention(q, k, v, Some(step.skip()), ..)
```

`GatedAttention::forward_fixed` does the last part for the Qwen family: pass it `Reads::Chosen(&step, ids)`.

Everything stays on the card, so it traces, and a replay chooses anew at every position. `step.skip()` and the ids of the
query's own block come from the position alone and are made once for all layers.

## A prompt chunk

The same choice, a row a query, and one op that reads each row's blocks as it attends them:

```rust
// A cache laid by block, chosen when the cache is made.
let layout = CacheLayout::for_chosen_blocks(kv_heads, head_dim, block);
// Once a chunk, if `burn_tt::attention_chosen_runs(device, shape, dtype)`; else mask the cache as below.
let chunk = ChosenKeys::new(visible, len, block, k);       // `visible`: `[t]`
let (write, _) = cache.chunk_write_rows(start, t, len);    // no `t x len` mask
// In each layer, after the writes:
let ids = chunk.choose(scores);                            // [t, _]
let y = burn_tt::attention_chosen(q, [keys, values], &ids, chunk.skips(), scale);
```

`GatedAttention::forward_fixed` takes `Reads::Chosen` for a chunk as for a step.

**Ask `attention_chosen_runs` first.** Off the card, under the reference contract and for a shape that does not fit a unit, the
op composes a gather of every row's keys, `t` times a step's memory. There the masked form is the right one
(`burn_tt::leave_out`, `chosen_keys::chosen`, `Reads::Prefix`), as `Qwen4::fixed` shows.

**Short caches keep the mask.** Reading each row's own keys costs about the same at any context, and more than one dense pass
over a short cache. The two cross near 16,384 positions for Qwen4 (below), so it lays a cache by block, and reads its chunks so,
from there on (`qwen4::model::BLOCKS_FROM`; `Qwen4::set_blocks_from` moves it, for gates that compare the two ways). Another
model has its own crossing: measure it.

**The layout.** `CacheLayout::Blocks` puts `block` positions of a head in one tile, position by position. Nothing reads that
tensor as it lies: `FixedWrite::write` and `FixedWrite::attended` translate, so a decoder's dense path does not change, but for
one copy of the prefix a pass. It holds one sequence.

## What it needs

| | |
|---|---|
| `len` and the cache's length | multiples of `block`, `len / block` more than `k` |
| `k` | 1 to 2,047 |
| cache | a step: any layout, F32 or BF16; a chunk: laid by block, `block x head_dim` = 1,024 |
| scores | F32, `blocks` a multiple of 32 for the card's op; any other width composes from sorts |
| queries | a step's one, or a chunk's rows; query heads a key/value head 1, 2, 4, 8 or 16 |

Below about `k block` positions every block is chosen: run the attention densely there, as Qwen4 does up to
`dense_limit()`.

## The two operations alone

- `burn_tt::wide_top_k_ids(scores, limits, k)`: `[rows, k]` ids, ascending, each row by its own count of scores that count.
  Up to 16 of a row, `burn_tt::top_k_ids` is the cheaper op.
- `burn_tt::select_blocks(table, ids, block)`: the rows of any table by blocks.

Both return `None` on a backend other than ours, and `chosen_keys` then composes the same result from Burn's operations, which
is how burn-flex checks it.

## How the choice works on the card

`tt_kernels::sfpu::choose_ids` is one job, `tt_kernels::wide_top_k` a level of the tree:
1. The reader brings up to 6,144 scores into `Dst`.
2. The SFPU finds the `k`-th largest by bisection, a bit a round over all 32 bits of the key, then which of its equals are
   chosen, and leaves a flag a place. It cannot bring the chosen together: where one goes depends on every flag before it.
3. The writing mover does that in L1 (`op::COMPACT`, `tt_isa::compact`), then writes the short row out.

Gates: `step434_wide_top_k` (one, two and three levels), `step435_select_blocks`, and `chosen_keys`' own tests against the
masked attention.

## Measured

Card 1, 2026-12-23, performance contract. Qwen4-35B-A3B's first four layers (one of them attention), a decode step after a
prompt of 8,192 tokens, traced, median (`qwen4_traced_generation`, 1,024-row chunks):

| Context | Masked, whole cache read | Chosen rows gathered |
|---|---|---|
| 9,216 | 8.39 / 8.44 ms (`1798045865`, `1798045922`) | 8.42 / 8.38 ms (`1798045679`, `1798045979`) |
| 24,576 | 8.99 ms (`1798044685`) | 8.46 ms (`1798044480`) |
| 32,768 | 13.39 ms (`1798044256`) | 8.53 ms (`1798044039`) |
| 131,072 | 34.79 ms (`1798043725`) | 8.55 ms (`1798046035`) |

The 24,576 and 32,768 rows were taken before a gather shared its tiles evenly over the units (below).

**A prompt chunk**, the same four layers, 1,024 rows, card clock (`--profile`), median:

| Context | Masked, whole cache | Chosen blocks read |
|---|---|---|
| 9,216 | 90.67 ms (`1798058916`) | 99.36 ms (`1798056944`) |
| 16,384 | 101.44 ms (`1798059158`) | |
| 24,576 | 113.50 ms (`1798059441`) | |
| 32,768 | | 99.95 ms (`1798056689`) |
| 131,072 | 374 ms (`1798040040`) | 117.63 ms (`1798056400`) |

The operations alone, one row, `k` = 512 (`step434_wide_top_k`, `step435_select_blocks`, a trace of eight calls less one of
four, over four):

| Scores | Positions, in blocks of 4 | A choice |
|---|---|---|
| 2,304 | 9,216 | 77 us |
| 6,144 | 24,576 | 123 us |
| 8,192 | 32,768 | 167 us |
| 32,768 | 131,072 | 205 us |
| 65,536 | 262,144 | 243 us |
| 262,144 | 1,048,576 | 411 us |

A gather of 2,080 rows of 512 BF16 columns in blocks of 4 takes 36 us, from a table of 8,192 rows or of 131,072.

At 9,216 positions, an attention layer: the attention reads 119 us less, the gathers cost ~100 us (two at 45 each, before
the even split) and the choice 68 (profiles `1798044979`, `1798045202`).

**A gather's tiles are shared evenly over the units** (`index::select_width`): a job a tile row left 55 of 120 units idle at 65
rows. 2,080 rows in blocks of 4: 45 -> 36 us; the same rows one by one: 878 -> 134 us. Every row select takes it.
