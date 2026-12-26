# Muse Glimmer 1.5 (text decoder)

A dense decoder of 30 billion parameters, run on two cards that compute as one, for four users at once with 262,144
positions each. Served with `cargo run -p tt-serve --release -- --model muse-glimmer-1.5`
([tt-serve](../../../tt-serve/README.md)).

- **Checkpoint:** `meta-models/Muse-Glimmer-1.5-30B`, BF16, 12 shards, 59.6 GB: `cargo xtask fetch-weights --model
  muse-glimmer-1.5`. The vision tower, its adapter and its projection share the last shard and are left unread, by
  name.
- **Reference:** `transformers` 5.24.1, through `reference/glimmer_reference.py`, which streams the layers from the
  shards.

## The model

`MUSE_GLIMMER_1_5`: 52 layers of width 6,656, 32 query and 2 key/value heads of 128, an MLP of 19,968, a vocabulary of
202,048 with a head of its own. The header of [`../glimmer.rs`](../glimmer.rs) lists what the configuration does not
state. What sets it apart:

- Three layers of every four see a sliding window of 2,048 positions, with a rotary embedding. The fourth sees all
  positions and has **no position encoding**.
- Queries and keys are normed to unit RMS a head, the queries times 3.87. That bounds every score, which the card's
  attention uses.
- The attention's output goes through a sigmoid gate of its own projection.
- Norms before and after both the attention and the MLP, scaled by `1 + weight`. The logits are scaled, then capped at
  20.

## Code

| File | What |
|---|---|
| [`../glimmer.rs`](../glimmer.rs) | The configuration and the plain model, whole or its first layers, or streamed a layer at a time (`streamed_logits`) on a host that cannot hold it |
| [`checkpoint.rs`](checkpoint.rs) | `Checkpoint`: the mapped shards, from which a card's part of a matrix is read |
| [`sharded.rs`](sharded.rs) | `ShardedGlimmer`: the model in shards that run in lockstep, its caches, its chunk and step |
| [`traced.rs`](traced.rs) | `Plan` (shapes) and `Traced` (the traces, slots, resuming), `Ethernet` (the exchange), `card_storage` (formats) |

The sharded form does not go through `TracedGenerator`: its steps take a token of each slot at the slot's own
position, and its caches are rings.

## How it runs on the cards

**Placement.** Each card has half of every layer: 16 query heads and the key/value head they read, half of the MLP's
width, half of the token table's columns and of the head's vocabulary. Norms are on both. After `o` and `down` the two
parts cross over Ethernet and are summed in F32 in shard order on both cards, so the streams stay equal bit for bit.
`sharded::Echo` stands in for the other card, to time one card's work alone; its results are not the model's.

**Formats** (`card_storage`): BFP8 matrices, a BF16 table, BF16 activations into the products, BF16 keys and values,
the stream and all sums in F32. The products run at **HiFi2** (`traced::FIDELITY`), which takes all of a BFP8 weight
and all but the last bit of a BF16 activation. There is no reference-contract form on the cards: in F32 the model fits
nowhere.

**Shapes.** `Plan::for_context(positions, slots, chunks)`:

| | Served default | Rule |
|---|---|---|
| Slots | 4 | a step decodes a token of each |
| Chunks | 128 and 960 | 960 rows fill a card's 120 units evenly in a chunk's attention; 128 is for short prompts, at lengths up to 32,768 |
| Cache | 263,040 positions | rounded up to whole largest chunks |
| Lengths the global layers attend to | 263,040, 66,240, 17,280, 4,800 | quarters of the cache; a pass takes the shortest that holds its positions, each length is a trace |

**Caches.** A global layer keeps every position. A sliding layer keeps a ring of the window and a chunk: position `p`
at row `p mod R`, with `R >= window - 1 + chunk`, so that a chunk, padding included, never overwrites a position one
of its rows still sees. That invariant is why the largest chunk is fixed with the cache.

**Slots.** A prompt is read a chunk at a time into a staging cache and copied to its slot (`commit`). With one slot
the two are one cache.

- A prompt that goes on from the last one read, or from what a slot still holds (`reload`), starts at the last
  boundary of 960 tokens the two share, if the rings still hold the window before it (`Plan::resumes`). One that
  extends the last always does; one that was cut back by more than about a chunk starts over.
- Each slot's rings are kept as its prompt left them too, since a reply writes round them.
- A prompt part-way through is set aside in its slot (`park`) while a shorter one is read, and brought back with
  `reload`, bit for bit.
- A conversation whose slot went to another comes back from the host's memory (`keep_on_host`, `recall`), bit for bit:
  the global layers' keys and values a chunk at a time, about 6.4 MB a card each, and the rings whole at a prompt's end,
  about 61 MB a card. It can be gone on from where rings were kept, and only there.

**Sampling.** A greedy token is the larger of the two halves' largest. Once any slot draws, every slot's logits are
read back and the host draws (`choose_on_host`). Because of that a reply cannot be held to a grammar: the server
refuses forced calls and JSON formats for it.

**Its own operations:** `burn_tt::attention_bounded` (scores that are bounded need no running maximum, so blocks of
keys are summed in any number of units), `burn_tt::sum_norm_add` (the parts' sum, the norm, the residual add and the
next norm as one op).

## Checks

| What | Where |
|---|---|
| The preset; four layers past the window; the whole model streamed, against the reference | `tests/glimmer_host.rs` |
| First layers on one card; four layers on two; a prompt past the window: burn-flex's | `step398_glimmer` (the first is in the smoke run) |
| The whole model against `transformers`, four sequences at once | `step398_glimmer::four_sequences_on_two_cards_agree_with_transformers` |
| Four users through the server | `silicon_serve::glimmer_serves_four_users_on_two_cards` |
| A prompt that fills the caches, three facts in it recalled | `silicon_glimmer_long` (a benchmark, about 40 minutes) |

**Agreement floors:** top-1 and top-5 at least 98%, mean logit PCC at least 0.995, over the 116 teacher-forced
positions of `prompt_sets/muse_glimmer_1_5.rs`.

```bash
cargo test -p tt-models --release --features weights --test glimmer_host       # the whole model streamed takes ~12 minutes
cargo xtask silicon --release --device 0 --filter step398_glimmer              # opens cards 0 and 1
TT_GEN_SLOTS=4 cargo xtask bench --release --filter silicon_bench_glimmer::glimmer_on_cards
```

`glimmer_half_layers` times one card's half of the first `TT_GEN_LAYERS` (4) layers, on one card. Both read
`TT_GEN_MAX_LEN` (8,192), `TT_GEN_SLOTS` (1), `TT_GEN_CHUNKS` (960), `TT_GEN_LENS` and `TT_GEN_NEW` (64).

**Performance:** 54.1 ms a step of four tokens and 403 ms a chunk of 960 at 8,192 positions; a prompt that fills 262,144
positions is read in 164.0 s (`1798234776`). Two cards, performance contract
([scoreboard](../../../../docs/learnings/performance-scoreboard.md)).

## Limits

- Two cards only. The weights are 30.9 GB in BFP8.
- About 3.8 GB of GDDR a card is left at 262,144 positions and four slots, so a longer context means fewer slots.
- Agreement with the base model is measured on short prompts. Past the window, four layers are held to burn-flex; at
  262,028 tokens only recalled facts are checked.
- The weights are read to their end even when the server is stopped while loading them.
- Open work: [roadmap](../../../../docs/plans/roadmap.md).
