# Mixture of experts

A mixture-of-experts (MoE) layer picks a few experts for each token and adds up what they compute. On the card the
picks are made on the card and only the picked experts' weights are read, inside a trace. `tt_models::moe`
([moe.rs](../../crates/tt-models/src/moe.rs)) is the one implementation. Inkling 2 Mini and Qwen4-35B-A3B use it:

| | [Inkling 2 Mini](../../crates/tt-models/src/inkling/README.md) | [Qwen4-35B-A3B](../../crates/tt-models/src/qwen4/README.md) |
|---|---|---|
| Experts, picks a token | 128, 8 | 256, 8 |
| Hidden width, expert width (`ff`) | 2,304, 1,152 | 2,048, 512 |
| Router | `sigmoid_routing` with a selection bias | `softmax_routing`, renormalised |
| Activation | soft-capped, its own closure | SwiGLU |
| Shared expert | none | one, computed by the model beside this path |
| Two cards | experts dealt by id | whole layers a card (pipeline); dealing by id is also supported |

## A layer, step by step

```rust
let routing = sigmoid_routing(x, router_weight, bias, k, scale);        // or softmax_routing(logits, k, true)
let y = routed_experts(layout, &experts, x.clone(), &routing, &act)     // routed_experts_swiglu for SwiGLU
    .unwrap_or_else(|| dense_experts(layout, std::slice::from_ref(&experts), x, &routing, &act));
```

`x` is `[t, hidden]` in F32. `Routing` holds each token's expert ids (`[t, k]`, I32, **ascending**) and their weights
(`[t, k]`, F32). It stays on the card.

`routed_experts` returns `None` where the card does not take the layer: another backend, `x` not in F32, or `ff` not a
multiple of 32. The three forms of the experts are:

| Form | When | What it reads | Bits |
|---|---|---|---|
| **Routed** | under 32 rows (a decode step) | each token's own `k` experts | the dense form's |
| **Grouped** | 32 rows or more (`moe::GROUPED_ROWS`; a prompt chunk) | each expert once a page of up to 32 tokens | its own (performance contract) |
| **Dense** (`dense_experts`) | the fallback, and the oracle of gates | every expert | the reference |

On the host `bank_experts` computes the same sum expert by expert and fetches an expert only when a token is routed to
it. It is the burn-flex oracle. It reads the routing back, so it is never for the card.

## The router

- **Logits.** `burn_tt::row_products` sums F32 products on the SFPU in burn-flex's order. The Matrix Unit's product
  rounds its operands to TF32, which moves a logit by about 2^-11 of its size. That is enough to swap the `k`-th
  expert for the next where their scores are close. `sigmoid_routing` always takes the exact form. Qwen4 takes the
  Matrix Unit under the performance contract only, where it is much faster on long chunks.
- **The choice.** `burn_tt::top_k_ids` is one op with a total order: NaN above every number, `-0` equal to `+0`, and of
  equal values the lower index. `k` is at most 16. Rows of up to 32 tiles take one op; wider ones, such as a
  vocabulary, are chosen in parts. burn-flex leaves the order of equal values open, so a gate that compares the two
  needs scores without ties.
- **The weights.** Sigmoid routing chooses by `score + bias` but weights by the unbiased score, normalised over the
  picks and scaled. For up to four rows, the choice, the pick and the normalisation are one op
  (`burn_tt::top_k_pick_normalize`), bit for bit the separate ones.

Do not turn the routing into a `[t, experts]` table on the card. `Routing::dense` does it with Burn's `scatter`, which
composes one op an index. It is for the dense form and gates.

## Experts' weights

A layer's experts are three whole matrices (`DenseExperts`): `gate` and `up` `[hidden, blocks ff]`, `down`
`[blocks ff, hidden]`. Expert `i` is a block of columns, or of rows in `down`. They are not one tensor an expert,
because an index read on the card can then move a read to any expert.

`ExpertLayout { experts, ff, zeros }` says where blocks of zeros lie among the experts:

| `Zeros` | Layout | For |
|---|---|---|
| `None` | `[E0..E]` | one card |
| `Last` | `[E0..E, Z]` | a layer whole on one card, as in Qwen4's pipeline |
| `Halves` | `[E0..h, Z, Eh..E, Z]` | experts dealt over two cards, or the same arithmetic on one card |

A zero block gives a card something to read for an expert it does not hold. It also gives an unused page a name.

**Format.** The experts are F32 under the reference contract, and BFP8 or BFP4 under the performance contract
([storage formats](storage-formats.md)). They are most of a model's bytes, so their format decides whether it fits.

**Load the experts first.** Each matrix goes to the card as F32 and is then stored in its format, and needs one free run
of that size a channel. After the other weights are loaded no such run may be left. Both models'
`pretrained_for_inference` do it in this order.

## The routed form: decode

`burn_tt::matmul_routed` multiplies one token's row by the blocks that its ids name:

- `Routed::Columns` for `gate` and `up`: `[1, hidden]` gives `[1, k ff]`.
- `Routed::Rows` for `down`: `[1, k ff]` gives `[1, hidden]`.

`gate` and `up` run as one joined op (`matmul_routed_pair`), which packs the row once. The activation is scaled by each
expert's weight before `down`. The unpicked experts would add exact zeros in the same ascending order, so the result is
bit for bit the dense form's. This is why ids are ascending.

**The parts of a joined op.** Nothing inside one op is a barrier: its units run their shares at once. A part may read or
overwrite what an earlier part moved only on the same unit. `gate` and `up` qualify because neither reads what the other
writes. `down` needs both, so it is an op of its own, behind a barrier. A joined op that breaks the rule is refused at
submission (`graph::OpDesc::part_conflict`) or when the capture ends (`barriers::check_parts`).

Several rows (a batch, or a chunk under 32 rows) go through each product at once, up to `burn_tt::routed_rows_max`: 32
on one card, 16 on two. Each row still reads its own experts.

**The read.** The mover's record `GATHER_INDEXED` (`tt_isa::dm::record`) is a gather whose weight block is moved by an
index from L1.

- An index at or past the weight's blocks stops the mover with `error::DOMAIN` before any read, so a wrong id never
  becomes a stray GDDR read.
- It cannot be prefetched, because its address is known only when the index has been read.
- Its program does not depend on the ids. A captured trace replays with whatever experts the next token picks.

## The grouped form: prompt chunks

Reading eight experts a token makes a long chunk's weight traffic grow with its rows. The grouped form turns the picks
around: for each expert, the tokens that chose it.

1. **Route table** (`burn_tt::route_pages`). The picks are counting-sorted by expert into pages of up to 32, each page
   for one expert. It is integer work on the card, with no host read: each tile row of tokens counts its picks of every
   expert, sums down the tile rows and over the experts give each expert its first slot, and each tile row then deals
   its picks their slots, so a tile row of tokens is a job (`crates/tt-kernels/src/sfpu/route.rs`).
2. **Products** (`burn_tt::matmul_grouped`). A page gathers its tokens' rows of `x` and reads its expert's `gate`, `up`
   and `down` blocks once.
3. **Combine.** `down` writes one row a pick, and each token's rows are added in ascending expert id.

**The table has a fixed size:** `ceil(t k / 32)` pages plus one for each expert on the card, the worst case. A trace's
programs therefore never depend on the routing. An unused page names the zero block, or a block past the weight's where
the layout has none, and the products skip it and read nothing. Its rows are undefined. The last page is always unused:
where the layout has a zero block it is computed, as zeros, because a pick that the card does not hold reads its row
there.

**On one card without `Halves`** the grouped form has faster paths with the same picks in the same order:

- `burn_tt::moe_grouped_fused`, for `routed_experts_swiglu` only, runs a page from its gather to `down` without leaving
  L1. A shape that does not fit in L1 takes the separate products instead. An expert's pages lie on neighbouring units:
  of each eight pages, one whose expert is the page's before it copies the weights from that unit and reads none
  from GDDR (`crates/tt-kernels/src/moe_fused/share.rs`). The card decides which, so a trace serves any routing. It
  needs units in whole groups of eight.
- `burn_tt::combine_dense` adds the picks in one op, from a `down` written as dense rows (`matmul_grouped_dense`).

**Numerics.** The routed form adds a token's experts in one chain inside `down`. The grouped form rounds each expert's
part first and then adds the parts, so its bits differ. That is allowed under
[ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md): results are deterministic and
the model is held to its agreement thresholds. The switch is made by the row count, not by the contract, so a gate that
needs the routed bits on 32 rows or more must call `moe::probe::set_grouped_rows(usize::MAX)`.

## Two cards

`burn_tt::tp::place_experts(&matrix, dim, experts)` deals a `Halves` matrix over a tensor-parallel device: experts
`0..h` and a zero block to card 0, the rest to card 1. Call it as soon as the matrix is made, before it is stored in its
block format. Each card then receives and stores only its half; two whole F32 matrices would not fit beside the other
layers. On one card it does nothing.

- An id that a card does not hold reads that card's zero block.
- Only `down`'s result crosses: one exchange for the rows of a product, summed **card 0's first**. In the grouped form
  `burn_tt::sum_cards` does this.
- Only the routed and grouped products take a dealt matrix. Any other reader is refused by name.

The same layout on one card runs each half in turn and then the sum. That is the two cards' oracle, bit for bit. It is
slower than `Zeros::None`, so use `Halves` only for two cards or for that comparison.

See [multi-card](multi-card.md) for placement in general and for Qwen4's pipeline, where no expert crosses.

## Adding a model

1. Say how the checkpoint packs its experts, dequantised exactly: a `PackedExperts` for
   `tt_models::expert_bank` (`inkling/expert_bank.rs`, `qwen4/experts.rs`), and
   check the host model against its reference with `bank_experts`.
2. Choose `sigmoid_routing` or `softmax_routing`, or return a `Routing` of your own with ascending ids.
3. Build a `DenseExperts` for each layer with `ExpertLayout::lay_out`, call `place_experts` for two cards, then store
   the format. Do this before loading any other weight.
4. Call `routed_experts_swiglu` where the activation is exactly `silu(gate) * up`, since only that form is fused.
   Otherwise call `routed_experts` with a closure.
5. Gate the routed form against `dense_experts` bit for bit, and the grouped form against its agreement thresholds.

## Limits

- `ff` is a multiple of 32, `k` is at most 16, and a token's picks are distinct.
- Two cards at most, holding equal halves.
- A token's experts are read again at every layer visit. No expert is cached in L1.
- Programs are shared between products of one shape, and a unit's program cache is 240 KB. Splitting a layer's experts
  over several matrices adds ops, and only the dense form takes more than one.

## Switches and gates

There is no environment variable for this path in normal use. Process-wide switches exist for gates and are hidden from
the documentation: those of `tt_models::moe::probe` (the row count that groups, the unused pages, the dense combine, the
joined `gate` and `up`), and `burn_tt::set_route_joined`. `Inkling::computing_every_expert` is a model that takes the
dense form.

| Gate | Holds |
|---|---|
| `step279_topk` | The top-k's order, NaN and ties included |
| `step323_pick_normalize`, `step324_route` | The router's joined ops, bit for bit the separate ones |
| `step280_routed_matmul` | Routed products against the dense product; a bad id is refused |
| `step310_joined_ops` | What the parts of a joined op may depend on |
| `step350_grouped_matmul`, `step351_route_pages`, `step410_one_card_skipped_pages` | Grouped products, the table, skipped pages |
| `step352_grouped_experts` | The grouped layer on one card and two, eager and traced |
| `step361_rows_combine`, `step413_combine_dense`, `step426_moe_fused` | The one-card fast paths against the separate ops |
| `step302_tp_experts` | Two cards bit for bit the one-card oracle |
| `step278_inkling`, `silicon_tp_inkling`, `step305_qwen4`, `silicon_tp_qwen4` | The models (silicon only) |
