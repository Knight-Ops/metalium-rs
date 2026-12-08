# Qwen4-35B-A3B on Blackhole

This document covers what the model is, how `tt-models` runs it, how to check it, and what has been measured. The
execution checklist, with every phase's evidence, is the [plan](../plans/qwen4-35b-a3b.md). This document is the
model's reference and stays current; the plan's history does not.

**Status (2026-12-05).** All 40 layers decode on two Blackhole cards, traced, under the performance contract, at
**82 ms a step**:

- top-1 94.53% and top-5 100% against HuggingFace `transformers`;
- every context up to 2,051 tokens. Longer contexts are refused by name until the QSA indexer lands (phase 6).

## The model

Qwen4-35B-A3B (`qwen4_moe`, released 2026-12-04) is a 35B-parameter mixture of experts with about 3B active per
token, plus a 20.5B-parameter hashed n-gram table. The checkpoint is the official `Qwen/Qwen4-35B-A3B-FP8`:

- 60.2 GB in 33 shards;
- E4M3 weights with `[128,128]` `weight_scale_inv` blocks where quantized, BF16 elsewhere;
- pinned in `PINS.toml` at revision `4d35041f`.

The text backbone has 40 layers, hidden 2048, a vocabulary of 248,320, an untied head and RMS epsilon 1e-6.

| Part | What it is | Relative to Qwen3.5-4B |
|---|---|---|
| Layer pattern | 3 Gated DeltaNet layers, then 1 attention layer, repeated (attention at 0-based 3, 7, …, 39) | same pattern |
| Gated DeltaNet | 16 key / 32 value heads of 128, conv k=4, F32 state | the gated norm uses **sigmoid**, not SiLU |
| Attention (QSA) | 16 q / 2 kv heads of 256, q/k norms, partial RoPE over 64 dims (θ 1e7), sigmoid output gate; an indexer picks the top 512 groups of 4 tokens | the indexer is new. Up to 2,051 tokens it selects every group, so attention is exactly dense |
| MoE, every layer | 256 experts of ff 512, softmax → top 8 → renormalized; a shared expert (ff 512) scaled by `sigmoid(shared_expert_gate(x))` | new to Qwen |
| Hyper-connections | 4 residual streams (8,192 wide). Each block reads them (grouped `(1+w)` RMSNorm, a 8192→256→8192 sigmoid mask, the stream mean, per-stream injection weights) and writes back `x_i += w_i·out`. A final mixer read collapses them to 2,048 for the head; there is no final norm | new |
| PLE n-gram embedding | At 0-based layer 1: each token's previous three ids hashed (splitmix64 multipliers, 16 prime moduli just above 1e7) to 16 rows of 128 values. Then projections, a signed-sqrt sigmoid gate per stream, and a dilation-3 causal depthwise conv (k=4) with SiLU, added on the streams before that layer's attention read | new |
| Not loaded | `mtp.*` (one MTP layer, kept for speculative decoding later) and `model.visual.*` | — |

The [plan](../plans/qwen4-35b-a3b.md#phase-0-facts-pins-contract-exception) records each convention settled from the
reference code: the router's renormalization, the `(1+w)` norms, the `q_proj` layout, QSA's dense limit, the hash's
EOS handling and the table's FP8 scale. It names the transformers commit each answer came from.

## Where it lives

| Piece | Code |
|---|---|
| Config, `QWEN4_35B_A3B`, `QWEN4_TOY`, `with_layers(n)` | `crates/tt-models/src/qwen4/mod.rs` |
| The model: layers, `EagerDecoder`, `FixedShapeDecoder`, loading, `storage_plan`, `ContextTooLong` | `crates/tt-models/src/qwen4/model.rs` |
| Hyper-connections (`HyperConnection::read`, `write`, `GroupedNorm`) | `crates/tt-models/src/qwen4/hyper.rs` |
| N-gram hash, the mapped FP8 table, the PLE layer | `crates/tt-models/src/qwen4/ple.rs` |
| Per-expert FP8 bank (mapped, dequantized on first use, 256-expert LRU) | `crates/tt-models/src/qwen4/experts.rs` |
| E4M3 and block-scale decoding | `crates/tt-models/src/fp8.rs` |
| Strict loading of mapped shards beside FP8 tensors | `load::load_mapped_shards` |
| Generic MoE: dense and routed forms, the halves layout, `softmax_routing` | `crates/tt-models/src/moe.rs` (shared with Inkling 2 Mini) |
| DeltaNet and gated attention | `crates/tt-models/src/qwen35.rs` (`GateActivation::Sigmoid`, `HybridCache`) |
| Per-step host rows in generation | `crates/tt-models/src/generate.rs` (`FixedShapeDecoder::host_rows`, `host_input`) |
| HuggingFace reference and prompt set | `crates/tt-models/reference/qwen4_reference.py`, `prompt_sets/qwen4_35b_a3b.rs` (generated) |

There is no model-specific driver: Qwen4 is a decoder for the generic `TracedGenerator` (ADR 0001).

## How it runs on the cards

**Placement (two cards, `Topology::TensorParallel { cards: [0, 1] }`).**

- **Routed experts.** Each layer's experts become three dense matrices in the halves layout
  `[E0..127, Z, E128..255, Z]` (Z a zero block). `burn_tt::tp::place_experts` deals each matrix by expert as it
  reaches the card, so each card holds its 128 experts.
  - A token's products read only its 8 experts' blocks (`burn_tt::matmul_routed`).
  - Each card sums its own half of `down`. One exchange adds the halves, card 0's first, so both cards hold the same
    bits.
- **Replicated on both cards:** everything else. That covers DeltaNet, attention, the shared expert, the router, the
  hyper-connections, the PLE projections, the embedding and the head.
- **KV cache.** It is whole on each card (`FixedCache::zeros_whole_in`). Placed by heads, a prompt chunk's context was
  refused at a repack, and the cache is only 20 KB a token.
- **Load order.** The experts are stored first, one layer's F32 matrices at a time, so later tensors fill around them
  without fragmenting GDDR. This was Inkling's lesson.

**Numerics (ADR 0006).**

| | Performance contract (inference default) | Reference contract |
|---|---|---|
| Routed experts | BFP8 | F32 |
| Other matrices | BFP8 | the checkpoint's BF16 values, exact |
| Router, shared-expert gate | F32 | F32 |
| Embedding table | BF16 | BF16 |
| KV cache | BF16 | F32 |

**The n-gram table stays on the host ([ADR 0007](../adr/0007-ngram-embedding-tables-stay-host-resident.md)).** It is
the one exception to device residency.

- The host keeps each sequence's token history and hashes the last three ids.
- It reads the 16 looked-up rows from the memory-mapped FP8 shards on the SSD and decodes them the way transformers'
  `FP8Embedding` does (exact product, one rounding to BF16).
- It uploads them as the step's one declared `[1, c, 2048]` input.
- A trace captures that input like any other. Each replay uploads the new rows; nothing else is computed on the host.

**GDDR (per card, two cards).** After loading, 13.25 GB is free (1.66 GB on the fullest channel). After building
the traces for shapes `(64, [8, 16])`, 7.55 GB is free (0.84 GB on the fullest channel).

## Checking it

Fetch the checkpoint first: 60.2 GB, only on request.

```bash
cargo xtask fetch-weights --model qwen4-35b-a3b
```

Run the gates in this order. Run each model gate alone: the host has 62 GB, and the whole-model oracle peaks at about
20 GB of RSS.

| Tier | Command | What it claims | Time |
|---|---|---|---|
| Host, against transformers | `cargo test -p tt-models --features weights --test qwen4_host` | The hash and its moduli equal the checkpoint's buffers; the looked-up rows match the reference bit for bit. Four layers: every stream within 6.7e-7. All 40 layers: logits within 1.5e-5, the argmax at every position, 12 greedy tokens, and the prompt set's top-1 at every position with top-5 logits within 1.9e-4 | ~5 min (the whole model 240 s) |
| One card | `cargo xtask silicon --release --device 0 --filter step305_qwen4` | The toy model eager and traced against burn-flex. The first four pretrained layers eager under the reference contract, and traced under the performance contract against burn-flex's emulation of the stored values | ~5 min (86 s and 206 s for the pretrained two) |
| Two cards | `cargo xtask silicon --release --device 0 --filter silicon_tp_qwen4` (the gate attaches cards 0 and 1 itself) | Four layers on two cards bit for bit the one-card oracle. All 40 layers traced, teacher-forced over the prompt set, against HuggingFace | ~5 min, ~27 min |

The reference script regenerates the prompt set and the printed reference values (`uv run`; see the module doc in
`qwen4_reference.py`).

Two probes are `#[ignore]`d and are for investigating distance, not gating:

- `step305_qwen4::probe_streams_by_layer_against_the_emulation`: per-layer stream distance against burn-flex;
- `silicon_tp_qwen4::probe_reference_arithmetic_on_the_stored_values`: the reference contract's arithmetic on the
  performance contract's stored values, via `Qwen4::computing_under`.

## Measured

All runs are release builds on 2026-12-05, under the performance contract, traced on `TtBackend` and timed by the host.

| What | Result | Runs |
|---|---|---|
| Decode step, 40 layers, two cards | **81.9-82.0 ms** (median of 31) | `1796433171`, `1796434790`, `1796446713` |
| Prompts of 19-27 tokens, two cards | 1.6-1.9 s | same |
| Agreement against HuggingFace (128 positions) | top-1 **94.53%**, top-5 **100%**. burn-flex emulating the stored values gets 96.09% / 100% | same |
| PCC against burn-flex's emulation | mean 0.993082 (least 0.9518) | same |
| Load / trace build, two cards | ~400 s / ~460 s; **108.7 s / 385.5 s** from 2026-12-07 (experts packed and dealt on the host, the decode parallel, measured choices kept) | same; `1796665719` |
| Decode step, first four layers, card 0 | 13.1 ms (prompt 911 ms; load 46 s, build 123 s) | `step305_qwen4` |
| Load / build, first four layers, card 0, 2026-12-07 | 26.3 s / 56.7 s with BFP packed on the host and measured choices kept across processes ([startup-cache.md](../plans/startup-cache.md)) | `1796662284` |
| Eager, first four layers, reference contract, card 0 | 523 ms a token | `step305_qwen4` |

A roofline estimate is about 3 GB read per card per token, so ~6.5 ms at 470 GB/s. The step is therefore bound by its
op count, about 2 ms a layer, not by bytes. The scoreboard row is in
[performance-scoreboard.md](performance-scoreboard.md).

## Why the device is 0.993 from burn-flex, not 0.995

The cards and burn-flex's emulation share the stored values, but their arithmetic differs by about 1e-3 relative at
layer 0. That is contract-independent: the reference contract on the same stored values lands at **0.992340**, at the
same low positions to four digits.

The per-layer probe locates it:

- the n-gram and attention layers each add only ~4e-5;
- the distance then grows in held jumps at layers 5, 17-19 and 21-23. Those are routing near-ties flipping: the top 8
  of 256 experts, 40 times over.

So the agreement gate's PCC floor is that reference-arithmetic run less `step269`'s 0.005 margin, derived as ADR 0006
asks. It is not Inkling's 0.995. Top-1 and top-5 keep Inkling's margins: each must be within 2 points of burn-flex's
emulation. The [operating notes](silicon-operating-notes.md) record the probes and runs.

## Limits and open work

- **Context past 2,051 tokens** is refused (`ContextTooLong`) until the QSA indexer exists (plan phase 6). That needs
  the 2048→640 indexer projection, a compressed-key cache, a top-512 beyond `top_k_ids`' `MAX_K`, and attention
  gathered over the selected groups.
- **Speed** (plan phase 7): fewer ops per layer. Candidates are the 80 hyper-connection reads a token, DeltaNet in
  fewer ops, and a token's three routed products as one op. No profile has been taken yet.
- **Attention split by heads** across the two cards, which needs the chunk-context repack.
- The n-gram lookup's latency on the step's critical path is not yet measured separately, and the declared upload is
  not yet counted by size in `assert_native_model`.
- Batched decode refuses the model (`TracedBatch` does not take host rows).
- Longer continuations and more prompts for the agreement gate, once decode is faster.
