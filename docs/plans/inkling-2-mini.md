# Inkling 2 Mini

Status: **active** (from 2026-11-25), a parallel lane beside the main roadmap (W3). Card 1 only.

Thinking Machines' Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`, Apache 2.0, released
2026-11-20): a 24-layer looped mixture-of-experts decoder, 26.4B parameters, 3.4B active a pass, 5.4B
a token counting the loop. It is the first mixture-of-experts model here. The lane's scope is the text
decoder correct on burn-flex, then fully on the card (eager, then traced) with a **dense** MoE (every
expert computed, the unrouted ones weighted zero), and measured. The sparse MoE kernel and the fused
attention are out of scope; this lane measures what they are worth.

## The architecture (from `transformers` 5.24.1 `modeling_inkling2_loop.py`)

- **The loop.** Layers 0-5 run once, layers 6-17 three times (passes share weights, each has its own
  KV and convolution state), layers 18-23 once: 48 layer visits a token. Passes 2 and 3 restart from
  layer 5's output and read **messages** from the previous pass: a softmax over its last two block
  states (`[h11, h17]`) with four learned queries a layer, mixed into the query, key, value and MLP
  inputs by rank-64 gates, `(1 - tanh(F z)) x + tanh(G z) m`, `z = P [rms(x); rms(m)]`.
- **Attention residuals** instead of a residual stream. Blocks of six layers; at a block's first
  layer the stream restarts from the attention output. Every sublayer's input is a softmax over the
  RMS-normalised block states (the embedding, finished blocks) and the running sum, with one learned
  query (three for the full-attention layers' q, k and v inputs). The final norm reads such a mix too.
- **Attention.** 24 query heads, 8 KV heads of 128. Layers 5, 11, 17, 23 attend to everything; the
  others to the latest 1,024 positions. No rotary embedding: a **relative position bias**, each head's
  query-side state (`d_rel` 16, L2-clipped) times a learned `[16, 1024]` bank of profiles, indexed by
  distance (zero past 1,024). A learned per-token **sink** logit, an L2 clip on queries (with a learned
  scale) and keys, an unweighted RMS norm on values, a sigmoid **output gate** of the layer input,
  **short convolutions** (kernel 4) on keys and values and after the attention and the MoE, scaled
  `(conv + x) / sqrt(5)`. The full layers' key and value convolutions are **dynamic** (taps from the
  input, `/ 3`) and their queries and position states log-scaled past position 8,191.
- **MoE.** 128 experts, top 8 by `sigmoid(router) + bias`, weights the unbiased scores normalised and
  scaled by 8. Expert `act = softcap4(g) sigmoid(g) softcap25(u)`, width 1,152. No shared expert.
- **Head.** Untied, 200,058 rows of a padded 201,024, logits soft-capped at 30.
- **Weights.** Experts NVFP4 (layers 0-19: E2M1, E4M3 scale per 16, a per-expert `amax / denominator`)
  and MXFP8 (20-23: E4M3, E8M0 scale per 32); the rest BF16 or F32. 19.5 GB.

## Numerics and memory

The reference contract computes in F32 on the dequantised values. They need F32: an NVFP4 value is
`e2m1 x e4m3 x factor` with an arbitrary F32 factor, not a BF16 value. F32 experts are 98 GB, more
than the host's 62 GB or the card's 32 GB:

- **burn-flex** keeps the experts packed (the memory-mapped file) and dequantises an expert when a
  token is routed to it (`inkling::ExpertBank`): the oracle is sparse.
- **The card** holds each layer's experts as two dense matrices in BFP8 (26 GB, the performance
  contract) or BFP4 (14 GB). The reference contract on the card is checked on the prelude (layers
  0-5, 6 GB of F32 experts) and on a random model of the full structure.

## Phases

### 1. Fetch and oracle

- [x] `cargo xtask fetch-weights --model inkling-2-mini` (`on_request`, revision and hash pinned).
- [x] `crates/tt-models/reference/inkling_reference.py`: the HF model in F32 with experts dequantised
  on use by `transformers`' own op (2 min for two prompts and 16 tokens, 8 threads); prints the
  config, top-10 logits and each visit's hidden state.
- [ ] `--prompt-set` writes `prompt_sets/inkling_2_mini.rs` (four chat prompts, 32 tokens each).

### 2. burn-flex model

- [x] `tt_models::inkling`: config, strict loading (its own loader: `burn-store` refuses the file's
  F8 tensors), exact dequantisation, the eager model with a growing state.
- [x] MoE through one function, `moe_experts`, the dense form (on the card) and the sparse form
  (burn-flex, from the bank) one arithmetic: `sum_e (w_e act_e) @ W2_e` over the selected experts in
  ascending order, a zero-weighted expert adding exact zeros.
- [x] Gate `inkling_host`: burn-flex reproduces the reference's top-10 (logits within 2.1e-5 and
  2.7e-5 on a raw and a chat prompt) and its 16-token greedy continuation (2026-11-25; 18.5 min,
  20 GB resident, the time the experts' dequantisation on use).

### 3. On card 1

- [ ] The fixed-shape cache and steps (`FixedShapeDecoder`): 48 visits' keys, values and four
  convolution states each; the relative bias by row selects; the sink as an extra softmax term.
- [ ] Gate `step278_inkling` (silicon only): the prelude and a random full-structure model under the
  reference contract against burn-flex; the full model under the performance contract (BFP8, then
  BFP4 experts) against HuggingFace's prompt set (top-1, top-5, PCC).
- [ ] Decode ms/token at batch 1, by op class (`--profile`); scoreboard and log rows.
- [ ] The report: what the sparse MoE kernel and the fused attention are worth, by measurement.

## Out of scope (next, coordinated with the main lane)

- Device-selected expert reads (a `SELECT_ROWS`-style indexed read of a product's `B` in a trace).
- Relative bias, sink and gate in the fused decode attention (`tt_kernels::attention`).
- A native top-k kernel (with roadmap W4).
- Two cards, the vision tower, the DSpark draft.
