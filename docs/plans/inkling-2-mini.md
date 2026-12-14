# Inkling 2 Mini

Status: **phases 1-3 done** (2026-11-25, card 1); next steps in the results and the roadmap.
Started 2026-11-25, a parallel lane beside the main roadmap (W3). Card 1 only.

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
- **The card** holds each layer's experts dense, in chunks of 32 of one shape: BFP4 (15.3 GB as
  stored) fits with the rest; BFP8 does not. The reference contract on the card is checked on the
  prelude (its first two layers, 8 GB of F32 experts) and on a random model of the full structure.

## Phases

### 1. Fetch and oracle

- [x] `cargo xtask fetch-weights --model inkling-2-mini` (`on_request`, revision and hash pinned).
- [x] `crates/tt-models/reference/inkling_reference.py`: the HF model in F32 with experts dequantised
  on use by `transformers`' own op (2 min for two prompts and 16 tokens, 8 threads); prints the
  config, top-10 logits and each visit's hidden state.
- [x] `--prompt-set` writes `prompt_sets/inkling_2_mini.rs` (four chat prompts, `reasoning_effort`
  `"none"`, 32 greedy tokens each and their top-5 at every position).

### 2. burn-flex model

- [x] `tt_models::inkling`: config, strict loading (its own loader: `burn-store` refuses the file's
  F8 tensors), exact dequantisation, the eager model with a growing state.
- [x] MoE through one function, `moe_experts`, the dense form (on the card) and the sparse form
  (burn-flex, from the bank) one sum: `sum_e (w_e act_e) @ W2_e` over the selected experts, a
  zero-weighted expert adding exact zeros (the dense form one product over every expert, the bank's
  a product an expert added in ascending order).
- [x] Gate `inkling_host`: burn-flex reproduces the reference's top-10 (logits within 1.5e-5 and
  1.9e-5 on a raw and a chat prompt) and its 16-token greedy continuation (2026-11-25; 3.9 min on 4
  threads, 21 GB resident). The bank's MoE runs expert by expert (each routed expert's tokens
  through its products, as the reference does); gathering each token's experts into one product
  copied ~255 MB a token a visit and took 18.5 min.

### 3. On card 1

- [x] The fixed-shape cache and steps (`FixedShapeDecoder`, `InklingCache`): 48 slots' keys and
  values and four convolution states each; the relative bias as a row select of a per-pass
  `[t extent, heads]` table; the sink as a softmax term; the convolutions' carried inputs those that
  end at a padded chunk's last token. burn-flex: the fixed-shape schedule computes what the growing
  state does (`inkling::tests`).
- [x] On the card everything is native (`assert_native_model`); the formulations that needed it:
  per-head scales applied before the head split (a split view times a plain tensor of another
  stored layout is refused, roadmap), the attention residual as an attention over the states
  (batched products, softmax over the last dimension), unit RMS norms as one op
  (`burn_tt::rms_norm` with a scale of ones), a token's convolution as one product and one sum, and
  the router's logits F32 (products and an SFPU sum, not the Matrix Unit's TF32 product).
- [x] **Routing is where two backends part.** The hidden state reaching the router differs between
  burn-flex and the card by the TF32 products' rounding (~1e-3 relative); where the k-th and the
  next expert's scores are that close they choose differently, and the outputs part by whole units.
  A random toy model's crowded sigmoid scores hit that within a few tokens, so the toy model routes
  every expert (`TOY.top_k == TOY.experts`); the pretrained model is held statistically (top-1 over a
  prompt set), as any performance-contract model is.
- [x] Gate `step278_inkling` (silicon only), card 1, 2026-11-25:
  - the toy model (`TOY`, random, the whole structure) eagerly: teacher-forced top-1 equal to
    burn-flex at every position, logits within 2.9e-2 of 1.58;
  - the toy model traced: bit for bit its fixed-shape schedule run eagerly on the card, top-1 equal
    to burn-flex (prompts padding chunks of 16 and 8), built in 5.1 s, 116 ms a step on one tile;
  - the pretrained prelude under the reference contract (F32 experts, dense): its first block, five
    sliding layers and the first full-attention layer (dynamic convolutions, its relative bias): top-1
    equal to burn-flex at every position (closest margin 0.0084), logits within 0.245 of 24.7, the
    free-running tokens identical (2026-11-26). The whole model's F32 experts (98 GB) fit neither the
    card nor the host: the reference contract is the prelude's and the toy model's.
- [x] The whole model under the performance contract, traced (`step278_inkling::the_model_traced_...`,
  card 1, `1795647097`). **BFP4 experts**: BFP8's do not fit one card dense (~611 MB free a channel
  after them; each BF16 table needs ~232 MB a channel in longer runs). What it took to fit and trace:
  the dense experts in chunks of 32 of one shape (one product over 128 filled a unit's program cache
  in two layers), stored before anything else is on the card, every parameter's shape read lazily
  (no random tensor is made), the tables uploaded as their BF16, capture reuse for the step (without
  it every visit's intermediates filled GDDR), chunks of 8 rows.
  - **Held:** the card against burn-flex on its own stored values (`Inkling::emulating`: experts
    rounded to BFP4, projections to BFP8): top-1 92.19% and top-5 99.22% against HuggingFace, at
    least the emulated model's (91.41%, 99.22%) less 2 points; PCC **0.999717** (least 0.986)
    against it, at least 0.995 (the 1.7B's margins, `step269`).
  - **Recorded:** what BFP4 costs: the emulated model against burn-flex F32, PCC 0.947 and 8.6
    points of top-1 against HuggingFace (burn-flex F32: 100%). The 1.7B's BFP4 `gate|up` option is
    recorded for the same reason.
- [x] **BFP8 experts on the card, eagerly** (`step278_inkling::the_model_with_bfp8_...`, card 1,
  2026-11-26, `1795656360`): top-1 **99.22%**, top-5 **100%** against HuggingFace, PCC **0.999243**
  (least 0.978) against burn-flex on its stored values (whose own agreement is 99.22% / 100%; BFP4's
  is 91.41% / 99.22%). Eager (~7.3 s a position): the traces' 8.6 GB do not fit beside 27 GB of BFP8
  experts. What fits them: the experts stored first (`pretrained_for_inference_in_parts`), then the
  embedding table and the head in 64 pieces (~3.6 MB a channel each). Today's loading packs every
  stored matrix on the card from an F32 copy, and the channels fragment: the whole tables (232 MB a
  channel) and eight pieces (29 MB) found no run; loading the tables first, the experts staged in
  chunks of 32 or 8 found none either (runs of 5.5 MB). Traced BFP8 needs host-side packing (an
  upload of packed BFP tiles: `burn_tt::storage`, `Session`, out of this lane's scope) or two cards.
- [x] Decode at batch 1: **312.1 ms a step** host-timed (`1795647097`), 325.5 ms on the card profiled
  (`1795650717`, 394 replays, 6,545 of 6,647 ops stamped). Scoreboard and log rows.
- [x] `step12_mnist` on card 1: 8 of 8 (its two-chip gate also opened card 0: roadmap, the runner's
  mesh gates).

## The routed MoE (2026-11-26)

The sparse MoE is built ([sparse-moe.md](../completed-plans/sparse-moe.md)): the router's top-8 chosen on the card, each token's
expert products reading only its experts' blocks of a layer's whole matrices, bit for bit the dense form.
**146.3 ms a step** traced (BFP4 experts, `1795710240`), from 312.1; the step on the card 158.6 ms, the MoE 44.1 of it
(the router 25.9). The table below is the dense form's (2026-11-25); the routed step's is in sparse-moe.md, "Results".
The step's gaps after that, measured and taken in turn: [inkling-speed.md](inkling-speed.md) (**85.2 ms a step**
on `Fusion<TtBackend>`, 91.6 on `TtBackend`, from 139.0: the router's clean-up, attention one op, fusers; 2026-11-28).

## Results: where a step goes, and what the next steps are worth

On the card, the step's 323.7 ms by op class (the profile mode, `1795650717`; method in the
[log](../learnings/performance-log.md#inkling-2-mini-on-card-1-traced-a-dense-moe-and-where-its-step-goes-2026-11-25-card-1)):

| Op class | Ops | ms | % |
|---|--:|--:|--:|
| MoE: expert weight products (30.5 GB of BFP4, 374 GB/s) | 385 | 81.6 | 25.2 |
| MoE: activation chains (one row in whole 32-row tiles) | 192 | 74.2 | 22.9 |
| MoE: router top-k, routing-weight scaling, router logits | 431 | 33.9 | 10.5 |
| attention: scores, bias, sink softmax, clips, KV writes | 569 | 21.6 | 6.7 |
| attention residual mixes, norms, convolutions, message gates | 981 | 30.6 | 9.4 |
| other products (projections, mixes) | 1,408 | 25.6 | 7.9 |
| other elementwise and layout ops | 2,576 | 45.0 | 13.9 |
| head and lookup (the lookup widens the BF16 table, 7.3 ms) | 3 | 11.3 | 3.5 |

- **The sparse MoE is worth ~156 ms** (48% of the step): the routed experts' products read 1.9 GB
  (~5 ms at the measured rate), and the activation chains and scaling run 1/16 of the width. A step
  of ~168 ms. Before any kernel, laying a chunk's activations as `[32, 1152]` bounds up to ~70 ms of
  the chains.
- **The fused attention is worth ~20-35 ms** (6-11% now; 12-20% after the sparse MoE): the composed
  core is 21.6 ms, its layout ops some of the 45.
- **The floor after both is op count**: ~5,600 small ops at ~22 us, ~125 ms, against a bandwidth
  floor of ~7 ms with routed BFP4 experts. As for Qwen3.5, fewer, fused ops a visit (the residual
  mixes, the gates, the norms with their neighbours) and per-op cost are the levers past the MoE.

## Out of scope (next, coordinated with the main lane)

- Device-selected expert reads (a `SELECT_ROWS`-style indexed read of a product's `B` in a trace).
- Relative bias, sink and gate in the fused decode attention (`tt_kernels::attention`).
- A native top-k kernel (with roadmap W4).
- Two cards, the vision tower. (The DSpark draft is [inkling-dspark.md](inkling-dspark.md).)
