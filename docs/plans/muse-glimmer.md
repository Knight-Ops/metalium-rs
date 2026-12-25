# Muse Glimmer 1.5 (text decoder)

Status: **served on two cards at BFP8, four users, 262,144 positions** (2026-12-23,
[results](#phase-2-results-2026-12-23-cards-0-and-1)). Phase 1 (2026-12-19, host only) is the pins, the model on
burn-flex, the `transformers` reference and the host gates; its text below is as written then, except where a gap is
marked closed. Next: the [speed items](#next-speed) at the end.

Meta's Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B`, Apache 2.0, not gated; card dated
December 2026, the repository created 2026-12-10 and last changed 2026-12-18): a dense 30B decoder
with a perception encoder. This lane covers the **text decoder only**. The vision tower, its adapter and
its projection share the last shard and are left unread, by name.

## The architecture

Sources: [C] the revision's `config.json`; [M] the model card (`README.md`) and `GETTING_STARTED.md`;
[T] `transformers` 5.24.1 `models/muse_glimmer/modeling_muse_glimmer.py` and
`configuration_muse_glimmer.py`. The text arithmetic is identical in 5.27.0.dev0; that version differs
only in the vision code. [I] the revision's `model.safetensors.index.json`. Every item below is also
checked by `glimmer_reference.py` or `tests/glimmer_host.rs`.

| | value | source |
|---|---|---|
| layers | 52 | C, M |
| hidden | 6,656 | C, M |
| heads (query / key-value) | 32 / 2 (GQA 16:1) | C, M |
| **head_dim** | **128**, explicit in the config, not `6656 / 32 = 208`: `q_proj` is `[6656 -> 4096]`, `o_proj` `[4096 -> 6656]`. Every width is a multiple of 32, so nothing needs padding | C, M, I |
| layer pattern | `[sliding, sliding, sliding, full]` x 13: global layers 3, 7, ..., 51 (13 global, 39 local) | C (`layer_types`), M |
| sliding window | 2,048 positions, the query's own included (`kv_idx > q_idx - 2048`) | C, T (`sliding_window_overlay`) |
| position encoding | RoPE, default type (no scaling), theta 500,000, rotate-half over all 128 dims, **sliding layers only**. Global layers are **NoPE** (`layer_rope_theta` 0). A non-zero entry only switches rotation on; the frequencies come from the global `rope_parameters` | C, M, T |
| context | `max_position_embeddings` 1,048,576. No rope scaling: the 1M context rests on NoPE global layers and windowed RoPE layers | C, M |
| attention scale | queries and keys unit-RMS normed per head **without a weight** (eps 1e-5), queries then x `qk_scale_factor` 3.87, scores x `head_dim^-0.5`. Values not normed. No attention sinks, no bias, no softcap on scores | C, T |
| gated attention | `context * sigmoid(gate_proj(x))`, `gate_proj` `[6656 -> 4096]` (one gate an element), `x` the layer's normed input, before `o_proj` | M ("Gated attention: Yes"), T, I |
| norms | sandwich: `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`, all **zero-centred** (`rms(x) (1 + w)`, F32). Input/pre norms eps 1e-5, post norms eps **1e-8** (`post_norm_eps`). The final norm scales by `w` (not centred), eps 1e-5 | C, T, I |
| embedding | normed without a weight (`rms(table[id])`, eps 1e-5), no `sqrt(hidden)` scale | T |
| MLP | SwiGLU (silu), inner 19,968 | C, M |
| head | **untied** `lm_head` `[202048, 6656]`. Logits `20 tanh(logits x 0.19611613513818404 / 20)`; the multiplier is `1/sqrt(6656/256)` | C, T |
| vocabulary | 202,048 (200,000 BPE + 2,048 special); bos 200000, eos 200001 and 200008 (generation config), pad 200018 | C, M |
| parameters | text: 27.85B (52 x 483.9M + table 1.34B + head 1.34B); vision tower, adapter and projection: 1.92B; file total 29.78B BF16 | I, computed |
| tensors | 52 x 12 + 3 = 627 text tensors; 809 vision (`model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`) | I |
| shards | 12 BF16 safetensors, 59.55 GB. The vision tower is in shard 12 with layers 50-51, so every shard is fetched | I |

Chat template: the template renders a long default system turn, and its `reasoning_effort` (`low`,
`medium`, `high`, `xhigh`, default `xhigh`) becomes `Reasoning strength: 8/32/256/512`. It stamps
`current_date` from the clock unless one is passed, so the reference fixes `current_date="2026-12-19"`
and `reasoning_effort="low"`. Sampling advice: temperature 1.0, top-p 0.95, top-k 64 [M].

Corrections to the brief: head_dim is 128, not 208 (so no padding gap). Global layers have no RoPE at
all. Rope has no scaling and no per-layer theta. The model adds an attention output gate, unweighted
q/k norms with a 3.87 query scale, an `output_multiplier` before the softcap of 20, and an untied head.

## Pins

`PINS.toml` and `xtask/src/pin.rs`: model `muse-glimmer-1.5`, `on_request`, revision
`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. The 12 shards (SHA-256 = the LFS oid) and, for serving,
`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json` (hashed
locally from the pinned revision). As `PINS.toml` says of every model, `config.json` is not pinned. The
reference script reads it and the shard index from the Hub at the revision.

## Mapping onto the code

`crates/tt-models/src/glimmer.rs` (`Glimmer`, `GlimmerConfig`, `MUSE_GLIMMER_1_5`) reuses:
`qwen35::CenteredNorm` (the four zero-centred norms; on the card `burn_tt::rms_norm` with the
`1 + w` scale made once), `gemma4::Norm` (the unweighted embedding and q/k norms, the final norm),
`gemma4::mask` (the window convention), `gemma4::ToF32` (lazy widening), `llama::project`,
`rope::Rope`, `load::load_safetensors_shards` (mmap'd, strict) and
`generate::EagerDecoder`. Gemma 4's `Norm`, `mask` and `ToF32` became `pub(crate)`; nothing else
changed outside the new module.

- A model may hold its **first `depth` layers** (`Glimmer::muse_glimmer_1_5(depth, ..)`): the truncated
  model, the cheap host check.
- `Glimmer::streamed_logits` runs the **whole depth** reading one layer at a time
  (`Glimmer::muse_glimmer_1_5_layer(i, ..)`). The host holds the table (BF16), the head (F32 5.4 GB)
  and one F32 layer (1.9 GB), never the 111 GB F32 model.
- **Attention path and K/V expansion (G1, done on the host 2026-12-19).** Burn's
  `burn::tensor::module::attention` requires as many key/value heads as query heads. Calling it on
  `repeat_kv`'s copies (Gemma 4's module, Llama's eager `Write::At`) would copy each of the 2 KV
  heads 16 times. On the card that is 0.91 -> 14.6 GB moved a decode step a card at 131k positions.
  `glimmer::grouped_attention` instead **folds each KV head's query heads into rows**: `q`
  reshaped `[n, kv_heads, groups t, head_dim]` (row `g t + i` is query head `kv groups + g` at
  position `i`, `repeat_kv`'s pairing), the causal or window mask repeated over the groups, keys
  and values read as cached. Llama's fixed-shape step (`Write::Fixed`), `burn_tt::attention_sinks`
  (decode rows) and `burn_tt::attention_partials` (flash blocks) fold the same way. It is generic
  in the ratio (1 is the identity).
  - The model code no longer copies K/V. The unit test `a_grouped_fold_is_the_repeated_attention`
    holds the fold to `repeat_kv`'s attention within a derived bound at ratios 16, 4 and 1. The
    bound covers the two products' accumulation orders through the scale, softmax and `P V`.
    Measured: 1.5% of the bound at 16, bit for bit at 4 and 1. The control (heads paired in the
    other order) moves the output by units.
  - On burn-flex the fold also moves an attention to Flex's flash path sooner: its naive path
    takes `rows x keys <= 256K`, and folding multiplies the rows by 16. That is another summation
    order, and the host gates below pass with it.
  - What remains of G1 is the card's side (below).
- Everything else (NoPE layers, the gate, the logit scale and cap) is model-level composition of
  ops the backend has. No `burn-tt`, `tt-kernels`, `tt-isa` or firmware change is needed for phase 1.

## Host correctness (phase 1)

The reference is `crates/tt-models/reference/glimmer_reference.py` (uv, `transformers` 5.24.1,
torch 2.14.1+cpu, F32, eager). It never builds the whole model either. It streams each
`MuseGlimmerTextDecoderLayer` from the mmap'd shards through `transformers`' own modules. At depth
8 or less it first asserts its loop equals `MuseGlimmerTextModel.forward` on a model of that depth,
**bit for bit** (passed at depth 4).

`crates/tt-models/tests/glimmer_host.rs` (weights-gated, `--release`):

- `the_preset_is_the_checkpoints_shape`: the preset equals the script's printed `text_config`.
- `the_first_four_layers_load_and_reproduce_the_reference_implementation`: layers 0-2 sliding, layer
  3 global and unrotated. Raw prompt, 2,201 tokens (past the window), chat prompt (159 tokens):
  top-10 equal, logits close.
- `the_whole_model_streamed_reproduces_the_reference_implementation`: 52 layers streamed. Raw prompt
  top-10, and the chat prompt's greedy answer teacher-forced in one pass (each position's argmax is
  the reference's next token).

Unit tests in `glimmer.rs` (no weights): a prompt at once leaves the cache its tokens one at a time
do (window shorter than the prompt), with a control that a token past the window still moves the
logits through the global layers; one unrotated global layer is blind to the order of earlier tokens
(control: rotated, it is not); the grouped fold is `repeat_kv`'s attention within a derived bound
at ratios 16, 4 and 1 (control: the heads paired in the other order); streaming the layers computes
the resident model bit for bit; the preset's global layers are the card's 3, 7, ..., 51.

Results: "Phase 1 results" below.

## Precision plan and memory

Under the performance contract (ADR 0006/0008: BF16 activations, BFP8 weights, HiFi2, deterministic,
held to recorded agreement thresholds against the base model):

| part | format | GB |
|---|---|--:|
| 52 layers' matrices (25.16B) | BFP8 (1,088 B a 1,024-value tile) | 26.74 |
| head (1.34B) | BFP8 | 1.43 |
| token table (1.34B) | BF16 (rows looked up) | 2.69 |
| norms | F32 | ~0.001 |
| **total** | | **30.86** |

One p150 (32 GB GDDR) cannot hold 30.9 GB of weights beside programs, traces and activations, so the
default is **two cards, tensor parallel** (the Megatron layout of
[tensor-parallelism.md](tensor-parallelism.md)). 32 query heads -> 16 a card, 2 KV heads -> 1 a card;
`q|k|v|gate` column-parallel by heads; `gate|up` column-parallel (9,984 = 312 tiles a card); `o` and
`down` row-parallel (`K` halves of 2,048 and 9,984). The head is split by vocabulary columns (101,024 a
card) with the greedy pick on halves.

| per card | GB |
|---|--:|
| layers (half) | 13.37 |
| head (half) | 0.71 |
| table: replicated / split | 2.69 / 1.34 |
| **weights** | **16.77 / 15.43** |
| KV, BF16, every layer's cache full length (today's `FixedCache`): 8k / 128k / 1M | 0.22 / 3.49 / 27.9 |
| KV, BF16, sliding layers a 2,048 ring + global full (gap G2): 8k / 128k / 1M | 0.10 / 0.91 / 7.02 |

So two cards fit to ~128k context with today's cache and to ~1M with a windowed cache (BFP8 KV would
halve it). A one-card fallback would need BFP4 matrices (14.15 + 0.76 + 2.69 = 17.6 GB). That is
outside the performance contract's default and would need its own quality record. It is not planned.

The reference contract on the card (F32, 111 GB) fits nowhere. As with Inkling's prelude, it is checked on the
truncated model (4 layers F32: 7.7 GB + head 5.4 + table) against burn-flex. The whole model is held
to the base model under the performance contract.

## Floors (two cards, batch 1)

Bandwidth 487 GB/s a card, compute 332 TFLOPS HiFi2 a card (owner's figures).

- **Decode:** each card reads 14.08 GB of weights a token (its halves; the table one row) -> **28.9 ms
  a step, 34.6 tokens/s**. Add the KV read: +0.20 ms at 8k, +1.9 ms at 128k (ring + global), +14.4 ms at
  1M; the cross-card exchanges (two a layer, 104 a step, ~3 us each on the E1s today) ~0.3 ms.
- **Prefill** (FLOPs a token: 50.3 G in the projections; attention 4 x 32 x 128 x keys, sliding layers
  at most 2,048 keys, global layers the whole prefix):

| prompt | GFLOP / token | floor tokens/s (2 cards) | whole prompt |
|--:|--:|--:|--:|
| 1,024 | 50.8 | 13,080 | 0.08 s |
| 8,192 | 52.3 | 12,685 | 0.65 s |
| 32,768 | 55.1 | 12,054 | 2.72 s |
| 131,072 | 65.6 | 10,124 | 12.9 s |
| 1,048,576 | 163.3 | 4,066 | 258 s |

Today's lanes are far from these (Inkling's 1,016-token prefill 19.03 s on one card;
[compute-bound-prefill.md](compute-bound-prefill.md)). Glimmer inherits that work rather than
starting its own.

## Gaps needing backend work (not done in this lane, but G1's host side)

| # | gap | why | size |
|---|---|---|---|
| G1 | **GQA without copying K/V.** Host side **done** (2026-12-19, `glimmer::grouped_attention`, the fold above). Left for the card: check that the fused decode attention and the flash blocks take 16 groups a KV head (16 rows a decode step, 16 x chunk rows a prefill chunk) within their L1 budgets; Inkling has 3, Qwen4 and the Llamas fewer | a `repeat_kv` on the card copies K/V 16x | a measurement; medium if a kernel's row budget must grow |
| G2 | **Windowed (ring) KV cache for sliding layers**: `FixedCache` keeps `max_len` positions for every layer; the window only selects flash blocks | per card 27.9 GB of KV at 1M, 3.5 GB at 128k, against 7.0 / 0.9 GB with a 2,048 ring | medium: a cache layout of `window` rows a sliding layer, writes at `position mod window`, masks by absolute position, trace-stable shapes; ring keys keep their rotation (applied before caching) |
| G3 | **Long traces and chunked prefill past 32k positions**: `long-context.md` built traces to 32,768 | 1M context | medium-large, shared with Qwen4/Inkling |
| G4 | **RoPE angles at large positions**: `Rope` makes `position x freq` and `sin`/`cos` on the device in F32; at position 1e6 an F32 angle's ulp is 0.06 rad. `transformers` makes the same F32 product, so the oracle has the same rounding, but the device's `sin`/`cos` range reduction at `|x|` up to 1.05e6 must be checked against an F32 reference (SFPU specification model) | sliding layers rotate at absolute positions | small (a gate), larger if the SFPU's reduction is not exact there (host-made tables then) |
| G5 | **Post-norms under row parallelism**: `o` and `down` outputs are normed (`post_*_layernorm`) before the residual add, so the two cards' partials must be summed before the norm; TP item 16 (b) fuses the sum into the residual add, which does not apply | sandwich norms | small (compose sum -> norm -> add); a fused `sum + centred norm + add` later if it measures |
| G6 | **Unweighted per-head q/k RMS norm** on the card: `burn_tt::rms_norm` takes a scale; pass ones (or the 3.87 query scale as the scale, exactly the product order) or add an unweighted form | 2 norms a layer over 34 heads x 128 | small |
| G7 | **Tensor-parallel placement for Glimmer** (`place_split`-style list: `q|k|v|gate` by heads, `gate|up` by columns, `o|down` by `K`), the head by vocabulary, the table placement choice | the model needs two cards | small-medium (generic Llama-family placement exists) |
| G8 | Optional: **`q|k|v|gate` as one product** (8,704 wide) and the logit multiplier folded into the cap's scale | fewer ops a layer | small, model code, perf only |

Not gaps: head_dim padding (128), NoPE (skip the rotation), the sigmoid gate (Qwen3.5, Inkling),
zero-centred norms (Qwen3.5), the logit soft cap (Gemma 4, Inkling), the 202k head split and pick
(Qwen4, Inkling), a 2,048 window (Inkling's 1,024 already runs flash-style).

## Phase 2: the cards (the plan as written 2026-12-19; run 2026-12-23, results at the end)

Scope (owner, 2026-12-19): two cards, BFP8, contexts to 128k. The remaining host prerequisite (no
card): a `--prompt-set` mode in the reference script for the agreement record (decision 4: the four
chat prompts of `prompt_sets/inkling_2_mini.rs`, 32 greedy tokens each, top-5 at every position,
`reasoning_effort="low"`). The streamed reference costs ~1 min a greedy token at full depth, so that
is ~2 h of host time in the background.

| gate | cards | what | card time (estimate) |
|---|---|---|---|
| `stepNNN_glimmer` (truncated, `SMOKE`) | card 0 | first 4 layers: reference contract against burn-flex (F32), performance contract against burn-flex's emulation of the stored values; eager then traced decode equal; a prompt past the window | ~15 min a run (load ~2 min) |
| `silicon_tp_glimmer` (whole model, `SMOKE`) | cards 0 and 1 | BFP8 two-card TP; the prompt set's teacher-forced top-1/top-5 and PCC against HF recorded as the model's thresholds (ADR 0008); greedy chat answer; decode step and prefill at 1k / 8k timed (`cargo xtask bench`) | load ~2-3 min (Qwen4's 60 GB: 109 s), traces ~4 min, gates ~10 min: ~20 min a run |
| long context | cards 0 and 1 | 32k and 128k prefill and decode. 128k needs traces past 32,768 positions (G3's first part); today's full-length cache fits (3.5 GB a card), so G2 is not needed | ~1 h |

First bring-up (G1, G5-G7, placement, the first agreement record), including fixes: **~4-6 h of
two-card time**, then ~20 min a run. `step12_mnist` is not needed unless backend arithmetic changes.

## Decisions (owner, 2026-12-19)

1. **Two cards with BFP8 weights is the default** (~15.4-16.8 GB a card). A one-card BFP4 variant
   (17.6 GB) comes later, with its own quality record.
2. **Phase 2 is scoped to 128k context.** 1M waits for G2 (the ring KV cache) and G3 (long chunked
   traces). *Superseded 2026-12-23: the owner asked for at least 256k, several users, `tt-serve`.*
3. **The DFlash-2 drafter** (`meta-models/Muse-Glimmer-1.5-30B-assistant`, a 5-layer
   Qwen3-architecture model, BF16 5.5 GB) **is a later, separate lane**, as Inkling's DSpark. *Its
   host side is done, 2026-12-23: [muse-glimmer-dflash2.md](muse-glimmer-dflash2.md).*
4. **The agreement record uses the other models' prompt set** (`PROMPT_SET` of the reference
   scripts, `prompt_sets/*.rs`: the capital of France, a Fibonacci function, 17 x 24, a hash table
   for a beginner) with `reasoning_effort="low"`.

## Phase 1 results (2026-12-19, host only, no card)

- **Pinned and fetched:** `meta-models/Muse-Glimmer-1.5-30B` at `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, 12
  shards (59,553,432,752 bytes) and the 4 serving files, every digest verified by
  `cargo xtask fetch-weights --model muse-glimmer-1.5` into the shared `vendor/weights/muse-glimmer-1.5/`.
- **Reference** (`glimmer_reference.py`): depth 4 in 49 s; depth 52, two prompts and 12 greedy tokens, in
  15.6 min (13 GB anonymous memory, the rest of its RSS the mapped shards' page cache). Its streamed loop
  equals `MuseGlimmerTextModel.forward` bit for bit at depth 4. The whole model answers "The capital of
  France is" with " Paris" (17.38, 3.27 above the next), and the chat prompt (`low`) greedily with
  " to=self<|message|>We need answer: Paris. Probably simple." (narrowest margins 0.26 and 0.32).
- **burn-flex against it** (`tests/glimmer_host.rs`, `--release --features weights`): the largest
  of the top-10 logits' differences, top-10 equal everywhere. Run first with `repeat_kv`, again with
  the grouped fold (G1):

| check | positions | `repeat_kv` | grouped fold | time (fold) | peak memory |
|---|--:|--:|--:|--:|--:|
| 4 layers, raw prompt | 6 | 2.7e-5 | 2.3e-5 | 97 s, all three | 18.1 GB |
| 4 layers, past the window | 2,201 | 2.4e-5 | 2.4e-5 | | |
| 4 layers, chat | 159 | 3.3e-5 | 3.3e-5 | | |
| 52 layers streamed, raw prompt | 6 | 1.5e-5 | 1.1e-5 | 12.2 min, both | 10.5 GB |
| 52 layers streamed, chat + answer teacher-forced | 170 | 2.7e-5, 12 of 12 tokens | 2.8e-5, 12 of 12 tokens | | |

The guard (1e-3) catches a wrong layer or constant, not an error bound (as Gemma 4's and Inkling's host
gates). A streamed pass is ~6 min, mostly one core loading and widening each layer, which matters only
to the host gate.

## Phase 2 results (2026-12-23, cards 0 and 1)

**Contract:** performance (ADR 0006/0008): BF16 activations, BFP8 weights, BF16 keys and values, HiFi2, the residual
stream and every sum in F32. Deterministic; held to the base model by agreement, not to bits.

**How it runs.** Tensor parallel over both cards (`tt_models::glimmer::ShardedGlimmer`, `burn_tt::mesh_pair`): 16 query
heads and one key/value head a card, half of every MLP, half the vocabulary. The parts after `o` and `down` cross as
BF16 and are summed in F32 in shard order (two exchanges a layer). `TracedGlimmer` holds the traces: chunks of 128 and
960 rows, one step for all slots.

- **Slots.** Prompts go through a staging cache a chunk at a time and are committed to a slot; a step takes one token
  a slot at each slot's own position. `tt_serve::slots` schedules them ([serving.md](serving.md)).
- **A prompt that goes on from the last one read** starts at the last boundary of 960 tokens the two share
  (`Plan::resumes`), where the sliding layers' rings still hold the window before it: a prompt that extends the last one
  always does, one cut back by more than about a chunk starts over. So does one that extends what a slot still holds,
  prompt and reply: the slot is copied back into the staging cache first (`TracedGlimmer::reload`), so four conversations
  can take turns.
- **Caches (G2, closed).** Sliding layers keep a ring of the window and a chunk; global layers keep every position.
  At 262,144 positions and four slots: 2.16 GB of GDDR a card is left (below).
- **Global attention (G1, closed)** is `burn_tt::attention_bounded` (`tt_kernels::attention_bounded`). Unit-RMS
  queries and keys bound the scores (`3.87 sqrt(128) = 43.8`), so the softmax needs no running maximum: blocks of keys
  sum `e^s V` and `e^s` by addition alone, on as many units as there are.
- **The sandwich norms (G5, closed)** are one op with the sum and the next norm: `burn_tt::sum_norm_add`,
  `y = x + rms_norm(a + b) g` and the next product's normed BF16 input. It is one op whose units hand each other the rows'
  sums of squares and their inverses through L1 (`tt_kernels::sandwich::linked`), or five passes, an op each, where a
  row's parts outnumber the units or L1 or a list has no room. Both ways give the same bits.
- **G6, G7, G8, closed:** q and k normed where they lie (`rms_norm_grouped`), a placement of its own, and `q|k|v|gate`
  one product.

**Agreement with the base model** (`step398_glimmer::four_sequences...`, the four prompts of
`prompt_sets/muse_glimmer_1_5.rs` in four slots at once, teacher-forced, 116 positions). Thresholds: top-1 0.98, top-5
0.98, PCC 0.995.

| build | top-1 | top-5 | PCC mean (least) | run |
|---|--:|--:|--:|---|
| HiFi4 | 99.14% | 100% | 0.999827 (0.998637) | `1798013771` |
| HiFi2 | 99.14% | 100% | 0.999781 (0.997760) | `1798022992` |
| HiFi2, fused sandwich, `q\|k\|v\|gate` | 99.14% | 100% | 0.999806 (0.998226) | `1798025677` |
| the same, attention in longer blocks, weights read ahead | 100% | 100% | 0.999807 (0.998339) | `1798035252` |
| the sandwich norm linked, rows stacked, attention's constants in GDDR | 100% | 100% | 0.999819 (0.998817) | `1798072436` |
| attention's reads shared, a shorter `silu_mul` | 99.14% | 100% | 0.999774 (0.995729) | `1798117409` |
| a chunk's weights streamed | 99.14% | 100% | 0.999774 (0.995729) | `1798121179` |

These are 116 short positions. Past the sliding window (2,048), four layers of both cards read a prompt of 4,797 tokens
and match burn-flex: correlation 0.999894 the least of seven rows, below it with earlier tokens altered
(`step398_glimmer::a_long_prompt_past_the_window_on_two_cards_is_burn_flex_s`, `1798038561`).

**The whole model after a long text** (`silicon_glimmer_agreement`, card run `1798154124`, one slot, weights streamed;
the reference is this model's own F32 on the host, `examples/glimmer_long_reference.rs`): 32,736 tokens of this repository's operating notes (technical text, tables), its
last 96 fed a step each.

| positions | top-1 | top-5 | PCC mean (least) |
|---|--:|--:|--:|
| the last row of each of 34 chunks | 100% | 100% | 0.999396 (0.990479) |
| 96 steps after the text | 97.92% (94) | 100% | 0.999683 (0.998996) |
| the same 96 after only its last 1,920 tokens | 96.88% (93) | 100% | 0.999466 (0.996417) |

Length costs nothing seen here: the steps agree at least as well after the whole text as after its end. Top-1 on this
text is a little under the prompt set's 0.98 in both, with two and three misses. The reference's own first two tokens
lie within 0.1 of a logit of each other at 9 of the 96 positions (8 after the short text), so near-ties could be all of
them; the probe prints each miss's margin since, and has not been run again. It holds the correlation alone. Nothing has been checked between 32,736
tokens and 262,144 but facts recalled.

**Time**, 52 layers, two cards, four slots, 8,192 positions (`silicon_bench_glimmer::glimmer_on_cards`):

| build | chunk of 960 | decode step (4 rows) | run |
|---|--:|--:|---|
| HiFi4, FP32 short reads | 733.2 ms | 82.70 ms | `1798014955` |
| HiFi2, BF16 short reads | 709.7 ms | 76.14 ms | `1798024120` |
| fused sandwich, `q\|k\|v\|gate`, blocks timed for one-row products | 582.4 ms | 66.73 ms | `1798026454` |
| attention in longer blocks, the head by column, weights read ahead | 553.6 ms | 63.29 ms | `1798036530` |
| the sandwich norm linked, rows stacked, attention's constants in GDDR | 508.3 ms | **54.14 ms** (56.24 with every slot sampled) | `1798073538` |
| attention's reads shared, a shorter `silu_mul` | 496.6 ms | not timed with four slots (one: 53.84) | `1798118228` |
| a chunk's weights streamed | **403.3 ms** | **54.05 ms** (55.96) | `1798122222` |

What each change gave on half the model at 4 layers: [log](../learnings/performance-log.md#muse-glimmer-15-on-two-cards-tensor-parallel-traced-four-slots-2026-12-23-cards-0-and-1).

Floors: 28.9 ms a step (weights at 487 GB/s), ~73 ms a chunk of 960 (products at 332 TFLOPS).

**Served at 262,144 positions, four slots** (`cargo run -p tt-serve --release -- --model muse-glimmer-1.5`, the HiFi2
build above): loaded in 74.7 s, traces built in 1,504 s, 0.47 GB of GDDR a card left.

| load | first token | tokens a second |
|---|--:|--:|
| one user, 159-token prompt | 1.12 s | 13.4 |
| four users at once | 2.1-5.8 s | 12.0-13.4 each, 38.8 together |
| a 27,353-token prompt beside three users | 51.5 s | 12.5; the others 6.6 each while it is read |

**A prompt that fills the caches** (`silicon_glimmer_long`, both cards, 263,040 positions a slot, four slots, performance
contract, 2026-12-24): 261,603 tokens read in **181.5 s**, and three facts put into it at 10%, 50% and 90% all recalled in the
reply (`1798122665`). Before a chunk's weights were streamed 262,028 in 207.6 s (`1798115367`); before attention's units shared
their reads and `silu_mul` was shortened 261,770 in 250.4 s (`1798077606`).

| the chunk of 960 starts | global layers attend to | ms a chunk | no streaming | nor shared reads |
|---|--:|--:|--:|--:|
| below 17,280 | 4,800 to 17,280 | **401** | 507 | 526 |
| 17,280 to 66,240 | 66,240 | **458-482** | 570 | 623-630 |
| past 66,240 | 263,040 | **734-743** | 829-832 | 1,022-1,028 |

A step with every slot full is **73.7 ms** (76.7 before); a commit of a full prompt 1.35 s. 2.16 GB of GDDR a card is left.
The traces' build was timed at 943 s, block choices measured in it; a warm start at this
size has not been timed. A chunk past 66,240 attends to all 263,040 positions wherever it starts, so more lengths would
save time from 66,240 to about 200,000; the traces' GDDR is what they would cost.

## Next: speed

**What binds a prompt chunk's products** (card 0, one card's half, 960 rows, performance contract,
`silicon_probe_performance_contract::prefill_products`, `1798085597`; multicast `1798085758`), us:

| product, tiles | as it runs | every read skipped | and no partial reloaded | multicast |
|---|--:|--:|--:|--:|
| `gate\|up` `[30,208,624]` | 2,334 | 1,758 | 1,344 | 2,292 |
| `down` `[30,312,208]` | 1,149 | 1,055 | 781 | 1,239 |
| `q\|k\|v\|gate` `[30,208,136]` | 571 | 366 | 314 | 627 |
| `o` `[30,64,208]` | 288 | 268 | 213 | 260 |

Reads and reloads bind together: skipping the reloads alone, with the reads as they are, gains nothing (2,340 / 1,175 / 573 /
295). Making the reads free would save 0.9 ms of a layer's 4.34; only both together reach 2.65.

Where a step's 54.1 ms go. The weights' reads are 28.9 at the card's full rate and the products take ~34 (0.62 a layer
and 1.6 the head, half the model at 4 layers, profile `1798068822`), the exchanges ~4; the rest is the ops between products. A step nearer 38-44 ms is what the products' measured rate and shorter small
ops would give; below that only fewer passes a token help (drafting, last item).

- [x] **The small ops of a step** (2026-12-24): the sandwich norm's five passes one linked op, a product's few rows of `A`
  stacked eight to a tile by the op that makes them, bounded attention's constant tiles read and not filled, a unit a
  tile of quotients, the host's draws from the cards' parts as they lie. 63.29 -> 54.14 ms.
- [ ] **The rest of them**: the attention's merge is three ops of 15, 6 and 18.5 us a layer where one could do; the two
  sandwich norms 63.5 us each, five dependent passes; the ops once a step that make the masks and indices ~0.5 ms.
- [x] **A chunk's four dense products** (2026-12-24): their weights streamed past resident strips of `A`, the same bits. 4.36 ->
  2.85 ms a layer; half the model at 4 layers 34.43 -> 28.50 ms a chunk
  ([log](../learnings/performance-log.md#weight-streaming-a-chunks-products-over-resident-strips-of-a-kept-2026-12-24-card-0)).
- [x] **The whole model with it on two cards**: a chunk 496.6 -> 403.3 ms, a prompt that fills 262,144 positions 207.6 -> 181.5 s
  (`1798122222`, `1798122665`), the agreement unchanged (`1798121179`).
- [ ] **Exchanges**: ~4 ms a step and ~70 ms a chunk of 960 over 104 exchanges. BFP8 parts would halve the bytes; it needs
  the agreement run again.
- [x] **`silu_mul`** on a chunk (2026-12-24): an exponential of its own for BF16 results, 3,879 -> 1,261 instructions a tile, within
  1.132e-4 of the exact value before the result's rounding: 423 -> 331 us a layer (profiles `1798094025`, `1798109615`). Its reads bind now.
- [ ] **Global attention at 262,144 positions**: a chunk of 960 over 263,040 keys takes 26.1 ms in the op alone (one card's
  16 heads; 2026-12-24, `1798140562`), 40.7-49.2 before units shared their reads in fours, and its trace holds 19.5 MB of
  lists ([performance-log.md](../learnings/performance-log.md#muse-glimmer-15-global-attentions-lists-more-than-halved-kept-2026-12-24-card-0)).
  A round's few query rows a slot read each key once: three slots of five tile rows 5,253 -> 1,203 us
  ([performance-log.md](../learnings/performance-log.md#muse-glimmer-15-attention-with-a-few-query-rows-reads-each-key-once-kept-2026-12-25-card-0)), not yet
  timed in the model. Next: a reader's copies as one entry each, a shorter exponential.
- [ ] **GDDR margin** at 262,144 positions and four slots: 2.16 GB a card. Each trace keeps its working tensors to itself though one
  runs at a time.
- [ ] **Accuracy at long context**: the whole model against the base model past 8,192 positions. (Three facts asked for
  from a prompt of 262,028 tokens are recalled.)
- [x] **Conversations taking turns** go on from their slots ([serving.md](serving.md)). One that goes back to
  before its last prompt's end by more than about a chunk starts over.
- [ ] **Drafting** with the model's DFlash-2 draft: how many drafted tokens it gets accepted, and what a pass over the drafted
  rows costs, decide it.
