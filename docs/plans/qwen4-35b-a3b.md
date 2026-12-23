# Plan: Qwen4-35B-A3B in metalium-rs

The model's current reference, covering how it runs, how to check it and what has been measured, is
[`docs/learnings/qwen4-35b-a3b.md`](../learnings/qwen4-35b-a3b.md). This plan is the execution checklist and its
evidence.

## Context

Qwen4-35B-A3B was released on 2026-12-04 (HF blog). Model type is `qwen4_moe`, from transformers 5.26.0.dev0. It is the next Qwen-family target after Qwen3.5-4B, and the roadmap already names "Qwen3.6/3.8 need DeltaNet with gated output, partial M-RoPE, MoE". The goal is a native `tt-models` implementation that decodes across both Blackhole cards and is checked against burn-flex and Hugging Face.

### Owner decisions (2026-12-04)
1. **The n-gram (PLE) table stays on the host SSD.** N-gram tables are an explicit exception to the device-resident rule.
2. **Source checkpoint:** the official `Qwen/Qwen4-35B-A3B-FP8`. It is 60.2 GB in 33 shards, with E4M3 weights and `[128,128]` block scales (`weight_scale_inv`); the n-gram table has one per-tensor `weight_scale`. It fits the 107 GB free on `/mnt/nvme`.
3. **Experts:** two cards, BFP8, dealt by expert id. This is Inkling's T5 layout.

### Architecture, and what is new relative to Qwen3.5-4B

Text backbone: 40 layers, hidden 2048, vocab 248320, untied head, rms eps 1e-6.

- **Layer pattern.** 3 Gated DeltaNet layers, then 1 attention layer, repeated (attention at 0-based layers 3, 7, …, 39). Every layer has a MoE MLP.
- **Gated DeltaNet.** Same projections as Qwen3.5: `in_proj_qkv` is 2048→8192, `in_proj_z` 2048→4096, `in_proj_a/b` 2048→32 each. 16 key heads and 32 value heads, all 128 wide, conv k=4, F32 state.
  - **Difference:** the gated RMSNorm uses **sigmoid**, not SiLU (`output_gate_type`).
- **Attention (QSA).** 16 q heads, 2 kv heads, head dim 256. q/k norms, partial RoPE over 64 dims with θ=1e7, and a sigmoid output gate. That is all as in Qwen3.5.
  - **New:** an indexer selects the top 512 groups of 4 tokens (budget 2048).
  - Up to 2051 tokens it selects every group, so the attention is exactly dense (confirmed in Phase 0).
- **MoE (new to Qwen).** 256 experts with ff 512. The router is softmax → top-8 → renormalize (`norm_topk_prob` defaults to true). There is a shared expert (ff 512) scaled by `sigmoid(shared_expert_gate(x))`.
  - The FP8 checkpoint stores experts **per expert** (`experts.N.{gate,up,down}_proj`), not fused.
- **Hyper-connections (new).** 4 residual streams, 8192 wide. The embedding is tiled 4×.
  - **Read**, per block (attention and MLP, each with its own weights):
    - `xn = hc_norm(x)`, an RMSNorm over each 2048-wide stream with `(1+w)`.
    - `m = sigmoid(up(silu(down(xn)/4)))`, where `down` is 8192→256 and `up` is 256→8192.
    - The block input is the mean over the 4 streams of `m*xn`.
    - `w = 2·sigmoid(inject(xn)/4)` gives one injection weight per stream.
  - **Write:** `x_i += w_i·out`.
  - **Final:** `hyper_connection_mixer` applies the same read, which collapses the streams to 2048.
- **PLE n-gram embedding (new).** One module, at 0-based layer 1.
  - **Hash.** Splitmix64-derived odd multipliers (seed 1234) are applied to the previous 3 token ids. Products are XORed and reduced mod 16 per-head primes just above 1e7, plus offsets. That gives 16 rows of 128 values, concatenated to 2048.
  - **Projections.** `key_proj` (2048→8192), `value_proj` (2048→2048), plus norms.
  - **Gating.** One signed-sqrt sigmoid gate per stream, computed against the 4 streams.
  - **Conv.** A dilation-3 causal depthwise conv (k=4) with SiLU, added on 8192 channels.
  - The table is ~1.6e8 rows × 128 (20.5B parameters), FP8 in this checkpoint.
- **Ignored on load:** `mtp.*` (a 1-layer MTP head, kept for later speculative decoding) and `model.visual.*`. M-RoPE with equal T/H/W positions reduces to ordinary partial RoPE for text, as `qwen35.rs` already documents.

### GDDR budget per card (two cards)

| Item | Size per card |
|---|---|
| Experts: 128 per card, BFP8, plus a zero block | ~17.1 GB |
| Replicated DeltaNet, attention, shared experts, router, PLE projections, BFP8 | ~1.9 GB |
| Hyper-connection matrices, 0.34B, BF16 | ~0.7 GB |
| Embedding table, BF16 | 1.0 GB |
| Head, BFP8 | 0.54 GB |
| KV cache at 8K (20 KB per token) | ~0.16 GB |
| DeltaNet state | ~0.06 GB |
| **Subtotal** | **~21.5 GB** |
| Traces (Inkling used 8.6 GB) | ~8 GB |

That leaves under 3 GB of headroom, so trace footprint is a tracked risk. The experts are stored first to avoid fragmentation, following Inkling's `pretrained_for_inference_in_parts`.

The exchange list is well inside the 512-entry E1 limit: one `[1,2048]` F32 halves-sum per MoE layer, plus the head pick, is about 41 entries. The dense-32B limit at 153% does not apply.

## Approach

New module `crates/tt-models/src/qwen4/`, split into `mod.rs`, `config.rs`, `hyper.rs`, `ple.rs` and `qsa.rs`. It implements `EagerDecoder` and `FixedShapeDecoder` (ADR 0001: a new family adds a decoder, not a driver). It reuses Qwen3.5 and Inkling pieces by generalizing them rather than copying them.

### Phase 0: Facts, pins, contract exception
- [x] This plan lives at `docs/plans/qwen4-35b-a3b.md`; roadmap entry under "Mixture of experts, generic".
- [x] Write an ADR for the n-gram host exception, [ADR 0007](../adr/0007-ngram-embedding-tables-stay-host-resident.md), and add a line in `AGENTS.md` under "Preserve these contracts". Its scope:
  - only a hashed n-gram lookup table may stay host/SSD-resident;
  - the host hashes token ids and decodes the looked-up rows' storage format (FP8×scale);
  - nothing else is computed on the host.
- [x] Save the same fact to auto-memory.
- [x] Pin the 33 FP8 shards in `PINS.toml` under `[[weights.files]]`, with model `qwen4-35b-a3b`, `on_request = true`, and a pinned revision and sha256. Fetch them with `cargo xtask fetch-weights --model qwen4-35b-a3b`. Pinned at revision `4d35041fcd017a5608bd83bb65388757919d029c`; mirrored in `xtask/src/pin.rs`.
- [x] Write `crates/tt-models/reference/qwen4_reference.py`, a uv script pinned to the transformers commit that contains `qwen4_moe`. It prints:
  - the config and the hash ids for fixed token sequences;
  - the PLE rows;
  - per-module activations and logits for a truncated model (4 layers: PLE at layer 1, attention at layer 3);
  - teacher-forced top-1 tokens for a short prompt set.
  It reads the PLE table and the experts lazily with `safe_open(...).get_slice`, so the run fits in 62 GB.
- [x] Settle from the reference code. Source: transformers `08641c5b43aff7e606734299c606e3a62171bc5f`, `models/qwen4_moe/modeling_qwen4_moe.py` and `configuration_qwen4_moe.py`, plus `masking_utils.py`, read on 2026-12-04:
  - **Router:** `norm_topk_prob` defaults to **true**. The top-8 softmax probabilities are renormalized in F32 and then cast to the logits' dtype.
  - **Final norm:** none. `hyper_connection_mixer`'s read goes straight into `lm_head`.
  - **PLE placement:** `ple_layer_ids` are one-indexed (`[2]`), so the PLE is on 0-based layer 1. Its output is added to the 8192-wide streams *before* that layer's attention read.
  - **Norm conventions:**
    - Every `Qwen4MoeTextRMSNorm` uses `(1+w)` with `w` initialized to zero, computed in F32 and cast back. That covers `hc_norm` (grouped per 2048), the q/k norms, the indexer's q/k norms and the PLE's `norm_key`, `norm_query` and `norm_conv` (grouped).
    - DeltaNet's gated norm is plain `w` (initialized to one), with a **sigmoid** gate (`output_gate_type`).
  - **`q_proj` layout:** viewed per head as `[query 256 | gate 256]`, as in Qwen3.5. The DeltaNet key heads are `repeat_interleave`d to the value heads, also as in Qwen3.5.
  - **QSA is exactly dense at short context.**
    - A query at valid count `c` sees its complete groups (`c // 4`, top-`min(512, ·)` of them) plus its tail tokens `4·(c//4) .. c-1`.
    - So while `c // 4 ≤ 512`, that is up to **2051 tokens**, every causal token is selected.
    - The eager path applies the selection as a mask over keys in position order, so summation order is unchanged.
    - Past it, Phase 6's selection (built 2026-12-15).
  - **N-gram hash.**
    - `shifted[p](t)` is `x[t-p]` when `t-p ≥ 0` and no EOS (248044, which is also BOS) lies in `x[t-p .. t-1]`; otherwise it is EOS. The context starts as two EOS ids. Padded positions become EOS.
    - Multipliers are below `(2^63-1) // 248320`, so each `x·m` is below 2^63. The XOR stays non-negative, and `remainder` equals plain `%`.
    - Head `h`'s modulus is the `(h+1)`-th prime ≥ 1e7. Offsets are prefix sums. The table is padded to a multiple of 512 rows.
  - **PLE conv:** dilation `ngram_size` = 3 and kernel 4, so the state holds 9 positions. The output is `gated + silu(conv(norm_conv(gated)))`, and padding rows are zeroed in both.
  - **MTP:** `mtp.*` is ignored on load (`_keys_to_ignore_on_load_unexpected`).
- [x] The PLE table's layout, read from the shard headers and from transformers' `conversion_mapping.py` and `integrations/finegrained_fp8.py`:
  - **Shape.** 128 tensors `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`, each F8_E4M3 `[1250028, 128]`, in shards 1-11. They concatenate on dim 0 into 160,003,584 rows. That equals the 16 primes' sum (160,003,086) padded to a multiple of 512, so the hash's primes check against the checkpoint.
  - **Scale.** One per-tensor `ngram_embedding.weight_scale`, BF16 `[1]`. Transformers' `FP8Embedding` computes `rows.to(bf16) * weight_scale` in **BF16**: E4M3 is exact in BF16, and the product rounds once to BF16 (RNE). Our host decode does the same: an exact F32 product, then RNE to BF16.
  - **Size.** About 20.5 GB.

### Phase 1: Loader and host model (burn-flex)
- [x] Add an E4M3 + `[128,128]` `weight_scale_inv` decoder: `crates/tt-models/src/fp8.rs`.
  - `fp8::{e4m3, dequantize_blocks, scaled_bf16}`; Inkling now uses the shared `e4m3`.
  - `qwen4::experts::ExpertBank` reads each expert's `weight` and `weight_scale_inv` pair from the mapped shards. It checks every shape and the scale grid at open, dequantises on first use, and keeps 256 experts (LRU).
  - Every dense tensor in the checkpoint is BF16 (`modules_to_not_convert`). But burn-store 0.21 refuses a whole file holding any F8 tensor: it converts every dtype while reading the header, before a filter applies. So `load::load_mapped_shards` reads mapped shards through a `ModuleMapper` instead.
    - It is just as strict, and keeps the file's dtype.
    - Its unit test covers reading beside FP8 tensors, the transposition, and refusals for a missing, misshapen, FP8 or unexpected tensor.
  - Exact against the reference, covering subnormals, ±0, NaN and max (E4M3 has no inf).
  - Reuse Inkling's `ExpertBank` mmap-and-dequantize pattern.
- [x] Add `Qwen4Config` and the `QWEN4_35B_A3B` constant. Following repo convention, it is hard-coded and checked against the reference printout, with `with_layers(n)` for truncation.
- [x] Generalize `qwen35::GatedDeltaNet` and `GatedNorm` (`crates/tt-models/src/qwen35.rs:270`, `:226`):
  - done: `Qwen35Config::output_gate: GateActivation` (`Silu` for Qwen3.5, `Sigmoid` for Qwen4), and `Qwen4Config` embeds a `Qwen35Config` for its mixers rather than a new shape type;
  - the PLE's dilated convolution is its own (`PleLayer::convolve`); Qwen3.5's `convolve` is unchanged;
  - Qwen3.5 stays bit-for-bit (`qwen35_host` passes unchanged).
- [x] Reuse `qwen35::GatedAttention` for dense attention (`qwen4::model`).
  - The indexer's weights stay in the file, ignored by name, until Phase 6.
  - ~~`Qwen4Config::check_context` refuses a state past `dense_limit()` (2051) with `ContextTooLong`.~~ Removed with Phase 6.
- [x] Add `hyper.rs`: `HyperConnection { read, write }` and the final mixer, composed from Burn ops (`burn_tt::rms_norm` over a `[.., 4, 2048]` view, linears, sigmoid and silu, a stream mean, a broadcast multiply-add).
- [x] Add `ple.rs`:
  - **`NgramHash`:** exact u64 splitmix64 and primes, with token history across chunks.
  - **`NgramTable`:** mmaps the FP8 shard tensors on the SSD and returns the decoded `[t, 2048]` rows for a token window.
  - **`PleLayer`:** the device-side projections, gate and conv, with its conv state in the cache.
- [x] Add host tests in `crates/tt-models/tests/qwen4_host.rs` (feature `weights`): hash ids exact, FP8 rows exact, and truncated-model activations and logits against the reference values.
  - Done 2026-12-04:
    - The table's 128 parts hold exactly the rows the hash addresses.
    - The hash's multipliers, moduli and offsets equal the checkpoint's I64 buffers.
    - The first token's 16 rows, and its first row's BF16 values (scale `0x3ba8`), equal the reference's bit for bit.
    - The reference's printed config equals `QWEN4_35B_A3B` field for field.
  - The 4-layer reference (`--layers 4 --hidden --forced`) runs in 16 s at 9.2 GB. Its `hidden[0]` is the tiled embedding, `hidden[1..=3]` follow layers 0-2, and the last entry is the mixer's 2048-wide read.
  - Done 2026-12-04: `four_layers_load_completely_and_reproduce_the_reference_implementation`, in 14 s.
    - It loads all 96 tensors strictly.
    - Every stream before every layer, and the head's input, match to the printed precision. The largest difference is 6.7e-7.
    - The top 10 after the prompt are in order, with logits within 7.9e-6.
    - The argmax matches at every position, over the whole prompt and token by token through `EagerDecoder::forced`.
- [x] Build a full-depth host oracle with lazy experts and a lazy PLE. It is used for model gates; run it alone, per the host-memory note.
  - `Qwen4::qwen4_35b_a3b(40, Precision::F32, ..)`. Only the dense part stays in RAM. Peak RSS is 20 GB, with the 256-expert cache.
  - Gate `the_whole_model_reproduces_the_reference_implementation`, 94 s:
    - the top 10 after "The capital of France is", with logits within 1.5e-5;
    - the argmax at every position;
    - 12 greedy tokens, " Paris. The capital of Germany is Berlin. The capital of".
  - The 40-layer reference produces the same output in about 7 min.

### Phase 2: Generic MoE (roadmap item "Mixture of experts, generic")
- [x] Promote Inkling's MoE into `crates/tt-models/src/moe.rs` (2026-12-05). It now holds:
  - `softmax_routing`, the router Qwen4 uses (softmax, top k on the card via `top_k_ids`, renormalized);
  - `ExpertWeights` and `bank_experts`, the host bank's per-expert products;
  - `ExpertLayout { experts, ff, halves }`, the dense layout (`[hidden, blocks*ff]`; with `halves`, `[E0..h, Z, Eh..2h, Z]`, each half closed by a zero block);
  - `DenseExperts` (three whole matrices), `dense_experts` (every expert, then the routing's weights) and `routed_experts` (each token's products read only its experts' blocks: `burn_tt::matmul_routed`).

  The router stays each model's own: Inkling's sigmoid with bias, Qwen4's softmax. So does the activation: Inkling's softcapped SwiGLU, Qwen4's `silu(gate)*up`, passed as a function. The shared expert also stays each model's own.
- [x] Inkling uses the generic module bit-for-bit. `inkling::{Expert, DenseChunk}` are aliases, and `moe_experts` tries `routed_experts`, then `dense_experts`, then `bank_experts`. The move is pure code motion. `inkling_host` passes at 1.5e-5 and 1.9e-5.
  - Silicon after the move (2026-12-05), all PASS:
    - `step278_inkling` on card 0: the toy model's three gates, the routed experts bit for bit the dense form (the toy's, and the whole model's: 596 s, `1796448371`), the pretrained prelude (`1796449918`), and the whole model traced against HuggingFace (`1796450009`). Its numbers are unchanged from before the move: top-1 92.19%, top-5 99.22%, PCC 0.999693 against the emulation.
    - `silicon_tp_inkling::bfp4_experts_on_two_cards_are_the_one_card_oracles_bit_for_bit` on cards 0 and 1 (1,211 s, `1796445498`).
    - `step302_tp_experts` on ttsim, 4 of 4.
    - Qwen3.5-4B after `HybridCache::new` gained `whole`: `step260_qwen35` (both tests, `1796449441`) and `step263_qwen35_traced` (`1796445147`, `1796448967`).

    Five of these had no `LONG` entry and timed out at the default 120 s. They have entries now.
- [x] Two-card rule. The halves layout and `burn_tt::tp::place_experts` deal each matrix by expert as it reaches the card. Each card's routed products cover its own experts; `down`'s two halves are summed on both cards, card 0's first. The shared expert, the router and attention run replicated, so the cards stay bit-identical.

### Phase 3: PLE on the device path
- [x] `FixedShapeDecoder` gained a per-step host input (2026-12-05):
  - `host_rows()` gives the row width: `ple_dim`, 0 for every other model.
  - `host_input(history, tokens)` gives the rows, F32 of the table's BF16 values.
  - `chunk_with` and `step_with` take them as `[1, c, width]`.
- [x] Both generators upload the host rows. `generate_fixed` and `TracedGenerator` keep the token history. A trace captures the rows as one more F32 input (`InputPayload::F32`, which the tensor-parallel engine also takes), and each replay uploads its rows.
  - `step_payloads` truncates the history to the step's position and then pushes the token. A prompt from position 0 forgets the last prompt's history.
  - `TracedBatch` refuses a model with host rows.
- [x] `assert_native_model` already admits creation data (`float_from_data`) and nothing computed on the host. The n-gram rows are such an upload, so no new allowance was needed.
  - Open: count the declared upload by size and token.
- Open: measure the lookup's latency on the step's critical path. It is in the decode median below, which is not yet split out.

### Phase 4: One-card truncated bring-up (silicon, card 0)
- [x] Gate `step305_qwen4` (steps 303 and 304 are taken in other worktrees). All four tests pass on card 0:
  - **The toy model** (`QWEN4_TOY`, random weights, a synthetic n-gram table), eager: teacher-forced top-1 equal to burn-flex's at every position under `assert_native_model`. 15 ms a token; 468 `matmul_routed` and 52 top-k ids ran on the card.
  - **The toy model, traced:** bit-for-bit its fixed-shape schedule run eagerly (`generate_fixed`), and in agreement with burn-flex. Prompts of 14 and 5 tokens pad a chunk of 16 by 2 rows and a chunk of 8 by 3. 7 ms a step.
  - **The pretrained first four layers, reference contract** (F32 dense experts), eager: 8 free-running tokens identical to burn-flex's. 523 ms a token; the run took 85.7 s.
  - **The pretrained first four layers, performance contract**, traced, teacher-forced against burn-flex's emulated model (`Qwen4::emulating`: the matrices and experts rounded as the card stores them). Top-1 equal at every position; the largest difference was 1.18e-2.
    - Load 45.9 s, trace build 122.7 s.
    - Prompt 911 ms, then 13.1 ms a step.
- [x] The fixed schedule against the eager model on flex: lib test `the_fixed_schedule_computes_what_the_eager_model_does`, with prompts of 5, 8 and 13 tokens. Its negative control: an unmasked chunk fails it.
- [x] No new device ops were needed.

### Phase 5: Full model on two cards (silicon, cards 0 and 1)
- [x] `Qwen4::pretrained_for_inference(config, .., numerics, halves, device)` (2026-12-05):
  - the experts are stored first, one layer's F32 matrices at a time, dealt by expert (`halves`), then stored BFP8 under the performance contract;
  - then every other matrix, as `storage_plan` says;
  - the KV cache stays whole on each card (`FixedCache::zeros_whole_in`, through `HybridCache::new`'s `whole`).

  The attention runs replicated, as Inkling's does. Placed by heads, a prompt chunk's context, held as each card's rows, was refused at a repack, and the cache is only 20 KB a token. Splitting the attention by heads is a later optimization.
- [x] Gate `silicon_tp_qwen4::four_layers_on_two_cards_are_the_one_card_oracles_bit_for_bit`: the halves layout on two cards gives the logits of the same layout on card 0, bit for bit, over 6 greedy steps, traced. PASS, 309 s (`1796430918`'s retry).
- [x] Gate `silicon_tp_qwen4::the_whole_model_on_two_cards_agrees_with_transformers`: all 40 layers, performance contract, traced on `TtBackend`, teacher-forced over the new prompt set `tt_models::prompt_sets::qwen4_35b_a3b`. The set is four chats, generated by `qwen4_reference.py --prompt-set` with `enable_thinking=False`, 128 positions. (Its `prompt` ids are Qwen3.5's template's, not Qwen4's own chat format, which opens with a reasoning-effort system turn: valid for comparing implementations, not what `tt-serve` sends.) The host test holds burn-flex in F32 to it: top-1 equal at every position, the top-5 logits within 1.9e-4.
  - **Agreement**, run `1796434790`, rerun under the final criterion as `1796446713` (1,608 s, every number the same): top-1 94.53% and top-5 100% against HuggingFace. burn-flex's emulated model scores 96.09% and 100%, so the device is within the 2-point margins. Mean PCC against the emulation is 0.993082 (least 0.9518).
  - **Load, traces and GDDR:**
    - load 394-406 s;
    - trace build 458-461 s (Shapes `(64, [8,16])`);
    - GDDR free after loading 13.25 GB (1.66 GB on the fullest channel), after tracing 7.55 GB (0.84 GB).
  - **Speed:** prompts of 19-27 tokens take 1.6-1.9 s. The decode step's median is **81.9-82.0 ms**, host-timed.
  - **The PCC floor**, derived as ADR 0006 asks: the reference contract's arithmetic on the same stored values (`Qwen4::computing_under`, probe `probe_reference_arithmetic_on_the_stored_values`, run `1796436451`) gives 0.992340, top-1 95.31%. The floor is that less `step269`'s 0.005 margin.
  - **Why not Inkling's 0.995.** The two contracts land at the same distance: the same positions are low, to four digits. The per-layer probe `step305_qwen4::probe_streams_by_layer_against_the_emulation` (runs `1796438444` and earlier) shows why:
    - layer 0 moves the streams by ~1e-3 relative; the n-gram and attention layers add ~4e-5 each, so no layer type is wrong;
    - the distance then grows in held jumps at layers 5, 17-19 and 21-23, which is routing near-ties flipping (top 8 of 256, 40 layers): 3.5e-2 relative by layer 24, logits PCC 0.99963 there.

    An exact-F32-product probe (`TT_EXACT_MATMUL=1`) times out even at 6 layers (`1796441854`).
  - Free-running greedy output on two cards: " The capital of France is **Paris**. …".
- [ ] Prompt-set agreement for longer continuations, and more prompts, once decode is faster.
- [x] Record silicon findings in `docs/learnings/silicon-operating-notes.md`. Add a performance-scoreboard row and a performance-log entry, stating the contract and run IDs.

### Phase 6: QSA beyond 2,051 tokens (owner, 2026-12-15: built before long-context benchmarks)

**Built from native ops, no new kernel** (`crates/tt-models/src/qwen4/qsa.rs`). The pinned `transformers`
applies the selection as an additive mask over keys in position order, so the dense attention stays and only its
mask grows. A query's selected keys are summed as the dense attention sums them. Gathered attention would read fewer
keys, but at 8,192 positions a step's whole KV read is ~160 MB, ~0.4 ms on two cards: not worth a new op before it
is measured.

**A decode step gathers since 2026-12-23** ([ADR 0009](../adr/0009-sparse-attention-gathers-its-chosen-keys.md),
[how](../learnings/sparse-attention.md)): the masked form below cost four layers 34.79 ms a step at 131,072 positions,
the gathered one 8.55. The masked form is what a prompt chunk and an eager pass still take.

- **Weights:** each attention layer's `self_attn.indexer.{index_qk_proj, q_layernorm, k_layernorm}`, held on Qwen4's
  `Layer` as `indexer` (the shared `GatedAttention` is unchanged). `index_qk_proj` is stored BF16 under both
  contracts (the scores only choose keys, but a rounding that moves one past another changes the choice).
- **Keys:** the raw indexer key (`[t, 128]`, the projection's last columns) is cached for every position, F32, in a
  `FixedCache` whose key and value slots hold two attention layers' keys each (traced writes and attended slices as
  the KV cache's). Only for a cache longer than `dense_limit()` (2,051): shorter caches carry nothing new.
- **Selection,** only in a pass attending to more than 2,051 positions (a decode bucket of 4,096 or 8,192; a chunk
  attending as far). For each query:
  1. `q`: 4 heads of 128, normed (`1 + w`) and rotated (the attention's partial RoPE, 64 dims) at its position.
  2. Each group of 4 cached keys: averaged, normed, rotated at its first position (the attention's table rows).
  3. Scores: `sum_h relu(q_h . k_g) / sqrt(128)`.
  4. The 512 best complete groups (`g < visible / 4`), plus every key of the query's incomplete group (its tail).
  5. ORed into the causal mask (`true` means skipped).
- **Ties:** the threshold is the 512th largest score, which is a function of the values alone, so any sort's tie
  order gives it. Groups above it are kept; of those equal to it, the earliest, by a running count. This is the
  pinned `transformers`' `select_topk_indices(deterministic=True)`, which the reference script turns on (its default
  `topk` choice among equal scores is unspecified). Scores are sums of `relu`s, so ties are mostly whole groups
  scored 0.
- **The card's sort takes axes of up to 1,024** (`tt_kernels::sfpu::sort::MAX_AXIS`). At 8,192 positions there are
  2,048 groups, so the threshold is found by tournament (`kth_largest`): each 1,024-wide part keeps its 512 largest,
  which together hold the row's 512 largest. On the card this and the ties are one op since 2026-12-20
  (`burn_tt::leave_out`, `sfpu/choose.rs`): a bisection, no sort, for rows of up to `choose::MAX_TILES` packed tiles and
  budgets up to 2,047. The tournament is what other backends and other shapes take, prompt chunks past 24,576 positions
  among them.
- [x] Host model and selection (`qsa.rs` tests against a plain sort with ties; at once against token by token past
  the range; the fixed schedule against eager; negative control: the dense budget's logits differ by 2.4e-2, against
  1.2e-7 agreement).
- [x] Against `transformers` (`qwen4_host`, `qwen4_reference.py --indexer-budget N --synthetic N`):
  - four layers, a 16-token budget (selection from token 20): 64 and 300 tokens, top 10 equal, logits within 8.3e-6
    and 5.0e-6;
  - the checkpoint's budget at 2,100 tokens: the host's DeltaNet (token by token) and the reference's (chunked)
    drift ~2e-3 apart there, more than the selection moves the logits (8.2e-4). So the test holds the selection's
    effect, selected minus dense: off by 2.8e-4, within 4e-4. The cause was dumped and measured: the last query's
    512 groups are the reference's but one swap at the threshold (its 512th and 513th, 0.02% apart).
- [ ] **Adopt the flash-style attention when inkling-loop lands it** (owner, 2026-12-15: Inkling's long contexts
  collapsed; the kernel will serve Qwen4's attention too). QSA needs its arbitrary-mask path: past 2,051 positions the
  mask is the causal one ORed with each query's unselected groups of 4 keys (requirement sent to the Inkling session).
  Long-context numbers taken before then are the composed attention's.
- [x] On the card, card 0 (`step305_qwen4`, a 64-token budget, a 100-token prompt from the prompt set):
  - eagerly, reference contract: max |Flex − card| 1.5e-2, every teacher-forced top-1 equal, 8 free-running tokens
    identical (`1797363581`);
  - traced, performance contract (a 128-position cache, chunks of 16 attending to 64 or 128): 2.3e-2, every top-1
    equal, 12.6 ms a step selecting (`1797363730`);
  - for scale, the dense gates on 17 tokens: 1.2e-2 (`1797358919`).
- [ ] On the card, at length: the whole model on two cards at
  4,096 and 8,192 positions (`qwen4_traced_generation`, `TT_GEN_MAX_LEN`, `TT_GEN_CONTEXTS`).

### Phase 7 (later): Speed and follow-ons
- Profile with `cargo xtask bench --profile`.
- **Rough roofline:** about 3 GB per card per token, so ~6.5 ms at 470 GB/s. Expect op count, not bytes, to dominate, as with Inkling (~21 µs an op).
- Fusion candidates, through fusers where possible:
  - the hyper-connection read as one op (80 a token);
  - DeltaNet in fewer ops (an existing roadmap item, which also helps Qwen3.5);
  - a token's three routed products as one op.
- Later: chunked WY prefill, MTP speculative decoding, vision with M-RoPE, batch 32, and host-side BFP packing to shorten the load (≈ Inkling's 280 s scaled up).

## Critical files
- **New:**
  - `crates/tt-models/src/qwen4/{mod,config,hyper,ple,qsa}.rs`
  - `crates/tt-models/src/fp8.rs`
  - `crates/tt-models/reference/qwen4_reference.py`
  - `crates/tt-models/tests/qwen4_host.rs`
  - `crates/tt-tests/tests/step3xx_qwen4.rs`, `silicon_tp_qwen4.rs`
  - `docs/plans/qwen4-35b-a3b.md`, `docs/adr/0007-ngram-embedding-tables-stay-host-resident.md`
- **Modified:**
  - `crates/tt-models/src/{qwen35.rs, inkling.rs, moe.rs, load.rs, generate.rs, lib.rs}`
  - `crates/tt-tests/tests/ladder_support/mod.rs`
  - `PINS.toml`, `xtask/src/silicon.rs`
  - `AGENTS.md` (contract line, and Qwen4 in the `tt-models` list), `docs/plans/roadmap.md`
- **Reused as-is:**
  - `burn_tt::{top_k_ids, matmul_routed, rms_norm, rope, attention_wide}`
  - `kv_cache::FixedCache`
  - `rope::Rope`
  - `TpEngine` and `Mesh` (`crates/burn-tt/src/tp.rs`, `crates/tt-kernels/src/mesh.rs`)
  - `load::load_safetensors_shards`
  - `quant::Plan` and `WeightOptions`

## Verification
- **Format and lint:** `cargo fmt --all --check`, and `cargo clippy --workspace --all-targets -- -D warnings`, also with `--features tt-tests/silicon`.
- **Host:** `cargo test -p tt-models --features tt-models/weights --test qwen4_host`. Phase 0 reference values must match exactly where exact (hash, FP8), and within derived bounds elsewhere.
- **Regressions from the refactors:**
  - Qwen3.5: `step260_qwen35` and `step263_qwen35_traced`, card 0.
  - Inkling: `step278_inkling` and `step302_tp_experts`, plus `silicon_tp_inkling` on `--device all`.
- **New gates:**
  - `cargo xtask silicon --release --device 0 --filter step3xx_qwen4`
  - `cargo xtask silicon --release --device all --filter silicon_tp_qwen4`
  - Run them alone, because of host memory.
- **Wider checks:** if any `burn-tt` op or routing changes, also run `cargo xtask conformance --release` and the `step12_mnist` training regression on card 0. If anything ships, run `cargo xtask check-no-sim-in-ship` and `check-no-flex-in-backend`.
