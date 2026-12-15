# Inkling 2 Mini: DSpark speculative decoding

Status: **Phase A done on the host (2026-12-14); Phase B (the card) open.** Roadmap W3, H12
([dataflow-compiler.md](../learnings/dataflow-compiler.md)).

## What DSpark is

Inkling 2 Mini ships its own draft for speculative decoding:
- the file is `mtp.safetensors`, 636 MB BF16, in `thinkingmachines/Inkling-2-Mini`, pinned at the target's
  revision;
- its shape is `config.json`'s `mtp_config`;
- SGLang runs it as `--speculative-algorithm DSPARK`, and the Hugging Face blog calls it "a three-layer DSpark
  draft".

DFlash2 (`incoai/Inkling-2-Mini-DFlash2`) is a separate third-party draft and is not used here.

There is no `transformers` implementation. The source of truth is SGLang at
`f78939950d2be702b4bd312e61a76643cd28b25a`:
- `models/inkling2_mtp.py`;
- `kernels/ops/speculative/inkling2_mtp.py`;
- `models/dflash.py`;
- `speculative/dspark_components/dspark_draft.py`;
- `kernels/ops/speculative/dspark/markov_sample.py`;
- the block-anchored window in `layers/attention/flashattention_backend.py`;
- the target's capture in `models/inkling2.py`.

As built in `tt_models::inkling_dspark`:

| Part | What it does |
|---|---|
| Target features | The residual stream entering visits 5, 23 and 41 (SGLang's `state.partial`), and the final normed state ("index 48", the visit count): `Inkling::hidden_with_taps`, one row a committed token. |
| Context K/V | Each of the 3 draft layers mixes a token's 4 features with its row of `softmax(fuse_weight)` (`[4, 4]`), RMS-norms the mix (`dflare_norm`), and projects keys and values only (`k_proj_ctx`, `v_proj_ctx`; keys head-normed by `k_norm_ctx` and rotated at the token's position, RoPE θ = 1e6). They form the draft's own cache, and only committed tokens enter it. |
| Block | 8 rows at positions `L..L+8`: the anchor's normed target embedding, then `mask_embed` × 7. Qwen3-style pre-norm layers: 24 q / 8 kv heads, head 128, q/k head norms, SiLU MLP 9216. Attention is **bidirectional** over the block and the context. Layers 0 and 2 see context from `L - 1025` (FA4's block-anchored window, 1024 + 1); layer 1 sees all of it. |
| Walk | Final norm, rows 1..8 → `h_s`. A rank-256 recurrent head computes `state, latent = GRU-like(cat[state, markov_w1[prev], h_s, f_rnn])`: `g = σ`, `state' = g·state + (1-g)·tanh`, `latent = tanh`. Here `f_rnn` is the last committed token's mix (row 3), normed. The step's logits are the target head's of `h_s + hidden_out(latent)`; SGLang folds `hidden_out` into `lm_head`, which is the same linear map. They are soft-capped at 30 and masked past the 200,058 used tokens, and the token is the argmax. That is 7 steps, one at a time, starting from the anchor. |
| Shared | The target's embedding and head (`Inkling::embed`, `Inkling::unembed_rows`). The file holds neither. |
| Verify | Linear: one target pass over `[anchor, d1..d7]`, greedy longest-prefix accept, plus the target's own next token. |

## Phase A: on the host, no cards (done)

- [x] **Pin `mtp.safetensors`** in `PINS.toml` and `xtask/src/pin.rs` (`on_request`, with `--model inkling-2-mini`). It
      has 54 tensors, all BF16, 317.9M parameters.
- [x] **`Inkling::hidden_with_taps`** (eager), `Inkling::unembed_rows` (the head without the soft cap), and a
      clonable `State` (a snapshot to return to).
- [x] **`tt_models::speculative`**: the generic `Verifier` / `Drafter` traits and `speculate` (greedy).
      `InklingVerifier` rolls back by restoring the state from before the pass and running the kept tokens
      again. Inkling's convolution states move with every token, so a rejected tail cannot simply be cut off; the
      KV could be.
- [x] **`tt_models::inkling_dspark`**: `DSpark` (loaded strictly) and `DSparkDrafter`.
- [x] **Reference**: `crates/tt-models/reference/inkling_dspark_reference.py`, a plain-torch transcription of the
      SGLang code above that runs on the `transformers` target with the cache recomputed each round.
- [x] **Toy gates** (flex, `cargo test -p tt-models --lib inkling_dspark speculative`):
  - every acceptance count gives the rule target's greedy tokens;
  - the last tap is the head's input;
  - the block attends both ways (the anchor's row moves with the masks);
  - context in pieces equals context at once;
  - local layers forget past the window, and the full layer does not;
  - speculation equals plain greedy for k = 1, 3 and 7;
  - an oracle draft is accepted whole, and an always-wrong draft (the rollback path) still gives the greedy
    tokens.
- [x] **Pretrained gate** (`crates/tt-models/tests/inkling_dspark_host.rs`, `--features weights`):
  - the draft loads with every tensor;
  - the first round's 7 drafts and each step's top 10 equal the reference's, with logits within the guard;
  - the 16-token speculative greedy run gives the reference's greedy tokens;
  - acceptance per round is `[4, 2, 2, 5]`, the reference's.
- [x] **Measured acceptance**: see the table below.

### Measured acceptance (burn-flex, F32, greedy)

The performance contract's prompt set (`tt_models::prompt_sets::inkling_2_mini`), 96 tokens a prompt, k = 7,
`dspark_acceptance_over_the_prompt_set` with `TT_DSPARK_TOKENS=96` (2026-12-14). Every prompt's speculative tokens equal
the reference continuation, all 32 of 32 stored tokens.

| Prompt | Tokens a verify | Rounds |
|---|---|---|
| What is the capital of France? | 2.88 | 33 |
| Write a Python function that returns the n-th Fibonacci number. | 2.72 | 36 |
| What is 17 multiplied by 24? Show your steps. | 3.16 | 32 |
| Explain what a hash table is to a beginner. | 2.16 | 44 |
| **All 145 rounds** | **2.68** | 145 |

Shorter drafts are estimated from the same rounds as `min(accepted, k) + 1`. The walk is sequential, so a shorter
draft is a prefix of the 7, but the round boundaries would differ:

| k (drafts) | Rows a verify | Tokens a target pass |
|---|---|---|
| 7 | 8 | 2.68 |
| 4 | 5 | 2.50 |
| 3 | 4 | 2.32 |
| 2 | 3 | 2.06 |
| 1 | 2 | 1.64 |

These are below the 3.0-3.7 that Inco reports for DSpark at T = 1. Their prompts and lengths differ, and short chat
answers with a code or explanation turn take fewer drafts. About one round in three accepts nothing (`accepted = 0`: 52 of
145).

## What it would take on the card (Phase B)

The step is 56.15 ms on one card, under the performance contract with BFP4 experts
([inkling-codesign-loop.md](inkling-codesign-loop.md), slice 5). A speculative token costs `(verify + draft) / T`,
where `T` is the measured tokens per target pass. Today an 8-row `Chunk` costs about 285 ms
([inkling-loop.md](inkling-loop.md) C3), about 5× a step: no residency plan, 192 convolution-state resets, and the
composed multi-row paths.

Speculation wins when `verify + draft < T × 56.15 ms`. That gives the combined budget for one round:

| k | Rows a verify | T | Verify + draft budget | Today's 8-row chunk alone |
|---|---|---|---|---|
| 7 | 8 | 2.68 | 150 ms (2.7 steps) | 285 ms: 106 ms a token, 1.9× slower than plain |
| 4 | 5 | 2.50 | 140 ms (2.5 steps) | |
| 3 | 4 | 2.32 | 130 ms (2.3 steps) | |
| 2 | 3 | 2.06 | 116 ms (2.1 steps) | |
| 1 | 2 | 1.64 | 92 ms (1.6 steps) | |

So **today DSpark would make decode slower on the card**. It pays only once a k-row pass costs well under
`T` steps, and the draft's own cost (not measured on the card) comes out of the same budget. A decode step is bound
by weight bytes, and a k-row pass reads the same weights once, so the target is a few rows for nearly the cost of one.
The draft per round reads:
- its 3 layers once (about 0.6 GB BF16; the 8 block rows share them);
- the head once for the 7 `h_s` rows;
- 7 sequential walk steps through the head, or through the folded `[vocab, 256]` table.

- [ ] **A verify trace key.** `Chunk` keeps only its last row before the head (`inkling.rs`, `FixedAt::Chunk`).
      Verify needs every row's on-card argmax and the 4 tap rows (the taps are `decode_tapped`'s; only the eager
      path takes them now). It must not reset the convolution states at a mid-sequence start.
- [ ] **Convolution-state rollback on the card.** Two options:
  - the chunk's `carry` (`short_conv.rs`) chooses the state's last row before the run, which is unknown before
    acceptance;
  - so the verify trace outputs each row's state, or a second 1..8-row pass commits the accepted prefix.

  Measure both. The KV needs no rollback, because rows past the committed length are never read
  (`kv_cache.rs`).
- [ ] **An 8-row pass near a step's cost.** The co-design loop's chunk/prefill items (residency-planned chunk
      capture, no per-chunk resets) are the lever. They also speed up prefill.
- [ ] **The draft traced on the card.** It has 3 dense layers (0.32B parameters BF16) plus 7 sequential walk steps,
      each a GEMV through the 200K-row head (`unembed_rows`), or through SGLang's folded `[vocab, 256]` table, which
      reads 9× fewer bytes a step.
- [ ] **Owner decision: exactness.** A `k`-row verify is not the one-row step's bits, because Inkling's step takes
      `t == 1` paths (H12 note). So speculative greedy can differ from plain greedy at near-ties. The options are to
      give those paths a row-equal multi-row form, or to declare the verify's output the performance contract's.
- [ ] **Sampling**: rejection sampling against the draft's step distribution (SGLang `AcceptSampling`) once greedy is
      on the card.
- [ ] Serving (`tt-serve`) behind a flag, and a `SMOKE` entry for the card gate.
