# Plan: `tt-serve` concurrency, active model polish, and hygiene

**Goal.** Finish turning `tt-serve` into a production multi-user, multi-model local host, and close the remaining
Qwen4-35B-A3B and Muse Glimmer 1.5 performance/quality gaps. Several models on a configurable pool of cards, and the API
fields of Step 3, are done; several users in one shared cache are not.

**Dependencies.** Builds on:
- [multi-card.md](../guide/multi-card.md) (`LayoutSpec`, mesh groups, shards and stages),
- [blackhole-native-ptq.md](blackhole-native-ptq.md) (standard BF16 safetensors + `quant_manifest.json` mixed-precision checkpoints and optional BFP8 KV cache).

## Where it stands

- **Static full-context slots.** Qwen4 (`--slots 2`) and Muse Glimmer (`--slots 4`) already take per-slot positions and
  support dynamic join/leave mid-batch, but reserve full static caches + trace sets even for short prompts
  ([tt-serve](../../crates/tt-serve/README.md#slots-conversations-and-limits)); SmolLM2 and Qwen3.5 serve 1 slot only
  (`TracedBatch` shares one position).
- **Active model gaps.** Qwen4 8k prefill is under its 3,000 ms; what is left of it is in [prefill.md](prefill.md).
- **Inkling 2 Mini remains on hold** (see end of this plan).

## Completed: Steps 2 and 3

How they work is in [tt-serve](../../crates/tt-serve/README.md).

- [x] **Step 2, a pool of cards for `tt-serve-switch`** (#402): `--cards`, as many models at a time as the cards hold,
  only as few giving way as a request needs, a reset that waits until no model is on any card, `"cards"` in `GET /v1/models`.
  Scripted servers on pools of one, two and four cards; real switches
  [timed](../learnings/performance-log.md#switches-between-models-that-share-the-cards-2027-01-01-cards-0-and-1).
- [x] **Step 3, `presence_penalty` and `logprobs`** (#401, #416): with and without guessing, log probabilities in Chat
  Completions and Completions only, both refused where a model's logits cannot be read. `silicon_serve` holds SmolLM2 and
  Qwen3.5-4B to them on one card, Qwen4 and Muse Glimmer on two (`1798820397`, `1798820836`).
- [x] **Step 3, a served gate of Qwen3.5-4B** (#401):
  `silicon_serve::qwen3_5_4b_serves_its_own_greedy_reply_on_one_card`.

## Implementation steps

### Step 1: Paged KV cache and per-sequence positions

Files: [kv_cache.rs](../../crates/tt-models/src/kv_cache.rs), `crates/tt-kernels/src/attention/`,
`crates/tt-kernels/src/attention_bounded/`, `crates/tt-kernels/src/block_cache.rs`,
`crates/tt-kernels/src/chosen_attention.rs`, [slots.rs](../../crates/tt-serve/src/slots.rs) and its `slots/`.

1. **Shared block pool (`BlockTable`).**
   - Divide KV cache GDDR into fixed-size blocks (64 or 128 tokens — matching tile-row multiples so no BFP exponent
     block or cache slot is split).
   - Each live sequence owns a logical-to-physical block list (`Vec<u32>`); free blocks live in a single free-list per
     model instance.
   - Support copy-on-write prefix sharing so multiple conversations starting with the same system prompt / tool schema
     share physical prefix blocks instead of duplicating them.
2. **Per-sequence positions and block tables.**
   - `SlotDecoder::step`, `TracedDecoder::step`, `ShardedGlimmer`, and `TracedPipeline` already take per-slot
     `positions: &[usize]` and allow sequences to join and leave mid-batch dynamically.
   - Upload per-slot block tables as trace inputs (avoiding host-side shape churn) to back those decoders with the
     shared block pool.
   - Replace the shared `position` assumption in `TracedBatch` (`crates/tt-models/src/batched.rs`) so SmolLM2 and
     Qwen3.5 can also serve multiple dynamic slots.
   - Reuse the block-table machinery already proven in Qwen4's `block_cache` / `select_blocks`
     ([attention.md](../guide/attention.md)).
3. **Gates:**
   - Unit tests for `BlockTable` allocation, exhaustion refusal, prefix sharing, and free-on-cancel.
   - Silicon gate with mixed-length prompts (e.g., 128, 1,024, and 8,192 tokens sharing one batch) checking zero
     cross-sequence bleed and matching standalone greedy outputs.
   - `tt-serve-soak` confirming flat memory under continuous churn and client disconnects.

### Step 4: Active model refinements

#### Qwen4-35B-A3B
The 8,192-token prefill is under **3,000 ms**. [prefill.md](prefill.md) owns what could make it faster still:

1. Channel-balance `hyper_read_mix` (one channel currently serves 19.9% vs 12.5% ideal) and fold the element-wise gate
   tail (`div`, `sigmoid`, `mul`) into the op.
2. Fuse DeltaNet's gate inputs (`softplus(a + bias) * -exp(A_log)` and `sigmoid(b)`) into `delta_blocks`.
3. Measure the host wait before a chunk's replay without the profiler and on two cards before building any dispatch
   change.
4. **Quality gates:** Extend agreement verification against HuggingFace past 128 positions and past `dense_limit`
   (2,051 positions); tighten `assert_native_model` to check n-gram upload size and token count, not just count of
   allowed uploads.

#### Muse Glimmer 1.5
1. **Merge attention combine** (3 ops -> 1 op in `crates/tt-kernels/src/session/ops/attention.rs`) and reduce the
   remaining per-round bias/index ops (~0.5 ms).
2. **Long-context agreement:** Re-measure agreement against the base model past 8,192 positions on the current model
   (previously measured to 32,736 tokens before the drafter and later speed work; currently re-measured to 7,776 tokens).

#### Inkling 2 Mini (on hold)
No card time or feature work while the owner hold remains in effect. When un-held, it plugs directly into:
- [multi-card.md](../guide/multi-card.md): `pp=2` or `ShardedModel` (fixing replicated attention/KV without needing
  `TpEngine` bias/sink forms);
- [blackhole-native-ptq.md](blackhole-native-ptq.md): BFP4 PTQ (closing its 99.22% -> 92.19% 1-card RTN drop);
- Step 1 and [prefill.md](prefill.md): paged KV + DSpark verified on the card + raising `tt-serve` defaults above
  2,048 / 8-row chunks.

## Done when

- [x] `tt-serve-switch` manages a configurable card pool, runs disjoint models concurrently, and passes scripted 2- and
  4-card tests plus timed real switches.
- [x] `presence_penalty` and `logprobs` work in `tt-serve`, and `silicon_serve` covers `qwen3.5-4b`.
- [ ] Paged KV cache serves mixed-length dynamic batches across Qwen4 (and SmolLM2/Qwen3.5) with zero cross-sequence
  bleed under `tt-serve-soak`.
- [ ] Qwen4 prefills 8,192 tokens in **<= 3,000 ms** on two cards (moving the finished items out of
  [prefill.md](prefill.md) and deleting `prefill.md` once Inkling's hold is resolved or split).
