# Plan: `tt-serve` concurrency, active model polish, and hygiene

**Goal.** Finish turning `tt-serve` into a production multi-user, multi-model local host across configurable card pools,
and close the remaining Qwen4-35B-A3B and Muse Glimmer 1.5 performance/quality gaps.

**Dependencies.** Builds on:
- [multi-card.md](../guide/multi-card.md) (`LayoutSpec`, mesh groups, shards and stages),
- [blackhole-native-ptq.md](blackhole-native-ptq.md) (standard BF16 safetensors + `quant_manifest.json` mixed-precision checkpoints and optional BFP8 KV cache).

## Where it stands

- **Static full-context slots.** Qwen4 (`--slots 2`) and Muse Glimmer (`--slots 4`) already take per-slot positions and
  support dynamic join/leave mid-batch, but reserve full static caches + trace sets even for short prompts
  ([tt-serve](../../crates/tt-serve/README.md#slots-conversations-and-limits)); SmolLM2 and Qwen3.5 serve 1 slot only
  (`TracedBatch` shares one position).
- **Single-model `tt-serve-switch`.** [switch.rs](../../crates/tt-serve/src/switch.rs) assumes one loaded model owns
  all cards, so two 1-card models cannot share a 2-card machine (nor two 2-card models share a 4-card machine).
- **Serving gaps.** `presence_penalty` (Qwen4 recommends 1.5 without thinking) and `logprobs` return 400.
- **Active model gaps.** Qwen4 8k prefill is 3,170.7 ms (171 ms above the 3,000 ms target in [prefill.md](prefill.md)).
- **Inkling 2 Mini remains on hold** (see end of this plan).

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

### Step 2: Card-pool-aware `tt-serve-switch`

Files: [switch.rs](../../crates/tt-serve/src/switch.rs), [service.rs](../../crates/tt-serve/src/service.rs),
[tt-serve/README.md](../../crates/tt-serve/README.md).

1. **Track a card pool instead of a single `Option<Running>`.**
   - Add `--cards 0,1` (default: all discovered cards) and read each model's `LayoutSpec` from its `*.toml` file
     (`cards_needed = tp * pp * replicas`).
   - Maintain `Vec<Running>` with each process's assigned card IDs and dedicated loopback `--inner` port.
2. **Concurrent placement and selective eviction.**
   - If a request arrives for an unloaded model whose `cards_needed` fits in free cards, spawn it immediately **without**
     stopping existing models (e.g., two 1-card PTQ models on a 2-card host, or Qwen4 `[0,1]` + Glimmer `[2,3]` on a
     4-card host).
   - If no disjoint subset is free, evict only the minimal idle/overdue overlapping subset (preserving `--hold`,
     graceful `SIGTERM` draining, and `KillMode=control-group` — never `kill -9`).
3. **Observability and timing.**
   - `GET /v1/models` already reports `"loaded": true|false`; extend it to also report `"cards": [...]` per model.
   - Time real model switches (Qwen4 <-> Glimmer) from saved trace snapshots (`TT_TRACE_SNAPSHOTS=1`) and record them
     in [performance-log.md](../learnings/performance-log.md).
4. **Gates:** Extend `crates/tt-serve/tests/switch.rs` with scripted 2-card and 4-card pools verifying concurrent
   disjoint models, selective eviction, and safe shutdown on `SIGTERM`.

### Step 3: Serving API parity and Qwen3.5-4B gate

Files: `crates/tt-serve/src/{api/request.rs, api/completions.rs, api/responses.rs, api/messages.rs, engine.rs,
models.rs, models/load.rs}`.

1. **`presence_penalty`.** Apply the standard penalty over tokens already emitted in the sequence (host logits path
   first, matching where sampling runs for Qwen4 with guessing and Glimmer; card-side path if `--guess off`). Gate with
   unit tests and a Qwen4 non-thinking check (`presence_penalty = 1.5`).
2. **`logprobs`.** Support `logprobs` / `top_logprobs` on Chat Completions and Completions by reading back the top-k
   log-softmax entries on the active step (refuse cleanly only when a backend cannot supply logits).
3. **Qwen3.5-4B served gate.** Add a `silicon_serve` entry for `qwen3.5-4b` (closing the open roadmap item).

### Step 4: Active model refinements

#### Qwen4-35B-A3B
Follow [prefill.md](prefill.md) to close the remaining **171 ms** on 8,192-token prefill (3,170.7 -> **<= 3,000 ms**):

1. Spread `route_pages` over > 32 units in fewer ops (0.80 ms/layer vs 0.12 ms floor).
2. Channel-balance `hyper_read_mix` (one channel currently serves 19.9% vs 12.5% ideal) and fold the element-wise gate
   tail (`div`, `sigmoid`, `mul`) into the op.
3. Fuse DeltaNet's gate inputs (`softplus(a + bias) * -exp(A_log)` and `sigmoid(b)`) into `delta_blocks`.
4. Measure the host wait before a chunk's replay without the profiler and on two cards before building any dispatch
   change.
5. **Quality gates:** Extend agreement verification against HuggingFace past 128 positions and past `dense_limit`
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

- [ ] Paged KV cache serves mixed-length dynamic batches across Qwen4 (and SmolLM2/Qwen3.5) with zero cross-sequence
  bleed under `tt-serve-soak`.
- [ ] `tt-serve-switch` manages a configurable card pool, runs disjoint models concurrently, and passes scripted 2- and
  4-card tests plus timed real switches.
- [ ] `presence_penalty` and `logprobs` work in `tt-serve`, and `silicon_serve` covers `qwen3.5-4b`.
- [ ] Qwen4 prefills 8,192 tokens in **<= 3,000 ms** on two cards (moving the finished items out of
  [prefill.md](prefill.md) and deleting `prefill.md` once Inkling's hold is resolved or split).
