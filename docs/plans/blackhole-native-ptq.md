# Plan: Blackhole-native post-training quantization (PTQ)

**Goal.** Build an offline PTQ pipeline targeting **Blackhole's native hardware formats only** (`BFP8`, `BFP4`, `BFP2`,
`BF16` — zero runtime dequantization overhead and zero firmware changes) so BFP4 keeps accuracy within
[ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md) thresholds while halving
weight bandwidth and doubling Matrix Unit throughput (`LoFi` 1 phase vs `HiFi2` 2 phases).

**Scope decisions.**
- **Native Blackhole formats only.** We do **not** probe unmeasured `FP8 (e5m2)`, `INT8`, or `BFP*a` ISA codes, and we
  do **not** build software SFPU INT4 dequantization (the SFPU is ~1/64th of `MVMUL`'s rate;
  [dataflow-compiler.md](../learnings/dataflow-compiler.md) T2).
- **Target models:** Validate fast on SmolLM2-1.7B, then run on **Muse Glimmer 1.5 (30B)** and **Qwen4-35B-A3B**.
  Inkling 2 Mini stays **on hold** (its 99.22% -> 92.19% RTN BFP4 drop will automatically benefit when un-held).

## Why RTN BFP4 fails on Blackhole

From [format.rs](../../crates/tt-isa/src/format.rs), [tile.rs](../../crates/tt-isa/src/tile.rs), and
[bfp.rs](../../crates/tt-layout/src/bfp.rs):

| Format | Tile slot | Magnitude bits | Shared exponent | Phases with BF16 `A` (`full_precision_phases`) |
|---|--:|--:|---|--:|
| BF16 | 2,112 B | 7 (IEEE mantissa) | per datum | 4 (HiFi4) |
| BFP8 | 1,152 B | 7 + sign | 1 byte per 16 face-row datums | 2 (HiFi2) |
| BFP4 | 640 B | 3 + sign (`0..7`) | 1 byte per 16 face-row datums | **1 (LoFi)** |
| BFP2 | 384 B | 1 + sign (`0..1`) | 1 byte per 16 face-row datums | **1 (LoFi)** |

Every 16 consecutive datums along a tile's 16x16 face row share one 8-bit exponent. Round-to-nearest (RTN) BFP4 fails
(SmolLM2-1.7B MLP BFP4: top-1 **86.6%**, PCC **0.93**; Inkling experts: **99.22% -> 92.19%**) because **one outlier
weight in a 16-datum group inflates the shared exponent and crushes the other 15 weights to zero**. Moving outliers
offline (scale absorption into norms) and optimizing the shared exponent + error feedback (BFP-block GPTQ) directly on
Blackhole's exact packing grid solves this at **zero runtime cost**.

```mermaid
flowchart LR
    BASE["Base Checkpoint<br/>(BF16 / FP8)"] --> CAL["1. Streaming Calibration<br/>128-512 tokens (prose + chat/code)<br/>H = 2 X^T X + lambda I, act maxes"]
    CAL --> SMOOTH["2. SmoothQuant / AWQ Absorption<br/>Fold s into RMSNorm & linear pairs<br/>(0 extra runtime ops)"]
    SMOOTH --> GPTQ["3. BFP-Block GPTQ<br/>16-datum exponent clipping +<br/>H^-1 error feedback on bfp::pack_tile"]
    GPTQ --> SOLVE["4. Mixed-Precision Solver<br/>Per-matrix KL/MSE sensitivity<br/>assigns BF16 / BFP8 / BFP4"]
    SOLVE --> TTQ["5. Pre-Packed .ttq Artifact<br/>By-column tiled bytes + manifest<br/>(fast DMA load)"]
```

## Implementation steps

### Step 1: Unified `QuantManifest` and `WeightSource`

Modified: [quant.rs](../../crates/tt-models/src/quant.rs) and model loaders (`llama.rs`, `qwen35.rs`,
`qwen4/model.rs`, `glimmer/checkpoint.rs`).

1. **Define `QuantManifest` (serialized as `quant_manifest.json`):**
   - Header: `format_version`, `base_model`, `base_revision`, `calibration_digest`, `packing_spec` (referencing
     `tt_layout::bfp` exact rules), total GDDR estimate.
   - `tensors`: map of parameter name -> `{ format: F32 | Bf16 | Bf16Stored | Bfp8 | Bfp4 | Bfp2, sha256, layout:
     ByColumn | Interleaved, shape, absorbed_scale: Option<String> }`.
   - `absorbed_norms`: optional overrides for `RMSNorm` scales (and any folded adjacent linear scales).
2. **Introduce a `WeightSource` trait** replacing ad-hoc per-model `storage_plan` / `card_storage` / raw safetensor
   loading branches:
   - Implementations: `SafetensorsSource` (today's path, including `fp8.rs` decode) and `TtqSource` (Step 6).
   - Keep `quant::Emulated` as the CPU oracle for any `QuantManifest`: `bfp_round_trip` must stay bit-for-bit equal to
     `tt_layout::bfp::pack_tile` and the card's packer (`step92_bfp_formats`, `step94_bfp_storage`).
3. **Gate:** Existing `quant.rs` unit tests + new manifest round-trip test verifying every target model produces an
   identical `QuantManifest` for today's default `Numerics::Performance` rules.

### Step 2: New `crates/tt-quant` crate and streaming calibration

New crate: `crates/tt-quant` (classified as **`DEV_ONLY`** in [ship.rs](../../xtask/src/ship.rs); run
`cargo xtask check-no-sim-in-ship`). Expose CLI subcommands via `tt-quant` binary (and optional `cargo xtask quantize`
wrapper).

1. **Calibration dataset loader (`calibrate.rs`).**
   - Accept a JSONL / text file of 128-512 representative token sequences mixing general prose (e.g. WikiText-2) with
     coding and tool-calling chats (avoiding any prompt in `prompt_sets/*` used for agreement scoring, so calibration
     never leaks into evaluation).
2. **Layer-by-layer streaming capture.**
   - Stream one transformer layer at a time on host CPU (or on card F32/BF16 when available) so 30B-35B checkpoints fit
     comfortably in host RAM without holding full F32 weights.
   - For each linear projection input $X \in \mathbb{R}^{M \times K}$:
     - Accumulate the damped input Hessian $H = 2 X^T X + \lambda I$ (use block/diagonal storage for very wide $K$ when
       full $K \times K$ exceeds budget, storing exact $K \times K$ for dense layers up to $K = 8192$ — 256 MB in F32).
     - Track per-channel activation maxima $a_j = \max_m |X_{m,j}|$ and RMS.
   - **MoE layers (Qwen4's 256 experts):** Track per-expert token hit counts and accumulate $H_e$ only from tokens
     actually routed to expert $e$; fall back to weight-only/isotropic damping for experts with fewer than a minimum
     token threshold (e.g. < 16 tokens).
3. **Cache statistics** under `$TT_CACHE_DIR/quant-stats/<model>-<calib_sha>/` so smoothing, GPTQ, and solver sweeps
   do not re-run calibration.

### Step 3: Zero-runtime-cost SmoothQuant / AWQ outlier absorption

File: `crates/tt-quant/src/smooth.rs`.

1. **Per-channel migration scales.** For each `(RMSNorm, linear_group)` boundary (e.g., `input_layernorm -> qkv`,
   `post_attention_layernorm -> gate|up`), compute:
   $$s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$$
   (clamped safely away from zero/inf to preserve finite F32 values).
2. **Block MSE grid search.** For each layer, search $\alpha \in \{0.25, 0.35, 0.5, 0.65, 0.75\}$ (and optionally AWQ
   salient-channel weighting) to minimize calibrated block output MSE under BFP4 emulation (`bfp_round_trip`).
3. **Absorb scales with zero runtime ops:**
   - Replace `RMSNorm` scale $\gamma \leftarrow \gamma / s$ and linear weight $W \leftarrow \operatorname{diag}(s) W$.
   - Where architecture allows (gated MLP linear outputs), absorb reciprocal scales between `up_proj` and `down_proj`
     ($W_{\text{up}} \leftarrow W_{\text{up}} \operatorname{diag}(s)^{-1}$, $W_{\text{down}} \leftarrow
     \operatorname{diag}(s) W_{\text{down}}$), and between `v_proj` and `o_proj` where un-normed/linear.
   - For fused projections (`q|k|v`, `gate|up`), use a single shared $s_j$ over the common input dimension $K$.
4. **Equivalence gate:** Before quantizing, verify that the F32 forward pass with absorbed scales matches the base
   checkpoint within F32 rounding noise (`logit PCC > 0.999999`), proving zero architectural drift and **0 extra ops**.

### Step 4: Hardware-exact BFP-block GPTQ

File: `crates/tt-quant/src/bfp_gptq.rs`.

1. **Operate directly on Blackhole's tile geometry.** Respect [bfp.rs](../../crates/tt-layout/src/bfp.rs) packing:
   each `[K, N]` matrix is tiled into 32x32 tiles of four 16x16 faces, and each **16-datum face row** shares one 8-bit
   exponent (`shared = max_exponent_in_group`).
2. **Joint shared-exponent clipping.** For each 16-datum group $b$:
   - Compute the natural exponent $e_{\max} = \max_{i \in b} \operatorname{exp}(\operatorname{bf16}(w_i))$ and a
     clipped candidate $e_{\max} - 1$ (which clamps the largest outlier to BFP4's max magnitude `7` while doubling
     resolution for the other 15 datums).
   - Pick the candidate minimizing the Hessian-weighted reconstruction error $(w_b - \hat{w}_b)^T H_{bb} (w_b -
     \hat{w}_b)$ (falling back to MSE when $H$ is isotropic).
   - Ensure the chosen exponent and quantized magnitudes encode **exact** valid Blackhole BFP4/BFP8 bit patterns
     (`tt_layout::bfp` decodes them identically).
3. **Cholesky $H^{-1}$ error feedback.**
   - Damp $H$: $\lambda = 0.01 \cdot \operatorname{mean}(\operatorname{diag}(H))$, compute Cholesky factor of $H^{-1}$.
   - Quantize in blocks of 32-128 columns (matching tile columns when packing along `K` or tile rows when packing
     along `N`), propagating quantization error $(W_{:,j} - \hat{W}_{:,j}) / (H^{-1})_{jj}$ into remaining unquantized
     entries inside the block and then updating trailing columns via BLAS/matrix multiply.
4. **Optional Step 4b — Block-16 Walsh-Hadamard rotation (fallback only).**
   - Build this **only** if Steps 3 + 4 leave a target model below its ADR 0008 floor on BFP4 MLPs/experts.
   - A 16-point Walsh-Hadamard transform aligns **exactly** with BFP's 16-datum shared-exponent block and flattens
     outliers across all 16 entries. Fold offline where linear, or add one tiny 16-lane SFPU butterfly kernel before
     `down_proj` / `o_proj` (gated on a >= 1% net end-to-end win and full accuracy pass).
5. **Exact packing gate:** Every quantized matrix packs cleanly through `tt_layout::bfp::pack_tile` and decodes via
   `quant::bfp_round_trip` with **zero bit delta** against the optimizer's internal quantized representation.

### Step 5: Sensitivity-driven mixed-precision budget solver

File: `crates/tt-quant/src/solver.rs`.

1. **Fixed safety pins:** Always keep routers, shared-expert gates, norm scales, position tables, embeddings, and small
   decision tensors in F32/BF16 (matching [storage-formats.md](../guide/storage-formats.md)). Optionally pin layer 0
   and the final layer/head at `>= BFP8`.
2. **Per-matrix sensitivity scoring:** For every candidate matrix, compute the accuracy impact of stepping
   `BFP8 -> BFP4` (and `BFP4 -> BFP2` only as an explicit opt-in):
   - Fast screen: layer output MSE on the calibration batch.
   - Final rank: $\Delta\text{KL}$ divergence of final-layer calibration logits against the base checkpoint.
3. **Greedy budget allocation:** Given `--target-gb <GB>` (e.g., fitting on 1 card vs 2 cards) and/or `--min-pcc <pcc>`,
   convert the lowest-sensitivity matrices per byte saved from BFP8 to BFP4 until the GDDR budget (accounting for KV
   cache + trace headroom) is met. Emit the final `quant_manifest.json`.
   - Report predicted GDDR per card, predicted decode byte reduction, and held-out calibration KL/PCC.

### Step 6: Pre-packed `.ttq` checkpoint format and optional BFP8 KV cache

Files: `crates/tt-quant/src/format.rs`, [storage-formats.md](../guide/storage-formats.md),
`crates/tt-kernels/src/attention*.rs`.

1. **`.ttq` binary shard format:**
   - Stores pre-tilized, **by-column** (`Layout::ByColumn`) tile slots matching the exact GDDR layout
     (`tt_kernels::tensor::Layout::for_weight`), plus `quant_manifest.json`, absorbed norm scales, and per-shard
     SHA-256 digests.
   - `tt-models` streams `.ttq` shards directly into GDDR via DMA (`Dram::dram_write`), eliminating host F32
     dequantization/repacking spikes and slashing startup weight-load time (Qwen4 128k load is 68 s today).
   - Keep loading existing safetensors checkpoints via `SafetensorsSource` so nothing breaks.
2. **Named BFP8 KV cache option (performance contract):**
   - Add `kv_bfp8: bool` to `WeightOptions` / attention builders so long-context serving (128k-256k) can halve KV GDDR
     compared with today's BF16 KV cache.
   - Gate with `step273_bf16_kv_cache`-style test plus ADR 0008 agreement check on Qwen4 and Muse Glimmer (re-run
     attention microbench first, since [failed-approaches.md](../learnings/failed-approaches.md) noted BFP8 KV lost on
     `attention_bounded` at 263,040 keys without a native BFP8 unpack kernel path — keep opt-in unless both accuracy and
     speed/capacity win).

## Targets and validation gates

| Model | Target configuration | Accuracy floor (ADR 0008) | Expected impact |
|---|---|---|---|
| **SmolLM2-1.7B** (fast dev vehicle) | BFP4 MLP (`gate_up`, `down`), BFP8 rest | top-1 >= 96% (up from 86.6% RTN), PCC >= 0.995 (up from 0.93) | Validates smoothing + BFP-GPTQ before 30B runs |
| **Muse Glimmer 1.5** (30B, 2 cards) | Mixed BFP4 MLP (`gate_up`, `down`) + BFP8 attention | top-1 >= 98%, top-5 >= 99%, PCC >= 0.995 | ~35-40% less decode weight traffic (4-slot 8k decode 54.1 ms -> ~35-38 ms), ~10 GB freed across pair |
| **Qwen4-35B-A3B** | Mixed BFP4 routed experts + BFP8 attention/DeltaNet | top-1/top-5 within 2 pts of emulated reference, PCC >= 0.98734 | Enables 1-card fit option OR frees ~16 GB across 2 cards (4+ 128k slots) |

**Commands.**
```bash
# Host / simulator checks
cargo xtask check-no-sim-in-ship
cargo test -p tt-quant -p tt-layout -p tt-models
cargo test -p tt-tests --test step92_bfp_formats --test step94_bfp_storage

# Silicon agreement & A/B/B/A speed (pinned TT_BLOCK_CHOICES)
cargo xtask silicon --release --device 0 --filter step269_performance_contract
/mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter step398_glimmer::four_sequences
/mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_tp_qwen4
```

## Done when

- [ ] `crates/tt-quant` is in `DEV_ONLY`, builds cleanly, and emits bit-exact `tt_layout::bfp` tiles verified against
  `quant::Emulated` and silicon unpackers.
- [ ] SmolLM2-1.7B BFP4 MLP beats RTN substantially and hits top-1 >= 96% / PCC >= 0.995 on silicon.
- [ ] At least one `.ttq` mixed-precision profile each for Muse Glimmer 1.5 and Qwen4-35B-A3B passes its silicon ADR 0008
  agreement floors and beats BFP8 on decode latency or GDDR headroom.
- [ ] `.ttq` DMA loading cuts weight-load time and removes peak F32 host RAM spikes on Qwen4 and Glimmer.
- [ ] [storage-formats.md](../guide/storage-formats.md), [performance-scoreboard.md](../learnings/performance-scoreboard.md),
  and [performance-log.md](../learnings/performance-log.md) are updated with the measured results.
