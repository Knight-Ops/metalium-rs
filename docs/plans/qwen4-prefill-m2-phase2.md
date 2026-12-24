# Qwen4-35B-A3B Prefill M2 Phase 2: `PARAMED` Emitters, `burn_tt::Tt` Gap, and Fusion/Balance Plan

**Classification:** Tier 2 — Active Plan & Execution Checklist (`docs/plans/`)
**Base commit:** `main` at `048c0f9a` (post-PR #227 Slices 1–3/5A/5B and PR #228 Slice 4 + Firmware Review Pass)
**Goal (M2):** Qwen4-35B-A3B 8,192-token prefill in **≤ 3.0 s** on 2-card Blackhole (`LayerPipeline`, 20 layers/card, `Numerics::Performance`, release), while keeping both `LayerPipeline` (PP) and `TensorParallel` (TP) supported and holding decode latency and base-model agreement thresholds ([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md), [ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)).

## 0. Status (2026-12-23)

**The whole model is at 3,171 ms** (2,048-row chunks; 3,196 in 1,024) with levers 2 and 3A-3C, from 3,558 / 3,620; decode 56.6 ms, 58.7 / 57.8 before
([log](../learnings/performance-log.md#qwen4-35b-a3b-levers-3a-3b-and-3c-together-on-the-whole-model-kept-2026-12-23-cards-0-and-1)). 171 ms are left to the goal.

Audited against the code at `60f83930`, then built or bounded lever by lever. What the measurements say overrides the sections below.

| Lever | State | Evidence |
|---|---|---|
| 1 `PARAMED` emitters | **Killed before building.** All of a four-layer chunk's copy-back costs 0.2-0.3 ms of 88.9; an 8k prefill's ~11-14 ms (extrapolated), not 200-300 | [log](../learnings/performance-log.md#qwen4-35b-a3b-paramed-programs-for-t0t2-bounded-out-four-layers-not-built-2026-12-23-card-1), [failed-approaches](../learnings/failed-approaches.md) |
| 2 `Tt` against `TtBackend` | **Done at four layers.** Chunk replay 88.90 -> 86.69 ms (`TtBackend` 87.26). The cause was `rms_norm_heads`, not `derived`. At 40 layers `Tt` was run alone (3,473 / 3,551 ms); against `TtBackend` on one commit it is open | [log](../learnings/performance-log.md), gate `step422_heads_read_in_place` |
| 3A `delta_blocks` split, 3C norm balance | **Done at four layers.** Chunk replay 88.9 -> 81.6 ms (-8.2%): 3C -2.3 ms (one run), 3A -5.0 ms by difference | [log](../learnings/performance-log.md#qwen4-35b-a3b-the-raw-delta-rule-in-two-stages-and-the-norms-uneven-ends-over-all-units-four-layers-kept-2026-12-23-card-0), gates `step427_hyper_fused`, `step428_delta_wy_raw` |
| 3B expert pages | **Done at four layers: the deal.** Chunk replay 88.92 -> 87.02 ms (-2.1%), real text -1.5%: the pages left over of a round go to the units GDDR serves fastest. Skipping unused pages on the card (~1.0-2.3 ms more a chunk, by probes) needs firmware and is open | [log](../learnings/performance-log.md#qwen4-35b-a3b-the-fused-moes-pages-dealt-from-the-last-unit-four-layers-kept-2026-12-23-card-0), gate `step426_moe_fused` |
| 3D conv epilogue | **SiLU was already there** (`causal_conv::Epilogue::Silu`), so its gain is in the baseline. The scalar gate as one op is open | `crates/tt-kernels/src/causal_conv.rs` |
| 3E | Open | |

**Premises below that are wrong:**
- Lever 1: `ARG` holds one set a launch, and every kernel of the chunk is in a streamed run that reads it at each batch. T0 and T2 hold half
  the program bytes, not the vast majority. Layers share their programs: 20 have the same distinct T0/T2 programs as four.
- Lever 2: "kept derived" counts copies made, and `TtBackend`'s replays run them too. The runs compared were different binaries with
  different matmul blocks.
- 3A: a block is 32 rows, not 64. `g` and `beta` are a value head's, so only `K K^T` and `Q K^T` are a key head's. No inverse is computed.
- 3C: the slowest-to-median ratio holds for an op alone between barriers; where a trace joins the next op behind it, idle units
  already take that op's work.
- The budget in section 5 counts Lever 1's 200-300 ms, which is not there.

---

## 1. Current Verified Baseline (`Numerics::Performance`, release)

| Configuration | Run ID | Steady 8k prefill (ms) | 20L chunk c0 / c1 (ms) | Decode (ms) | Trace entries (c0/c1) | Trace GDDR (c0/c1) | Copy-back (segs) | GDDR free/ch |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| 4L Card 0 `--profile` (`C=1,024`, `9,216`) | `1797993618` | 1,908.9 host | `88.94` card (4L) | `8.55` card | 4.59 M | 149.4 MB | 58.95 MB (7 segs) | 3.48 GB |
| 40L 2-card `burn_tt::Tt` (`C=1,024`, `9,216`) | `1797994644` | **3,619.6** | 394–399 / 392–396 | **57.82** | 21.74 / 21.94 M | 706.6 / 712.9 MB | 309.4 / 320.1 MB (39/39) | 1.47 / 1.52 GB |
| 40L 2-card `burn_tt::Tt` (`C=2,048`, `10,240`) | `1797993997` | **3,558.3** | 698–701 / 692–695 | **58.73** | 40.22 / 40.57 M | 1,302.0 / 1,313.5 MB | 447.9 / 460.4 MB (40/39) | 1.32 / 1.40 GB |
| 40L 2-card `TtBackend` ref (`C=1,024`, `9,216`, pre-S4) | `1797972642` | **3,542.8** | 384–389 / 381.5–386.4 | 59.81 | 25.95 / 26.14 M | 841.1 / 847.4 MB | 304.4 / 314.5 MB (38/39) | 1.46 / 1.51 GB |
| 40L 2-card `TtBackend` ref (`C=2,048`, `10,240`, pre-S4) | `1797973107` | **3,466.4** | 678–683 / 671.1–674.4 | 60.06 | 46.88 / 47.28 M | 1,515.4 / 1,528.1 MB | 475.0 / 487.0 MB (41/41) | 1.31 / 1.36 GB |

**Gap to M2 (≤ 3,000 ms):** **`466–558 ms`** end-to-end on `C = 2,048` (`~93–112 ms` per 20L chunk slot across 5 pipeline slots). Note that the zero-bubble 4-slot rate on `TtBackend` `C = 2,048` is already `4 × 679 ≈ 2,716 ms`, so cutting chunk latency and/or shrinking the 2-stage bubble cleanly clears 3.0 s.

---

## 2. Lever 1 — Wire Slice 4B (`PARAMED` / `ARG[0..4]`) into Top `PROGRAM_CACHE` Emitters

### Problem & empirical evidence
`ProgramCache` (`crates/tt-kernels/src/program_cache.rs`) keys cached role binaries by their exact word slice. Because L1 buffer base addresses (`a_base`, `b_base`, `out_base`, `prior_base`) and loop/tile counts are baked directly into `LOADI` / `THCON` / `Loop.count` words, double-buffered slots, ragged edges, and layers generate thousands of distinct binaries (`358–519 MB` stored programs across 120 units per card on 40L).

As a result, 40L `C = 2,048` thrashes the 245,760 B `PROGRAM_CACHE` across **39–40 segments** with **`447.9 + 460.4 = 908.3 MB` total copy-back per replay** (`C = 1,024`: 39/39 segments, `629.5 MB` copy-back). On 4L Card 0 (`1797985484`), `PROGRAM_CACHE` hits `243,352 / 245,760 B` (`7` segments, `58.95 MB` copy-back/replay).

**Top 4L `SPACE` report `PROGRAM_CACHE` consumers (`1797985484`, max bytes on a single unit):**

| # | Op / kernel | Max bytes on 1 unit | Share of 245 KiB cache | Notes |
|---:|---|--:|--:|---|
| 1 | `float_matmul` (`blocked matmul gather`) | **83,048 B** | 33.8% | 1,066 rows, 17.34 MB across units |
| 2 | `moe_grouped_fused` (`down` + `gate` + `rows laid dense`) | **63,348 B** | 25.8% | `down` 26,564 B + `gate` 20,952 B + `rows laid dense` 15,832 B |
| 3 | `attention/online` (`online attention gather`) | **59,420 B** | 24.2% | 118.8 KB across 2 rows |
| 4 | `hyper_write_norm` (`p1` + `p0`) | **26,272 B** | 10.7% | `p1` 14,996 B + `p0` 11,276 B |
| 5 | `route_pages` (`sfpu gather`) | **22,408 B** | 9.1% | |
| 6 | `tt_softmax` (`softmax row gather`) | **21,524 B** | 8.8% | |
| 7 | `delta rule WY raw` (`delta rule raw gather`) | **19,112 B** | 7.8% | |
| 8 | `rms_norm_grouped` (`rms apply gather`) | **19,000 B** | 7.7% | |
| 9 | `tt_chain` (`sfpu gather`) | **18,576 B** | 7.6% | |
| 10 | `combine_dense` (`dense combine gather`) | **18,440 B** | 7.5% | |
| 11 | `topk/ids` (`top-k gather`) | **18,352 B** | 7.5% | |

*(Additional smaller consumers: `row_products` 17,852 B, `rms_norm` 16,856 B, `float_mul` 16,684 B, `float_matmul` unblocked 14,152 B, `float_cast` 13,464 B, `topk/pick_normalize` 12,372 B, `delta rule` 11,492 B, `float_matmul` streamed 11,168 B, `argmax/row` 11,052 B, `conv/causal` 10,680 B.)*

### Key architectural insight
`Code::pack_params` (`crates/tt-kernels/src/code.rs:119`) explicitly forbids combining `PARAMED` with `FUSED` (`.ttinsn` on T1) or `STREAMED`.

- **T0 (unpack) and T2 (pack) NEVER use `FUSED`** (T0/T2 firmware refuses `FUSED`) and hold the vast majority of `PROGRAM_CACHE` duplication because L1 address loads (`THCON_SEC0/1_REG3_Base_address`, `THCON_SEC0_REG1_L1_Dest_addr`) live on T0 and T2.
- **T1 (math)** rarely references L1 addresses directly and already deduplicates well across slots and layers.

Therefore, **Phases 1.1–1.4 parameterize T0 and T2 first**, with zero conflict against T1 `.ttinsn` fusion. T1 `PARAMED` is considered only where T1 varies solely by loop count and `FUSED` does not pay for the extra binary duplication.

### Design & host plumbing (`crates/tt-kernels/src/`)
- **`code.rs` (`ParamBuilder`):** ergonomic wrapper over `Code::pack_params` that records `(Kind, arg_idx, shift16, target_word_idx)` patch sites (`ReplaceLo16`, `ReplaceWord`, `LoopCount`) while emitting T0/T2 instruction streams.
- **Optional launch arguments (`dm.rs`, `session.rs`, `barriers.rs`, `trace.rs`, `profile_mode.rs`):** carry `args: [u32; 4]` and `arg_mask: u8` on kernel launch items (zero extra list entries when `arg_mask == 0`). When non-zero, B emits `op::POKE` writes to `mailbox::ARG + 4 * i` (`MAILBOX_BASE + 0x70`) immediately before `op::KERNEL`.
- **Interaction with `op::LOOP` and `store_segmented`:** repeated `POKE + KERNEL` sequences can be compressed by `op::LOOP` with delta words on the `ARG` values; `Session::store_segmented` keeps `POKE`→`KERNEL` ordering intact across segment boundaries; `ProgramCache` continues hashing `(words, len_word)` identically (no `ProgramCache` format change).
- **Runtime safety invariant:** `PROGRAM_CACHE` remains strictly immutable; patching happens on the fly in `tt_firmware::corpus::push_parsed` (already proven with 7 card-side negative controls in `step431_role_runtime_args`).

### Phased rollout checklist
- [-] **Phase 1.0:** Add `ParamBuilder` in `crates/tt-kernels/src/code.rs` and `args`/`arg_mask` `POKE` plumbing through `dm.rs`, `session.rs`, `barriers.rs`, `trace.rs`, `profile_mode.rs`. Add unit + ttsim gate verifying bit-exact equivalence vs non-`PARAMED` and `op::LOOP` delta compression compatibility.
- [-] **Phase 1.1:** `float_matmul` blocked (`crates/tt-kernels/src/matmul.rs`) — parameterize T0 (`a_base`, `b_base`, `prior_base`, `k` loop count) and T2 (`out_base`, `out_tiles`). Target the 83 KiB top consumer first.
- [-] **Phase 1.2:** `moe_grouped_fused` (`crates/tt-kernels/src/moe_fused.rs`) — parameterize T0/T2 L1 slot bases and page/block counts across `gate` / `up` / `down` / `rows laid dense`.
- [-] **Phase 1.3:** `attention/online` (`crates/tt-kernels/src/attention.rs`) — parameterize T0/T2 L1 slot bases (`q`, `k`, `v`, `mask`, `out`) and block loop counts.
- [-] **Phase 1.4:** Medium consumers — `hyper_fused.rs`, `route.rs`, `softmax.rs`, `delta_blocks.rs`, `rms_norm_grouped` (`sfpu/`), and `combine_dense` (`index.rs`).

### Expected gain & kill criteria
- **Target:** cut 40L `C = 2,048` program segments from `39–40` to **`≤ 12`** and total copy-back from `908 MB` to **`≤ 250 MB`**, saving **`~200–300 ms`** per 8k prefill (plus faster trace builds and `+100–200 MB` free GDDR/card).
- **Kill/stop per emitter:** stop parameterizing smaller emitters once 40L copy-back drops below ~100 MB or segment count plateaus. Revert any individual emitter whose extra `POKE` entries + `push_parsed` overhead exceeds its copy-back savings on 4L/40L silicon.

---

## 3. Lever 2 — Diagnose and Close the `burn_tt::Tt` vs `TtBackend` Prefill Gap

### Problem & empirical evidence
Even after Slice 4C fixed the `attention_online` refusal, `burn_tt::Tt` remains slower than `TtBackend` on 40L prefill while beating `TtBackend` on decode by ~2 ms:

- `C = 1,024`: `burn_tt::Tt` **`3,619.6 ms`** (`394–399 / 392–396 ms`, `1797994644`) vs `TtBackend` **`3,542.8 ms`** (`384–389 / 381.5–386.4 ms`, `1797972642`) → **`+76.8 ms` (+10 ms/chunk)**.
- `C = 2,048`: `burn_tt::Tt` **`3,558.3 ms`** (`698–701 / 692–695 ms`, `1797993997`) vs `TtBackend` **`3,466.4 ms`** (`678–683 / 671.1–674.4 ms`, `1797973107`) → **`+91.9 ms` (+18–20 ms/chunk)**.

### Primary smoking gun: `kept derived: 24 -> 0`
From the 40L `C = 2,048` build event tables:
- `TtBackend` (`1797973107`):
  - `warm-up Chunk { c: 2048, len: 10240 } | kept 0 transposes, 12 derived`
  - `capture Chunk { c: 2048, len: 10240 } | kept 0 transposes, 24 derived`
- `burn_tt::Tt` (`1797993997` and `1797982105`):
  - `warm-up Chunk { c: 2048, len: 10240 } | kept 0 transposes, 0 derived`
  - `capture Chunk { c: 2048, len: 10240 } | kept 0 transposes, 0 derived`

`TtTensor::derived` (`crates/burn-tt/src/tensor.rs:332`, called by `ops::relaid` at `crates/burn-tt/src/ops.rs:2182` for RoPE `[1, 1, t, d]` tables and static broadcast layouts) caches relaid views beside their source tensor so they are **not** recomputed inside every chunk replay. Under `burn-fusion` (`crates/burn-tt/src/fusion/{mod,chain,dag,eltwise,custom}.rs`), `0 derived` are retained — either because fusion intercepts RoPE/elementwise ops before `ops::view_op`/`relaid` (materializing broadcasts/expands every chunk) or because fused wrapper handles drop `.derived` caches.

### Secondary confounders to isolate
1. **Binary difference:** `1797993997` ran Pass A3 (`op::LOOP` active) whereas `1797973107` ran pre-Slice-4 — run a clean same-commit A/B of `TtBackend` vs `burn_tt::Tt` on 4L Card 0 `--profile` first.
2. **Measured matmul block variance:** `[64, 64, 288]` picked `[8, 4, 7]` (`1,123.6 us`) in `1797993997` vs `[5, 3, 16]` (`1,170.0 us`) in `1797973107`; pin block caches for the A/B.
3. **Fusion policy regressions on prefill shapes:** inspect whether any `burn-fusion` chains that help decode (`m = 1`) hurt `m = 1,024 / 2,048` residency, copy-back, or barrier structure (e.g., `hyper_read_mix + float_matmul + div + sigmoid + mul`, `conv/causal + ...`, or extra `broadcast/expand` ops).

### Execution checklist
- [x] **Step 2.1:** Run same-commit 4L Card 0 `--profile` A/B (`TtBackend` vs `burn_tt::Tt`, pinned block cache); diff `cargo xtask profile top` and `op` outputs to attribute every millisecond of the gap.
- [x] **Step 2.2:** Trace why `kept derived` dropped `24 -> 0` across `crates/burn-tt/src/fusion/` and `crates/burn-tt/src/ops.rs::relaid`. Restore `TtTensor::derived` caching (or bypass fusion for static `relaid` views/RoPE tables).
- [x] **Step 2.3:** Fix any `burn-fusion` prefill-only regressions exposed by Step 2.1 (gate on `m` / shape where decode and prefill disagree).
- [ ] **Step 2.4:** Validate on 4L Card 0 and 40L 2-card `LayerPipeline` (`C = 1,024` and `C = 2,048`). Confirm `burn_tt::Tt` matches or beats `TtBackend` prefill while keeping `burn_tt::Tt`'s decode win (`~57–58 ms`).

### Expected gain & kill criteria
- **Target:** **`~80–120 ms`** recovered on `burn_tt::Tt` 40L `C = 2,048` prefill (making `burn_tt::Tt` strictly dominant over `TtBackend` for both prefill and decode).
- **Kill criterion:** if a specific fusion policy still loses on prefill after restoring `derived` caching, disable only that policy above a row-count threshold rather than abandoning `burn_tt::Tt`.

---

## 4. Lever 3 — Additional Fusion & Multi-Core Load-Balancing Opportunities

Ranked by expected impact on 40L `C = 1,024 / 2,048` prefill using Pass A3 4L Card 0 `--profile` (`1797993618`, `Chunk { c: 1024, len: 9216 }`, `88.94 ms` card clock, `185 / 304` ops timed = `48.68 ms`).

### 3A. `delta rule WY raw` — Break the 64-Unit Ceiling (`crates/tt-kernels/src/delta_blocks.rs`)
- **Evidence (`1797993618`, op 118):** `2,814.3 us` / layer (`8,435.8 us` across 3 DeltaNet layers in 4L = **17.3% of timed ops**, `~42.2 ms` per 20L card). Runs on **only 64 of 120 units** (46.7% of the chip idle!). Bytes floor = `247.1 us` (`2,567.1 us` lost/layer; mover `packed 1,942.8 us`, `rest 687.7 us`).
- **Root cause:** `slices()` (`crates/tt-kernels/src/delta_blocks.rs:331`) stops at `n = 2` (`vh = 32 × 2 = 64` jobs) because `vt = 4` (`vd = 128`) and `n = 4` yields 128 jobs (`128 > 120`). Meanwhile, Phase A (per-block `g_scan`, `exp` decay masks, `A_raw = K @ K^T * decay`, triangular solve, `W = A_inv @ K`, `U = A_inv @ V`) is **100% independent across all `B = T/64` time blocks** (`32 × 16 = 512` jobs at `C = 1k`, `32 × 32 = 1,024` at `C = 2k`) and currently duplicates K-side work across both `vd` slices.
- **Design:** Split `delta_blocks_raw` into two stages:
  1. **Block-parallel Phase A (120 units):** `(kh=16, block)` computes `A_inv`, `K_dec`, `Q_dec` once (eliminating 2× duplication); `(vh=32, block)` computes `W`, `U`, and block-local `O_intra` across all 120 units.
  2. **Lean sequential Phase B recurrence (64 or 120 units):** reads only `W`, `U`, `K_dec`, `Q_dec` per block and runs `v_new = U - W @ S`, `O_b = O_intra + Q_dec @ S`, `S = decay * S + K_dec^T @ v_new` (no SFPU `exp` or triangular solve on the sequential critical path).
  - *Trade-off to measure:* ~64 MB/layer intermediate GDDR traffic at 400 GB/s ≈ `160 us` vs saving `~1,000–1,400 us` of 64-unit compute.
- **Checklist:**
  - [x] Timed at Qwen4's shape, `T=1024`: 2,674.0 -> 1,242.8 us; one block 134.4 -> 138.8, so one block keeps the single stage.
  - [x] Bit for bit the one-stage op (`step428_delta_wy_raw`, with the control without decay masks), ttsim and card 0.
  - [x] Measured at 4L with `--profile`, `C=1k` (section 0).
  - [x] Measured at 40L on two cards with the other two (section 0).
- **Expected gain:** `~0.9–1.3 ms` / DeltaNet layer → `~13–19 ms` / 20L card → **`~110–160 ms` / 8k prefill**.

### 3B. `moe_grouped_fused` — Balance Expert Pages & Trim L1 Slot Stalls (`crates/tt-kernels/src/moe_fused.rs`)
- **Evidence (`1797993618`, op 78):** `5,190.0 us` / layer (`10,128.6 us` for 2 timed layers = **20.8% of timed ops**, `~40–50 ms` per 20L card). **26% idle units:** slowest unit (unit 2) = `5,189.0 us`, median = `3,666.6 us`, fastest (unit 116) = `2,896.2 us` (**1.42× slowest/median**). Bytes floor = `4,069.5 us` (`1,120.5 us` lost/layer). Mover breakdown: `room 1,644.6 us`, `loops 732.4 us`, `compute 715.4 us`, `written 683.6 us`, `slots 424.1 us`.
- **Design:**
  1. Instrument per-unit active page counts, `GATHER_INDEXED` read counts, and `room` stalls inside `moe_grouped_fused`.
  2. Rebalance expert-page assignment across 120 units (even active-page count / round-robin across `pages`, channel-aware staggering of BFP8 weight reads) to bring the slowest unit down toward the `3,854 us` mean.
  3. Investigate `room 1,644.6 us` — test whether deeper `B` prefetch buffering or earlier credit releases between `gate` / `up` / `down` remove L1 slot stalls.
- **Checklist:**
  - [x] Skew source: the round's left-over pages sat on units 0-30, the rows GDDR serves slowest. Used pages were already even by count.
  - [x] The deal, from the last unit (`moe_fused::page_unit`), bit for bit (`step426_moe_fused`).
  - [ ] Credit and prefetch tuning (`room` stalls): not tried.
  - [ ] Skip unused pages on the card: ~1.0-2.3 ms a four-layer chunk by probes; needs firmware (`SKIP_IF` over `PAIR_CALL` and `TILIZE`).
  - [x] Measured at 4L with `--profile`: `C=1k` 88.92 -> 87.02 ms, `C=2k` 155.15 -> 153.20 ms, about 0.47 ms a layer at `C=1k`.
  - [x] Measured at 40L on two cards with the other two (section 0).
- **Expected gain:** `~0.6–1.0 ms` / MoE layer → `~12–20 ms` / 20L card → **`~100–160 ms` / 8k prefill**.

### 3C. `hyper_write_norm` & `rms_norm_grouped` — Eliminate the `128 mod 120 = 8` Wave Tail
- **Evidence (`1797993618`):**
  - `hyper_write_norm` (op 156, `crates/tt-kernels/src/hyper_fused.rs`): `747.1 us × 4 + 1,202.4 us` fused = **`~4.2 ms` / 4L** (`~21 ms` / 20L card). **46% idle units:** slowest = `745.6 us`, median = `383.0 us`, fastest = `307.2 us` (**1.95× slowest/median**).
  - `rms_norm_grouped` (op 87): `536.9 us` (`2,867.5 us` across 15 ops in 4L, `~14 ms` / 20L card). **29% idle units:** slowest = `535.8 us`, median = `372.3 us`, fastest = `277.3 us` (**1.44× slowest/median**).
- **Root cause:** At `C = 1,024`, `32 tile_rows × 4 streams = 128 jobs` on `120 units` → 8 units execute **2 full jobs** while 112 units execute **1 job** (nearly 2× wall time). At `C = 2,048`, `64 × 4 = 256 jobs` → 16 units execute **3 jobs** while 104 execute **2 jobs** (1.5× wall time).
- **Design:** Split each `(tile_row, stream)` norm job across `k = 2` (or tile-granular) cooperating units along `H = 2,048` (64 tiles → 32 tiles per half-job, one `~1.5 us` peer-L1 `sum_sq` reduction hop, then parallel scale/apply). Yields `256` half-jobs (`C = 1k`) / `512` half-jobs (`C = 2k`) so max/mean drops from `1.95×` (`C = 1k`) / `1.50×` (`C = 2k`) to **`≤ 1.15×`**.
- **Checklist:**
  - [x] Built another way: strips double-buffered, and the units with a job more leave their last strips to a second op over all units. No split reduction, so every sum keeps its order.
  - [x] `step427_hyper_fused` and `step370`, ttsim and card 0.
  - [x] Measured at 4L with `--profile`, `C=1k` (section 0).
  - [x] Measured at 40L on two cards with the other two (section 0).
- **Expected gain:** `~250–300 us` / boundary on `hyper_write_norm` + `~130 us` on `rms_norm_grouped` → `~8–14 ms` / 20L card → **`~60–110 ms` / 8k prefill**.

### 3D. DeltaNet Conv + Activation + Gate Chain Fusion (`crates/tt-kernels/src/causal_conv.rs`)
- **Evidence (`1797993618`, ops 43, 105, 106):** `1,611.7 us` (3 DeltaNet ops) + `556.5 us` + `505.5 us` = **`2.67 ms` / 4L** (`~13 ms` / 20L card). Op 43 chains **13 sequential kernels** (`causal conv gather + conv carry + 9× sfpu gather + 2× native repack`), reading `39.7 MB` and writing `35.1 MB` (`best = 154.3 us` vs `534.7 us` actual!).
- **Design:**
  1. Add optional fused `SiLU` epilogue in `tt_kernels::causal_conv`, eliminating the `conv_out -> silu` GDDR round-trip.
  2. Fuse DeltaNet scalar gate prep (`a + dt_bias -> softplus -> * (-exp(A_log))` and `sigmoid(b)`) into a single L1-resident SFPU op (or absorb directly into `delta_blocks_raw` Phase A inputs from 3A).
- **Checklist:**
  - [x] (Already there before this plan.) Add `SiLU` epilogue flag to `causal_conv` with bit-exact/bounded-error gate.
  - [ ] Fuse scalar gate prep (standalone SFPU op or inside `delta_blocks_raw` Phase A).
  - [ ] Measure 4L `--profile` and 40L 2-card.
- **Expected gain:** `~250–300 us` / DeltaNet layer → `~4–5 ms` / 20L card → **`~30–45 ms` / 8k prefill**.

### 3E. Secondary Opportunistic Fusions, Balance & Pipeline Bubble
- [ ] **`hyper_read_mix + float_matmul + div + sigmoid + mul`** (`4,854.7 us` / 4L, 112 units, busiest channel **19.9%** vs 12.5% even — `22.15 / 111.15 MB` on channel 2): fix channel hot-spot and evaluate fusing trailing `div + sigmoid + mul` into the matmul/read_mix epilogue.
- [ ] **`combine_dense + float_matmul + float_matmul`** (`965.8 us` / 4L, **47% idle units**: slowest `482.7 us` vs median `193.4 us`): rebalance `combine_dense` unit deal.
- [ ] **`float_select`** (op 0, `589.9 us`, `131,072 × 64 B` reads on 96 units): spread across 120 units and coalesce contiguous row runs.
- [ ] **`route_pages`** (`1.89 ms` / 4L across 35 ops, 29% idle units): merge adjacent independent `route_pages` calls.
- [ ] **2-stage pipeline bubble reduction (`C = 2,048`):** once per-chunk latency drops via Levers 1–3, evaluate asymmetric/micro-chunked head/tail slots (e.g., `1k + 2k + 2k + 2k + 1k`) to cut the 2-stage bubble from `~695 ms` to `~350 ms` (`~150–250 ms` end-to-end at `8,192` tokens, subject to trace GDDR budget — note `C = 1k` + `C = 2k` traces both have to fit or share `PARAMED` programs!).

---

## 5. Recommended Execution Order & Combined Budget to M2 (≤ 3.0 s)

Execute in order of certainty and dependency leverage:

1. **Lever 2 first** — fastest diagnosis (~1 day). Restores `kept derived: 24` and aligns `burn_tt::Tt` as the single fast path for both prefill and decode (`~80–120 ms` recovered).
2. **Lever 1 second** — highest-certainty structural win (`PARAMED` / `ARG[0..4]` emitters). Slashes 40L copy-back 3–4× (`~200–300 ms`), speeds up trace builds, and frees GDDR headroom needed by Lever 3.
3. **Lever 3 third** — ordered by ROI/effort:
   1. **3C** `hyper_write_norm` / `rms_norm_grouped` wave-tail split (small, surgical)
   2. **3A** `delta_blocks_raw` 120-unit Phase A/B split (largest compute win)
   3. **3B** `moe_grouped_fused` balance + `room` stall tuning
   4. **3D** `causal_conv` + `SiLU` + DeltaNet gate fusion
   5. **3E** secondary ops + asymmetric pipeline bubble

**Budget roll-up (`40L 2-card LayerPipeline`, `C = 2,048`, `Numerics::Performance`):**

| Step | Expected Δ (ms) | Running conservative (ms) | Running optimistic (ms) |
|---|--:|--:|--:|
| Current Pass A3 `burn_tt::Tt` (`1797993997`) | — | 3,558 | 3,558 |
| Lever 2: `burn_tt::Tt` `derived` / fusion parity | −80 to −120 | 3,478 | 3,438 |
| Lever 1: `PARAMED` T0/T2 emitters (`908 → ≤ 250 MB` copy-back) | −200 to −300 | 3,278 | 3,138 |
| Lever 3C: `hyper_write_norm` + `rms_norm_grouped` wave tail | −60 to −110 | 3,218 | 3,028 |
| Lever 3A: `delta_blocks_raw` 120-unit Phase A/B split | −110 to −160 | 3,108 | 2,868 |
| Lever 3B: `moe_grouped_fused` balance + slot tuning | −100 to −160 | 3,008 | 2,708 |
| Lever 3D: `causal_conv` + `SiLU` + gate fusion | −30 to −45 | **2,978** | **2,663** |
| Lever 3E (upside): secondary ops / asymmetric bubble | −100 to −250 | ~2,878 | ~2,413 |

*(Estimates are illustrative; Levers 3A–3D partially overlap with Lever 1 program-cache savings and are re-baselined after each merged slice. **M2 target ≤ 3,000 ms** is reached cleanly with margin even under conservative assumptions.)*

---

## 6. Verification Protocol (Per Slice PR)

- **Host & firmware checks:** `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, silicon feature clippy, `check-no-sim-in-ship`, `check-no-flex-in-backend` (plus firmware clippy plain & `--features profile` and `cargo xtask fw-size` if any firmware/ISA changes occur).
- **Correctness gates:** ttsim gate with meaningful negative control → Card 0 silicon gates + `step12_mnist::the_mlp_trains_on_a_reduced_dataset` (`cargo xtask silicon --release --device 0`) → `cargo xtask conformance --release` (`0` unexpected failures).
- **Performance & quality gates (`Numerics::Performance`, release):**
  - 4L Card 0 `--profile` (`TT_GEN_CHUNKS=1024`) comparing `cargo xtask profile top|op` against `1797993618`.
  - 40L 2-card `LayerPipeline` (`C = 1,024` and `C = 2,048`, single 2-card run via `/mnt/nvme/tt-lock.sh all ... cargo xtask silicon --release --device 0 ...`), checking steady prefill, decode latency, copy-back MB/segments, free GDDR/ch, and generated tokens / base-model PCC agreement (ADR 0008).
- **Docs:** record run IDs and empirical findings in [performance-scoreboard.md](../learnings/performance-scoreboard.md), [performance-log.md](../learnings/performance-log.md), [silicon-operating-notes.md](../learnings/silicon-operating-notes.md), and any killed ideas in [failed-approaches.md](../learnings/failed-approaches.md).
