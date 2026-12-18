# Prefill prior art: how other stacks make LLM prefill compute-bound

Researched 2026-12-18 for Qwen4-35B-A3B (Gated DeltaNet + attention, 256-expert top-8 MoE) and Inkling 2 Mini
(MoE + attention). Primary sources only: source at pinned commits, papers, official docs and blogs. Statements
marked *(inferred)* or *(computed)* are ours, not the source's.

Pinned sources (all links below resolve at these commits):

| Repo | Commit |
|---|---|
| fla-org/flash-linear-attention (FLA) | `f78cbeb89d98d84ebcb63ef9dce50d12da2e3456` |
| vllm-project/vllm | `33d70b87596bade081f4d6465b08adf187aa1f70` |
| sgl-project/sglang | `8ccc88111f685ffd3412eb4e380abf812b613804` |
| tenstorrent/tt-metal | `aa8d6087e04f1c66611a7e35e7059a81ffa9504c` |

Short link prefixes: `FLA/` = `https://github.com/fla-org/flash-linear-attention/blob/f78cbeb89d98d84ebcb63ef9dce50d12da2e3456/`,
`VLLM/` = `https://github.com/vllm-project/vllm/blob/33d70b87596bade081f4d6465b08adf187aa1f70/`,
`SGL/` = `https://github.com/sgl-project/sglang/blob/8ccc88111f685ffd3412eb4e380abf812b613804/`,
`TTM/` = `https://github.com/tenstorrent/tt-metal/blob/aa8d6087e04f1c66611a7e35e7059a81ffa9504c/`.

## Lessons for us

1. **Thousands of tokens/s needs only ~5% MFU; we are overhead-bound, not compute-bound.** At ~6 GFLOP/token,
   5k tok/s is ~30 TFLOPS of two cards' ~664. GPU MoE prefill reaches ~20-25% MFU, and so does gpt-oss-20b on four
   Blackhole chips (~45k tok/s) *(computed, section 4)*.
2. **Rows per op are the lever.** Each of these stacks sends 512-16,384 rows to every op in one prefill call: tt-metal
   512-2048 rows per matmul, 2048-128K tokens per call; vLLM and SGLang default to 8-16K tokens. A P150 GEMM gets
   ~53 TFLOPS at M = 640 and ~300 at M >= 2560 (section 3). Our 8-128-row chunks sit at the bottom of that curve.
3. **MoE: sort by expert, pad to the tile, one grouped matmul per projection, over the whole chunk.** vLLM, SGLang,
   TRT-LLM and tt-metal's DeepSeek prefill all do this; tt-metal pads to 32 rows with device-side counts and no host
   sync (section 2). gpt-oss on Blackhole: routed pairs only, 1K TTFT 1,198 -> 137 ms. Tenstorrent's own Qwen3.6-35B-A3B
   still runs down over all experts and gets ~414 tok/s, so that is the pattern to avoid.
4. **MoE chunk size sets the weight-traffic ceiling.** Streaming Qwen4's routed experts once per chunk costs ~18 ms
   per card, which caps prefill at ~7k tok/s for 128-row chunks and ~28k for 512. Routed experts are compute-bound
   only near ~11k tokens per chunk (section 2, computed). Gather rows by index and fuse the weighted sum into the down
   matmul (vLLM epilogue, TRT-LLM finalize, gpt-oss in-place combine). Fold the shared expert in as one more routed
   slot (SGLang `qwen4_exp`).
5. **DeltaNet: split at the recurrence.** The state-independent work goes wide across the grid: decay, `beta K K^T`
   with its triangular inverse, `w`/`u`, `q k^T`. Only `v_new = u - w S` and `S = g S + k^T v_new` run sequentially
   over chunks, parallel over heads and V-blocks (FLA, vLLM, SGLang and tt-metal, section 1). The recurrence core is
   ~10% of a DeltaNet layer's FLOPs.
6. **DeltaNet numerics:**
   - **Gates:** cumulative gates chunk-local in F32, often in log2. Only exponentiate `g_i - g_j <= 0`, and select
     the masked upper triangle out (`where`, or `safe_exp`) rather than multiply by a mask.
   - **State and inverse:** recurrent state and triangular inverse in F32.
   - **Chunk size:** tt-metal on Blackhole runs HiFi4 with F32 DEST for this op only, and chunk **32**, a single
     tile. They found chunk 64's block inverse "ill-conditioned enough that the fp32 block inverse loses precision"
     (section 1.3). This matches our killed composed-WY run (blk16 failed PCC).
7. **Matmul-only inverses suit the matrix unit.** FLA's recursive doubling (`M <- M + M N M`) and vLLM's 4-round
   BF16 Newton-Schulz invert 16x16 blocks with matmuls only. tt-metal uses either Horner on the matrix engine or one
   SFPU forward substitution (Blackhole, chunk 32) (section 1).
8. **Reference point on our hardware:** tt-metal's phased GDN op does T = 2048, 32 heads in 1.28 ms on one Blackhole
   device. Applied to Qwen4's 30 GDN layers, that is ~38 ms per 2048 tokens *(computed)*, so the recurrence alone
   should not stop thousands of tok/s.
9. **Trace big, fixed chunks, or skip the trace.** Qwen3.6 on Blackhole traces one all-layer 2048-token chunk and
   replays it with a runtime `chunk_start`. ttt_compat traces only prompts of 128-8K tokens, because larger ops hide
   the host. Either way the op count per chunk is per layer, not per row (sections 3, 4).
10. **Precision recipe for prefill:** BFP8 (or BFP4 for FFN/experts) weights at HiFi2 (LoFi for BFP4), BF16
    activations, HiFi4 only for SDPA, norms and the DeltaNet core. Tenstorrent uses this; it fits our performance
    contract (section 3).

## 1. Chunked Gated DeltaNet prefill (WY / chunkwise-parallel form)

Papers: Yang et al., *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (NeurIPS 2024,
arXiv:2406.06484) introduces the WY/UT chunkwise form; Yang, Kautz, Hatamizadeh, *Gated Delta Networks* (ICLR 2025,
arXiv:2412.06464) adds the scalar gate.

### 1.1 FLA `chunk_gated_delta_rule` (the reference everybody vendors)

Chunk size: public API default 64, only 16/32/64 accepted (`FLA/fla/ops/gated_delta_rule/chunk.py#L376-L378`).
Optional in-kernel L2 norm of q and k before everything else (`chunk.py#L55-L57`). The forward is four stages
(`FLA/fla/ops/gated_delta_rule/chunk_fwd.py#L42-L106`):

1. **Gate cumsum, chunk-local, F32, in log2.** `g_t = -exp(A_log) * softplus(a_t + dt_bias)` then `tl.cumsum`
   within each chunk, multiplied by `RCP_LN2 = 1/ln 2` so later kernels use `exp2` (`FLA/fla/ops/common/gate.py#L181-L198`,
   `chunk_fwd.py#L42-L52`, `FLA/fla/ops/utils/constant.py#L10`). Output dtype F32 by default (`gate.py#L504`). The
   cumsum restarts every chunk, so exponents stay bounded by one chunk's decay.
2. **Intra-chunk WY (`chunk_gated_delta_rule_fwd_intra`)**, three sub-steps
   (`FLA/fla/ops/gated_delta_rule/chunk_fwd_intra.py#L447-L574`):
   - `A = strictly_lower(beta_i * (k_i . k_j) * exp2(g_i - g_j))`, i.e. `beta * K K^T * Gamma`, accumulated in F32
     (`#L143-L169`).
   - `T = (I + A)^-1`. Hierarchical: the 64x64 is split into 16x16 diagonal blocks, each inverted by
     **forward substitution** (`FLA/fla/ops/utils/solve_tril.py#L34-L77`) or **recursive doubling**, which is matmul-only:
     `M_{k+1} = M_k + (M_k N_k) M_k` for 2->4->8->16 (`solve_tril.py#L80-L130`). Off-diagonal blocks are merged
     exactly, e.g. `Ai_21 = -Ai_22 A_21 Ai_11` (`solve_tril.py#L290`; 4x4 block merge for 64 at `#L319-L411`; fused
     version `chunk_fwd_intra.py#L194-L203, #L376-L381`). Diagonal inverses are kept in **F32** (`Ai` buffer is
     `torch.float32`, `chunk_fwd_intra.py#L503`); the merge dots use `tf32x3`/`bf16x3` or IEEE precision depending on
     hardware (`#L35-L50`). The final `A` is stored in the input dtype (BF16) (`#L502`).
   - `w = T (beta * exp2(g) * K)`, `u = T (beta * V)` (`#L390-L444`); the `u` dots use `allow_tf32=False`.
   For chunk 16 (and Intel) it falls back to separate `chunk_scaled_dot_kkt_fwd` (F32 output) -> `solve_tril` ->
   `chunk_gated_delta_rule_fwd_wy` (`#L545-L573`).
3. **Inter-chunk state recurrence (`chunk_gated_delta_rule_fwd_h`)**: one program per (sequence, value head,
   V-block of 16-64 columns); the loop over chunks is sequential inside the kernel
   (`FLA/fla/ops/common/chunk_delta_h.py#L180`, grid `#L687`). State `h [K, V]` lives in **F32 registers** as 64-row
   slices (`#L106-L112`); per chunk: store `h` (BF16, `h = k.new_empty`, `#L680-L683`) for the output stage, then
   `v_new = u - w @ h` (`#L220-L236`, `h` cast to BF16 for the dot), `v_new *= exp2(g_last - g_t)` (`#L247`),
   `h = h * exp2(g_last) + k^T @ v_new` (`#L253-L261`). Final state is F32 (`#L681, #L684`).
4. **Output (`chunk_fwd_o`)**, parallel over chunks: `o = scale * (q @ h) * exp2(g) + tril(scale * (q k^T) *
   exp2(g_i - g_j)) @ v_new`, F32 accumulators (`FLA/fla/ops/common/chunk_o.py#L110-L162`).

Stability devices, all visible in the code: chunk-local cumulative gates (never a global cumsum); only *differences*
`g_i - g_j` with `i >= j` (non-positive) are exponentiated, the upper triangle is replaced by 0 with `tl.where`
before use (`chunk_fwd_intra.py#L166, #L189-L190`; `chunk_o.py#L152-L153`), so an overflowing `exp2` of a positive
exponent never multiplies into a result; SGLang's copy goes further with `safe_exp(x) = exp(where(x <= 0, x, -inf))`
(`SGL/python/sglang/kernels/ops/attention/fla/op.py#L26-L27`, used at `.../fla/chunk_delta_h.py#L249`); the
triangular inverse and the state are F32; q/k are L2-normalised so `beta k k^T` entries are bounded.

**Matmul count and shapes per chunk per value head** *(computed from the four stages above, C = chunk, d = dk = dv)*:

| Product | Shape (M x K x N) | Kind |
|---|---|---|
| `K K^T` | C x d x C | C^2 d |
| `T` (inverse) | blocked, ~C^3/3 | small |
| `w = T (bKg)` | C x C x d | C^2 d |
| `u = T (bV)` | C x C x d | C^2 d |
| `w h` | C x d x d | C d^2 (sequential) |
| `k^T v_new` | d x C x d | C d^2 (sequential) |
| `q h` | C x d x d | C d^2 |
| `q k^T` | C x d x C | C^2 d |
| `(qk^T) v_new` | C x C x d | C^2 d |

FLOPs per token per value head ~ `2 (5 C d + 3 d^2)`. At C = 64, d = 128: ~180 kFLOP; Qwen4's 32 value heads:
~5.8 MFLOP/token/layer, against ~67 MFLOP/token for that layer's projections (hidden 2048 -> q,k,v 8192, z 4096, out
4096 -> 2048) *(computed; dims from `docs/learnings/qwen4-35b-a3b.md`)*. The recurrence core is ~10% of a DeltaNet
layer's FLOPs; only the two `C d^2` state products per chunk are sequential.

### 1.2 vLLM and SGLang (Qwen3-Next / Qwen3.5 family)

- **vLLM** vendors FLA (`vllm.third_party.flash_linear_attention`,
  `VLLM/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L90-L100`) and picks a prefill backend per
  GPU: FlashInfer's GDN prefill kernel on SM80/90/100/120 when `head_k_dim == head_v_dim == 128`, an in-tree CuTeDSL
  kernel on Blackwell (opt-in), AITER on ROCm, else FLA Triton (`#L344-L380, #L490-L526`). The dispatch layer keeps
  `g` in log space and exponentiates for FlashInfer in F32 (`#L730-L732`).
- vLLM's CuTeDSL kernel states the same algorithm in three kernels (`kkt_inv_uw` -> `h` -> `o`,
  `VLLM/vllm/model_executor/layers/mamba/ops/gdn_chunk_cutedsl/__init__.py#L186-L240`), `BT = 64` hard-coded,
  `K = V = 128` (`.../kernel_kkt_inv_uw.py#L25-L52`), cumulative gates in F32 (`__init__.py#L191`). It inverts the four
  16x16 diagonal blocks by **Newton-Schulz** iterations `Ai <- 2 Ai - Ai (I + A) Ai`, two MMAs per round, starting
  from `I - A`, in BF16, with "the fourth round [keeping] correlated-key KKT blocks stable in BF16"
  (`kernel_kkt_inv_uw.py#L527-L577`). *(Inferred: for nilpotent strictly-lower `A` the error after r rounds is
  `A^(2^(r+1))`, which is exactly 0 for a 16x16 block after 3 rounds; the fourth absorbs BF16 rounding.)*
- **SGLang** vendors FLA with `CHUNK_SIZE = 64` and the same four stages (gate cumsum -> fused kkt+solve+w/u ->
  `fwd_h` -> `fwd_o`) (`SGL/python/sglang/kernels/ops/attention/fla/chunk.py#L34, #L57-L101`). Its default prefill
  backend becomes FlashInfer on SM90 (F32 state, server prefill chunks up to 32,768 tokens) and SM100 (BF16 state,
  up to 8,192), Triton otherwise (`SGL/python/sglang/srt/layers/attention/linear/selection.py#L250-L294`). These limits
  are on the *server* prefill chunk (`chunked_prefill_size`), i.e. GPU stacks run the GDN kernel over thousands of
  tokens per call; the 64-row chunk is internal tiling.

### 1.3 tt-metal: a native Blackhole `chunk_gated_delta_rule`

tt-metal ships the op (`TTM/ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/`) and the Blackhole Qwen3.5/
3.6/3.8 demo uses it for every GDN prefill (`TTM/models/demos/blackhole/qwen36/tt/gdn/fused_chunk.py#L1-L48`).

- **Per-chunk math** is FLA's naive chunk form (`.../device/kernels/compute/chunk_gated_delta_rule.cpp#L1-L20`):
  `decay = tril @ g` (cumsum as a matmul), `L = tril(exp(decay_i - decay_j))`, `N = strictly_lower(k_beta k^T * L)`,
  `T = (I + N)^-1`, `u = T v_beta`, `w = T (k_beta * exp(decay))`, `intra = (q k^T) * L`, then
  `v_new = u - w S`, `o = q_decay S + intra v_new`, `S = S exp(decay_last) + k_dec^T v_new`.
- **Split at the recurrence** exactly like FLA's intra/h/o split (`.../device/chunk_gdn_phased.hpp#L1-L11`): PREP is
  parallel over (head x chunk) across the whole grid and emits seven F32 per-chunk tensors; SCAN is sequential over
  chunks, parallel over heads and V-blocks, carrying `S [K, V]` on-core. The scan folds the decay into one DST
  accumulation with a diagonal matmul `S = (dl I) S + k_dec^T v_new` and computes `v_new = T (v_beta + nkd S)`
  (`.../kernels/compute/chunk_gdn_scan.cpp#L1-L20`).
- **Program variants** (`.../chunk_gated_delta_rule_config.hpp#L17-L70`): *mono* (one core per head, slowest),
  *phased* (prep -> DRAM -> scan, two programs, the bit-exact reference), *fused* (one program: NP producer cores per
  head NoC-write the seven intermediates into NV receiver cores' circular buffers, nothing through DRAM, with a
  credit/VALID hand-off ring 1-8 deep and a calibrated cost model choosing NP/NV/placement).
- **Precision is fixed**: HiFi4, F32 DEST accumulation, no approx mode, "its recurrent state and WY inverse are
  fp32"; other settings are rejected (`.../device/chunk_gdn_compute_config.hpp#L18-L37`). Chunk size 32 or 64 only
  (`#L39-L46`).
- **WY inverse**: `HORNER` (quadrant split, two 15-term Horner inverses plus an exact off-diagonal on the matrix
  engine, ~60 LLK calls per chunk) or, on Blackhole at chunk 32, one **SFPU forward-substitution** solve on the 32x32
  tile in F32 (`chunk_gated_delta_rule_config.hpp#L75-L85`, `chunk_gdn_compute_config.hpp#L48-L70`).
- **Chunk 32, not 64, for numerics**: "chunk_size=64 splits the WY matrix into a 2x2 tile-block whose bottom-right
  32x32 sub-block can be ill-conditioned enough that the fp32 block inverse loses precision on some chunks; 32
  avoids that" (`TTM/models/demos/blackhole/qwen36/tt/gdn/fused_chunk.py#L18-L25`). Chunk 128 "exceeds the L1 CB
  budget" (same lines). The demo L2-normalises q/k itself (`#L15-L16`) or in-kernel on the flat path (chunk 32).
- **Measured timings** (QB2 = four Blackhole devices; T = 2048, chunk 32 -> 64 chunks, K = V = 128, single device,
  `.../device/chunk_gdn_device_operation.cpp#L345-L372, #L448-L450`): producer (prep) item ~16.0 us per head-chunk;
  scan step 2.6-4.5 us depending on V-slice width; phased prep+scan 1.28 ms at 32 heads, 1.91 ms at 48 heads.
  *(Computed: 32 heads x 2048 tokens in 1.28 ms is ~1.6 M head-tokens/s; Qwen4's 30 GDN layers at that rate would
  cost ~38 ms per 2048 tokens, i.e. the GDN core alone allows >50k tokens/s. One prep item is ~4.5 MFLOP in 16 us,
  ~0.28 TFLOPS per core at HiFi4/F32.)*
- Prefill around it runs **2048-token chunks** and is **traced**: "chunk-outer" traced prefill (one trace per full
  2048 chunk plus a tail) for long prompts, masked fixed-bucket traces for short ones
  (`TTM/models/demos/blackhole/qwen36/README.md#L27-L30, #L133-L136`; `TTM/models/demos/blackhole/qwen36/tests/test_model_tp.py#L13-L15, #L119`;
  `TTM/models/demos/blackhole/qwen36/tt/qwen36_vllm.py#L6, #L35`).

## 2. MoE prefill

Every stack below does the same thing: group the (token, expert) pairs by expert, pad each expert's segment to the
GEMM M tile, run **one grouped GEMM per projection over the whole batch** (gate+up fused, then down), and scatter
back with the top-k weighted sum. TensorRT-LLM is pinned at `5616bea4e71be9f5bcca04d52713633f7afa7d76`
(`TRT/` = `https://github.com/NVIDIA/TensorRT-LLM/blob/5616bea4e71be9f5bcca04d52713633f7afa7d76/`).

**vLLM (Triton `fused_moe`).**
- `moe_align_block_size` returns `sorted_token_ids` (flat token*top_k indices grouped by expert, padding slots hold
  the sentinel `numel`), `expert_ids` (one expert per BLOCK_SIZE_M block) and `num_tokens_post_padded`
  (`VLLM/vllm/model_executor/layers/fused_moe/moe_align_block_size.py#L96-L125`); buffer bound
  `topk_ids.numel() + E (block_size - 1)` (`#L137`); under EP non-local experts map to -1 (`#L165`). The CUDA kernel:
  shared-memory histogram, per-expert count rounded up to the block, block-scan prefix sum, scatter
  (`VLLM/csrc/moe/moe_align_sum_kernels.cu#L186-L220, #L360`).
- `fused_moe_kernel`: B is the stacked `(E, N, K)` weight; A rows are *gathered* by `offs_token // top_k`, not
  copied (`VLLM/vllm/model_executor/layers/fused_moe/fused_moe.py#L451-L475, #L558, #L571`); each M block reads its
  expert from `expert_ids` (`#L516-L531`); router weights multiplied in F32 in the epilogue (`#L715-L727`).
- Pipeline (`fused_experts_impl`, `#L2025-L2236`): align -> GEMM1 gate_up `(E, 2I, H)` -> separate SiLU*mul kernel
  -> GEMM2 down with router weight in its epilogue -> `moe_sum` over top_k. Two GEMM kernels plus two small ones per
  MoE layer, independent of token count. Alignment is skipped only when `tokens * top_k * 4 <= E` (<= 8 tokens at
  E = 256, top-8) (`#L1931-L1934`).
- Tile sizes grow with M: BLOCK_M 16/32/64/128 for M <= 32/96/512/larger, BLOCK_N 128 above M = 64, GROUP_M 16
  only when tokens per expert > 128 (`#L1696-L1720`). Tuned H100 table for E = 256, N = 512 (Qwen-class experts):
  M = 2048 -> BM128 BN128 BK64; M = 4096 -> BM128 BN256 BK64
  (`VLLM/vllm/model_executor/layers/fused_moe/configs/E=256,N=512,device_name=NVIDIA_H100_80GB_HBM3.json#L122, #L138`).
- FP8 prefill path through DeepGEMM: permute to an M-sum aligned to `get_mk_alignment_for_contiguous_layout()`,
  `m_grouped_fp8_gemm_nt_contiguous` for w1 and w2, fused act+mul+quant between
  (`VLLM/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py#L460-L516`).
- Prefill batch: `max_num_batched_tokens` resolves to 16,384 on >= 70 GB GPUs (offline) or 8,192 (API server on
  H100) (`VLLM/vllm/engine/arg_utils.py#L3133-L3167`).

**SGLang.** Same align + two-GEMM Triton design with a separately tuned down-projection config
(`SGL/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py#L489-L525, #L703, #L986, #L1083-L1139`). Its
Qwen4 model (`qwen4_exp`) loads the **shared expert as routed slot `num_experts`**, so it runs inside the same grouped
GEMM (`SGL/python/sglang/srt/models/qwen4_exp.py#L2683-L2684, #L2993-L2997`; router column
`SGL/python/sglang/srt/layers/moe/topk.py#L731-L735`). DeepEP mode `AUTO` resolves to `NORMAL` (throughput) for
batches with prefill work, `LOW_LATENCY` otherwise (`SGL/python/sglang/srt/layers/moe/utils.py#L390-L397`). Default
`chunked_prefill_size`: 8,192 on A100-80/H100/H200, 16,384 on B200/MI300
(`SGL/python/sglang/srt/arg_groups/memory_hook.py#L132-L153`).

**TensorRT-LLM** (`TRT/cpp/tensorrt_llm/kernels/moe/cutlass/moe_kernels.cu`, `runMoe` at `#L4695`): build expert maps
by sort/prefix-sum (`#L557`, three-step variant `#L883-L908`) -> `expandInputRowsKernel` copies each token into
expert-sorted rows (`#L1453`) -> grouped `gemm1` over `expert_first_token_offset`, gated activation fused on Ampere or
a separate kernel (`#L3951-L4036`) -> `gemm2` (`#L4164`) -> `finalizeMoeRoutingKernel` unpermutes, weights and
reduces, fused into the GEMM2 epilogue under `EpilogueFusion::FINALIZE` (`#L2161, #L4260-L4273`).

**DeepGEMM / DeepEP** (READMEs, main branch, cited by section): DeepGEMM's *contiguous* grouped GEMM groups only M
and is for "training forward passes or inference prefilling", each expert segment "aligned to the GEMM M block
size"; the *masked* layout is for CUDA-graph decode where the host does not know per-expert counts
(github.com/deepseek-ai/DeepGEMM, "Grouped GEMMs"). DeepEP v1.2.1 "normal" kernels are benchmarked at 4,096
tokens/batch (intranode EP8 ~153 GB/s dispatch), "low-latency" kernels at 128 tokens/batch
(github.com/deepseek-ai/DeepEP/blob/v1.2.1/README.md).

**tt-metal.**
- DeepSeek prefill (`deepseek_v3_d_p`): dispatch into expert-centric buffers `[chips, experts_per_chip, tokens,
  emb]`, "Dense expert matmuls: No wasted compute (each expert only processes its routed tokens)", capacity factor
  for imbalance, then combine (`TTM/models/demos/deepseek_v3_d_p/tt/moe/README.md#L7-L18`). Routing setup is a
  device-side per-expert histogram plus offsets `sum ceil(count/32)*32`, i.e. `moe_align_block_size` with block =
  one 32-row tile (`TTM/models/demos/deepseek_v3_d_p/tt/moe/tt_moe_routing_setup.py#L13-L66`). On Blackhole one C++ op
  `unified_routed_expert_moe` loops over local experts on device, "no Python per-expert loop, no host-device count
  sync", sizing `per_core_M` from device-side counts (`TTM/models/demos/deepseek_v3_d_p/tt/moe/tt_routed_expert.py#L440-L443, #L709-L823`).
  Lightly loaded experts go to `moe_fused_swiglu` (gate, up, SiLU*up and down in one program, intermediate never in
  DRAM, W_gate on NoC0 and W_up on NoC1) with a measured crossover
  (`TTM/models/demos/deepseek_v3_d_p/tt/moe/tt_moe.py#L342-L349`;
  `TTM/ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/moe_fused_swiglu/moe_fused_swiglu_kernel_explained.md#L7-L59`).
- gpt-oss-20b (QuietBox 2): routed pairs only, experts placed for load balance (1K TTFT 1,198 -> 137 ms); input rows
  read through an index instead of copied top_k times, GEMM2's last pack writes rows, combine reads expert rows in
  place (`TTM/models/demos/gpt_oss/README.md#L157-L182`).
- Qwen3.6-35B-A3B (same MoE shape as Qwen4): part-dense sparse_matmul in 512-token groups, down over all local
  experts (section 3). Qwen3.8-Flash-Next: `moe_compute` caps a call at 128 tokens, so a 2048-row slab is 16 calls
  (`TTM/models/demos/blackhole/qwen38_flash_next/docs/PREFILL.md#L31-L35`).
- GLM-5.3 prefills 8,192-token chunks (2,048 bucket): 2.6K tok/s at ISL 4K (half padding), 4.8K at 32K
  (`TTM/models/demos/glm53_flash/doc/perf/short_prefill.md#L7-L28`).

**Arithmetic for 256 experts, top-8** *(computed)*: each expert sees `tokens * 8 / 256 = tokens / 32` rows on
average. At a 128-row chunk that is 4 rows, padded to a 32-row tile (8x wasted MACs), and every chunk re-streams the
touched expert weights. Qwen4's routed experts are 256 x 3 x 2048 x 512 BFP8 (~1.06 B/element) = ~0.86 GB per layer,
~17 GB over 40 layers, ~8.6 GB per card with experts split over two cards. Streaming that once per chunk at ~470 GB/s
costs ~18 ms, so the weight-traffic ceiling is ~7k tokens/s at 128-row chunks, ~28k at 512 and ~110k at 2048
(before compute). Expert FLOP per weight byte is ~`0.059 x tokens`; at Blackhole's ~660 FLOP/B (332 TFLOPS / 0.5
TB/s) routed experts only become compute-bound near ~11k tokens per chunk (~6k with BFP4), which is the GPU stacks'
8k-16k default.

## 3. tt-metal prefill in general (closest hardware)

`models/tt_transformers` is now an import alias for `models/ttt_compat` (fixes only; new work moved to the separate
tenstorrent/tt-transformers repo) (`TTM/models/tt_transformers/__init__.py#L4`, `TTM/models/ttt_compat/README.md#L3-L8`).
Perf targets live in `TTM/models/model_targets.yaml`.

**Rows per call.** `max_prefill_chunk_size` is per model and device, 4K-128K tokens (Llama-3.1-8B: 4K N150, 64K
N300, 128K T3K/TG/P150x4) (`TTM/models/ttt_compat/tt/model_config.py#L2645-L2721`); longer prompts are chunked over
paged KV, minimum chunk 2048 (`TTM/models/ttt_compat/tt/generator.py#L2161-L2193`). Inside a call the MLP reshapes
the sequence to `[1, S/cutoff, cutoff, H]` with cutoff 512 on Blackhole, 1024 on Wormhole
(`model_config.py#L685`, `TTM/models/ttt_compat/tt/mlp.py#L193-L195`); QKV splits at 2048 rows
(`TTM/models/ttt_compat/tt/attention.py#L1213-L1222`). So each matmul sees M = 512-2048 rows while one call covers
thousands of tokens. Llama-70B Galaxy batches 32 users into one prefill "up to 2048 tokens. Above this length there's
no benefit since prefill gets compute-bound" (`TTM/models/demos/llama3_70b_galaxy/README.md#L60-L62`). DeepSeek-V3:
`SEQ_LEN_CHUNK_SIZE = 1024` ("should be 512 for blackhole"), SDPA q/k chunks 128/64
(`TTM/models/demos/deepseek_v3/utils/config_helpers.py#L66-L68`).

**Matmul configs.** The LLM guide: every prefill matmul is 2D multicast
(`MatmulMultiCoreReuseMultiCastProgramConfig`), DRAM-interleaved in and out, because "these matmuls should be compute
bound"; decode uses DRAM-sharded matmuls (`TTM/tech_reports/LLMs/llms.md#L685-L687, #L1533-L1537, #L1587-L1592`).
ttt_compat derives `per_core_M = ceil(m / (32 grid_y))`, `per_core_N = ceil(n / (32 grid_x))`, `out_subblock_h = 1`,
`in0_block_w` = largest divisor of the per-core K tiles, grid 8 rows (`model_config.py#L3786-L3825, #L919-L931`).
Newer: `ttnn.experimental.minimal_matmul` (`M_block = K_block = N_block = 8`, subblock 1x1) replaces 2D matmul for
prefill rows > 128 (`model_config.py#L219-L222, #L1529-L1541`); the Blackhole Qwen3.6 port (where it is opt-in,
`QWEN36_PREFILL_MINIMAL_MATMUL=1`, default off) reports "minimal_matmul is 3-5x faster on the prefill shapes", a
1D-mcast linear winning at <= 128 rows, and per-(K, N, M-range) block tuning
with subblock (1, 4) 5-18% faster (`TTM/models/demos/blackhole/qwen36/tt/prefill_matmul.py#L3-L16, #L55-L74`).

**GEMM efficiency vs M on one P150 (13x10 grid, BFP8, HiFi2)** (`TTM/tech_reports/GEMM_FLOPS/GEMM_FLOPS.md#L633-L644`):

| M x K x N | TFLOPS |
|---|---|
| 640 x 832 x 832 | 16.9 |
| 640 x 1664 x 1664 | 53.1 |
| 1280 x 3328 x 3328 | 262.6 |
| 2560 x 3328 x 3328 | 302.1 |
| 3840 x 4992 x 6656 | 322.0 |
| 4160^3 (all DRAM) | 296.3 |

**Fidelity and dtypes.** Defaults: BFP8 weights, QKV/O prefill HiFi2, SDPA prefill HiFi4; the performance preset
uses BFP4 FF1/FF3 at LoFi (`model_config.py#L257, #L410-L432`). Guide rule: HiFi2 for BFP8, LoFi for BFP4; HiFi2 is
2x and LoFi 3.6x the HiFi4 rate (`llms.md#L1888-L1892`). gpt-oss routed-expert prefill: LoFi, BF16 DEST, BF8
activations, BF4 weights (`TTM/models/demos/gpt_oss/tt/experts/prefill_routed.py#L26-L31`). DeepSeek: LoFi without
F32 accumulation (`config_helpers.py#L192-L198`).

**Attention.** Causal flash SDPA; q/k chunks are powers of two, multiples of 32, default 512 (`llms.md#L404,
#L581-L585`); ttt_compat picks 256 at seq >= 2048 else 64, full grid on Blackhole (`model_config.py#L1701-L1747`);
chunked prefill uses `chunked_scaled_dot_product_attention` (`attention.py#L1396-L1424`).

**Multi-device.** Prefill uses the decode TP layout: Qwen3.6-27B TP=4/8 on P150x4/x8 over FABRIC_1D; 35B-A3B is TP=4
plus sparse MoE (`TTM/models/demos/blackhole/qwen36/README.md#L7-L36`). gpt-oss-20b on QuietBox 2 adds a
sequence-parallel residual from 1K tokens (S/4 rows per chip between layers) and BF8 CCL payloads on 2 links
(`TTM/models/demos/gpt_oss/README.md#L157-L165`).

**Trace vs eager.** The guide: prefill is not traced since "in prefill we have large operations in the millisecond
plus range which the host can dispatch quickly" (`llms.md#L1466-L1471`). ttt_compat now traces prefill only at fixed
short lengths (default 128 and 1024; up to 8192 for some Llama configs), because "for bigger sequence lengths, op2op
gaps are already small" (`model_config.py#L2723-L2773, #L3355-L3368`). Qwen3.6 on Blackhole captures one all-layer
2048-token chunk trace and replays it per chunk with a runtime `chunk_start` (under "the 4 GiB trace limit")
(`TTM/models/demos/blackhole/qwen36/tt/model.py#L2542-L2546`). Qwen3.8-Flash-Next (`qwen4_exp` config: GDN/QSA, 512
experts, host PLE table) prefills 128-row chunks by default with optional 512-2048-row slabs, because `moe_compute`
refuses more than 128 tokens per call (`TTM/models/demos/blackhole/qwen38_flash_next/README.md#L3-L5`,
`TTM/models/demos/blackhole/qwen38_flash_next/docs/PREFILL.md#L10-L35`); it publishes no prefill numbers.

**Published prefill numbers** (tok/s = input length / TTFT, *computed*; TTFT includes the first decode token):

| Model, hardware | ISL | TTFT | tok/s | Source |
|---|---|---|---|---|
| gpt-oss-20b (3.6B active MoE), QuietBox 2 (4 BH), TP4, untraced | 1K / 4K / 8K / 32K | 55.6 / 105.3 / 180.1 / 788 ms | ~18k / ~39k / ~45k / ~42k | `TTM/models/demos/gpt_oss/README.md#L141-L153` |
| same, batch 32 x 1K | 32K total | 634.9 ms | ~52k | same |
| Qwen3.6-35B-A3B, P150x4, warm trace | 128 / 4096 | 490 / 9,900 ms | ~261 / **~414** | `TTM/models/model_targets.yaml#L2047-L2073` |
| Qwen3.6-27B dense, P150x4 | 4K / 32K / 128K | 2.03 / 19.96 / 77.6 s | ~2.0k / ~1.6k / ~1.7k | `model_targets.yaml#L2086` ff. |
| Llama-3.1-8B, Wormhole N150 / N300 / T3K | 64K | 64.4 / 36.2 / 16.2 s | ~1.0k / ~1.8k / ~4.1k | `TTM/models/ttt_compat/PERF.md#L115-L139` |
| Llama-3.3-70B, Galaxy TP32 | 128 | 53 ms | ~2.4k | `TTM/README.md#L36-L62` |

gpt-oss's MoE change "computes only the routed experts": "each chip computes the (token, expert) pairs routed to its
experts, with the experts placed over the chips to balance the load ... Most of the speed-up (1K: 1,198 → 137 ms)"
(`TTM/models/demos/gpt_oss/README.md#L157-L161`). Tenstorrent's own Qwen3.6-35B-A3B (our closest sibling, ~414 tok/s)
is still part-dense: 512-token groups, gate/up skip an expert per 32-token tile only if no token in the tile routes
to it ("~21 of 64 local experts hit per 32-tok tile"), and **down runs over all local experts** with routing weights
zeroing the rest (`TTM/models/demos/blackhole/qwen36/tt/moe/prefill.py#L23-L26, #L50-L56, #L93-L110`).

## 4. Per-op overhead and achieved MFU

**Fewer, larger ops.** The kernel count per layer in these stacks does not grow with tokens: GDN prefill is 3-4
kernels per layer (FLA gate cumsum / intra / h / o, section 1.1; vLLM CuTeDSL 3, section 1.2; tt-metal fused 1
program); MoE is align + 2 grouped GEMMs + 2 small kernels (vLLM, section 2) or fewer with fused finalize
(TRT-LLM). Rows per op are the lever: tt-metal's guide traces prefill only at short lengths because large prefill ops
are "in the millisecond plus range which the host can dispatch quickly" (`TTM/tech_reports/LLMs/llms.md#L1466-L1471`;
`TTM/models/ttt_compat/tt/model_config.py#L3355-L3368`), and a P150 GEMM goes from ~53 TFLOPS at M = 640 to ~300 at
M >= 2560 (section 3). Where comms exist, prefill overlaps them with compute by two micro-batches (DeepSeek and
SGLang below).

**Achieved prefill throughput and MFU.**

| System | Prefill throughput | Notes | Source |
|---|---|---|---|
| DeepSeek-V3/R1 production, H800 | ~73.7k input tok/s per node (8 GPUs), incl. 56.3% on-disk KV cache hits | prefill EP32 / DP32 over 4 nodes, two micro-batches alternate so one's comms hide behind the other's compute | github.com/deepseek-ai/open-infra-index, `202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md` |
| SGLang DeepSeek-V3, 4 nodes x 8 H100, EP32 | 57.7k / 54.5k / 50.3k tok/s per node at 1K / 2K / 4K prompts; 16,384 tokens per device with two-batch overlap (+27-35%) | DeepEP normal + DeepGEMM contiguous for prefill | lmsys.org/blog/2025-05-05-large-scale-ep/ |
| gpt-oss-20b, QuietBox 2 (4 Blackhole) | ~45k tok/s at 8K | section 3 | `TTM/models/demos/gpt_oss/README.md#L141-L153` |
| Qwen3.6-35B-A3B, P150x4 | ~414 tok/s at 4K | part-dense MoE | `TTM/models/model_targets.yaml#L2047-L2073` |

*(Computed MFU, linear layers only, 2 FLOP per active parameter, attention ignored, so a lower bound on work:)*
SGLang at ~6.8k tok/s/GPU x 74 GFLOP (37B active) is ~0.5 PFLOPS per H100, ~25% of the 1,979 TFLOPS dense-FP8 peak.
gpt-oss-20b at ~45k tok/s x 7.2 GFLOP (3.6B active) is ~0.33 PFLOPS over four P150s, ~22% of ~4 x 360 TFLOPS (P150 BFP8
HiFi2 peak implied by the 89.6%-at-322-TFLOPS row in `GEMM_FLOPS.md#L643`; its experts run BF4 at LoFi, a faster
rate, so this overstates its utilisation). Tenstorrent's Qwen3.6-35B-A3B at 414
tok/s is ~0.2%. For us: Qwen4 at ~6 GFLOP/token (3B active), 5,000 tokens/s is ~30 TFLOPS, **~5% of two cards'
~664 TFLOPS**; GPU-class 20-25% MFU would be ~20-25k tokens/s.
