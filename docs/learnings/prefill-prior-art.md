# Prefill prior art: how other stacks make LLM prefill compute-bound

External research for Qwen4-35B-A3B (Gated DeltaNet and attention, 256 experts, top 8) and Inkling 2 Mini (MoE and
attention). Primary sources only: source at pinned commits, papers, official docs. Statements marked *(computed)* or
*(inferred)* are ours. Open prefill work: [prefill.md](../plans/prefill.md).

| Prefix | Repository at its pinned commit |
|---|---|
| `FLA/` | `https://github.com/fla-org/flash-linear-attention/blob/f78cbeb89d98d84ebcb63ef9dce50d12da2e3456/` |
| `VLLM/` | `https://github.com/vllm-project/vllm/blob/33d70b87596bade081f4d6465b08adf187aa1f70/` |
| `SGL/` | `https://github.com/sgl-project/sglang/blob/8ccc88111f685ffd3412eb4e380abf812b613804/` |
| `TTM/` | `https://github.com/tenstorrent/tt-metal/blob/aa8d6087e04f1c66611a7e35e7059a81ffa9504c/` |
| `TRT/` | `https://github.com/NVIDIA/TensorRT-LLM/blob/5616bea4e71be9f5bcca04d52713633f7afa7d76/` |

## Lessons for this hardware

1. **Thousands of tokens a second need about 5% of the cards' arithmetic.** Qwen4 is ~6 GFLOP a token, so 5,000
   tokens/s is ~30 TFLOPS of two cards' ~664 at HiFi2. What stands in the way is movement and waiting. GPU MoE prefill
   reaches 20-25% *(computed, section 4)*.
2. **Rows an op are the lever.** These stacks give every op 512 to 16,384 rows. A P150 GEMM does ~53 TFLOPS at 640
   rows and ~300 at 2,560 (section 3).
3. **MoE: sort by expert, pad to a tile, one grouped product a projection over the whole chunk.** vLLM, SGLang,
   TensorRT-LLM and tt-metal's DeepSeek all do it. Running `down` over every expert is the pattern to avoid:
   Tenstorrent's own Qwen3.6-35B-A3B does, at ~414 tokens/s.
4. **The chunk size sets the ceiling that experts' weights allow:** ~28,000 tokens/s at 512 rows, ~110,000 at 2,048.
   Routed experts are bound by compute only from about 11,000 tokens a chunk *(computed, section 2)*.
5. **Avoid copies around the experts:** gather rows by index, put the weighted sum into `down`'s epilogue, load a
   shared expert as one more routed slot.
6. **DeltaNet: split at the recurrence.** Decay, the triangular inverse, `w`, `u` and `q k^T` do not depend on the
   state, and go wide. Only `v_new = u - w S` and `S = g S + k^T v_new` run in turn. They are ~10% of the layer's
   FLOPs.
7. **DeltaNet numerics:** gates cumulative within a block only, in F32; exponentiate only `g_i - g_j <= 0`, and
   *select* the masked triangle out, never multiply by a mask; state and inverse in F32.
8. **One tile a block is the safest inverse.** tt-metal found a 64-row block's inverse can lose precision in F32, and
   uses 32.
9. **Trace big, fixed chunks.** Op counts are then a layer's, not a row's.
10. **Precision:** BFP8 weights at HiFi2, BFP4 at LoFi, BF16 activations, HiFi4 for attention, norms and the DeltaNet
    core.

## 1. Gated DeltaNet in blocks (WY form)

Papers: Yang et al., *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (arXiv:2406.06484),
the block form; Yang, Kautz, Hatamizadeh, *Gated Delta Networks* (arXiv:2412.06464), the gate.

### The algorithm, as FLA has it

Blocks of 16, 32 or 64 rows, 64 by default (`FLA/fla/ops/gated_delta_rule/chunk.py#L376-L378`). Four stages
(`chunk_fwd.py#L42-L106`):

1. **Gates:** `g_t = -exp(A_log) * softplus(a_t + dt_bias)`, summed cumulatively inside a block, F32, in log2
   (`FLA/fla/ops/common/gate.py#L181-L198`). The sum restarts each block, which bounds the exponents.
2. **Inside a block** (`chunk_fwd_intra.py#L447-L574`):
   - `A = strictly_lower(beta_i (k_i . k_j) exp2(g_i - g_j))`, accumulated in F32.
   - `T = (I + A)^-1`: 16x16 diagonal blocks by forward substitution or by recursive doubling `M <- M + M N M`,
     products only (`FLA/fla/ops/utils/solve_tril.py#L34-L130`), then an exact merge `T_21 = -T_22 A_21 T_11`. The
     diagonal inverses are F32.
   - `w = T (beta exp2(g) K)`, `u = T (beta V)`.
3. **State, in turn over blocks** (`FLA/fla/ops/common/chunk_delta_h.py#L180-L261`), parallel over heads and columns
   of `V`: `v_new = u - w h`, then `h = h exp2(g_last) + k^T (v_new exp2(g_last - g_t))`. The state is F32.
4. **Output** (`chunk_o.py#L110-L162`), parallel over blocks: `o = (q h) exp2(g) + tril((q k^T) exp2(g_i - g_j))
   v_new`.

**Stability.** Only non-positive differences are exponentiated, and the upper triangle is replaced by 0 before use.
SGLang goes further: `safe_exp(x) = exp(where(x <= 0, x, -inf))`
(`SGL/python/sglang/kernels/ops/attention/fla/op.py#L26-L27`). `q` and `k` are L2-normalised, which bounds `beta k
k^T`.

**Products a block and value head** *(computed; `C` rows, `d` the key and value width)*:

| Product | M x K x N | |
|---|---|---|
| `K K^T`, `q k^T` | C x d x C | parallel |
| `T (bKg)`, `T (bV)`, `(q k^T) v_new` | C x C x d | parallel |
| `q h` | C x d x d | parallel |
| `w h` | C x d x d | in turn |
| `k^T v_new` | d x C x d | in turn |

FLOPs a token and head: ~`2 (5 C d + 3 d^2)`. For Qwen4 at `C` = 64, that is ~5.8 MFLOP a token and layer, against ~67
for the layer's projections.

### vLLM and SGLang

- vLLM picks a kernel by GPU: FlashInfer's, an in-tree one for Blackwell, AITER, or FLA's
  (`VLLM/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L344-L526`). The Blackwell kernel inverts 16x16
  blocks by four Newton-Schulz rounds `T <- 2 T - T (I + A) T`, products only, in BF16
  (`.../ops/gdn_chunk_cutedsl/kernel_kkt_inv_uw.py#L527-L577`). Three rounds are exact for a nilpotent `A`; the fourth
  absorbs BF16 rounding *(inferred)*.
- SGLang vendors FLA at 64 rows a block. Its server gives the kernel up to 32,768 tokens a call
  (`SGL/python/sglang/srt/layers/attention/linear/selection.py#L250-L294`): the 64 rows are tiling inside it.

### tt-metal on Blackhole

`TTM/ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/`, used by its Qwen3.5 and 3.6 demos:

- **Split at the recurrence** (`device/chunk_gdn_phased.hpp#L1-L11`). PREP is parallel over heads and blocks and makes
  seven F32 tensors a block. SCAN runs over blocks in turn, parallel over heads and columns, and keeps the state on
  its core.
- **Three programs** (`chunk_gated_delta_rule_config.hpp#L17-L70`): a core a head; prep and scan through DRAM; and
  fused, where producer cores write the tensors into the scan cores' buffers over the NoC with credits.
- **Precision is fixed** (`device/chunk_gdn_compute_config.hpp#L18-L46`): HiFi4, F32 in `Dst`, blocks of 32 or 64.
- **Inverse:** Horner on the Matrix Unit, or at 32 rows one forward substitution on the SFPU in F32.
- **32 rows, not 64:** at 64 the bottom-right tile "can be ill-conditioned enough that the fp32 block inverse loses
  precision on some chunks" (`TTM/models/demos/blackhole/qwen36/tt/gdn/fused_chunk.py#L18-L25`).
- **Timing** (`device/chunk_gdn_device_operation.cpp#L345-L372, #L448-L450`): 2,048 tokens, 32 heads, one device: 1.28
  ms. That is ~38 ms for Qwen4's 30 layers *(computed)*, so the recurrence does not stand in the way of thousands of
  tokens a second.

## 2. MoE prefill

All of these group (token, expert) pairs by expert, pad each expert's rows to the kernel's row tile, run one grouped
product a projection, and scatter back with the weighted sum.

| Stack | What it does | Source |
|---|---|---|
| vLLM | Sorted token ids padded by a sentinel, one expert a row block. `A` rows are gathered by index, not copied. Gate and up are one product; the router weight is in `down`'s epilogue. 8,192 to 16,384 tokens a batch | `VLLM/vllm/model_executor/layers/fused_moe/moe_align_block_size.py#L96-L165`, `fused_moe.py#L451-L727, #L2025-L2236` |
| SGLang | The same, with `down` tuned apart. Qwen4's shared expert is routed slot `num_experts`, inside the same product. 8,192 to 16,384 tokens a chunk | `SGL/python/sglang/srt/models/qwen4_exp.py#L2683-L2684, #L2993-L2997` |
| TensorRT-LLM | Rows copied into expert order, two grouped products, the unpermute and sum fused into the second's epilogue | `TRT/cpp/tensorrt_llm/kernels/moe/cutlass/moe_kernels.cu#L1453, #L2161, #L4164-L4273` |
| DeepGEMM | The contiguous grouped form for prefill; a masked form for decode, where the host does not know the counts | github.com/deepseek-ai/DeepGEMM, "Grouped GEMMs" |
| tt-metal, DeepSeek | A histogram on the device and offsets rounded up to 32 rows. One op loops over the local experts with no host sync. Lightly loaded experts go to a fused gate, up, SwiGLU, down program that stays out of DRAM | `TTM/models/demos/deepseek_v3_d_p/tt/moe/tt_moe_routing_setup.py#L13-L66`, `tt_routed_expert.py#L709-L823`, `tt_moe.py#L342-L349` |
| tt-metal, gpt-oss-20b | Routed pairs only, experts placed to balance load, rows read through an index: a 1K prompt's first token 1,198 -> 137 ms | `TTM/models/demos/gpt_oss/README.md#L157-L182` |
| tt-metal, Qwen3.6-35B-A3B | 512-token groups; gate and up skip an expert no token of a tile chose; `down` runs over all experts | `TTM/models/demos/blackhole/qwen36/tt/moe/prefill.py#L23-L110` |

**Arithmetic for 256 experts, top 8** *(computed)*. An expert sees `tokens / 32` rows on average, so 4 at a 128-row
chunk, padded to 32. Qwen4's experts are ~0.86 GB a layer in BFP8, ~8.6 GB a card over two. Read once a chunk at ~470
GB/s they take ~18 ms, which caps prefill at ~7,000 tokens/s with 128-row chunks, 28,000 with 512 and 110,000 with
2,048. An expert does ~`0.059 x tokens` FLOP a weight byte. At ~660 FLOP a byte (332 TFLOPS over 0.5 TB/s) compute
binds from ~11,000 tokens a chunk, ~6,000 with BFP4. GPU stacks default to about that size.

## 3. tt-metal's prefill in general

- **Rows a call.** 4K-128K tokens by model and device; inside a call a matmul sees 512 to 2,048 rows
  (`TTM/models/ttt_compat/tt/model_config.py#L2645-L2721, #L685`, `tt/mlp.py#L193-L195`).
- **Matmuls.** Prefill's are 2-D multicast, interleaved in DRAM, because they "should be compute bound"
  (`TTM/tech_reports/LLMs/llms.md#L1533-L1592`). A newer `minimal_matmul` (blocks of 8) replaces them above 128 rows,
  "3-5x faster on the prefill shapes" (`TTM/models/demos/blackhole/qwen36/tt/prefill_matmul.py#L3-L74`).
- **Fidelity.** BFP8 weights at HiFi2, attention HiFi4; the performance preset has BFP4 `gate` and `up` at LoFi. HiFi2
  is 2x and LoFi 3.6x HiFi4's rate (`llms.md#L1888-L1892`).
- **Attention.** Flash attention in key and query blocks of 64 to 512, 256 from 2,048 tokens
  (`model_config.py#L1701-L1747`).
- **Traces.** Long prefills run untraced: ops of a millisecond hide the host (`llms.md#L1466-L1471`). Qwen3.6 on
  Blackhole replays one 2,048-token chunk trace with the start as an input
  (`TTM/models/demos/blackhole/qwen36/tt/model.py#L2542-L2546`).

**GEMM against rows, one P150** (13x10 grid, BFP8, HiFi2; `TTM/tech_reports/GEMM_FLOPS/GEMM_FLOPS.md#L633-L644`):

| M x K x N | TFLOPS |
|---|--:|
| 640 x 832 x 832 | 16.9 |
| 640 x 1664 x 1664 | 53.1 |
| 1280 x 3328 x 3328 | 262.6 |
| 2560 x 3328 x 3328 | 302.1 |
| 3840 x 4992 x 6656 | 322.0 |
| 4160 x 4160 x 4160, all in DRAM | 296.3 |

**Published prefill numbers** (tokens/s = prompt over time to the first token, *computed*):

| Model, hardware | Prompt | First token | Tokens/s | Source |
|---|---|---|---|---|
| gpt-oss-20b, four Blackhole chips, untraced | 1K / 4K / 8K / 32K | 55.6 / 105.3 / 180.1 / 788 ms | ~18k / 39k / 45k / 42k | `TTM/models/demos/gpt_oss/README.md#L141-L153` |
| Qwen3.6-35B-A3B, P150x4 | 128 / 4,096 | 490 / 9,900 ms | ~261 / 414 | `TTM/models/model_targets.yaml#L2047-L2073` |
| Qwen3.6-27B, P150x4 | 4K / 32K / 128K | 2.03 / 19.96 / 77.6 s | ~2.0k / 1.6k / 1.7k | `model_targets.yaml#L2086` ff. |
| GLM-5.3, 8,192-token chunks | 4K / 32K | | 2.6k / 4.8k | `TTM/models/demos/glm53_flash/doc/perf/short_prefill.md#L7-L28` |
| Llama-3.1-8B, Wormhole N150 / N300 / T3K | 64K | 64.4 / 36.2 / 16.2 s | ~1.0k / 1.8k / 4.1k | `TTM/models/ttt_compat/PERF.md#L115-L139` |
| Llama-3.3-70B, Galaxy | 128 | 53 ms | ~2.4k | `TTM/README.md#L36-L62` |

## 4. Achieved utilisation

These stacks run 3 or 4 kernels a layer for DeltaNet and 3 to 5 for a MoE, whatever the token count.

| System | Prefill | Of peak *(computed)* | Source |
|---|---|---|---|
| SGLang, DeepSeek-V3 on 4 x 8 H100 | 50-58k tokens/s a node, 16,384 tokens a device, two half batches taking turns so that one's exchange hides behind the other's compute (+27-35%) | ~25% of FP8's | lmsys.org/blog/2025-05-05-large-scale-ep/ |
| DeepSeek-V3 in production, H800 | ~73.7k input tokens/s a node, 56.3% of them cache hits | | github.com/deepseek-ai/open-infra-index, day 6 |
| gpt-oss-20b, four P150-class chips | ~45k tokens/s at 8K | ~22% of BFP8 HiFi2's; its experts run LoFi, so this overstates it | as above |
| Qwen3.6-35B-A3B, P150x4 | ~414 tokens/s at 4K | ~0.2% | as above |

FLOPs count linear layers only, 2 an active parameter. At 20-25% two of our cards would prefill Qwen4 at 20,000-25,000
tokens/s.
