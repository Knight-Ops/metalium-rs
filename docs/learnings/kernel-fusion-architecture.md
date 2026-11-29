# Tenstorrent Kernel Fusion: Architectural Ground Truth

This document establishes the permanent empirical and architectural principles of **Kernel Fusion** for Tenstorrent Blackhole accelerators within the `metalium-rs` stack. It details how the software-level graph representation in Burn interfaces with the physical micro-architecture of Tensix cores, and why our direct Rust compilation model eliminates the multi-tier compiler bloat seen in traditional accelerator stacks.

> **Superseded in part (2026-10-28):** §4 ("Why We Do Not Need a Second Graph Compiler"), §6.2 (an `SfpuMicroOp` engine that was never built) and §3's "~1.2 MB" arena (it is 896 KiB plus 88 KiB capture-only, `tt_isa::l1`) are superseded by [dataflow-compiler.md](dataflow-compiler.md) and [ADR 0003](../adr/0003-a-tile-level-dataflow-compiler-below-burn.md). The fusion classes and the rule that fusion never leaves the microsecond compile budget stand.

---

## 1. The Two-Stage Fusion Model

Accelerating deep learning operations through fusion requires distinguishing between **Graph-Level Pattern Matching (Software IR)** and **Hardware-Level Resource Scheduling (Tensix Execution)**.

```mermaid
flowchart TD
    subgraph SoftwareLevel["Stage 1: Software / Framework Layer (Burn IR)"]
        BurnOps["Burn Operation Stream (Matmul, Add, ReLU)"]
        BurnFuser["burn-fusion Fusers (Pattern Matchers)"]
        TtOpt["TtOptimization (Fused Operation Descriptor)"]
        BurnOps --> BurnFuser --> TtOpt
    end

    subgraph HardwareLevel["Stage 2: Accelerator Realization (Tensix Execution)"]
        subgraph RegisterLevel["Level 2A: Intra-Core / Register-Level Fusion"]
            Unpack["TRISC0 (Unpack from L1 CB)"]
            Math["TRISC1 (Math: GEMM into Dst)"]
            SFPU["TRISC1 (SFPU: Epilogue Math in Dst)"]
            Pack["TRISC2 (Pack Dst into L1 CB)"]
            Unpack --> Math --> SFPU --> Pack
        end
        subgraph L1Streaming["Level 2B: Inter-Kernel / L1 Circular Buffer Streaming"]
            StageA["Kernel Stage A (Producer)"]
            CB["L1 Circular Buffer (Pages in SRAM)"]
            StageB["Kernel Stage B (Consumer)"]
            StageA -->|Push page| CB -->|Pop page| StageB
        end
    end

    TtOpt -->|Emits Compound Kernel| RegisterLevel
    TtOpt -->|Emits Multi-Stage Pipeline| L1Streaming
```

### Stage 1: Software Level (Burn Graph IR)
Burn's role is **graph capture and identification of fusible patterns**:
- Burn tracks operations lazily in an abstract syntax DAG (e.g., `float_matmul` followed by `float_add` followed by `relu`).
- The Burn fusion client buffers operations and presents them to backend-registered `OperationFuser` instances.
- **Burn does NOT compile machine instructions or manage hardware registers.** It evaluates whether operations are mathematically compatible, tracks tensor handle lifetimes, and emits a structured optimization request (e.g., `TtOptimization::MatmulEpilogue`).

### Stage 2: Hardware Level (Tensix Execution on Blackhole)
Tenstorrent's role is **eliminating memory hierarchy traversals**:
Accessing memory on Blackhole exhibits extreme disparities in latency, bandwidth, and energy:
- **`Dst` Register / SFPU LRegs**: 0–1 cycle latency, internal to compute datapath.
- **L1 SRAM (1.5 MB per Tensix core)**: Single-digit cycle latency, multi-terabyte/sec aggregate bandwidth across the 2D mesh.
- **GDDR7 (DRAM)**: Hundreds of cycles latency, strictly bandwidth-limited (~tens of GB/s per channel).

Hardware-level fusion operates across two physical boundaries:
1. **Intra-Kernel / Register-Level Fusion**:
   - Operations execute *within a single Tensix execution pass*.
   - Intermediate values never touch L1 SRAM or GDDR; they reside in the **`Dst` registers** or SFPU register file.
   - Example: A GEMM accumulates into `Dst`. Before TRISC2 packs `Dst` to memory, TRISC1 executes SFPU math (vector add, GELU, SiLU) directly on `Dst`.
2. **Inter-Kernel / L1 Residency Fusion**:
   - Operations execute as *distinct program stages* or kernels.
   - Intermediate activations are preserved in **L1 SRAM** via Circular Buffers (CBs) or sharded L1 memory.
   - The NoC writes to GDDR (`NC` writer) and NoC reads from GDDR (`B` reader) are completely bypassed.

---

## 2. Tensix Hardware Execution Realities

Each Tenstorrent Blackhole Tensix tile is a heterogeneous, five-core processing cluster:
- **BRISC (RISC-V B)**: Data mover responsible for NoC0 inbound reads from GDDR/PCIe into L1.
- **NCRISC (RISC-V NC)**: Data mover responsible for NoC1 outbound writes from L1 to GDDR/PCIe.
- **TRISC0 (Unpack)**: Unpacks data from L1 Circular Buffers into the `SrcA` and `SrcB` register banks.
- **TRISC1 (Math & SFPU)**: Executes matrix products into the `Dst` register and evaluates vector math via the Special Function Processing Unit (SFPU).
- **TRISC2 (Pack)**: Formats, rounds, and packs datums from the `Dst` register back into output L1 Circular Buffers.

### The 512-Row `Dst` Register Allocation
On Blackhole, the 32-bit `Dst` register space contains 512 rows of 64 bytes (half-tile faces). In `tt-kernels` (`sfpu/kernel.rs`), rows are partitioned with strict hardware contracts:

| Row Range | Designated Purpose | Hardware Owner |
| :--- | :--- | :--- |
| `0 .. 64` (`A_ROW`) | First operand ($A$) | TRISC0 Unpacker writes; TRISC1 Math/SFPU reads |
| `64 .. 128` (`B_ROW`) | Second operand ($B$) / Row Broadcast | TRISC0 Unpacker writes; TRISC1 Math/SFPU reads |
| `128 .. 192` (`OUT_ROW`) | Execution result | TRISC1 Math/SFPU writes; TRISC2 Packer reads |
| `192 .. 256` (`C_ROW`) | Third operand ($C$) (Ternary / Bias) | TRISC0 Unpacker writes; TRISC1 SFPU reads |
| `256 .. 512` (`SPILL_ROW`) | Register spill area (`log1p`, `pow`, etc.) | TRISC1 SFPU internal scratch; untouched by Unpack/Pack |

### Zero-Cost Epilogues in `Dst`
When executing a standard Matrix Multiplication:
1. TRISC0 unpacks tiles of $A$ and $B$ into `SrcA` and `SrcB`.
2. TRISC1 Math issues matrix multiply instructions, accumulating the product directly into `Dst` rows `0..64` (or `128..192`).
3. In an **unfused** execution: TRISC2 immediately packs `Dst` to an L1 buffer, and NCRISC writes it over NoC1 to GDDR. A subsequent Bias-Add kernel must read it from GDDR on NoC0, unpack to `Dst`, add, and pack back to GDDR.
4. In a **fused** execution:
   - Before TRISC2 initiates packing, TRISC1 switches to SFPU mode.
   - TRISC0 unpacks the bias row into `B_ROW` / `C_ROW`.
   - TRISC1 SFPU evaluates the vector addition and activation function (e.g. ReLU, GELU) directly on the contents of `Dst`.
   - TRISC2 packs the finalized result out of `Dst` once.
   - **GDDR traffic saved**: 2 full tensor writes and 2 full tensor reads eliminated per linear layer.

---

## 3. L1 SRAM Budget and Circular Buffer Streaming

### The 1.5 MB L1 SRAM Budget
Blackhole provides 1.5 MB of L1 SRAM per Tensix core. It is statically partitioned:
- **Firmware & Stack**: ~200–300 KB reserved for RISC-V B/NC/T0–T2 binaries, stack, mailboxes, and hardware profiling structures (`tt_isa::l1`).
- **Data Arena (`tt_isa::l1::DATA`)**: ~1.2 MB available for Circular Buffers and staging tiles.

Whole activation tensors in modern models (e.g., $1024 \times 1024$ FP32 = 4 MB) cannot fit in a single core's 1.2 MB data arena. Therefore, inter-kernel fusion on Tensix must operate via **tiled streaming** rather than full-tensor materialization.

### Circular Buffer Fusion via `Requirements::fuse`
In `metalium-rs`, memory is never allocated as raw, unmanaged addresses. Kernels declare [`Requirements`](../../crates/tt-kernels/src/l1.rs):
- Buffers specify `bytes`, `align`, and a liveness interval `live: Range<u32>` across kernel execution stages.
- Circular buffers are declared with a `page` size, `pages` count, a `producer` endpoint, and a `consumer` endpoint.

[`Requirements::fuse`](../../crates/tt-kernels/src/l1.rs#L240-L340) provides compile-time fusion:
```rust
pub fn fuse(
    first: &Requirements,
    second: &Requirements,
    edges: &[(Buf, Buf)],
) -> Result<Fused, PlanError>
```
1. **Concatenates Stages**: The stages of `second` are shifted to follow `first`.
2. **Unifies Circular Buffers**: For each `(out, input)` edge in `edges`:
   - `out`'s producer and `input`'s consumer are connected into a single circular buffer.
   - The buffer's lifetime is extended from `first`'s start to `second`'s end.
   - **Eliminates GDDR legs**: The GDDR write leg of `first` (NC writer) and the GDDR read leg of `second` (B reader) are dropped entirely.
3. **Guarantees L1 Capacity**: The fused requirement is planned as one unified allocation. If the combined footprint exceeds the 1.2 MB L1 arena, planning fails deterministically at build time with `PlanError::OutOfMemory`, preventing runtime corruption or silent memory overlaps.

---

## 4. Why We Do Not Need a Second Graph Compiler

In the broader AI compiler landscape, stacks often involve 3–4 translation layers:
$$\text{PyTorch} \xrightarrow{\text{FX / Dynamo}} \text{TorchInductor} \xrightarrow{\text{Dialect}} \text{MLIR / TT-Forge} \xrightarrow{\text{C++ Emitter}} \text{TT-Metalium C++} \xrightarrow{\text{LLK}} \text{Tensix Binary}$$

This introduces severe drawbacks:
- Multi-second compilation latency.
- High memory footprint from multiple intermediate representations.
- Brittle Python-to-C++ FFI boundaries and opaque debuggability.

### The Native Rust Model in `metalium-rs`
In our stack, **Burn's `burn-fusion` serves as the sole graph-level pattern matcher**:

```mermaid
flowchart LR
    BurnIR["Burn Lazy IR Graph"] -->|burn-tt Fusers| TtOpt["TtOptimization Descriptor"]
    TtOpt -->|tt-kernels Program Builder| Tensix["Tensix Machine Code & L1 Plan"]
```

1. **No Intermediate Dialects**: Burn's IR directly captures the math DAG.
2. **Direct Hardware Translation**: The `burn-tt` fusers (`ElementWiseFuser`, `MatmulEpilogueFuser`) emit typed Rust descriptors that directly invoke `tt-kernels` program builders.
3. **Microsecond JIT Overhead**: Compiling a fused program and computing its L1 plan takes microseconds, not seconds.
4. **End-to-End Type Safety**: Rust's type system guarantees buffer alignment, register allocation validity, and lifetime bounds across the entire pipeline.

---

## 5. Comparison: `metalium-rs` vs. TT-Metalium (`tt-metal` / `ttnn`)

| Feature | TT-Metalium (`tt-metal` / `ttnn`) | Native Rust (`metalium-rs`) |
| :--- | :--- | :--- |
| **Fusion Mechanism** | Hand-written C++ kernels and LLK template specializations (e.g. `bmm_op` variants) | Dynamic greedy pattern matching via Burn `OperationFuser` + composable Tensix micro-kernels |
| **L1 Residency Control** | Manual `MemoryConfig(L1)` specified by the user or Python framework | Automatic via Burn tensor lifetimes + `Requirements::fuse` Circular Buffers |
| **L1 Memory Safety** | Runtime `OutOfMemoryError` or silent core hangs if allocations collide | Checked at plan construction; deterministic build-time `PlanError` |
| **Epilogue Execution** | Fixed C++ macro sequences in LLK compute thread | Parameterized SFPU instruction sequences evaluated directly on `Dst` |
| **Language Boundary** | Python $\to$ C++ $\to$ LLK C++ $\to$ Clang / GCC RISC-V | 100% Native Rust (`burn-tt` $\to$ `tt-kernels` $\to$ `tt-isa`) |

---

## 6. The Generalized Fusion Engine: Eliminating Combinatorial Recipe Explosion

A common failure mode in domain-specific AI compilers is the **combinatorial recipe explosion**: hand-crafting dedicated kernels for every observed combination ($A + B = AB$, $A + B + C = ABC$, e.g. `AddRelu`, `AddGelu`, `MulAddSigmoid`, `LinearBiasGelu`). This approach is unmaintainable and constantly lags behind new model architectures.

In `metalium-rs`, fusion is generalized into **three canonical dataflow classes** driven by a **unified SFPU micro-op bytecode engine**.

```mermaid
flowchart TD
    subgraph C1 ["Class 1: Pointwise Chain (1:1 Dataflow)"]
        In1["Inputs (A, B...)"] --> SFPU1["TRISC1: SFPU Micro-Op Bytecode (L0..L7)"]
        SFPU1 --> Out1["Output (Packed to L1)"]
    end

    subgraph C2 ["Class 2: Contraction Epilogue (GEMM -> Pointwise)"]
        GEMM["TRISC1: FPU GEMM into Dst"] --> SFPU2["TRISC1: SFPU Micro-Op Bytecode (Dst Rows)"]
        SFPU2 --> Out2["Output (Packed to L1)"]
    end

    subgraph C3 ["Class 3: Reduce-Map (Pointwise -> Reduce -> Pointwise)"]
        In3["Input (A)"] --> Pre["SFPU: Pre-Map (e.g. x - max)"]
        Pre --> Red["SFPU: Row Reduction (Sum / Max)"]
        Red --> Post["SFPU: Post-Map (e.g. x / sum)"]
    end
```

### 6.1. The Three Canonical Dataflow Classes

Instead of pattern matching by operation name, operations are classified strictly by their **memory and dataflow footprint**:

1. **Pointwise Chains (1:1 Dataflow)**:
   - Arithmetic: `Add`, `Sub`, `Mul`, `Div`, `Neg`, `Abs`.
   - Activations: `ReLU`, `GELU`, `SiLU`, `Tanh`, `Sigmoid`, `HardSigmoid`.
   - Bounds: `Clamp`, `MaskFill`.
   - **Invariance Rule**: Any directed acyclic graph (DAG) of pointwise operations can **always** fuse into a single kernel pass over L1 tiles, provided active live variables fit the register budget and shapes are broadcast-compatible.
2. **Contraction Epilogues (GEMM $\to$ Pointwise)**:
   - Matrix Multiplications (`float_matmul`) followed by any Pointwise sub-DAG (e.g., Bias Add $\to$ Activation $\to$ Scale).
   - **Invariance Rule**: The GEMM accumulator resides in `Dst`. Any following pointwise operations evaluate directly on `Dst` before TRISC2 packs the result to L1 or GDDR.
3. **Reduce-Map Chains ($\text{Pointwise} \to \text{Reduce} \to \text{Pointwise}$)**:
   - `LayerNorm`, `RMSNorm`, `Softmax`.
   - **Invariance Rule**: Reductions along tile/matrix axes form natural stage barriers. By evaluating the pre-reduction map, the reduction, and the post-reduction normalization within L1 circular buffers, intermediate values never spill to GDDR.

### 6.2. The Unified SFPU Micro-Op Bytecode Engine

On Tensix Blackhole, the SFPU is a 32-lane vector processor with 8 local vector registers (`L0..L7`). Rather than compiling separate binary kernels for every op combination, `tt-kernels` provides a **single parameterized SFPU kernel** that executes a compact sequence of micro-op instructions passed via the job descriptor:

```rust
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SfpuMicroOp {
    /// Load tile face row from Dst into local SFPU register
    LoadDst { src_row: u8, dst_reg: u8 },
    /// Store local SFPU register into Dst row
    StoreDst { src_reg: u8, dst_row: u8 },
    /// Arithmetic: dst = src1 + src2
    Add { src1: u8, src2: u8, dst: u8 },
    /// Arithmetic: dst = src1 * src2
    Mul { src1: u8, src2: u8, dst: u8 },
    /// Multiply-Add: dst = src1 * src2 + src3
    Mad { src1: u8, src2: u8, src3: u8, dst: u8 },
    /// Activation functions
    Relu { src: u8, dst: u8 },
    Gelu { src: u8, dst: u8 },
    Silu { src: u8, dst: u8 },
    Tanh { src: u8, dst: u8 },
    Sigmoid { src: u8, dst: u8 },
}
```

### 6.3. How the Engine Bridges FPU and SFPU

Both the FPU (Matrix Unit) and SFPU share the same physical RISC-V math core (`TRISC1`) and write/read the same 512-row `Dst` register file. Consequently, the **exact same micro-op interpreter** powers both standalone element-wise fusion and GEMM epilogues:

- **Standalone Pointwise**: TRISC0 unpacks L1 tiles into `Dst` rows `0..64` and `64..128`. TRISC1 executes the bytecode on `L0..L7`, storing results in `OUT_ROW`. TRISC2 packs to L1.
- **GEMM Epilogue**: TRISC1 executes the FPU GEMM inner loops, leaving raw dot products in `Dst` rows `0..64`. Instead of packing immediately, TRISC1 seamlessly transitions to the SFPU micro-op interpreter, applying bias addition and activations directly to `Dst` rows `0..64` before TRISC2 packs.

### 6.4. Compiler Invariants

To guarantee safety and peak efficiency without human intervention, the Burn fuser enforces three strict compiler invariants:
1. **The 8-Register Budget**: The SFPU provides 8 registers (`L0..L7`). A greedy linear-scan register allocator tracks live ranges across the pointwise DAG. If live variables exceed 8, the fuser cuts the chain into two kernels.
2. **Broadcast Compatibility**: Unpackers repeat rows for rank-broadcast operands (e.g., `[1, 128]` bias into `[64, 128]` activations) without host intervention.
3. **Single-Consumer / Fan-Out Rule**: Intermediate nodes with multiple consumers are only fused if recomputation is cheaper than GDDR writeback, or if all consumers reside within the same fused tile loop.

## 7. What burn-fusion hands the fusers (measured on Inkling 2 Mini, 2026-11-28)

- **A model runs under `Fusion<TtBackend>` only if every op it calls has a `Tt` form.** burn-tt's custom ops (no
  Burn method: `top_k_ids`, `matmul_routed`, `attention_sinks`) are registered in the fusion stream as custom
  operations (`burn_tt::fusion::custom`); before that, Inkling's traced step ran on `TtBackend` and no fuser saw it.
- **burn-fusion (0.21.0) does not implement some of Burn's ops, so Burn's default compositions reach the fusers, and
  a pattern matches the composed form:**
  `clamp_max(c)` arrives as `greater_elem(c)` and `mask_fill(c)` (a NaN kept, where `TtBackend`'s `CLAMP_MAX` returns
  the bound: the two backends' bits differ on NaN); Burn's `softmax` as `max_dim`, `sub`, `exp`, `sum_dim`, `div`
  (`TtBackend`'s own softmax, a streamed kernel, is ~5 us a call faster); `neg` as `mul_scalar(-1)`.
- **burn-fusion's `embedding` is Burn's default** (`float_select`) for the same reason, not the backend's: a backend-side bug in
  `embedding` (here: a BF16 table widened to F32 a call, 7.3 ms of a 108.5 ms step) does not show on `Tt`. Compare a
  model's profile on both backends before crediting the fusers with a difference.
- A fuser that would compute what the unfused ops do only for some inputs (dtype, storage, shape) decides before
  running and otherwise runs the ops unfused (`fusion::chain_runs`): no fallback composition of its own.
- **A model's explicit `expand` is a copy on the card; Burn's implicit broadcast is not.** `x * w.expand(shape)`
  materialises the broadcast (row-gather or block-copy lists, ~11 us an entry, no kernel), where `x * w` hands
  `TtBackend`'s binary op the `[rows, 1]` or `[1, cols]` operand its kernels broadcast (`sfpu::ops::Broadcast`). No
  fuser recovers an expand that meets its consumer through a reshape or a `cat`: write the broadcast as the op's
  operand. Inkling 2 Mini: 451 such copies a step, 6.3 ms of 91.5 (`docs/plans/inkling-speed.md` 4d).
