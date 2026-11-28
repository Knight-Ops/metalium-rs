# tt-kernels

Host-side Tensix kernels and everything that runs them: instruction streams for the
three Tensix roles (unpack on T0, math on T1, pack on T2, as tt-metal's LLK splits
them), the runner, the chip session, GDDR-resident tensors, the L1 planner, and the
on-tile and chip-to-chip data movers. Shippable; depends on `tt-isa`, `tt-device`,
`tt-layout`, `tt-kmd`, never on the simulator.

## Modules

| Module | What it holds |
|---|---|
| `session` | `Session<T>`: owns a chip for compute. Bring-up order, per-tile reset, resident roles. `TileChoice::{Exactly, First, Count(n), All}`; `Session::open_card(index, ROLES, choice)` for silicon. `enable_dram`, `upload`/`download`/`free`, `matmul_dram`, `eltwise`, `sum_rows`. Also `matmul_on`, the reset-per-run host-staged matmul. |
| `tensor` | `DramTensor`: row-major `[rows, cols]` FP32 stored as 32x32 tiles interleaved over the usable GDDR channels. `DramAlloc`. The GDDR matmul, element-wise and column-sum ops, built as `Work` (jobs) dealt over the session's tiles. |
| `bf16` | `Bf16Tensor`: separate two-byte storage in 2112-byte aligned slots. Raw upload/download, native bit copies/views, device ties-even narrowing and SrcA/MOVA2D widening, compact packed gathers and K-block matmul with F32 accumulation. Allocation and trace holds retain the physical slot size. |
| `bfp` | `BfpFormat::{Bfp8, Bfp4, Bfp2}` and distinct `BfpTensor`: shared exponents, native pack/unpack and packed K-block matmul. Format participates in cache keys and physical allocation/ownership. |
| `fpu` | Opt-in 16×16 GMPOOL/GAPOOL block max/sum/mean, and BF16 window sums with F32 continuation and explicit mean divisors. General F32 reductions keep their SFPU semantics. |
| `dm` | `DataMover`: the `dm_b` image (a pure GDDR reader) on RISCV B of one tile, or the `dm_nc` image (a pure writer) on RISCV NC. `read`/`write`, `run_list`/`submit_list`/`wait`, and `enqueue`, which checks a list as the mover will before writing it. Lists carry op records (`tt_isa::dm::record`), `KERNEL`/`LAUNCH` entries that drive the resident roles, and `PAIR` packets: a reader and a writer section joined by circular-buffer credits, one host commit. |
| `runtime` | `Kernel` (three role programs + `Schedule`), `run` (stage, start, wait, collect), `Resident` (role images left running between kernels), `Profile`. |
| `program_cache` | `ProgramCache`: the host's mirror of one tile's resident programs in `tt_isa::l1::PROGRAM_CACHE` (exact-word keys, first fit, LRU, pinned while a list names them, programs over half the region bypassed, cleared on reset). A `KERNEL` entry names each role's resident program, so one list runs kernels of any shape. `Session::program_cache_stats` gives hits, misses, uploads and evictions per tile. |
| `l1` | The L1 planner. A kernel declares `Requirements` (buffers: scratch or circular buffers with pages and one producer/consumer; live stages; semaphores). `Requirements::plan` places them in `tt_isa::l1::DATA`, sharing bytes between buffers never live together; `check` verifies a plan independently; `Requirements::fuse` merges two kernels, unifying producer and consumer buffers. |
| `matmul` | The Matrix Unit datapath: `Src` staging, role preludes, `Fidelity` (`Lo`, `HiFi2..4`), `SrcRoute` (`Tf32FromFp32`, `Bf16FromFp32`, `Bf16FromBf16`, `Bfp(format)`), chunk planning (`plan`, `chunk_fits`), `matmul_requirements`, `tilize_f32` / `detilize_packed`. |
| `adc_copy` | `Session::copy_rect_adc`: exact F32 rectangular copies using unpacker XY counters and Dst (16-column boundaries). `Session::copy_planes_adc`: arbitrary nonempty F32 Y/X planes selected from `[W,Z,Y,X]` using Z/W counters and bounded staging. Both preserve raw bits and produce zero padding. |
| `datapath` | Unpacker/packer configuration for flat FP32 runs; thread state reset. |
| `link` | `Link`, `Mover`, `discover`: chip-to-chip moves over Ethernet with the `eth_e1` image. |
| `shard` | `Fabric`, `Chip`: a matmul split along `N` across cabled chips, bit-identical to one chip. |
| `sfpu` | SFPU program builders and the interpreter (`sfpu::interp`): element-wise `ops` (including exact `rem`), `scan`, `reduce`, `round`, device `sort`, `approx` (`MathMode::{Precise, Approx}`), and the `SFPLOADMACRO` schedule model `macro_sched`. |
| `fp16` | `Fp16Tensor`: IEEE binary16 in BF16's two-byte slots, with exact SFPU casts to and from F32 and the packer's own conversion kept only as a measurement. |
| `prng` | Seeded random on the device: the host model of the hardware stream, the tile kernels and `Session::random_*`. |
| `atomics` | The guarded runner for mutexes and L1 atomics: bounded deadline, blocked status and host release. |
| `mesh_trace` | Capture and replay of a trace across chips, with the Ethernet transfers replayed in capture order. |
| `graph` | The L2 graph (G0): every captured op's `OpDesc` (what it reads and writes by allocation serial, and the tile ops it was built from), mandatory at submission; `Graph::from_records`, its edges the dataflow; `check_against` the residency graph (`TT_PROBE_L2_GRAPH=1` checks every capture); `Decisions` for the planned capture, keyed by op and tile op and held to the plan pass's layout hash. |
| `barriers` | Which of a capture's barriers its data needs: every captured op's moves read off the streams as byte ranges of GDDR and of other tiles' L1, each barrier classed unneeded, sparse or full (`analyse`, `TT_PROBE_BARRIERS=<dir>`), and the unneeded ones dropped from the streams as the capture ends (`prune`, `Session::set_barrier_prune`). |

A feature module adds its own `impl Session` block (`fp16`, `prng`, `mesh_trace`, `sfpu::sort`); `session.rs` keeps the core bring-up and the BF16 methods.

## Many tiles

BF16 narrowing is silicon-only with the pinned simulator, which refuses late
pack mode `0x105`. Raw BF16 storage/copy, packed matmul and BF16 pooling window
staging have simulator gates. Device conversion rounds ties-even, quiets NaNs
while retaining sign/high payload and flushes BF16 subnormals to signed zero;
raw storage/copies preserve every bit. See `step74`–`step78` and
[the implementation record](../../docs/completed-plans/tensix-next-features.md).

A session with `TileChoice::Count(n)` or `All` runs one unit (resident roles + data
mover) per surviving tile. A GDDR op is a set of independent jobs dealt round-robin
over the units, each unit's work queued as one packet (B reads, the roles compute, NC
writes); no job's arithmetic depends on where it runs, so results are the
same bits for any tile count. Callers pick the count through `burn_tt::Topology`
(`TT_TILES`, `tt-mnist --tiles`).

## Test

```bash
cargo test -p tt-kernels
```

Unit tests here: the L1 planner, op-record expansion against the list builders it
replaced, job dealing over units, list batching, matmul planning. Device gates
are in `tt-tests`; the BFP extension is covered by step92–96. The active
inventory and silicon evidence are in `docs/completed-plans/hardware-coverage.md`.

## Gotchas

- **Open a chip through `Session`.** It reads the Tensix grid from the ARC before
  touching any tile, refuses a tile the chip lacks (`SessionError::NoSuchTile`),
  registers the driver's cleanup write, and resets each tile's cores, backend and
  per-thread state. Skipping any of these has cost silicon runs (a fused-off tile
  hangs the NoC; stale `Config` and `Dst` leak between runs).
- Kernels never name L1 addresses in `tt_isa::l1::DATA`; they go through `l1`.
  A fused kernel that does not fit is a planning error, never an overlap.
- Encoder `unwrap`s in the builders are bugs in this crate, not caller errors. The
  runner returns `runtime::RunError`.
- `Topology::Cards` (via `shard`) computes on one tile per card. After
  `Fabric::enable_resident` each chip holds a `Session` and `DramTensor`s in its
  own GDDR, and `matmul_resident` splits output columns across the chips,
  moving whole tile slots over Ethernet (relayed through intermediate chips when
  a chip is not adjacent to chip 0). Operands enter and results leave through
  chip 0, and the per-chip steps are issued one after another, not
  concurrently. The legacy `Fabric::matmul`, which stages operands from the
  host per matmul, remains for a fabric without resident sessions and is
  refused on a resident one. `mesh_trace` captures and replays inference work
  (transfers replayed in capture order); there is no all-reduce or
  data-parallel training.

## General reductions and K blocking

`Session::repack` constructs a matrix from source-coordinate metadata using
aligned B reads, local word copies and NC writes, preserving bits and parent
padding claims. Ragged output padding is undefined. Burn uses it for general
axis reductions and materializing non-tile-coherent views. Long column sums
and row/column maxima preserve an unfolded accumulator across bounded chunks.

Resident ordinary and supported tile-aligned batched matmuls automatically
split K when necessary. Each output tile stays on one unit, with FP32 prior
accumulators reloaded in product order. `set_matmul_k_block_limit` optionally
forces a maximum K tile count; `None` restores automatic planning. Existing
unsplit pipelining remains. `step67`/`step68` cover simulator and both-card
execution (`1791145571`); BFP K reloads are covered separately by step94.
Release BFP measurements are recorded in `docs/learnings/performance-log.md`.

## Current extension status

Inclusive min/max scans use raw F32 total ordering. Integer reductions use
wrapping sum/product and signed min/max without F32 conversion. Hardware BF16/
TF32 precision modes are opt-in and preserve documented Blackhole rounding
behavior; ordinary BF16 casts retain their separate contract. Checked integer
division/remainder is enabled and validated by step82 on both cards. See
[the current handoff](../../docs/completed-plans/tensix-next-features.md).

## Resident BFP storage

After `enable_dram`, `Session::bfp_from_f32` packs an F32 `DramTensor` into
`BfpTensor`; `bfp_to_f32` widens on device. `download_bfp` returns decoded F32,
`download_bfp_raw` returns diagnostic physical tile images, and `free_bfp`
preserves trace holds/deferred frees. Conversion repairs dirty input padding
without changing a parent view's padding claim.

Each 32×32 tile carries a 16-byte header and 64 exponent bytes. BFP8/4/2 image
sizes are 1104/592/336 bytes; aligned GDDR slots are 1152/640/384 bytes. B/NC
perform transfers only. `bfp_matmul` consumes same-format nontransposed operands
directly, with F32 accumulation and bounded K reloads; mixed/transposed inputs
widen on device. `copy_into_bfp` retains physical bytes and exponent groups.
Initial execution is single-card; packed mesh transport remains deferred.

Step92/94 cover independent encoding/arithmetic oracles, special values,
ragged padding, physical sizes and changed-input replay on simulator and both
cards. Pinned ttsim refuses direct BFP2 matmul; that arm is silicon-only. See
[the delivered contract and validation](../../docs/completed-plans/mixed-bfp-storage.md)
and [conversion/matmul release medians](../../docs/learnings/performance-log.md).

`Session::copy_xmov` / `zeros_xmov` and `copy_bf16_xmov` / `zeros_bf16_xmov`
are explicit single-card, bit-preserving Tensix L1 movement APIs. They support
whole tile-row views and initialize all output padding to zero. B gathers,
T0 moves (XMOV plus scalar tails), a T2 semaphore shell guards output ownership,
and NC writes payloads. These APIs are silicon-only because ttsim refuses the
memory instructions/setup. Native copy and automatic Burn routing are unchanged;
large/ragged XMOV copies are slower end to end in the initial release benchmark.
