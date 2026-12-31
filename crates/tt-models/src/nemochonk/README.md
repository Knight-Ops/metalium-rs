# NemoChonk (Mistral 5 Nano, 95B-A7B)

Checkpoint handling, the L1 forward and the device path for the NemoChonk release. Open work is in
[docs/plans/nemochonk.md](../../../../docs/plans/nemochonk.md); measurements are in the
[performance log](../../../../docs/learnings/performance-log.md).

## Checkpoint and reference

- **L0 gate** (`mod.rs`, `config.rs`, `inventory.rs`): validates a checkpoint directory
  (`params.json` + `consolidated.safetensors.index.json`) before any device path exists:
  config ranges, the 72-slot layer plan derived from tensor names, DSA sharing, and every
  index tensor consumed exactly once. `ValidationMode::Text` defers the vision tensors;
  `Full` requires the complete vision tower and multimodal adapter.
- **Loader** (`weights.rs`): mmap'd sharded safetensors read with the L0 gate as its
  precondition; `fp8_dequant` (BF16 E4M3 fake-quant times F32 UE8M0 qscale per 32-block)
  and `mxfp4_dequant` (U8 E2M1 nibbles low-first times E8M0 scale per 32). Dequant stays at
  repack/stream time; nothing is held twice.
- **L1 forward** (`model.rs` + `runtime.rs`/`ops.rs`/`residual.rs`/`gdp.rs`/`dsa.rs`/
  `moe.rs`/`mtp.rs`): the assembled decoder as F32 burn tensors on any backend (burn-flex
  on the host), one token at a time so prefill and decode are the same path. Wide residual,
  GDP mixer, DSA attention with indexer, latent MoE (routed experts stay MXFP4-packed in
  the checkpoint and dequantize only when routed to), dense squared-ReLU FFN, and the MTP
  draft head. Tests assert determinism, prefill == decode bit-exact, finite logits, and
  MTP speculative greedy == plain greedy over 32 tokens.

## Device path

- **Model** (`model.rs` and the mixers): the layer plan drives a `tt-models` module that
  runs natively on burn-tt. The tiny random decoder (`tiny_probe_model`) matches burn-flex
  on ttsim and the card, with no host arithmetic. The real 72-layer checkpoint's one-token
  forward runs on card 0: reference mode (`NEMOCHONK_EXACT=1`) matches flex's argmax with
  worst relative logit difference under 1e-3 (ADR 0006); default fast mode is the
  performance contract (ADR 0008) and prints its agreement stats. The dense MoE path
  routes and runs experts on the card (`sigmoid_routing` + `routed_experts`); the expert
  pager reads only the routing ids back to place misses. `pack_bf16()` stores 2-D weights
  BF16 and keeps 1-D weights (norms, biases, connections) F32 on the card, and installs
  the packed expert rings.
- **Expert pager** (`pager.rs`): `ExpertRing` keeps `NEMOCHONK_EXPERT_RING` (default 16)
  expert slots per MoE layer as ordinary tensors. Picks are assigned LRU slots, misses
  dequantize from the mmap'd checkpoint into the evicted slot, ids are remapped to block
  positions, and `MoeW::forward_split` runs `moe::routed_experts` over the paged dense form.
  Only the routing ids are read back to the host. Both `ExpertRing::assign` and
  `PackedRing::assign` update a slot's expert as soon as a miss claims it, so a later pick
  of the evicted expert is a miss, not a hit on the overwritten slot.
- **Packed ring** (`packed.rs`): MXFP4 maps onto BFP4 tiles (each per-32 E8M0 scale becomes
  two shared per-16 exponents). Per MoE layer `PackedRing` holds two resident BFP4 matrices:
  `gate` `[latent, slots*ff]` with each slot's `w1^T` as a column block, and `down`
  `[slots*ff, latent]` with each slot's `w2^T` as a row block. Routed products read only
  the chosen slots' bytes (`Routed::Columns`/`Routed::Rows`). Host misses pack straight from
  raw MXFP4 bytes (`pack_mxfp4_tiles_t`) and write slot blocks in place as packed tile bytes
  (`write_slots`). The ring is a performance-contract path only: BFP4 repack rounds about
  one ulp per expert datum against the F32 reference; its ring is about 8x smaller than F32.
- **Host experts** (`host_experts.rs`): `NemoModel::stage_host_experts` packs all 512 experts
  of every MoE layer's `gate` and `down` into read-only host memory pinned for the card
  (`HostLayer`: two 864 MiB segments a layer, 56 segments / 47.25 GiB in all; 31.6 s).
  The host fills a segment before it is mapped for the card (`Transport::host_memory_read_only`),
  so the DMA mapping is made after the writes. Each block is stored column-major by tile,
  matching the plan's by-column L1 order, so a gather reads each column as one contiguous host
  run. `MoeW::forward_split` and `SegmentedNemo` serve
  picks through `packed::serve_packed_host` → `burn_tt::matmul_routed_host`: the card selects
  each expert by the routing ids already in L1 (`record::GATHER_HOST`) and reads its tiles
  from host memory into the compute tile's L1 slots, with no routing-id readback or host pack.
  All 28 layers' host serves matched the packed-ring serves bit for bit on real activations;
  the greedy tokens `[1594, 2296]` match the packed-ring baseline after the pager fix.
- **KV pager** (`kv_page.rs`): `KvPager` is one mflashkv `BlockCache` per attention slot
  over `attn-{i}.kv` (rows of `2 * kv_dim` F32) and `idx-{i}.kv` (rows of `dsa_head_dim`
  F32), plus a `.rows` sidecar for exact resume. Appends are 4 KiB page read-modify-write,
  so speculative rewinds overwrite bit for bit. `AttnState`/`IndexerState` take an optional
  shared pager (state clones keep snapshot semantics): writes go through the host to NVMe,
  reads batch-prefetch missing pages and upload as one tensor. `NemoModel::new_state_paged`
  uses io_uring; `new_state_paged_with` takes a pager factory for tests. Knobs:
  `NEMOCHONK_KV_NVME=<dir>`, `NEMOCHONK_KV_CACHE_BLOCKS` (default 2048),
  `NEMOCHONK_KV_URING_DEPTH` (default 128).
- **Traced decode** (`traced.rs`): `TracedNemo` captures one complete step at the state's
  fixed capacity (`NemoModel::traced_step`, fixed-capacity KV). The token id, position and
  valid-prefix mask are trace inputs (`TraceStep`), so **one capture serves every length** up
  to the capacity: `AttnState::write_row_at` and `IndexerState::write_and_rows_at` scatter the
  new KV/indexer rows at the runtime position with `burn_tt::write_rows`, and
  `AttnW::forward_at` / `IndexerW::select_at` read the fixed `0..capacity` buffer masked by
  `0`/`-1e30`. On silicon with the whole card (`TT_TILES=all`) and the host store bound to the
  card's PCIe NUMA node (`numactl --membind=2`, run `1798755543`): staging 47.25 GiB 31.6 s,
  one capture for 37 positions 22.5 s, 4 prompt tokens 0.57 s, 32 decode tokens 4.58 s =
  **0.143 s/token (6.99 tok/s)**; its first 8 decode tokens match the fixed eager ring baseline
  (run `1798735251`, 2.18 s/token). `probe_nemochonk_ops` passes 7/7 on ttsim and on silicon
  (run `1798754018`). `SegmentedNemo` still splits capture around
  each MoE layer and per length; with host experts it keeps a block's route and serve
  host-free (ids stay on the card in `GATHER_HOST`). Rapidtt is 7.2-7.6 ms/token (132-138
  tok/s), so the remaining ~19-20x gap is device-side per-op/segment latency, not host weight
  bandwidth (the all-miss host floor is 25.0 ms/token at 39.6 GB/s; remaining ~0.12 s/token is device latency). The path is
  [ADR 0012](../../../../docs/adr/0012-expert-weights-are-gathered-from-host-memory-by-the-card.md).

## Gates and bench

```bash
NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview \
  cargo test -p tt-models --lib nemochonk -- --ignored
cargo test -p tt-tests --test probe_nemochonk_ops             # ttsim, tiny probes
cargo xtask silicon --release --device 0 --filter probe_nemochonk_ops
NEMOCHONK_CHECKPOINT=... cargo xtask silicon --release --device 0 --include-ignored \
  --filter silicon_probe_nemochonk_checkpoint
NEMOCHONK_CHECKPOINT=... cargo xtask bench --release --device 0 --include-ignored \
  --filter silicon_bench_nemochonk
# Host-gathered experts (47.25 GiB of host memory, bound to the card's PCIe node) and the whole-step trace, all tiles:
NEMOCHONK_CHECKPOINT=... NEMOCHONK_HOST_EXPERTS=1 NEMOCHONK_TRACED=1 \
  NEMOCHONK_WHOLE_TRACE=1 TT_TILES=all numactl --membind=2 \
  cargo xtask bench --release --device 0 --include-ignored --filter silicon_bench_nemochonk
```

`probe_nemochonk_ops` has 7 device probes (tiny forward, packed ring, expert pager, traced
step, segmented traced pager, single-KV-head DSA, paged KV) plus an ignored real-checkpoint
ttsim test. `step483_burn_host_matmul` gates `burn_tt::matmul_routed_host` against
`burn_tt::matmul_routed` for both modes. `silicon_probe_nemochonk_checkpoint` is the full real-checkpoint one-token
agreement gate. `silicon_bench_nemochonk` is the real-checkpoint decode bench; its decode rate
sums the decode-step walls (token choice included), excluding prefill and diagnostics (the
per-step bench diagnostics are enabled by `NEMOCHONK_STEP_TRACE`). `NEMOCHONK_DECODE_TOKENS`
defaults to 32; use 512-1024 for rapidtt's long-generation comparison. Knobs:
`NEMOCHONK_EXPERT_RING`, `NEMOCHONK_HOST_EXPERTS`, `NEMOCHONK_DECODE_TOKENS`,
`NEMOCHONK_PROMPT`, `NEMOCHONK_KV_NVME`, `NEMOCHONK_TRACED`, `NEMOCHONK_WHOLE_TRACE`,
`NEMOCHONK_FUSION`, `NEMOCHONK_SERVER_REPORT`, and the diagnostics `NEMOCHONK_STEP_TRACE`,
`NEMOCHONK_PAGER_TRACE`, `NEMOCHONK_PACKED_TRACE`, `NEMOCHONK_SERVE_TRACE`,
`NEMOCHONK_SEG_TRACE` (capture progress and per-segment replay timing),
`NEMOCHONK_BLOCK_TRACE`.

Formulas are the ones of burn-vllm's `docs/kernel-specs.md` §7 (`../burn-vllm`
`src/nemochonk/`); the L0 validation logic is ported from its
`crates/model-loader/src/models/nemochonk/`.
