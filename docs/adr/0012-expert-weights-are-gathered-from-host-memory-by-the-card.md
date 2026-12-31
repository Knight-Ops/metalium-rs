---
number: 12
title: "Expert weights that do not fit in GDDR are gathered by the card from read-only host memory"
status: "accepted"
affected_paths:
  - "crates/tt-kmd/src/host.rs"
  - "crates/tt-kmd/src/lib.rs"
  - "crates/tt-device/src/transport.rs"
  - "crates/tt-isa/src/dm/record.rs"
  - "crates/tt-isa/src/dm.rs"
  - "crates/tt-firmware/src/lib.rs"
  - "crates/tt-firmware/src/mover.rs"
  - "crates/tt-kernels/src/tensor.rs"
  - "crates/tt-kernels/src/session.rs"
  - "crates/tt-kernels/src/barriers.rs"
  - "crates/tt-kernels/src/residency.rs"
  - "crates/tt-kernels/src/trace.rs"
  - "crates/tt-kernels/src/profile.rs"
  - "crates/tt-kernels/src/profile_mode.rs"
  - "crates/burn-tt/src/lib.rs"
  - "crates/burn-tt/src/ops.rs"
  - "crates/burn-tt/src/server.rs"
  - "crates/tt-models/src/nemochonk/host_experts.rs"
  - "crates/tt-models/src/nemochonk/model.rs"
  - "crates/tt-models/src/nemochonk/moe.rs"
  - "crates/tt-models/src/nemochonk/packed.rs"
  - "crates/tt-models/src/nemochonk/pager.rs"
  - "crates/tt-models/src/nemochonk/traced.rs"
---

# 12. Expert weights that do not fit in GDDR are gathered by the card from read-only host memory

## Context
NemoChonk has 28 MoE layers of 512 experts, 10 picks per token, `latent` 768 and
`expert_hidden` 4096. In our BFP4 packed slots one matrix of one expert is 3,072 tiles of
576 bytes (1,728 KiB); an expert's `gate` and `down` blocks are 3.375 MiB together. All 512
experts of all 28 layers are 56 such 864 MiB segments, 47.25 GiB, more than a card's 32 GiB
GDDR. A token's 280 picks are nearly disjoint from the previous token's (~222 distinct of
280), so no ring size removes the misses. Picks are produced on the card mid-step, so a
captured replay cannot ask the host to pack and upload the chosen experts. The eager MoE
host serve was ~10.8 s/token and the whole-step trace was blocked on exact expert staging.

Rapidtt's Mistral 5 Nano port shows the mechanism: expert weights live in host RAM pinned
read-only for the card (`tt_pin_pages` with `TT_DMA_FLAG_READ_ONLY` through the IOMMU), and
card-side carrier code reads them by PCIe into on-card places using NoC #0 reads with a
64-bit host address, selected by the routing ids on the card. Our stack already had static
`HOST_READ`/`HOST_WRITE` mover entries and a hugepage/iATU host buffer, but no data-dependent
host address and no read-only direct-IOMMU pinning.

## Decision
**Expert weights too large for GDDR stay in host memory pinned read-only for the card,
and the card selects and reads them during the traced step through a new B-mover record,
`record::GATHER_HOST` (opcode `0x1C`, 7 entries).**

1. **Read-only host memory (`Transport::host_memory_read_only`,
   `tt_kmd::host::HostBuffer::pin_read_only`).** A contiguous run of ordinary anonymous memory
   is mapped, aligned to the kernel's transparent-huge-page PMD size
   (`/sys/kernel/mm/transparent_hugepage/hpage_pmd_size`, best effort with `MADV_HUGEPAGE`,
   `MADV_POPULATE_WRITE` and `MADV_COLLAPSE`), filled by the caller **before** it is mapped
   for the card, and pinned with `PIN_PAGES` + `READ_ONLY` only — no reserved hugepage and no
   outbound iATU window. The driver returns a DMA IOVA; the card reaches it directly through
   the NoC-to-host IOMMU window (`0x0...`). The fill happens before `PIN_PAGES` so the
   driver's DMA mapping is made after the host writes (the host's DMA ops can then do any
   cache maintenance); host writes after pinning are not guaranteed visible to the card.
   `tt-kmd`'s older hugepage/`NOC_DMA` path is unchanged for bidirectional staging.

2. **`GATHER_HOST` record layout.** Rows 0–4 have the `GATHER` layout:
   `[GATHER_HOST, flags, a_at, b_at, i0, rows, j0, cols]`, `A` TensorRef (GDDR),
   `B` TensorRef (geometry only; its GDDR bytes are never read). Row 5 is the
   `GATHER_INDEXED` index row `[idx_at, r, block, bound, mode, skip, 0, 0]`. Row 6 is
   `[host_lo, host_hi, stride, 0, 0, 0, 0, 0]`: the chosen segment's 64-bit host address for
   expert 0 and the bytes of one expert block (`tiles_per_block * slot`).

3. **Resolution on the tile (`record::host_gather`).** During expansion B reads the expert id
   from the L1 index tile.
   - An id at or past `bound` is refused with `error::DOMAIN` before any read (a skipped block,
     `skip != 0 && id >= skip`, reads nothing and sets A and B resident, like
     `GATHER_INDEXED`).
   - The chosen block's host address is `host + id * stride`. The record's `host`/`stride`
     geometry, the block size and a single host window are validated on the host and again on
     the tile.
   - `B`'s tiles are emitted as `HOST_READ` entries into the same L1 operand slots a
     `GATHER` fills, one host read per K row (`cols * slot` bytes each), split at 4 GiB host
     address boundaries. `A` is read from GDDR as a `GATHER` reads it, or is resident
     (`GATHER_A_RESIDENT`). The host block is laid row-major by tile and both A and B
     references must be interleaved; a by-column B is refused (`error::LAYOUT`).

4. **Runtime seam (`Session::matmul_routed_host`, `burn_tt::matmul_routed_host`).**
   `route_gathers` turns each planned `GATHER` of a routed product into a `GATHER_HOST`
   carrying the segment base and stride, and `Session::matmul_routed_host` runs the same tile
   schedule and kernels as `Session::matmul_routed`, with B's tiles coming from host memory.
   `burn_tt::matmul_routed_host` (and the `Engine` method of the same name) takes a
   `tt_kernels::tensor::HostWeight { base, stride, experts }`. A captured trace stores the
   constant segment base in the record; a replay reads the current step's ids from GDDR and
   selects the experts with no host involvement.

5. **NemoChonk wiring.** `NemoModel::stage_host_experts` packs all experts of each
   MoE layer into two read-only host segments (`HostLayer`: `gate` and `down`) from the
   checkpoint's MXFP4 bytes, using the same `misses_packed_bytes` packer as the ring.
   `MoeW::forward_split` and `SegmentedNemo` call `packed::serve_packed_host`, which runs the
   gate and down products through `burn_tt::matmul_routed_host` with the routing ids directly
   (`routing.ids`), so no routing-id readback or host pack sits inside the step.

A NemoChonk layer matrix's 512 experts form one 864 MiB segment; the 28 layers' `gate` and
`down` matrices are 56 such segments, 47.25 GiB in all. Each segment's base is a constant in
that layer's records; a segment that starts near a 4 GiB boundary is split per read.

## Evidence
Measured on card 0 (`0002:01:00.0`, PCIe Gen5 x16, host Ampere Altra aarch64, 64 KiB base
pages; see [performance-log.md](../learnings/performance-log.md)):

- **Pin and read:** `host_memory_read_only` pins anonymous memory with `READ_ONLY`; card
  reads land byte for byte through the window-0 IOMMU mapping (silicon gate `step57_host_dma`,
  run `1798671537`, 3/3, including a host address above 4 GiB).
- **Dynamic selection and traces:** `GATHER_HOST` selects the expert from an L1 index tile
  loaded by `READ_RUN`; a captured record replays after the ids tensor is rewritten and reads
  the new expert (silicon gates `step481_host_gather` run `1798671544`, 2/2, and
  `step482_host_routed_matmul` run `1798671548`, 2/2).
- **Full routed product:** `Session::matmul_routed_host` gives bit-identical results to
  `Session::matmul_routed` over the same BFP4 tiles for `gate` (`Columns`) and `down`
  (`Rows`), eager and on trace replay, on ttsim and on silicon (run `1798671548`).
  `burn_tt::matmul_routed_host` passes the same comparison on ttsim and silicon with the
  software BFP4 packer (run `1798675565`).
- **Bandwidth:** the B mover's host read reaches 39.5-39.6 GB/s with 4-32 units, both from
  read-only ordinary pages through the IOMMU (window 0) and from a 512 MiB hugepage through the
  iATU (window 4) (bench run `1798671576`). `GATHER_HOST` reaches 39.55 GB/s at 32 units
  (`Columns`) and 39.49 GB/s (`Rows`), 31.87 / 31.43 GB/s with one unit, and a single gather
  list takes ~412-414 µs wall including host submission (run `1798671567`).
- **Transparent huge pages are not required here:** this host's THP PMD size is 512 MiB
  (64 KiB base pages) and `MADV_COLLAPSE` fails with `ENOMEM` on fragmentation; ordinary 64 KiB
  pages still gave the same 39.6 GB/s as the reserved hugepage.
- **Single-capture traced step (2026-12-31):** `TracedNemo` captures once at the state's
  fixed capacity and takes the token id, position and valid-prefix mask as trace inputs
  (`TraceStep`): `AttnState::write_row_at` / `IndexerState::write_and_rows_at` write the KV
  and indexer rows at the runtime position with `burn_tt::write_rows`; `AttnW::forward_at` /
  `IndexerW::select_at` read the fixed `0..capacity` buffer with a `0`/`-1e30` mask.
  `probe_nemochonk_ops` passes 7/7 on ttsim and on silicon (run `1798737943`). On silicon
  with the whole card (`TT_TILES=all`), run `1798737986`: staging 47.25 GiB in 32.9 s, one
  capture for 37 positions in 22.9 s, prefill 4 tokens in 0.62 s, 32 decode tokens in
  4.95 s = **0.155 s/token (6.46 tok/s)**; its first 8 decode tokens `[1594, 2296, 53648,
  53648, 53648, 18049, 18049, 53648]` match the fixed eager ring baseline (run `1798738086`,
  2.05 s/token).
- **Card state after a reset event:** intermittent wrong results and `DOMAIN` errors were seen
  on this branch, `1894f7ae` and `origin/main` after card 0 re-enumerated. The driver's ASIC
  reset (`/usr/src/tenstorrent-2.11.1-pre/tools/reset.c 0`, the ioctl `tt-smi -r` uses; `tt-smi`
  is not installed here) restored the card: the pre-existing traced-scatter probe passed again
  (run `1798702506`) and `probe_nemochonk_ops` passed 7/7 on the default tile (run
  `1798702805`). Two concurrent silicon jobs on one card also fail with `LENGTH`/`DOMAIN`.
- **Real model (real checkpoint, performance contract ADR 0008, `numactl
  --interleave=0,2,3` for host experts):**
  - Staging all 28 layers (47.25 GiB in 56 segments of 864 MiB) takes 31.6 s on the final
    build and reads/packs the checkpoint's MXFP4 experts into column-major BFP4 host segments.
  - A pager bug was found and fixed on the way:
    `ExpertRing::assign` and `PackedRing::assign` checked all picks of a token against the
    slot table from the previous step, so a miss that evicted expert X could make a later pick
    of X look like a hit on the slot being overwritten by the miss. Both now update the slot
    as it is claimed; regression tests cover it. The old greedy baseline `[5162, 47457]` was
    produced under this bug; the corrected baseline prefix is `[1594, 2296]`.
  - **Eager on the final build (`TT_TILES=all`, run `1798738086`):** prefill 4 tokens
    9.07 s, decode 2 tokens 4.10 s = 2.05 s/token (0.488 tok/s), greedy `[1594, 2296]`.
  - **Host experts vs ring (pre-rebase, `TT_TILES=8`):** ring run `1798683607` (16.47 s/token)
    and host run `1798683419` (16.22 s/token) both gave `[1594, 2296]`.
  - **Segmented traced (`NEMOCHONK_TRACED=1`), host experts, 8 tiles:** run `1798683974`:
    capture 5 lengths 314.5 s, prefill 4 tokens 8.20 s, decode 1 token 2.05 s (0.49 tok/s),
    greedy `[1594]`. Per-segment replay (run `1798682598`): 65 segments; `MoeServe`+finish
    ~15.3 ms, `MoeRoute`+mixer 15-30 ms, two-block `Blocks` 26.8 ms, `Head` 257 ms.
  - **Follow-up performance commits:**
    - `packed_weight_matmul_into` now reads a transposed BF16-stored weight through the
      kernel's `GATHER_B_UNPACK_TRANSPOSE` instead of widening the whole weight to F32 on every
      projection; the prefetched-job builder leaves a gather in place when `ahead::split`
      declines it, and NemoChonk's GDP conv taps stay F32.
    - `GATHER_HOST` reads column-major host storage in the plan's by-column L1 order: each
      column of a gather is one contiguous `kt * slot` host read instead of `kt` tiny reads.
    - The embedding table is stored as a BF16 tensor (not F32-in-BF16-storage), so its lookup
      gathers the one row where it lies and casts only that row; previously each token widened
      the whole 1.6 GB table.
    - The wide-residual connection scales (write and retention) are cached once at load and
      `WideResidual::write` no longer computes a read its callers discarded; capture fell from
      23.0 s to 18.6 s (`1798753305`) with identical tokens.
    - **Bind the host expert store to the card's PCIe NUMA node, not interleaved.**
      `silicon_bench_host_gather` at 32 units: 42.32 GB/s (`numactl --membind=2`, card 0's
      node), 41.20 node 3, 38.93 node 1, 32.76 node 0, and 23.12 GB/s with
      `numactl --interleave=0,2,3` (runs `1798755517`, `1798755520`, `1798755515`,
      `1798755513`, `1798755487`). The model's 32-token decode followed: 5.52 s interleaved
      (`1798753305`) vs 4.58 s on node 2 (`1798755543`), identical tokens.
    - Together these cut 32-token decode from 11.70 s to **4.95 s** and capture from 67.0 s to
      **18.6 s** on the final build. A profile after the changes (run `1798738303`, residency
      off) shows **17.51 GB moved per replay** (down from 55.81 GB): weights/inputs read
      8.92 GB, 4.72 GB of trace-made values read back, 3.82 GB written; 34.2 ms at full GDDR
      speed. The trace still has about 3,237 ops; an earlier MoE-window profile (run
      `1798730405`) put the two host-routed products at ~1.08 ms (gate) and ~1.20 ms (down)
      per MoE layer, the down product on 24 of 120 units because its 24 output tile columns
      are the jobs.

## Consequences
- **All-miss cost bounds parity from below.** One token's 280 picks × 3.375 MiB = 945 MiB
  from host at 39.6 GB/s is 25.0 ms/token, at most ~40 tok/s before compute. Parity with
  rapidtt's 132–138 tok/s (7.2–7.6 ms/token) requires keeping a large share of expert bytes
  resident in GDDR and reading only misses from host. `GATHER_HOST`'s per-record base/bound
  allow that split later; the resident table and eviction policy are not decided here.
- **Measured traced host decode is still ~19-20x slower than rapidtt.** The best measured
  decode is 0.143 s/token (6.99 tok/s, one whole-step trace on all tiles, host store on node 2,
  run `1798755543`, 32 decode tokens), against rapidtt's 7.2-7.6 ms/token (132-138 tok/s). The host read floor
  for all 280 picks is 25.0 ms, so ~0.13 s/token is device-side per-op/segment latency and
  repeated small kernel launches, not host weight bandwidth. Eager is 2.05 s/token
  (run `1798738086`), ~275x slower than rapidtt.
- **Per-length traces no longer bind `TracedNemo`.** `TracedNemo` captures once at the state's
  capacity and serves every position through the `pos`/mask inputs (one trace, ~0.94 GiB
  GDDR on the real model). `SegmentedNemo` still captures per length; attention cost now
  follows the full state capacity rather than the current length, so bucketed capacities for
  long contexts remain open work.
- **Every record table must know the new op.** `direction`, `len`, `skippable`,
  `placed_by_index`, barrier `indexed`, residency `Use::of`, profile names and move kinds.
- **Pinned host memory must outlive the trace.** Its base address is baked into captured
  records; repinning at another address requires recapturing.
- **Firmware room:** the profile `dm_b` image is 55,912 bytes of its 58,368-byte slot
  (2,456 bytes of room); the safe image is 50,412 bytes. `dm_nc` is 18,980 safe / 22,408
  profile. Later B-mover code must watch `fw-size`.
- **Host layout follows the plan.** `GATHER_HOST` reads both interleaved host storage (tests) and
  column-major host storage in the plan's by-column L1 order; NemoChonk's host store is
  column-major by tile, so each column is one contiguous host read.
- **The driver requires a translated IOMMU** for `READ_ONLY`; on an identity IOMMU the pin
  is refused (`EOPNOTSUPP`), and the model cannot use read-only host memory.
