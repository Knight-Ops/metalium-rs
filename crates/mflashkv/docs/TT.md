# Same technique on the Tenstorrent board?

The board here is a Tenstorrent Blackhole p150a (`/dev/tenstorrent0`), driven by
the native-Rust stack in `metalium-rs` (`tt-device`, `tt-kmd`, `tt-firmware`,
`burn-tt`). Short answer: **the cache technique applies, the zero-copy data path
does not.** It becomes a host-staged pipeline instead of device-driven NVMe.

## What MFlashKV does on CUDA

The accelerator itself drives the NVMe queue pair (GPUDirect RDMA over
RoCEv2/DOCA): the GPU warp posts NVMe commands and the SSD DMAs straight into GPU
memory. The host only sets the connection up.

## What the Tenstorrent stack offers

| piece | where | what it gives us |
|---|---|---|
| GDDR device memory | `tt-device::dram` (`dram_write` / `dram_read`) | the KV cache's resident set on the card |
| host↔device DMA | `tt-device` transport (`HOST_READ` / `HOST_WRITE` through the PCIe tile) | moving a 4 KiB page between host and GDDR |
| pinned host memory | `tt-kmd::host::PinnedBuffer` | page-aligned, pinned-for-NoC staging pages, exactly the buffer O_DIRECT and NVMe want |
| NVMe | host side (`mflashkv::BlockBackend`, `UringBackend`) | cold KV blocks on disk |
| compute | Tensix kernels via `burn-tt` / `tt-kernels` | the attention that consumes the KV |

There is no path where a Tensix core or the PCIe tile posts an NVMe command:
Blackhole is a PCIe endpoint, not a queue-pair initiator for storage. So the
"accelerator drives the SSD" trick is out.

## What is left, and it is still useful

A two-stage pipeline with double buffering:

```
NVMe --(io_uring + O_DIRECT)--> pinned host page --(PCIe DMA)--> GDDR KV slot
         prefetch for block n+1          copy block n, overlapped with compute
```

1. `BlockCache` (this crate) owns the host resident set and issues
   `prefetch(next_ids)`; with `UringBackend` the reads are already in flight.
2. While the Tensix kernel computes block `n`, the host drains block `n+1`'s
   pages into `PinnedBuffer`s.
3. Before the kernel needs block `n+1`, `dram_write` DMAs the pinned pages into
   its GDDR slot.

This lets the KV working set exceed GDDR, with the NVMe read hidden behind
compute. The cost is the PCIe copy: unlike the CUDA path, every byte crosses the
host twice (SSD -> host -> card).

## What it would take

- A `tt` feature in this crate depending on `metalium-rs` (`tt-device`,
  `tt-kmd`) that wraps `PinnedBuffer` + `dram_write` as a `BlockBackend`
  sink (the cache side is unchanged).
- A GDDR KV ring in the engine (`burn-tt` tensor storage) with slot eviction
  driven by the same LRU.
- Measurements on the card: PCIe DMA bandwidth for 4 KiB pages, NVMe read
  bandwidth, and how much of the NVMe read hides behind a Tensix layer. Small
  pages through PCIe are latency-dominated, so batching (one DMA per many
  pages) matters.

None of it needs new hardware capabilities: device access, pinned memory and
DMA are already in `metalium-rs`. It is engineering plus a benchmark, not a
research risk.
