# mflashkv (Rust)

Rust side of [MFlashKV](https://github.com/MiniMax-AI/MFlashKV), the NVMe-direct
KV-cache I/O engine from MiniMax-AI.

MFlashKV lets accelerator kernels read and write 4 KiB blocks on an NVMe SSD.
The SSD host runs a kernel module that takes over the NVMe controller and
exports its queues; an initiator drives one queue pair per link:

- **NVIDIA CUDA** (Hopper+) over RoCEv2 with DOCA GPUNetIO,
- **Ascend 950 AIV** over UDMA.

The application builds an `IoBatch` of `IoRequest { block_id, address, lkey }`,
calls `submit_batches`, does independent work while the first wave runs, calls
`finish_batches`, then reads one `IoStatus` per request.

## What this crate covers

The part that is portable and testable without that hardware:

| module | contents |
|---|---|
| `sys` | ABI mirror of `mflashkv/batch.hpp` with compile-time size/alignment assertions (24-byte `IoRequest`, 64-byte aligned `IoStatus`) and 4 KiB-aligned `Page`s |
| `backend` | the `BlockBackend` seam a real link implements, plus a positioned-I/O `FileBackend` (buffered or `O_DIRECT`) |
| `cache` | an LRU `BlockCache` that pages KV blocks between a bounded resident set and the backend, with batch prefetch |
| `uring` (feature `uring`) | `UringBackend`: `io_uring` reads/writes, the pure-Rust mapping of MFlashKV's submit/finish model |

```
cargo test --features uring
```

The crate is pure Rust: the only dependencies are `libc` (the `O_DIRECT`
constant) and optionally `io-uring`. There is no C or C++ shim.

For the Tenstorrent board in this lab, see [`docs/TT.md`](docs/TT.md): the cache
technique applies, but the data path is host-staged (NVMe -> pinned host page ->
PCIe DMA -> GDDR) because Blackhole cannot drive an NVMe queue pair itself.

## What is not here yet

The `cuda` and `ascend` features are reserved. Binding the C++ API needs:

1. an `extern "C"` shim around the namespaced C++ entry points
   (`mflashkv::cuda::submit_batches`, `finish_batches`, `create_context`,
   `prepare_link`, `activate_link`, `register_buffer`, `close_context`), since
   the library exports no C API;
2. the DOCA GPUNetIO / libibverbs stack and a Hopper+ GPU, or CANN + ACLSHMEM
   and an Ascend 950;
3. ops-side setup on the SSD host: unmount the controller, unbind the native
   NVMe driver, load `mflashkv_target.ko`, prepare an endpoint, and exchange it
   with the initiator. That is a root-level, exclusive-ownership operation and
   belongs in deployment tooling, not in this crate.

Because of that, the hardware backends are untested here by construction; the
portable core above is what this crate verifies today.

## Integration shape

An inference engine keeps its hot KV pages in `BlockCache` and calls
`prefetch` with the block ids of the next attention window while the current
one is still computing. On a machine with an MFlashKV link, the only change is
the `BlockBackend` implementation: the cache, the block layout and the
descriptor types stay the same.

## License

MIT, matching MFlashKV.
