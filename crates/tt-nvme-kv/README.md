# tt-nvme-kv

NVMe-backed KV staging for the Blackhole card, built for
[NemoChonk](../../docs/plans/nemochonk.md). Blackhole is a PCIe
endpoint and cannot post NVMe commands itself, so the data path is host-staged:

```text
NVMe --(io_uring, O_DIRECT)--> pinned host page --(PCIe DMA)--> GDDR KV slot
```

- `ring::KvRing` — the GDDR side: `slots` contiguous 4 KiB pages on one DRAM
  channel, so a batch of slots is one `DramRange` and stages as one coalesced
  `dram_write`. Slots are stable addresses; the LRU order and dirty bits live here.
- `sink` — where pages land: `CardSink` DMAs through a TLB window
  (`Device::dram_write`/`dram_read`); `MockSink` keeps pages in memory for host
  tests.
- `bridge::Bridge` — the pipeline: an mflashkv `BlockCache` over NVMe (LRU host
  resident set, batch prefetch, write-through), a staging buffer (pinned
  `HostBuffer` on the card, a vector in tests), and the sink. `stage` moves blocks
  NVMe -> host page -> GDDR slot, evicting LRU victims (dirty ones are read back
  and written through to NVMe first); `store` writes a card-produced page
  through to NVMe.
- `mflashkv` (vendored in `crates/mflashkv`) — the 4 KiB block cache over NVMe:
  `BlockCache`, `FileBackend`, `UringBackend`, and the MFlashKV `sys` ABI.

Gates: host tests in the crate (round-trip bit-exact, LRU eviction write-back,
prefetch); the silicon gate and bandwidth benches in
`crates/tt-tests/tests/silicon_nvme_kv.rs`:

```bash
cargo xtask silicon --release --device 0 --filter silicon_nvme_kv   # the gate
cargo xtask bench --release --device 0 --filter silicon_nvme_kv       # the benches
```

NemoChonk is the first user: `nemochonk::kv_page::KvPager` keeps its KV/indexer
history in per-slot mflashkv `BlockCache`s (host-resident pages over NVMe,
batch-prefetched), not in the GDDR ring yet; the ring's stable slots are for a
future on-device traced read ([plan](../../docs/plans/nemochonk.md),
[README](../tt-models/src/nemochonk/README.md)).
