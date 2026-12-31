//! NVMe-backed KV staging for the Blackhole card, built per
//! [this build](../../README.md). Blackhole is a
//! PCIe endpoint and cannot post NVMe commands itself, so the data path is
//! host-staged:
//!
//! ```text
//! NVMe --(io_uring, O_DIRECT)--> pinned host page --(PCIe DMA)--> GDDR KV slot
//! ```
//!
//! - [`ring::KvRing`]: the GDDR side — one contiguous placement of `slots` 4 KiB
//!   slots, so a batch of staged blocks is one coalesced `dram_write` range, with
//!   stable slot addresses and an LRU order shared with the host cache.
//! - [`sink`]: where pages land — [`sink::CardSink`] DMAs through a TLB window
//!   into a slot; [`sink::MockSink`] keeps them in memory for host tests.
//! - [`bridge::Bridge`]: the host pipeline — an mflashkv [`BlockCache`] over
//!   NVMe (LRU resident set, batch prefetch, write-through), a pinned staging
//!   buffer, and the sink. `stage` moves blocks NVMe -> host page -> GDDR slot;
//!   `store` writes a card-produced page through to NVMe.
//!
//! NemoChonk is the first user ([plan](../../../docs/plans/nemochonk.md)): its
//! KV cache is the ring's first resident set.

pub mod bridge;
pub mod ring;
pub mod sink;

pub use bridge::{Bridge, BridgeError, PinnedBuf, StageBuf, VecBuf};
pub use ring::{KvRing, RingError};
pub use sink::{CardSink, DmaSink, KvSink, MockSink, SinkError};
