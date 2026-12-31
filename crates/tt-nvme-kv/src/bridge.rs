//! The staging bridge: the host pipeline that moves KV blocks between NVMe and
//! the card's KV ring,
//!
//! ```text
//! NVMe --(BlockCache prefetch, one batch)--> host page --(staging buffer)--> GDDR slot
//! ```
//!
//! [`Bridge::stage`] is the decode-side miss path: missing blocks are prefetched
//! from NVMe in one batch, then each is copied through the staging buffer into
//! its ring slot with one sink write per page (a contiguous run of slots can be
//! written with [`crate::sink::KvSink::write_pages`] as one range). [`Bridge::store`]
//! is the write path: a page the card produced is written through to NVMe, so
//! eviction never loses data and the ring entry becomes clean.
//!
//! The host cache's capacity should be at least the ring's slot count: the ring
//! is the device resident set, the cache the host resident set on top.

use mflashkv::sys::Page;
use mflashkv::{BlockBackend, BlockCache, BLOCK_BYTES};

use crate::ring::{KvRing, RingError};
use crate::sink::{KvSink, SinkError};

/// Why a bridge operation failed.
#[derive(Debug)]
pub enum BridgeError {
    /// The NVMe backend or the staging buffer failed.
    Io(std::io::Error),
    /// The ring could not place a block.
    Ring(RingError),
    /// The sink refused the page.
    Sink(SinkError),
    /// The ring is full and nothing is evictable.
    RingFull,
}

impl std::fmt::Display for BridgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BridgeError::Io(e) => write!(f, "{e}"),
            BridgeError::Ring(e) => write!(f, "{e}"),
            BridgeError::Sink(e) => write!(f, "{e}"),
            BridgeError::RingFull => write!(f, "the KV ring is full"),
        }
    }
}

impl std::error::Error for BridgeError {}

impl From<std::io::Error> for BridgeError {
    fn from(e: std::io::Error) -> Self {
        BridgeError::Io(e)
    }
}
impl From<RingError> for BridgeError {
    fn from(e: RingError) -> Self {
        BridgeError::Ring(e)
    }
}
impl From<SinkError> for BridgeError {
    fn from(e: SinkError) -> Self {
        BridgeError::Sink(e)
    }
}

/// The staging buffer pages are copied through on their way to the sink. On the
/// card it is a pinned [`tt_kmd::host::HostBuffer`] (what `O_DIRECT` and the NoC
/// want); in host tests a plain vector.
pub trait StageBuf {
    /// At least `BLOCK_BYTES` bytes.
    fn bytes(&mut self) -> &mut [u8];
}

/// A pinned host page as the staging buffer.
pub struct PinnedBuf(pub tt_kmd::host::HostBuffer);

impl StageBuf for PinnedBuf {
    fn bytes(&mut self) -> &mut [u8] {
        self.0.as_mut_slice()
    }
}

impl StageBuf for Box<dyn StageBuf> {
    fn bytes(&mut self) -> &mut [u8] {
        (**self).bytes()
    }
}

/// A heap buffer as the staging buffer (host tests).
pub struct VecBuf(pub Vec<u8>);

impl StageBuf for VecBuf {
    fn bytes(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

/// The pipeline: NVMe cache + GDDR ring + staging buffer + sink. The staging
/// buffer is boxed so the caller picks pinned host memory on a host that can
/// pin it, or a plain allocation where it cannot (a host with no reserved
/// hugepage large enough for the buffer, so `Kmd::pin_host` is refused and
/// BAR writes carry the DMA).
pub struct Bridge<B: BlockBackend, S: KvSink> {
    pub cache: BlockCache<B>,
    pub ring: KvRing,
    pub sink: S,
    buf: Box<dyn StageBuf>,
}

impl<B: BlockBackend, S: KvSink> Bridge<B, S> {
    /// `buf` must hold at least one 4 KiB page.
    pub fn new(
        cache: BlockCache<B>,
        ring: KvRing,
        sink: S,
        buf: impl StageBuf + 'static,
    ) -> Result<Self, BridgeError> {
        let mut b = Bridge {
            cache,
            ring,
            sink,
            buf: Box::new(buf),
        };
        if b.buf.bytes().len() < BLOCK_BYTES {
            return Err(BridgeError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the staging buffer holds less than one 4 KiB page",
            )));
        }
        Ok(b)
    }

    /// Prefetch `blocks` from NVMe into the host cache in one batch — the
    /// overlap half of the pipeline: call this for the next attention window
    /// while the current one stages.
    pub fn prefetch(&mut self, blocks: &[u64]) -> Result<usize, BridgeError> {
        Ok(self.cache.prefetch(blocks)?)
    }

    /// Stage `blocks` into ring slots, returning each block's slot. Resident
    /// blocks are just touched; missing ones are claimed a slot (free first,
    /// then LRU eviction with write-back of dirty victims), prefetched from
    /// NVMe in one batch, and copied through the staging buffer to the sink.
    pub fn stage(&mut self, blocks: &[u64]) -> Result<Vec<usize>, BridgeError> {
        let Bridge {
            cache,
            ring,
            sink,
            buf,
        } = self;
        let mut out = vec![usize::MAX; blocks.len()];
        let mut missing: Vec<(usize, u64)> = Vec::new();
        for (i, &b) in blocks.iter().enumerate() {
            if let Some(s) = ring.resident(b) {
                ring.touch(b);
                out[i] = s;
            } else {
                missing.push((i, b));
            }
        }
        if missing.is_empty() {
            return Ok(out);
        }
        let ids: Vec<u64> = missing.iter().map(|&(_, b)| b).collect();
        cache.prefetch(&ids)?; // one NVMe batch for every missing block

        // Claim slots: free ones first, then LRU evictions (dirty victims are
        // read back and written through to NVMe before their slot is reused).
        let mut claimed: Vec<(usize, u64, usize)> = Vec::with_capacity(missing.len());
        for &(i, b) in &missing {
            let slot = match ring.free_slot() {
                Some(s) => s,
                None => {
                    let (victim, slot, was_dirty) =
                        ring.evict_lru().ok_or(BridgeError::RingFull)?;
                    if was_dirty {
                        let range = ring.slot_range(slot)?;
                        let b = buf.bytes();
                        sink.read_pages(range, &mut b[..BLOCK_BYTES])?;
                        cache.put(victim, Page(b[..BLOCK_BYTES].try_into().unwrap()))?;
                    }
                    slot
                }
            };
            ring.assign(b, slot)?;
            claimed.push((i, b, slot));
        }

        // Stage the pages: host page -> staging buffer -> GDDR slot.
        for &(i, b, slot) in &claimed {
            let page = cache.get(b)?;
            let dst = buf.bytes();
            dst[..BLOCK_BYTES].copy_from_slice(&page.0);
            let range = ring.slot_range(slot)?;
            sink.write_pages(range, &dst[..BLOCK_BYTES])?;
            ring.mark_clean(b);
            out[i] = slot;
        }
        Ok(out)
    }

    /// Write a card-produced `page` of `block` through to NVMe; a resident ring
    /// entry becomes clean because ring and disk now agree.
    pub fn store(&mut self, block: u64, page: Page) -> Result<(), BridgeError> {
        self.cache.put(block, page)?;
        self.ring.mark_clean(block);
        Ok(())
    }

    /// Read a resident block's slot back through the sink (tests, and the
    /// write-back path's counterpart).
    pub fn read_slot(&mut self, block: u64, out: &mut [u8]) -> Result<(), BridgeError> {
        let slot = self
            .ring
            .resident(block)
            .ok_or(BridgeError::Ring(RingError::NoSlot(usize::MAX)))?;
        let range = self.ring.slot_range(slot)?;
        Ok(self.sink.read_pages(range, out)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sink::MockSink;
    use mflashkv::FileBackend;
    use tt_isa::dram::Dram;

    fn page_of(b: u64) -> Page {
        let mut p = Page::default();
        for (i, byte) in p.0.iter_mut().enumerate() {
            *byte = (b as u8) ^ (i as u8);
        }
        p
    }

    struct Fixture {
        path: std::path::PathBuf,
    }

    fn fixture(name: &str) -> Fixture {
        let path =
            std::env::temp_dir().join(format!("tt-nvme-kv-{name}-{}.kv", std::process::id()));
        let _ = std::fs::remove_file(&path);
        Fixture { path }
    }

    fn bridge(
        path: &std::path::Path,
        cache_slots: usize,
        ring_slots: usize,
    ) -> Bridge<FileBackend, MockSink> {
        let backend = FileBackend::create(path).unwrap();
        let cache = BlockCache::new(backend, cache_slots);
        let ring = KvRing::new(&Dram::FULL, 0, ring_slots, 64 << 20).unwrap();
        Bridge::new(
            cache,
            ring,
            MockSink::default(),
            VecBuf(vec![0u8; BLOCK_BYTES]),
        )
        .unwrap()
    }

    #[test]
    fn staging_round_trips_blocks_bit_exact() {
        let f = fixture("roundtrip");
        let mut br = bridge(&f.path, 8, 4);
        for b in 0..6u64 {
            br.cache.put(b, page_of(b)).unwrap();
        }
        let slots = br.stage(&[0, 1, 2, 3]).unwrap();
        assert_eq!(slots.len(), 4);
        for (b, _) in [0u64, 1, 2, 3].iter().zip(&slots) {
            let mut got = vec![0u8; BLOCK_BYTES];
            br.read_slot(*b, &mut got).unwrap();
            assert_eq!(got, page_of(*b).0, "block {b} staged wrong");
        }
        // Resident blocks keep their slots on a second stage, in request order.
        let again = br.stage(&[3, 2, 1, 0]).unwrap();
        assert_eq!(again, vec![slots[3], slots[2], slots[1], slots[0]]);
        let _ = std::fs::remove_file(&f.path);
    }

    #[test]
    fn eviction_writes_dirty_victims_back_to_nvme() {
        let f = fixture("evict");
        let mut br = bridge(&f.path, 8, 2);
        for b in 0..4u64 {
            br.cache.put(b, page_of(b)).unwrap();
        }
        br.stage(&[0, 1]).unwrap();
        // The card rewrites block 0 in its slot: mark dirty, then make it the
        // victim by touching 1 and staging two more blocks.
        let card_page = {
            let mut p = Page::default();
            p.0[..8].copy_from_slice(&[0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4]);
            p
        };
        let slot0 = br.ring.resident(0).unwrap();
        br.sink
            .write_pages(br.ring.slot_range(slot0).unwrap(), &card_page.0)
            .unwrap();
        br.ring.mark_dirty(0);
        br.stage(&[1]).unwrap(); // touch 1, so 0 is LRU
        br.stage(&[2, 3]).unwrap(); // forces eviction of 0, write-back, then of 1
                                    // Block 0's card page must now be on NVMe at offset 0 (FileBackend::create
                                    // truncates, so read the file directly).
        let mut head = [0u8; 8];
        use std::os::unix::fs::FileExt;
        std::fs::File::open(&f.path)
            .unwrap()
            .read_exact_at(&mut head, 0)
            .unwrap();
        assert_eq!(&head, &[0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4]);
        let _ = std::fs::remove_file(&f.path);
    }

    #[test]
    fn prefetch_then_stage_matches_direct_stage() {
        let f = fixture("prefetch");
        let mut br = bridge(&f.path, 8, 4);
        for b in 0..4u64 {
            br.cache.put(b, page_of(b)).unwrap();
        }
        br.prefetch(&[2, 3]).unwrap();
        let slots = br.stage(&[0, 1, 2, 3]).unwrap();
        for (b, &s) in [0u64, 1, 2, 3].iter().zip(&slots) {
            let mut got = vec![0u8; BLOCK_BYTES];
            br.sink
                .read_pages(br.ring.slot_range(s).unwrap(), &mut got)
                .unwrap();
            assert_eq!(got, page_of(*b).0);
        }
        let _ = std::fs::remove_file(&f.path);
    }
}
