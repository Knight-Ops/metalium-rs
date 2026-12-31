//! A bounded resident set of KV pages over a [`BlockBackend`], with LRU
//! eviction and batch prefetch. This is the layer an inference engine would
//! hold KV blocks in while MFlashKV pages the rest to/from NVMe.

use crate::backend::{BlockBackend, BlockReq};
use crate::sys::{Operation, Page};
use std::collections::HashMap;

struct Entry {
    page: Page,
    last_used: u64,
}

/// LRU cache of 4 KiB KV blocks. Pages are copies of the backend's blocks:
/// [`BlockCache::put`] writes through, so eviction never loses data.
pub struct BlockCache<B: BlockBackend> {
    backend: B,
    capacity: usize,
    resident: HashMap<u64, Entry>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl<B: BlockBackend> BlockCache<B> {
    pub fn new(backend: B, capacity: usize) -> Self {
        assert!(capacity > 0, "capacity must be positive");
        Self {
            backend,
            capacity,
            resident: HashMap::new(),
            clock: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// The same cache over a mapped backend, resident pages kept: for rewrapping a
    /// concrete backend as `Box<dyn BlockBackend>` without losing the resident set.
    pub fn map_backend<B2: BlockBackend>(self, f: impl FnOnce(B) -> B2) -> BlockCache<B2> {
        BlockCache {
            backend: f(self.backend),
            capacity: self.capacity,
            resident: self.resident,
            clock: self.clock,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }

    pub fn len(&self) -> usize {
        self.resident.len()
    }

    pub fn is_empty(&self) -> bool {
        self.resident.is_empty()
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Evict least-recently-used entries until at most `capacity` remain,
    /// returning the evicted ids. A just-inserted entry has the largest
    /// `last_used`, so with `capacity >= 1` (asserted in `new`) it always
    /// survives its own insertion — `get`'s "just fetched" relies on this.
    fn evict_if_needed(&mut self) -> Vec<u64> {
        let mut evicted = Vec::new();
        while self.resident.len() > self.capacity {
            let victim = self
                .resident
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&id, _)| id)
                .expect("non-empty");
            self.resident.remove(&victim);
            evicted.push(victim);
        }
        evicted
    }

    fn insert(&mut self, block: u64, page: Page) {
        let now = self.tick();
        self.resident.insert(
            block,
            Entry {
                page,
                last_used: now,
            },
        );
        self.evictions += self.evict_if_needed().len() as u64;
    }

    /// Fetch `blocks` that are not resident in one backend batch.
    pub fn prefetch(&mut self, blocks: &[u64]) -> std::io::Result<usize> {
        let mut missing: Vec<u64> = blocks
            .iter()
            .copied()
            .filter(|b| !self.resident.contains_key(b))
            .collect();
        missing.sort_unstable();
        missing.dedup();
        if missing.is_empty() {
            return Ok(0);
        }
        let mut pages: Vec<Page> = vec![Page::default(); missing.len()];
        let mut reqs: Vec<BlockReq<'_>> = missing
            .iter()
            .zip(pages.iter_mut())
            .map(|(&id, p)| BlockReq::new(id, p))
            .collect();
        let st = self.backend.submit(Operation::Read, &mut reqs);
        for (i, s) in st.iter().enumerate() {
            if !s.is_success() {
                return Err(std::io::Error::other(format!(
                    "block {} read failed: {s:?}",
                    missing[i]
                )));
            }
        }
        for (id, page) in missing.into_iter().zip(pages) {
            self.insert(id, page);
        }
        Ok(st.len())
    }

    /// The page for `block`, read from the backend on a miss.
    pub fn get(&mut self, block: u64) -> std::io::Result<&Page> {
        if self.resident.contains_key(&block) {
            self.hits += 1;
            let now = self.tick();
            self.resident.get_mut(&block).unwrap().last_used = now;
        } else {
            self.misses += 1;
            self.prefetch(&[block])?;
        }
        Ok(&self.resident.get(&block).expect("just fetched").page)
    }

    /// Write a page through to the backend and keep it resident.
    pub fn put(&mut self, block: u64, page: Page) -> std::io::Result<()> {
        let mut page = page;
        let mut req = [BlockReq::new(block, &mut page)];
        let st = self.backend.submit(Operation::Write, &mut req);
        if !st[0].is_success() {
            return Err(std::io::Error::other(format!(
                "block {block} write failed: {:?}",
                st[0]
            )));
        }
        self.insert(block, page);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FileBackend;

    fn page_of(block: u64) -> Page {
        let mut p = Page::default();
        for (i, c) in p.0.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = block as f32 + i as f32 * 0.5;
            c.copy_from_slice(&v.to_le_bytes());
        }
        p
    }

    #[test]
    fn cache_pages_through_the_backend() {
        let path = std::env::temp_dir().join(format!("mflashkv-test-{}.bin", std::process::id()));
        let be = FileBackend::create(&path).unwrap();
        let mut cache = BlockCache::new(be, 4);
        for b in 0..10u64 {
            cache.put(b, page_of(b)).unwrap();
        }
        // Only the 4 most recent stay resident...
        assert_eq!(cache.len(), 4);
        // ...and every block reads back correctly (hits and misses).
        for b in [0u64, 9, 4, 1, 7, 3] {
            assert_eq!(*cache.get(b).unwrap(), page_of(b), "block {b}");
        }
        assert!(cache.hits > 0 && cache.misses > 0);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn prefetch_more_than_capacity_never_panics_and_evicts() {
        let path = std::env::temp_dir().join(format!("mflashkv-cap1-{}.bin", std::process::id()));
        let be = FileBackend::create(&path).unwrap();
        let mut cache = BlockCache::new(be, 1);
        for b in 0..4u64 {
            cache.put(b, page_of(b)).unwrap();
        }
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.evictions, 3);
        // Asking for more blocks than fit reads them all but keeps only one;
        // each get() then misses again and re-reads — never a "just fetched" panic.
        // 3 is still resident, so only 0, 1, 2 are fetched.
        let fetched = cache.prefetch(&[0, 1, 2, 3]).unwrap();
        assert_eq!(fetched, 3);
        assert_eq!(cache.len(), 1);
        assert_eq!(*cache.get(0).unwrap(), page_of(0));
        assert_eq!(*cache.get(1).unwrap(), page_of(1));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn prefetch_reads_missing_blocks_once() {
        let path = std::env::temp_dir().join(format!("mflashkv-pf-{}.bin", std::process::id()));
        let be = FileBackend::create(&path).unwrap();
        let mut cache = BlockCache::new(be, 8);
        for b in 0..8u64 {
            cache.put(b, page_of(b)).unwrap();
        }
        // Everything resident: nothing to fetch.
        assert_eq!(cache.prefetch(&[0, 1, 2]).unwrap(), 0);
        // Evict 0..4 by touching 4..8, then prefetch them back in one batch.
        for b in 4..8u64 {
            cache.get(b).unwrap();
        }
        cache.put(8, page_of(8)).unwrap();
        cache.put(9, page_of(9)).unwrap();
        let fetched = cache.prefetch(&[0, 1, 2, 3]).unwrap();
        assert!(fetched > 0);
        assert_eq!(*cache.get(2).unwrap(), page_of(2));
        std::fs::remove_file(path).ok();
    }
}
