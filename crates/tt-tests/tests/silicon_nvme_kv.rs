//! NVMe-backed KV staging on the card: the gate and the bandwidth benches of
//! [the tt-nvme-kv build](../../../tt-nvme-kv/README.md)'s build list.
//!
//! - `nvme_kv_pages_stage_bit_exact` (the gate, in `SMOKE`): KV blocks written to a
//!   real NVMe file are staged through a pinned host page into the GDDR KV ring
//!   with `dram_write` and read back with `dram_read`, bit for bit — including
//!   evictions when the ring is smaller than the working set.
//! - `nvme_kv_bw` (bench, in `BENCH`): the proposal's three measurements on this
//!   p150a — NVMe 4 KiB read bandwidth, PCIe DMA bandwidth for 4 KiB pages and
//!   for one coalesced span, and a full stage's end-to-end time, plus a run with
//!   the NVMe prefetch of the next window overlapped with the current window's
//!   DMA — each also through the card's own DMA (`DmaSink`: pinned host page ->
//!   B `HOST_READ` -> L1 -> NC `WRITE` on NoC #1 -> GDDR), which the gate's
//!   second pass verifies bit-exact in both directions.
//!
//! `cargo xtask silicon --release --device 0 --filter silicon_nvme_kv` runs the gate;
//! `cargo xtask bench --release --device 0 --filter silicon_nvme_kv` the bench.

#![cfg(feature = "silicon")]

use std::time::Instant;

use mflashkv::sys::Page;
use mflashkv::{BlockCache, UringBackend, BLOCK_BYTES};
use tt_device::tlb::WindowKind;
use tt_device::Transport;
use tt_nvme_kv::{Bridge, CardSink, DmaSink, KvRing, KvSink, PinnedBuf, VecBuf};
use tt_tests::bench::{on_card, report, report_rate, Stats, REPS};
use tt_tests::harness::tile;

/// Where in channel 0 the ring sits: clear of the low GDDR the sessions use
/// (as `silicon_bench_memory` does).
const BASE: u64 = 64 << 20;
/// The ring for the gate: smaller than the working set, so staging evicts.
const GATE_SLOTS: usize = 32;
const GATE_BLOCKS: u64 = 64;
/// Bench sizes.
const BW_BLOCKS: usize = 256;
const STAGE_SLOTS: usize = 64;

fn page_of(b: u64, seed: u32) -> Page {
    let mut p = Page::default();
    let mut x = u64::from(seed) ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for byte in &mut p.0 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *byte = x as u8;
    }
    p
}

fn kv_file(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("tt-nvme-kv-{tag}-{}.kv", std::process::id()))
}

/// The gate: `GATE_BLOCKS` KV pages on NVMe staged into a `GATE_SLOTS`-slot ring
/// and read back, bit for bit.
#[test]
fn nvme_kv_pages_stage_bit_exact() {
    on_card(|d| {
        let w = d.alloc_window(WindowKind::FourGib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let ring = KvRing::new(&dram, 0, GATE_SLOTS, BASE).unwrap();

        let path = kv_file("gate");
        let backend = UringBackend::create_direct(&path, 128).unwrap();
        let mut cache = BlockCache::new(backend, BW_BLOCKS);
        for b in 0..GATE_BLOCKS {
            cache.put(b, page_of(b, 7)).unwrap();
        }
        // Pinned host memory when the driver can pin it; otherwise stage
        // through a plain buffer and let the BAR writes carry the DMA.
        let buf = match d.transport().pin_host(BLOCK_BYTES) {
            Ok(h) => Box::new(PinnedBuf(h)) as Box<dyn tt_nvme_kv::StageBuf>,
            Err(_) => Box::new(VecBuf(vec![0u8; BLOCK_BYTES])),
        };
        let sink = CardSink {
            dev: &mut *d,
            window: &w,
        };
        let mut br = Bridge::new(cache, ring, sink, buf).unwrap();

        // Stage and verify in windows of the ring's capacity: the second window
        // evicts the first, so every read-back is of a resident block.
        let mut got = vec![0u8; BLOCK_BYTES];
        for window in 0..GATE_BLOCKS / GATE_SLOTS as u64 {
            let lo = window * GATE_SLOTS as u64;
            let hi = lo + GATE_SLOTS as u64;
            let blocks: Vec<u64> = (lo..hi).collect();
            let slots = br.stage(&blocks).unwrap();
            assert_eq!(slots.len(), GATE_SLOTS);
            assert!(
                br.ring.free_slots() == 0,
                "the ring should be full after staging"
            );
            for &b in &blocks {
                br.read_slot(b, &mut got).unwrap();
                assert_eq!(got, page_of(b, 7).0, "block {b} read back wrong");
            }
            // Re-staging the window is a hit: same slots.
            let again = br.stage(&blocks).unwrap();
            assert_eq!(again, slots);
        }
        let _ = std::fs::remove_file(&path);

        // The same stage through the card's own DMA: pinned host page -> L1 ->
        // GDDR (upload) and back (download), bit for bit.
        let host = d.transport().host_memory(1 << 20).unwrap();
        let t = tile(d, 3, 4);
        let dsink = DmaSink::new(d, &w, t, host).unwrap();
        let ring = KvRing::new(&dram, 0, GATE_SLOTS, BASE).unwrap();
        let path = kv_file("gate-dma");
        let backend = UringBackend::create_direct(&path, 128).unwrap();
        let mut cache = BlockCache::new(backend, BW_BLOCKS);
        for b in 0..GATE_BLOCKS {
            cache.put(b, page_of(b, 7)).unwrap();
        }
        let buf = Box::new(VecBuf(vec![0u8; BLOCK_BYTES])) as Box<dyn tt_nvme_kv::StageBuf>;
        let mut br = Bridge::new(cache, ring, dsink, buf).unwrap();
        let mut got = vec![0u8; BLOCK_BYTES];
        for window in 0..GATE_BLOCKS / GATE_SLOTS as u64 {
            let lo = window * GATE_SLOTS as u64;
            let hi = lo + GATE_SLOTS as u64;
            let blocks: Vec<u64> = (lo..hi).collect();
            let slots = br.stage(&blocks).unwrap();
            assert_eq!(slots.len(), GATE_SLOTS);
            for &b in &blocks {
                br.read_slot(b, &mut got).unwrap();
                assert_eq!(got, page_of(b, 7).0, "dma: block {b} read back wrong");
            }
            let again = br.stage(&blocks).unwrap();
            assert_eq!(again, slots);
        }
        let _ = std::fs::remove_file(&path);
    });
}

/// The bandwidth benches of the proposal's measurement item.
#[test]
#[ignore = "benchmark"]
fn nvme_kv_bw() {
    // NVMe 4 KiB reads need no card: measure them host-side.
    let path = kv_file("bw");
    {
        // Capacity = one window: every timed prefetch is a full set of misses.
        let backend = UringBackend::create_direct(&path, 128).unwrap();
        let mut cache = BlockCache::new(backend, BW_BLOCKS);
        let a: Vec<u64> = (0..BW_BLOCKS as u64).collect();
        let b: Vec<u64> = (BW_BLOCKS as u64..(BW_BLOCKS * 2) as u64).collect();
        for &x in a.iter().chain(b.iter()) {
            cache.put(x, page_of(x, 3)).unwrap();
        }
        cache.prefetch(&b).unwrap(); // resident: b; a evicted
        let mut samples = Vec::with_capacity(REPS);
        for _ in 0..REPS {
            let t = Instant::now();
            cache.prefetch(&a).unwrap(); // BW_BLOCKS real 4 KiB reads
            samples.push(t.elapsed());
            cache.prefetch(&b).unwrap(); // evict a again, untimed
        }
        let us = Stats::of_durations(samples);
        report_rate(
            "nvme_kv_bw::prefetch_4k_pages",
            "host",
            (BW_BLOCKS * BLOCK_BYTES) as f64,
            us,
            None,
        );
    }
    let _ = std::fs::remove_file(&path);

    on_card(|d| {
        let w = d.alloc_window(WindowKind::FourGib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let ring = KvRing::new(&dram, 0, STAGE_SLOTS, BASE).unwrap();

        // (b) PCIe DMA bandwidth: one 4 KiB page per dram_write, REPS samples.
        let mut page = vec![0u8; BLOCK_BYTES];
        page[..8].copy_from_slice(b"nvme-kv!");
        let mut samples = Vec::with_capacity(REPS);
        for r in 0..REPS {
            let range = ring.slot_range(r % STAGE_SLOTS).unwrap();
            let t = Instant::now();
            d.dram_write(&w, range, &page).unwrap();
            samples.push(t.elapsed());
        }
        let us = Stats::of_durations(samples);
        report_rate(
            "nvme_kv_bw::dram_write_one_4k_page",
            "host",
            BLOCK_BYTES as f64,
            us,
            None,
        );

        // (c) one coalesced span: 64 pages in a single dram_write.
        let mut span = vec![0u8; STAGE_SLOTS * BLOCK_BYTES];
        for (i, b) in span.iter_mut().enumerate() {
            *b = i as u8;
        }
        let mut samples = Vec::with_capacity(REPS);
        for _ in 0..REPS {
            let range = ring.span_range(0, STAGE_SLOTS).unwrap();
            let t = Instant::now();
            d.dram_write(&w, range, &span).unwrap();
            samples.push(t.elapsed());
        }
        let us = Stats::of_durations(samples);
        report_rate(
            "nvme_kv_bw::dram_write_64_page_span",
            "host",
            (STAGE_SLOTS * BLOCK_BYTES) as f64,
            us,
            None,
        );

        // (c2) the card's own DMA (mover HOST_READ/WRITE through a pinned host
        // page): one 4 KiB page, then one coalesced 64-page span.
        {
            let host = d.transport().host_memory(1 << 20).unwrap();
            let t = tile(d, 3, 4);
            let mut dsink = DmaSink::new(d, &w, t, host).unwrap();
            let mut page = vec![0u8; BLOCK_BYTES];
            page[..8].copy_from_slice(b"nvme-kv!");
            let mut samples = Vec::with_capacity(REPS);
            for r in 0..REPS {
                let range = ring.slot_range(r % STAGE_SLOTS).unwrap();
                let t = Instant::now();
                dsink.write_pages(range, &page).unwrap();
                samples.push(t.elapsed());
            }
            let us = Stats::of_durations(samples);
            report_rate(
                "nvme_kv_bw::dma_one_4k_page",
                "host",
                BLOCK_BYTES as f64,
                us,
                None,
            );
        }

        {
            let host = d
                .transport()
                .host_memory(STAGE_SLOTS * BLOCK_BYTES)
                .unwrap();
            let t = tile(d, 3, 4);
            let mut dsink = DmaSink::new(d, &w, t, host).unwrap();
            let mut span = vec![0u8; STAGE_SLOTS * BLOCK_BYTES];
            for (i, b) in span.iter_mut().enumerate() {
                *b = i as u8;
            }
            let mut samples = Vec::with_capacity(REPS);
            for _ in 0..REPS {
                let range = ring.span_range(0, STAGE_SLOTS).unwrap();
                let t = Instant::now();
                dsink.write_pages(range, &span).unwrap();
                samples.push(t.elapsed());
            }
            let us = Stats::of_durations(samples);
            report_rate(
                "nvme_kv_bw::dma_64_page_span",
                "host",
                (STAGE_SLOTS * BLOCK_BYTES) as f64,
                us,
                None,
            );
        }

        // (d) end to end: stage STAGE_SLOTS blocks NVMe -> pinned -> GDDR.
        let path = kv_file("bw-stage");
        let backend = UringBackend::create_direct(&path, 128).unwrap();
        let mut cache = BlockCache::new(backend, STAGE_SLOTS * 2);
        for b in 0..STAGE_SLOTS as u64 {
            cache.put(b, page_of(b, 11)).unwrap();
        }
        for b in STAGE_SLOTS as u64..(STAGE_SLOTS * 2) as u64 {
            cache.put(b, page_of(b, 11)).unwrap(); // evict the first half
        }
        // Pinned host memory when the driver can pin it; otherwise stage
        // through a plain buffer and let the BAR writes carry the DMA.
        let buf = match d.transport().pin_host(BLOCK_BYTES) {
            Ok(h) => Box::new(PinnedBuf(h)) as Box<dyn tt_nvme_kv::StageBuf>,
            Err(_) => Box::new(VecBuf(vec![0u8; BLOCK_BYTES])),
        };
        let ids: Vec<u64> = (0..STAGE_SLOTS as u64).collect();
        let mut br = {
            let sink = CardSink {
                dev: &mut *d,
                window: &w,
            };
            Bridge::new(cache, ring, sink, buf).unwrap()
        };
        let mut samples = Vec::with_capacity(REPS);
        for _ in 0..REPS {
            let t = Instant::now();
            br.stage(&ids).unwrap();
            samples.push(t.elapsed());
            // Drop residency so the next rep re-stages: evict everything and
            // return the slots to the free list.
            while let Some((_, slot, _)) = br.ring.evict_lru() {
                br.ring.release_slot(slot);
            }
        }
        let us = Stats::of_durations(samples);
        report("nvme_kv_bw::stage_64_pages_end_to_end", "us", "host", us);
        let _ = std::fs::remove_file(&path);

        // (d2) the same end-to-end stage, but the GDDR write is the card's own
        // DMA from the pinned page instead of a BAR write.
        let path = kv_file("bw-stage-dma");
        let backend = UringBackend::create_direct(&path, 128).unwrap();
        let mut cache = BlockCache::new(backend, STAGE_SLOTS * 2);
        for b in 0..(STAGE_SLOTS * 2) as u64 {
            cache.put(b, page_of(b, 11)).unwrap();
        }
        cache
            .prefetch(&(STAGE_SLOTS as u64..(STAGE_SLOTS * 2) as u64).collect::<Vec<_>>())
            .unwrap();
        let ring = KvRing::new(&dram, 0, STAGE_SLOTS, BASE).unwrap();
        let host = d.transport().host_memory(1 << 20).unwrap();
        let t = tile(d, 3, 4);
        let dsink = DmaSink::new(d, &w, t, host).unwrap();
        let buf = Box::new(VecBuf(vec![0u8; BLOCK_BYTES])) as Box<dyn tt_nvme_kv::StageBuf>;
        let ids: Vec<u64> = (0..STAGE_SLOTS as u64).collect();
        let mut br = Bridge::new(cache, ring, dsink, buf).unwrap();
        let mut samples = Vec::with_capacity(REPS);
        for _ in 0..REPS {
            let t = Instant::now();
            br.stage(&ids).unwrap();
            samples.push(t.elapsed());
            while let Some((_, slot, _)) = br.ring.evict_lru() {
                br.ring.release_slot(slot);
            }
        }
        let us = Stats::of_durations(samples);
        report(
            "nvme_kv_bw::stage_64_pages_end_to_end_dma",
            "us",
            "host",
            us,
        );
        let _ = std::fs::remove_file(&path);
    });
}
