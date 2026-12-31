//! Card-side gathers from read-only host memory (`record::GATHER_HOST`):
//! sustained read bandwidth and per-gather latency at expert-block chunk size
//! (24 K rows x 32 columns of BFP4 tiles = 442,368 bytes, the `gate` shape;
//! and 32 K rows x 24 columns, the `down` shape), for 1 to 32 units.
//!
//! Each unit pins its own slice via `Transport::host_memory_read_only` (the
//! host IOMMU's read-only mapping, no reserved hugepage or iATU window), writes
//! an index 0 into its L1, and runs a `LOOP` of `GATHER_HOST` records: one
//! record expands on the tile into `kt` `HOST_READ`s of `cols * slot` bytes
//! each, read from host memory into the tile's L1.
//!
//! `cargo xtask bench --include-ignored --filter silicon_bench_host_gather`

#![cfg(feature = "silicon")]

use std::time::Instant;

use tt_device::tlb::WindowKind;
use tt_device::Transport;
use tt_isa::dm::{record, TILE_SLOT};
use tt_isa::noc::Noc0;
use tt_kernels::dm::DataMover;
use tt_tests::backend::tensix_grid;
use tt_tests::bench::{on_card, report_rate, Stats, REPS};
use tt_tests::harness::tile;

const L1_AT: u64 = 0x2_0000;
const SLOT: u64 = tt_isa::format::TileFormat::BFP4.slot_bytes();
const BLOCK: u32 = 32;
/// One `GATHER_HOST` reads this many tiles: 442,368 bytes (the `gate` chunk is 24 x 32
/// tiles, the `down` chunk 32 x 24 tiles).
const CHUNK_BYTES: u64 = 768 * SLOT;
/// Repetitions of the gather inside one `LOOP` list: 30 MiB a tile.
const LOOP_REPS: u32 = 64;
/// Host bytes pinned: up to 32 units, each a 2 MiB slice.
const SLICE: u64 = 2 << 20;

fn pattern(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as u8
        })
        .collect()
}

/// One `GATHER_HOST` record, in `mode`, reading `CHUNK_BYTES` from `host_base` with index 0.
fn gather_list(mode: u32, host_base: u64) -> Vec<[u32; 8]> {
    let (kt, cols, b_ct) = match mode {
        record::GATHER_INDEXED_COLUMNS => (24u32, 32u32, 32u32),
        _ => (32u32, 24u32, 24u32),
    };
    let a = [1u32, 0, 0, 1, 0, 0, 0, 0];
    let a_base = [0x1000u32, 0, 0, 0, 0, 0, 0, 0];
    let b = [1u32, 0, 0, b_ct, 0, 0, 0, 0];
    let b_base = [0u32; 8];
    let word = record::GatherWord::new(kt)
        .with(record::GatherFlags::A_RESIDENT)
        .with_b_format(tt_isa::tile::L1Format::Bfp4)
        .expect("BFP4 is a gather format");
    let idx_at = tt_isa::l1::DATA.end - TILE_SLOT;
    let mut body = vec![[
        record::GATHER_HOST,
        word.bits(),
        L1_AT as u32,
        L1_AT as u32,
        0,
        1,
        0,
        cols,
    ]];
    body.extend([a, a_base, b, b_base]);
    body.push([idx_at as u32, 0, BLOCK, 1, mode, 0, 0, 0]);
    body.push([
        host_base as u32,
        (host_base >> 32) as u32,
        CHUNK_BYTES as u32,
        0,
        0,
        0,
        0,
        0,
    ]);
    body
}

/// A list of one `LOOP` of `REPS` `GATHER_HOST` records.
fn loop_list(mode: u32, host_base: u64) -> Vec<[u32; 8]> {
    let body = gather_list(mode, host_base);
    let mut list = vec![tt_isa::dm::words::Loop {
        reps: LOOP_REPS,
        body: body.len() as u32,
        deltas: 0,
        gen_step: 0,
    }
    .encode()];
    list.extend(body);
    list
}

#[test]
#[ignore = "benchmark"]
fn gather_host_bandwidth() {
    on_card(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let grid = tensix_grid(d);
        let coords: Vec<_> = grid.tiles::<Noc0>().take(32).collect();
        let mut movers: Vec<DataMover<Noc0>> = coords
            .iter()
            .map(|c| {
                let t = tile(d, c.x(), c.y());
                DataMover::start(d, &w, t, &dram, tt_firmware_images::DM_B.1).unwrap()
            })
            .collect();
        // One read-only host segment per unit, each a different pattern.
        let mut hosts: Vec<Box<dyn tt_device::HostMemory>> = (0..movers.len())
            .map(|u| {
                let data = pattern(u as u64 + 1, SLICE as usize);
                let h = d
                    .transport()
                    .host_memory_read_only(SLICE as usize, &mut |buf| {
                        let n = data.len().min(buf.len());
                        buf[..n].copy_from_slice(&data[..n]);
                    })
                    .unwrap();
                assert!(h.len() as u64 >= SLICE);
                h
            })
            .collect();
        let bases: Vec<u64> = hosts.iter().map(|h| h.noc_address()).collect();
        println!(
            "MEASURE host bases: first {:#x}, last {:#x}, crossing 4 GiB: {}",
            bases[0],
            bases[bases.len() - 1],
            bases.iter().filter(|&&b| b >= 1 << 32).count()
        );
        for &(name, mode) in &[
            ("columns", record::GATHER_INDEXED_COLUMNS),
            ("rows", record::GATHER_INDEXED_ROWS),
        ] {
            // The index word 0 in every unit's L1 index slot.
            let idx_at = (tt_isa::l1::DATA.end - TILE_SLOT) + tt_isa::dm::TILE_DATA;
            for m in &movers {
                d.write32(&w, m.tile(), idx_at, 0).unwrap();
            }
            // One gather per unit, timed.
            let single: Vec<Vec<[u32; 8]>> =
                bases.iter().map(|&base| gather_list(mode, base)).collect();
            let mut run_single = || {
                let t0 = Instant::now();
                let mut last = Vec::new();
                for (m, l) in movers.iter_mut().zip(&single) {
                    last.push(m.enqueue(d, &w, l).unwrap());
                }
                for (m, &at) in movers.iter_mut().zip(&last) {
                    m.wait_for(d, &w, at).unwrap();
                }
                t0.elapsed().as_secs_f64() * 1e6
            };
            run_single();
            let us = Stats::of((0..REPS).map(|_| run_single()));
            report_rate(
                &format!("gather host {name} single gather 1 unit"),
                "host",
                CHUNK_BYTES as f64,
                us,
                None,
            );
            for n in [1usize, 2, 4, 8, 16, 32] {
                let lists: Vec<Vec<[u32; 8]>> = bases[..n]
                    .iter()
                    .map(|&base| loop_list(mode, base))
                    .collect();
                let mut run_once = || {
                    let t0 = Instant::now();
                    let mut last = vec![0u32; n];
                    for ((m, list), at) in movers.iter_mut().zip(&lists).zip(&mut last) {
                        *at = m.enqueue(d, &w, list).unwrap();
                    }
                    for (m, &at) in movers.iter_mut().zip(&last) {
                        m.wait_for(d, &w, at).unwrap();
                    }
                    t0.elapsed().as_secs_f64() * 1e6
                };
                run_once();
                let us = Stats::of((0..REPS).map(|_| run_once()));
                report_rate(
                    &format!("gather host {name} {n:>2} units"),
                    "host",
                    (n as u64 * u64::from(LOOP_REPS) * CHUNK_BYTES) as f64,
                    us,
                    None,
                );
                // Every unit's last gather landed the first tile's bytes.
                let mut want = vec![0u8; 16];
                for (u, (m, host)) in movers.iter().zip(hosts.iter_mut()).enumerate().take(n) {
                    let mut got = vec![0u8; 16];
                    d.l1_read(&w, m.tile(), L1_AT, &mut got).unwrap();
                    // SAFETY: the card is idle between runs.
                    unsafe {
                        tt_device::HostMemory::with_bytes(
                            host.as_mut(),
                            0..want.len(),
                            &mut |buf| want.copy_from_slice(buf),
                        );
                    }
                    assert!(got == want, "{name}: unit {u} read the wrong bytes");
                }
            }
        }
        // Keep the hosts alive until the movers are stopped.
        for m in movers {
            m.stop(d, &w).unwrap();
        }
        drop(hosts);
    });
}
