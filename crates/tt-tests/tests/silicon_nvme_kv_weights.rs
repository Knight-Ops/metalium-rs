//! Weight pages through the nvme-kv bridge on the card: real NemoChonk checkpoint
//! expert blocks, read from the sharded safetensors via mflashkv's `ShardBackend`,
//! staged into a GDDR ring through the card's own DMA (`DmaSink`), and read back bit
//! for bit. The weight-page half of the expert-streaming lane
//! (`docs/plans/nemochonk.md`).
//!
//! Not in `SMOKE`: needs the local checkpoint.
//!
//! ```bash
//! NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview \
//!   cargo xtask silicon --release --device 0 --include-ignored \
//!   --filter silicon_nvme_kv_weights --timeout-secs 900
//! ```

#![cfg(feature = "silicon")]

use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use mflashkv::{BlockCache, ShardBackend, BLOCK_BYTES};
use tt_device::tlb::WindowKind;
use tt_device::Transport;
use tt_nvme_kv::{Bridge, DmaSink, KvRing, VecBuf};
use tt_tests::bench::on_card;
use tt_tests::harness::tile;

/// Ring base in channel 0, clear of the sessions' low GDDR (as `silicon_nvme_kv`).
const BASE: u64 = 64 << 20;

/// The shard files of `dir`, sorted by name, as one logical block space.
fn shards(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    v.sort();
    v
}

/// `tensor`'s `(shard index, file start, file end)` from the consolidated index
/// plus the shard headers (`data_offsets` are relative to the end of the header).
fn tensor_span(dir: &Path, shard_paths: &[PathBuf], tensor: &str) -> (usize, u64, u64) {
    let index: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("consolidated.safetensors.index.json")).unwrap(),
    )
    .unwrap();
    let shard_name = index["weight_map"][tensor].as_str().unwrap();
    let shard = shard_paths
        .iter()
        .position(|p| p.file_name().unwrap() == shard_name)
        .unwrap();
    let f = std::fs::File::open(&shard_paths[shard]).unwrap();
    let mut lenb = [0u8; 8];
    f.read_exact_at(&mut lenb, 0).unwrap();
    let hlen = u64::from_le_bytes(lenb) as usize;
    let mut hdr = vec![0u8; hlen];
    f.read_exact_at(&mut hdr, 8).unwrap();
    let hdr: serde_json::Value = serde_json::from_slice(&hdr).unwrap();
    let offs = hdr[tensor]["data_offsets"].as_array().unwrap();
    let data_base = 8 + hlen as u64;
    (
        shard,
        data_base + offs[0].as_u64().unwrap(),
        data_base + offs[1].as_u64().unwrap(),
    )
}

/// Byte offset of `shard`'s start in the virtual concatenation of `paths`.
fn seg_of(paths: &[PathBuf], shard: usize) -> u64 {
    paths[..shard]
        .iter()
        .map(|p| std::fs::metadata(p).unwrap().len())
        .sum()
}

/// Byte `at` of the virtual concatenation of `paths`, `len` bytes (a block may
/// straddle a shard boundary).
fn read_concat(paths: &[PathBuf], at: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut done = 0usize;
    let mut cur = at;
    while done < len {
        let mut seg_start = 0u64;
        let mut shard = 0usize;
        for (i, p) in paths.iter().enumerate() {
            let l = std::fs::metadata(p).unwrap().len();
            if cur < seg_start + l {
                shard = i;
                break;
            }
            seg_start += l;
        }
        let f = std::fs::File::open(&paths[shard]).unwrap();
        let seg_len = std::fs::metadata(&paths[shard]).unwrap().len();
        let take = ((seg_len - (cur - seg_start)) as usize).min(len - done);
        f.read_exact_at(&mut out[done..done + take], cur - seg_start)
            .unwrap();
        cur += take as u64;
        done += take;
    }
    out
}

#[test]
#[ignore = "needs the local checkpoint: NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview"]
fn expert_weight_pages_stage_bit_exact_through_card_dma() {
    let Ok(dir) = std::env::var("NEMOCHONK_CHECKPOINT") else {
        return;
    };
    let dir = Path::new(&dir);
    let paths = shards(dir);
    assert!(paths.len() >= 4, "the 4 shards of the release");
    let backend = ShardBackend::open(&paths).unwrap();

    // The blocks covering a few real expert tensors of layer 0.
    let tensors = [
        "layers.5.experts.0.w1.weight",
        "layers.5.experts.0.w1.weight_scale",
        "layers.5.experts.3.w2.weight",
        "layers.5.experts.7.w1.weight",
    ];
    let mut spans = Vec::new();
    for t in tensors {
        let (shard, start, end) = tensor_span(dir, &paths, t);
        let b0 = backend.block_of(shard, start);
        let b1 = backend.block_of(shard, end - 1);
        spans.push((t, shard, b0, b1, start, end));
    }
    // Adjacent tensors can share a boundary block; `stage` wants unique ids.
    let mut blocks: Vec<u64> = spans
        .iter()
        .flat_map(|(_, _, b0, b1, _, _)| *b0..=*b1)
        .collect();
    blocks.sort_unstable();
    blocks.dedup();
    let n_blocks = blocks.len();
    eprintln!(
        "staging {n_blocks} blocks covering {} expert tensors",
        tensors.len()
    );

    on_card(|d| {
        let w = d.alloc_window(WindowKind::FourGib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let ring = KvRing::new(&dram, 0, n_blocks, BASE).unwrap();
        let host = d.transport().host_memory(1 << 20).unwrap();
        let t = tile(d, 3, 4);
        let dsink = DmaSink::new(d, &w, t, host).unwrap();
        let cache = BlockCache::new(backend, n_blocks);
        let buf = VecBuf(vec![0u8; BLOCK_BYTES]);
        let mut br = Bridge::new(cache, ring, dsink, buf).unwrap();

        let slots = br.stage(&blocks).unwrap();
        assert_eq!(slots.len(), n_blocks);
        // Every staged block reads back bit-exact against the shard files.
        let mut got = vec![0u8; BLOCK_BYTES];
        for (i, &b) in blocks.iter().enumerate() {
            br.read_slot(b, &mut got).unwrap();
            let want = read_concat(&paths, b * BLOCK_BYTES as u64, BLOCK_BYTES);
            assert_eq!(got, want, "block {b} (slot {}) read back wrong", slots[i]);
        }
        // And a whole expert tensor's bytes land intact at its offset inside its
        // first block (the block grid is over the concatenation, so the shard's
        // own start must be added back).
        for (t, shard, b0, b1, start, end) in &spans {
            let concat_start = seg_of(&paths, *shard) + start;
            let off = (concat_start - b0 * BLOCK_BYTES as u64) as usize;
            let len = (end - start) as usize;
            let mut all = vec![0u8; (b1 - b0 + 1) as usize * BLOCK_BYTES];
            for k in 0..=(*b1 - *b0) {
                let lo = k as usize * BLOCK_BYTES;
                br.read_slot(b0 + k, &mut all[lo..lo + BLOCK_BYTES])
                    .unwrap();
            }
            let want = read_concat(&paths, concat_start, len);
            assert_eq!(&all[off..off + len], &want[..], "{t} bytes wrong");
        }
        eprintln!("all {n_blocks} weight pages bit-exact through card DMA");
    });
}
