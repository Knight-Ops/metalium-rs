//! The FP32 tiles moved a face row at a time are those the datum-by-datum path makes, and read back as it reads them:
//! `placement.rs` holds that path to the specification.

use tt_isa::tile::L1Format;
use tt_layout::fp32::{detilize_rows, tilize_tiles, Tiles, HEADER_BYTES, TILE_IMAGE_BYTES};
use tt_layout::{detilize, tilize, HostDtype, Layout, TensorView, TensorViewMut};

/// Bits that arithmetic would change (NaN payloads, signed zeros, subnormals), each made its place's own.
fn odd_bits(n: usize) -> Vec<u32> {
    const ODD: [u32; 4] = [0x7FA0_0000, 0xFFC0_0000, 0x8000_0000, 0];
    (0..n).map(|i| ODD[i % 4] ^ i as u32).collect()
}

fn le_bytes(bits: &[u32]) -> Vec<u8> {
    bits.iter().flat_map(|b| b.to_le_bytes()).collect()
}

fn layout(rows: usize, cols: usize) -> Layout {
    Layout::tt_metal_32x32(L1Format::Fp32, HostDtype::F32, [1, rows, cols]).unwrap()
}

/// Every shape of one or two tiles each way: every partial tile there is, alone and after a whole one.
fn shapes() -> impl Iterator<Item = (usize, usize)> {
    let small = (1..=64).flat_map(|rows| (1..=64).map(move |cols| (rows, cols)));
    small.chain([(33, 200), (200, 33)])
}

#[test]
fn tilizing_by_the_face_row_is_tilizing_by_the_datum() {
    /// Between images, and never written.
    const GAP: usize = 48;
    for (rows, cols) in shapes() {
        let bits = odd_bits(rows * cols);
        let (bytes, layout) = (le_bytes(&bits), layout(rows, cols));
        let view = TensorView::contiguous(&bytes, HostDtype::F32, [1, rows, cols]);
        let want = tilize(&view, &layout).unwrap();
        // From every tile on, as each thread starts at its own.
        for first in 0..layout.grid_tiles() {
            let tiles = first..layout.grid_tiles();
            let stride = TILE_IMAGE_BYTES + GAP;
            let mut out = vec![0xAA; tiles.len() * stride];
            tilize_tiles(&bits, rows, cols, tiles, &mut out, stride);
            let want = &want[first * TILE_IMAGE_BYTES..];
            for (slot, want) in out.chunks(stride).zip(want.chunks(TILE_IMAGE_BYTES)) {
                let (image, gap) = slot.split_at(TILE_IMAGE_BYTES);
                assert!(image == want, "[{rows}, {cols}] from tile {first}");
                assert!(gap.iter().all(|&b| b == 0xAA), "[{rows}, {cols}]: the gap");
            }
        }
    }
}

#[test]
fn detilizing_by_the_face_row_is_detilizing_by_the_datum() {
    for (rows, cols) in shapes() {
        let layout = layout(rows, cols);
        // Padding is not zero here: it must be dropped, not trusted.
        let images = le_bytes(&odd_bits(layout.total_bytes() / 4));
        let mut want = vec![0u8; rows * cols * 4];
        let mut view = TensorViewMut::contiguous(&mut want, HostDtype::F32, [1, rows, cols]);
        detilize(&images, &layout, &mut view).unwrap();

        let across = cols.div_ceil(32);
        let from = Tiles {
            src: &images,
            stride: TILE_IMAGE_BYTES,
            skip: HEADER_BYTES,
            first: 0,
            across,
        };
        let mut got = vec![0f32; rows * cols];
        // Each tile column by itself, as threads that share a tile row take them.
        for j in 0..across {
            let mut pieces: Vec<&mut [f32]> = (got.chunks_exact_mut(cols))
                .map(|row| &mut row[32 * j..(32 * (j + 1)).min(cols)])
                .collect();
            detilize_rows(from, 0, j, &mut pieces);
        }
        let got: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
        assert!(le_bytes(&got) == want, "[{rows}, {cols}]");
    }
}
