//! Tilize and detilize on the host for the matmul paths, over the host's threads.

use tt_isa::tile::L1Format;
use tt_layout::fp32::{self, Datum, Tiles, DATUM_BYTES};

pub use tt_layout::fp32::TILE_IMAGE_BYTES;

/// A row-major `[rows, cols]` matrix as `tt_metal_32x32` tile images in
/// `format`, and the layout that describes them.
pub fn tilize_f32(
    values: &[f32],
    rows: usize,
    cols: usize,
    format: L1Format,
) -> (Vec<u8>, tt_layout::Layout) {
    use tt_layout::{tilize, HostDtype, Layout, TensorView};
    assert_eq!(values.len(), rows * cols);
    let layout = Layout::tt_metal_32x32(format, HostDtype::F32, [1, rows, cols])
        .expect("a matrix of F32 has a layout in the formats a product reads");
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::contiguous(&bytes, HostDtype::F32, [1, rows, cols]);
    (
        tilize(&view, &layout).expect("the view is of the shape the layout was made for"),
        layout,
    )
}

/// [`tilize_f32`] for FP32 tiles, a face row at a time ([`tt_layout::fp32`]).
pub fn tilize_f32_fp32(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(values.len(), rows * cols);
    let tiles = rows.div_ceil(32).max(1) * cols.div_ceil(32).max(1);
    let mut out = vec![0u8; tiles * TILE_IMAGE_BYTES];
    tilize_into(values, rows, cols, 0..tiles, &mut out, TILE_IMAGE_BYTES);
    out
}

/// Tiles `tiles` of a row-major `[rows, cols]` matrix, as [`tilize_f32_fp32`]
/// lays each out, into `out` one every `stride` bytes from its start: straight
/// into the pinned buffer a DMA upload sends from, with no copy of its own.
pub fn tilize_into<D: Datum>(
    values: &[D],
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [u8],
    stride: usize,
) {
    let threads = copy_threads(tiles.len());
    over_tiles(threads, tiles, out, stride, &|run, out| {
        fp32::tilize_tiles(values, rows, cols, run, out, stride);
    });
}

/// Tiles `tiles` of a row-major `[rows, cols]` matrix of F32 values (`get(i)` is value `i`'s
/// bits) packed in `format` as the card's packer packs them (`tt_layout::bfp::pack_tiles`) into
/// `out`, one every `stride` bytes:
/// [`tilize_into`]'s threads, straight into the pinned buffer a packed upload sends from.
pub fn pack_bfp_into<'a>(
    row: &(impl Fn(usize) -> &'a [f32] + Sync),
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    format: tt_layout::bfp::BfpFormat,
    out: &mut [u8],
    stride: usize,
) {
    let threads = host_threads(tiles.len());
    over_tiles(threads, tiles, out, stride, &|run, out| {
        tt_layout::bfp::pack_tiles(row, rows, cols, run, format, out, stride);
    });
}

/// [`pack_bfp_into`] of a matrix given by the block, decoded by the threads that pack it.
pub fn pack_source_into(
    source: &dyn tt_layout::source::RowSource,
    tiles: std::ops::Range<usize>,
    format: tt_layout::bfp::BfpFormat,
    out: &mut [u8],
    stride: usize,
) {
    let threads = host_threads(tiles.len());
    over_tiles(threads, tiles, out, stride, &|run, out| {
        tt_layout::bfp::pack_source(source, run, format, out, stride);
    });
}

/// `pack` over `tiles`, each `stride` bytes of `out`, in runs over `threads` threads.
fn over_tiles(
    threads: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [u8],
    stride: usize,
    pack: &(impl Fn(std::ops::Range<usize>, &mut [u8]) + Sync),
) {
    if threads <= 1 {
        return pack(tiles, out);
    }
    let per = tiles.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let mut rest = out;
        let mut first = tiles.start;
        while first < tiles.end {
            let run = first..(first + per).min(tiles.end);
            // A run's last tile ends its data, not its slot: the next run starts a slot on.
            let take = (run.len() * stride).min(rest.len());
            let (chunk, tail) = std::mem::take(&mut rest).split_at_mut(take);
            rest = tail;
            scope.spawn(move || pack(run, chunk));
            first += per;
        }
    });
}

/// [`host_threads`] for a layout change, which only moves datums: one below
/// [`FEWEST_TILES_TO_SPLIT`] tiles.
fn copy_threads(tiles: usize) -> usize {
    if tiles < FEWEST_TILES_TO_SPLIT {
        1
    } else {
        host_threads(tiles)
    }
}

/// Fewest tiles whose layout change is worth waking other threads for. A tile
/// is 0.15-0.2 us of it, and card 0's host, a virtual machine, takes hundreds of
/// microseconds to have idle cores running: 1024 tiles took one thread 0.2 ms, two
/// 0.64 and four 0.42; 2048 took one 0.72 and eight 0.65 (`tilize_speed`).
const FEWEST_TILES_TO_SPLIT: usize = 2048;

/// Threads to split `tiles` tiles of host tile conversion over: one per
/// [`HOST_TILES_PER_THREAD`], up to the host's cores.
fn host_threads(tiles: usize) -> usize {
    if tiles < 2 * HOST_TILES_PER_THREAD {
        return 1;
    }
    crate::parallel::threads_for(tiles, HOST_TILES_PER_THREAD).min(16)
}

/// Fewest tiles a thread of host tile conversion is given.
const HOST_TILES_PER_THREAD: usize = 256;

/// Row-major `[rows, cols]` FP32 values from packed output tiles: each tile's
/// 1024 datums as [`tile_roles`](super::tile_roles) packs them, with no header, one after another
/// in row-major tile order -- [`tilize_f32_fp32`]'s faces, read back.
pub fn detilize_packed(packed: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let tiles = rows.div_ceil(32).max(1) * cols.div_ceil(32).max(1);
    assert!(
        packed.len() >= tiles * DATUM_BYTES,
        "not enough packed tiles"
    );
    let mut out = vec![0f32; rows * cols];
    detilize_from(packed, DATUM_BYTES, 0, rows, cols, 0..tiles, &mut out);
    out
}

/// Tiles `tiles` of a `[rows, cols]` matrix into row-major `out`, from
/// `src`: tile `first + n`'s 1024 datums at `n * stride + skip` -- straight
/// out of the pinned buffer a DMA download lands in.
pub fn detilize_from(
    src: &[u8],
    stride: usize,
    skip: usize,
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [f32],
) {
    let ct = cols.div_ceil(32).max(1);
    let threads = copy_threads(tiles.len());
    let from = Tiles {
        src,
        stride,
        skip,
        first: tiles.start,
        across: ct,
    };
    // A range that starts or ends inside a tile row is a part of a transfer larger than the pinned
    // memory: one thread, a tile row's tiles at a time.
    if tiles.start % ct != 0 || tiles.end % ct != 0 {
        let mut t = tiles.start;
        while t < tiles.end {
            let (i, j) = (t / ct, t % ct);
            let next = ((i + 1) * ct).min(tiles.end);
            let (left, right) = (32 * j, (32 * (j + next - t)).min(cols));
            let mut pieces: Vec<&mut [f32]> = out[32 * i * cols..(32 * (i + 1)).min(rows) * cols]
                .chunks_exact_mut(cols)
                .map(|row| &mut row[left..right])
                .collect();
            fp32::detilize_rows(from, i, j, &mut pieces);
            t = next;
        }
        return;
    }
    let (r0, r1) = (tiles.start / ct, tiles.end / ct);
    let mine = &mut out[(32 * r0).min(rows) * cols..(32 * r1).min(rows) * cols];
    if mine.is_empty() {
        return;
    }
    // Bands of whole tile rows, each cut into parts across when there are fewer of them than
    // threads (a step's logits are one tile row, a vocabulary across): each thread's part is its own.
    let down = (r1 - r0).div_ceil(threads);
    let parts = threads.div_ceil((r1 - r0).div_ceil(down)).min(ct);
    let across = ct.div_ceil(parts);
    std::thread::scope(|scope| {
        for (k, band) in mine.chunks_mut(32 * down * cols).enumerate() {
            let mut columns: Vec<Vec<&mut [f32]>> = (0..ct.div_ceil(across))
                .map(|_| Vec::with_capacity(32 * down))
                .collect();
            for row in band.chunks_exact_mut(cols) {
                for (part, piece) in columns.iter_mut().zip(row.chunks_mut(32 * across)) {
                    part.push(piece);
                }
            }
            for (c, mut rows) in columns.into_iter().enumerate() {
                let mut run =
                    move || fp32::detilize_rows(from, r0 + k * down, c * across, &mut rows);
                if threads <= 1 {
                    run();
                } else {
                    scope.spawn(run);
                }
            }
        }
    });
}

/// [`detilize_packed`] through `tt_layout`'s detilizer: the oracle the fast
/// one is checked against.
#[cfg(test)]
fn detilize_packed_generic(packed: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    use tt_layout::{detilize, HostDtype, Layout, TensorViewMut};
    let layout = Layout::tt_metal_32x32(L1Format::Fp32, HostDtype::F32, [1, rows, cols]).unwrap();
    let mut images = Vec::with_capacity(layout.total_bytes());
    for tile in packed.chunks_exact(1024 * 4).take(layout.grid_tiles()) {
        images.extend_from_slice(&[0u8; 16]);
        images.extend_from_slice(tile);
    }
    assert_eq!(
        images.len(),
        layout.total_bytes(),
        "not enough packed tiles"
    );
    let mut out = vec![0u8; rows * cols * 4];
    let mut view = TensorViewMut::contiguous(&mut out, HostDtype::F32, [1, rows, cols]);
    detilize(&images, &layout, &mut view).unwrap();
    out.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod fast_layout {
    use super::*;

    fn values(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as f32) * 0.5 - 7.25).collect()
    }

    #[test]
    fn fast_tilize_is_tt_layouts() {
        for (rows, cols) in [
            (1usize, 1usize),
            (32, 32),
            (64, 784),
            (33, 17),
            (100, 70),
            (7, 129),
            // Enough tiles to split over threads, with ragged edges.
            (2000, 1500),
            (4096, 600),
        ] {
            let v = values(rows * cols);
            let (want, _) = tilize_f32(&v, rows, cols, L1Format::Fp32);
            assert!(tilize_f32_fp32(&v, rows, cols) == want, "[{rows}, {cols}]");
        }
    }

    /// Bits, not values: a NaN's payload and a negative zero come through as they are.
    #[test]
    fn bits_are_tilized_as_they_are() {
        let odd = [0x7FA0_1234u32, 0xFFC0_0001, 0x8000_0000, 0x0000_0001];
        for (rows, cols) in [(32usize, 32usize), (33, 17), (5, 70)] {
            let bits: Vec<u32> = (0..rows * cols).map(|i| odd[i % 4] ^ (i as u32)).collect();
            let values: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
            let tiles = rows.div_ceil(32) * cols.div_ceil(32);
            let mut out = vec![0xAAu8; tiles * TILE_IMAGE_BYTES];
            tilize_into(&bits, rows, cols, 0..tiles, &mut out, TILE_IMAGE_BYTES);
            assert!(
                out == tilize_f32_fp32(&values, rows, cols),
                "[{rows}, {cols}]"
            );
            let mut back = vec![0f32; rows * cols];
            detilize_from(&out, TILE_IMAGE_BYTES, 16, rows, cols, 0..tiles, &mut back);
            assert!(back.iter().zip(&bits).all(|(b, w)| b.to_bits() == *w));
        }
    }

    /// Tile rows cut across for the threads, and a matrix taken in runs that break inside its tile
    /// rows, as one larger than the pinned memory is.
    #[test]
    fn detilize_deals_every_tile_once() {
        for (rows, cols, run) in [
            (16usize, 70_001usize, 2188usize),
            (50, 40_001, 2502),
            (70, 32 * 600 + 5, 700),
            (100, 70, 4),
            (40, 90, 5),
        ] {
            let want = values(rows * cols);
            let images = tilize_f32_fp32(&want, rows, cols);
            let tiles = images.len() / TILE_IMAGE_BYTES;
            let mut back = vec![f32::NAN; rows * cols];
            for first in (0..tiles).step_by(run) {
                let part = first..(first + run).min(tiles);
                let src = &images[first * TILE_IMAGE_BYTES..part.end * TILE_IMAGE_BYTES];
                detilize_from(src, TILE_IMAGE_BYTES, 16, rows, cols, part, &mut back);
            }
            assert!(back == want, "[{rows}, {cols}] in runs of {run}");
        }
    }

    /// `cargo test --release -p tt-kernels --lib tilize_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn tilize_speed() {
        for (rows, cols) in [
            (64usize, 784usize),
            (512, 512),
            (1024, 1024),
            (8192, 1024),
            (16, 202_048),
        ] {
            let v = values(rows * cols);
            let tiles = rows.div_ceil(32) * cols.div_ceil(32);
            let mut images = vec![0u8; tiles * TILE_IMAGE_BYTES];
            let mut back = vec![0f32; rows * cols];
            let (mut up, mut down) = (Vec::new(), Vec::new());
            for _ in 0..41 {
                let t = std::time::Instant::now();
                tilize_into(&v, rows, cols, 0..tiles, &mut images, TILE_IMAGE_BYTES);
                up.push(t.elapsed());
                let t = std::time::Instant::now();
                detilize_from(
                    &images,
                    TILE_IMAGE_BYTES,
                    16,
                    rows,
                    cols,
                    0..tiles,
                    &mut back,
                );
                down.push(t.elapsed());
            }
            assert!(back == v);
            up.sort();
            down.sort();
            println!(
                "{rows}x{cols}, {tiles} tiles: tilize {:?}, detilize {:?}",
                up[20], down[20]
            );
        }
    }

    #[test]
    fn fast_detilize_is_tt_layouts() {
        for (rows, cols) in [
            (1usize, 1usize),
            (32, 32),
            (64, 784),
            (33, 17),
            (100, 70),
            (7, 129),
            // Enough tiles to split over threads, with ragged edges.
            (2000, 1500),
            (4096, 600),
        ] {
            let (rt, ct) = (rows.div_ceil(32), cols.div_ceil(32));
            let packed: Vec<u8> = (0..rt * ct * 4096).map(|i| (i * 31 % 251) as u8).collect();
            let a = detilize_packed(&packed, rows, cols);
            let b = detilize_packed_generic(&packed, rows, cols);
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "[{rows}, {cols}]"
            );
        }
    }
}
