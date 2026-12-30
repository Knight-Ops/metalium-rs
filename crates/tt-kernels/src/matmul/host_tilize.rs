//! Tilize and detilize on the host for the matmul paths, over the host's threads.

use tt_isa::tile::L1Format;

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
    let layout = Layout::tt_metal_32x32(format, HostDtype::F32, [1, rows, cols]).unwrap();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::contiguous(&bytes, HostDtype::F32, [1, rows, cols]);
    (tilize(&view, &layout).unwrap(), layout)
}

/// Bytes in one FP32 `tt_metal_32x32` tile image: the 16-byte header, then
/// 1024 datums.
pub const TILE_IMAGE_BYTES: usize = 16 + 1024 * 4;

/// [`tilize_f32`] for FP32 tiles, as one copy pattern: each 32x32 tile, in
/// row-major tile order, its 16-byte header then four 16x16 faces (top left,
/// top right, bottom left, bottom right), each row-major; zeros past `rows`
/// and `cols`. `tt_layout`'s tilizer handles every format element by element,
/// ~18 us a tile on the host -- more than the card's DMA takes to move it
/// (`silicon_bench_host_dma::session_transfers`). Checked against it
/// (`fast_tilize_is_tt_layouts`).
pub fn tilize_f32_fp32(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(values.len(), rows * cols);
    let tiles = rows.div_ceil(32).max(1) * cols.div_ceil(32).max(1);
    let mut out = vec![0u8; tiles * TILE_IMAGE_BYTES];
    tilize_into(values, rows, cols, 0..tiles, &mut out, TILE_IMAGE_BYTES);
    out
}

/// A 32-bit value the host tilizes: moved as its bits, whatever they mean.
pub trait Datum: Copy + Sync {
    /// Its bytes as a tile holds them.
    fn tile_bytes(self) -> [u8; 4];
}

impl Datum for f32 {
    fn tile_bytes(self) -> [u8; 4] {
        self.to_le_bytes()
    }
}

impl Datum for u32 {
    fn tile_bytes(self) -> [u8; 4] {
        self.to_le_bytes()
    }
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
    let n = tiles.len();
    let threads = copy_threads(n);
    if threads <= 1 {
        return tilize_serial(values, rows, cols, tiles, out, stride);
    }
    // Contiguous runs of tiles, each thread its own run of `out`.
    let per = n.div_ceil(threads);
    std::thread::scope(|scope| {
        for (k, chunk) in out[..n * stride].chunks_mut(per * stride).enumerate() {
            let first = tiles.start + k * per;
            let run = first..(first + per).min(tiles.end);
            scope.spawn(move || tilize_serial(values, rows, cols, run, chunk, stride));
        }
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
    over_tiles(tiles, out, stride, &|run, out| {
        tt_layout::bfp::pack_tiles(row, rows, cols, run, format, out, stride)
    })
}

/// [`pack_bfp_into`] of a matrix given by the block, decoded by the threads that pack it.
pub fn pack_source_into(
    source: &dyn tt_layout::source::RowSource,
    tiles: std::ops::Range<usize>,
    format: tt_layout::bfp::BfpFormat,
    out: &mut [u8],
    stride: usize,
) {
    over_tiles(tiles, out, stride, &|run, out| {
        tt_layout::bfp::pack_source(source, run, format, out, stride)
    })
}

/// `pack` over `tiles`, each `stride` bytes of `out`, in runs over the host's threads.
fn over_tiles(
    tiles: std::ops::Range<usize>,
    out: &mut [u8],
    stride: usize,
    pack: &(impl Fn(std::ops::Range<usize>, &mut [u8]) + Sync),
) {
    let n = tiles.len();
    let threads = host_threads(n);
    if threads <= 1 {
        return pack(tiles, out);
    }
    let per = n.div_ceil(threads);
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
    // Asked once: `available_parallelism` reads the cgroup's CPU quota
    // files on every call, ~40 us -- more than a small transfer's DMA.
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cores = *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    (tiles / HOST_TILES_PER_THREAD).clamp(1, cores.min(16))
}

/// Fewest tiles a thread of host tile conversion is given.
const HOST_TILES_PER_THREAD: usize = 256;

fn tilize_serial<D: Datum>(
    values: &[D],
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [u8],
    stride: usize,
) {
    let ct = cols.div_ceil(32).max(1);
    let header = fp32_tile_header();
    for (n, t) in tiles.enumerate() {
        let image = &mut out[n * stride..][..TILE_IMAGE_BYTES];
        let (i, j) = (t / ct, t % ct);
        image[..16].copy_from_slice(&header);
        for face in 0..4 {
            let (fr, fc) = (face / 2, face % 2);
            let col0 = 32 * j + 16 * fc;
            let n = cols.saturating_sub(col0).min(16);
            for r in 0..16 {
                let row = 32 * i + 16 * fr + r;
                let at = 16 + (face * 256 + r * 16) * 4;
                let dst = &mut image[at..at + 64];
                if row >= rows || n == 0 {
                    dst.fill(0);
                    continue;
                }
                put_face_row(&values[row * cols + col0..][..n], dst);
            }
        }
    }
}

/// `src`, at most 16 datums, as a face row's 64 bytes; zeros past them.
#[inline(always)]
fn put_face_row<D: Datum>(src: &[D], dst: &mut [u8]) {
    let mut row = [[0u8; 4]; 16];
    match src.first_chunk::<16>() {
        Some(src) => row = src.map(D::tile_bytes),
        None => {
            for (b, v) in row.iter_mut().zip(src) {
                *b = v.tile_bytes();
            }
        }
    }
    dst.copy_from_slice(row.as_flattened());
}

/// The first of a face row's 16 datums at `src`'s start, as many as `dst` holds.
#[inline(always)]
fn take_face_row(src: &[u8], dst: &mut [f32]) {
    let src: &[u8; 64] = src.first_chunk().expect("a face row's bytes");
    // Read whole before the first is stored: else the compiler, which cannot tell that the two do not
    // overlap, moves one datum at a time.
    let row: [f32; 16] = std::array::from_fn(|k| {
        let b = &src[4 * k..4 * k + 4];
        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
    });
    match dst.first_chunk_mut::<16>() {
        Some(dst) => *dst = row,
        None => dst.copy_from_slice(&row[..dst.len()]),
    }
}

/// The header `tt_layout` gives every FP32 tile.
fn fp32_tile_header() -> [u8; 16] {
    use std::sync::OnceLock;
    static HEADER: OnceLock<[u8; 16]> = OnceLock::new();
    *HEADER.get_or_init(|| {
        let (image, _) = tilize_f32(&[0.0; 1024], 32, 32, L1Format::Fp32);
        image[..16].try_into().unwrap()
    })
}

/// Row-major `[rows, cols]` FP32 values from packed output tiles: each tile's
/// 1024 datums as [`tile_roles`] packs them, with no header, one after another
/// in row-major tile order -- [`tilize_f32_fp32`]'s faces, read back.
pub fn detilize_packed(packed: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let tiles = rows.div_ceil(32).max(1) * cols.div_ceil(32).max(1);
    assert!(packed.len() >= tiles * 4096, "not enough packed tiles");
    let mut out = vec![0f32; rows * cols];
    detilize_from(packed, 4096, 0, rows, cols, 0..tiles, &mut out);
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
            detilize_band(from, i, j, &mut pieces);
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
                let mut run = move || detilize_band(from, r0 + k * down, c * across, &mut rows);
                if threads <= 1 {
                    run();
                } else {
                    scope.spawn(run);
                }
            }
        }
    });
}

/// Tile images one after another, of a matrix `across` tiles wide: tile `first + n`'s datums at
/// `n * stride + skip` of `src`.
#[derive(Copy, Clone)]
struct Tiles<'a> {
    src: &'a [u8],
    stride: usize,
    skip: usize,
    first: usize,
    across: usize,
}

/// The tiles from tile row `i0` and tile column `j0` on into `rows`, each a piece of one matrix row that
/// starts at that column.
fn detilize_band(from: Tiles<'_>, i0: usize, j0: usize, rows: &mut [&mut [f32]]) {
    let width = rows.first().map_or(0, |row| row.len());
    for (i, rows) in rows.chunks_mut(32).enumerate() {
        for j in 0..width.div_ceil(32) {
            let n = (i0 + i) * from.across + j0 + j - from.first;
            let tile = &from.src[n * from.stride + from.skip..][..4096];
            for (r, row) in rows.iter_mut().enumerate() {
                // The row's two halves lie in the tile's left and right face.
                let left = ((r / 16) * 2 * 256 + (r % 16) * 16) * 4;
                for (half, piece) in row[32 * j..].chunks_mut(16).take(2).enumerate() {
                    take_face_row(&tile[left + half * 1024..], piece);
                }
            }
        }
    }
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
