//! 32-bit datums between a row-major matrix and [`Layout::tt_metal_32x32`]'s FP32 tiles, a face row at a time.
//!
//! [`crate::tilize`] handles every layout and format datum by datum, some 18 us a tile: more than the card's DMA takes
//! to move one. These two move the 16 datums of a face row as one 64-byte value and convert nothing, for the runs of
//! tiles a caller deals to its threads. `tests/fp32.rs` holds them to [`crate::tilize`] and [`crate::detilize`].
//!
//! [`Layout::tt_metal_32x32`]: crate::Layout::tt_metal_32x32

use core::ops::Range;

use crate::layout::{face_row, FACE_SIDE, TILE_DATUMS, TILE_SIDE};

/// Bytes of a tile's header, all zero.
pub const HEADER_BYTES: usize = 16;

/// Bytes of a tile's 1024 datums.
pub const DATUM_BYTES: usize = TILE_DATUMS * 4;

/// Bytes of one tile image: the header, then the datums.
pub const TILE_IMAGE_BYTES: usize = HEADER_BYTES + DATUM_BYTES;

/// Bytes of a face row's 16 datums.
const FACE_ROW_BYTES: usize = FACE_SIDE * 4;

/// Bytes of a face's 16 rows.
const FACE_BYTES: usize = FACE_SIDE * FACE_ROW_BYTES;

/// A 32-bit value: moved as its bits, whatever they mean.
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

/// Tiles `tiles` of the row-major `[rows, cols]` matrix `values`, each an image of [`TILE_IMAGE_BYTES`], into `out`,
/// one every `stride` bytes; zeros past `rows` and `cols`. Tile `t` is tile row `t / ct`, column `t % ct`, with `ct`
/// the matrix's tile columns.
///
/// # Panics
///
/// Where `stride` or `out` does not hold the tiles, or `values` the matrix.
pub fn tilize_tiles<D: Datum>(
    values: &[D],
    rows: usize,
    cols: usize,
    tiles: Range<usize>,
    out: &mut [u8],
    stride: usize,
) {
    let ct = cols.div_ceil(TILE_SIDE).max(1);
    for (n, t) in tiles.enumerate() {
        let (i, j) = (t / ct, t % ct);
        let image = &mut out[n * stride..][..TILE_IMAGE_BYTES];
        let (header, datums) = image.split_at_mut(HEADER_BYTES);
        header.fill(0);
        for face in 0..4 {
            let (down, across) = (face / 2, face % 2);
            let col = TILE_SIDE * j + FACE_SIDE * across;
            let width = cols.saturating_sub(col).min(FACE_SIDE);
            // A face's rows follow one another in the image.
            let first = FACE_SIDE * down;
            let face = &mut datums[face_row(first, across) * FACE_ROW_BYTES..][..FACE_BYTES];
            for (r, dst) in face.chunks_exact_mut(FACE_ROW_BYTES).enumerate() {
                let row = TILE_SIDE * i + first + r;
                if row >= rows || width == 0 {
                    dst.fill(0);
                    continue;
                }
                put_face_row(&values[row * cols + col..][..width], dst);
            }
        }
    }
}

/// `src`, at most 16 datums, as a face row's bytes; zeros past them.
#[inline(always)]
fn put_face_row<D: Datum>(src: &[D], dst: &mut [u8]) {
    let mut row = [[0u8; 4]; FACE_SIDE];
    match src.first_chunk::<FACE_SIDE>() {
        Some(src) => row = src.map(D::tile_bytes),
        None => {
            for (b, v) in row.iter_mut().zip(src) {
                *b = v.tile_bytes();
            }
        }
    }
    dst.copy_from_slice(row.as_flattened());
}

/// Tiles one after another of a matrix `across` tiles wide: tile `first + n`'s datums at `n * stride + skip` of
/// `src`, which starts at tile `first`.
#[derive(Copy, Clone, Debug)]
pub struct Tiles<'a> {
    pub src: &'a [u8],
    pub stride: usize,
    /// Bytes of a slot before its datums: [`HEADER_BYTES`] of an image, 0 of a packed tile.
    pub skip: usize,
    pub first: usize,
    pub across: usize,
}

/// The tiles from tile row `i0` and tile column `j0` on into `rows`, each a piece of one matrix row that starts at that
/// column: all of one length, the first at the tile row's top.
///
/// # Panics
///
/// Where `from` does not hold the tiles.
pub fn detilize_rows(from: Tiles<'_>, i0: usize, j0: usize, rows: &mut [&mut [f32]]) {
    let width = rows.first().map_or(0, |row| row.len());
    for (i, rows) in rows.chunks_mut(TILE_SIDE).enumerate() {
        for j in 0..width.div_ceil(TILE_SIDE) {
            let n = (i0 + i) * from.across + j0 + j - from.first;
            let datums = &from.src[n * from.stride + from.skip..][..DATUM_BYTES];
            for (r, row) in rows.iter_mut().enumerate() {
                let halves = row[TILE_SIDE * j..].chunks_mut(FACE_SIDE).take(2);
                for (across, piece) in halves.enumerate() {
                    take_face_row(&datums[face_row(r, across) * FACE_ROW_BYTES..], piece);
                }
            }
        }
    }
}

/// The first of a face row's 16 datums at `src`'s start, as many as `dst` holds.
#[inline(always)]
fn take_face_row(src: &[u8], dst: &mut [f32]) {
    let src: &[u8; FACE_ROW_BYTES] = src.first_chunk().expect("a face row's bytes");
    // Read whole before the first is stored: else the compiler, which cannot tell that the two do not
    // overlap, moves one datum at a time.
    let row: [f32; FACE_SIDE] = core::array::from_fn(|k| {
        let b = &src[4 * k..4 * k + 4];
        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
    });
    match dst.first_chunk_mut::<FACE_SIDE>() {
        Some(dst) => *dst = row,
        None => dst.copy_from_slice(&row[..dst.len()]),
    }
}
