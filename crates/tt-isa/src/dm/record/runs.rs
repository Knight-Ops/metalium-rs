//! Records that move whole tiles one way: a block's outputs, a run of tiles, a tensor's edge tiles for their padding.

use super::*;
use bitflags::bitflags;

/// One matmul block's outputs, L1 -> GDDR: `[SCATTER, out_at, out_stride, i0,
/// rows, j0, cols, 0]` + `C`. Output `(i, j)`'s datums are at `out_at + (i *
/// cols + j) * out_stride`.
pub const SCATTER: u32 = 0x11;
words! {
    /// A [`SCATTER`]'s header.
    pub struct Scatter: SCATTER {
        1 => out_at: u32,
        2 => stride: u32,
        3 => i0: u32,
        4 => rows: u32,
        5 => j0: u32,
        6 => cols: u32,
    }
}

/// Set the padding of a run of a tensor's edge tiles: `[FILL_PAD, value,
/// first, count, rows, cols, stage, rt]` + `A`, where `rows` and `cols` are
/// the valid rows of the last tile row and columns of the last tile column
/// (`0`: 32, that edge is not ragged) and `rt` the tile rows. The edge tiles,
/// numbered: the last tile row left to right if its rows are ragged, then the
/// last tile column top to bottom (without a corner already counted) if its
/// columns are; tiles `first..first + count` of that numbering are each read
/// into slot `n` of the staging area at `stage`, filled with `value` outside
/// the valid region ([`op::FILL`]) and written back in place.
pub const FILL_PAD: u32 = 0x14;
/// A run of whole tiles, GDDR -> L1: `[READ_RUN, first, count, at, flags, ct, rt, 0]` + `X`.
/// Tiles `first..first + count`, row-major over a grid `ct` tiles wide (the output's; `X`'s own
/// when `ct` is 0), each into the next tile slot from `at`. `flags` ([`ReadRunFlags`]): none, tile
/// `(i, j)` of the grid is `X`'s own; else one of [`ReadRunFlags::BROADCAST_ROW`],
/// [`ReadRunFlags::BROADCAST_COL`] (which [`ReadRunFlags::AS_IT_LIES`] may join) and
/// [`ReadRunFlags::TRANSPOSED`]; [`ReadRunFlags::COLUMN_MAJOR`] joins any but the last. `rt` is the
/// column-major grid's height, 0 without one.
pub const READ_RUN: u32 = 0x15;
words! {
    /// A [`READ_RUN`]'s header.
    pub struct ReadRun: READ_RUN {
        1 => first: u32,
        2 => count: u32,
        3 => at: u32,
        4 => flags: ReadRunFlags,
        /// The grid's width, or 0 for the tensor's own.
        5 => ct: u32,
        /// The column-major grid's height, or 0.
        6 => rt: u32,
    }
}

bitflags! {
    /// [`READ_RUN`]'s word 4. Decoded with `from_bits_retain`: the mover passes over a bit that has no name here.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    #[repr(transparent)]
    pub struct ReadRunFlags: u32 {
        /// `X` is one tile row broadcast down, tile `(0, j)` read for every `(i, j)`: how a `[1, n]`
        /// bias meets a `[m, n]` tensor.
        const BROADCAST_ROW = 1 << 0;
        /// `X` is one tile column broadcast across, tile `(i, 0)` read and its column 0 copied into
        /// every column ([`op::READ_BROADCAST_COL`]): how a `[m, 1]` tensor meets a `[m, n]` one.
        const BROADCAST_COL = 1 << 1;
        /// The run counts down a grid `rt` tiles tall, tile `n` being
        /// `((first + n) % rt, (first + n) / rt)`: the order a reduction over rows reads a column of
        /// tiles in.
        const COLUMN_MAJOR = 1 << 2;
        /// Tile `(i, j)` is `X`'s tile `(j, i)` transposed ([`op::READ_TRANSPOSED`]): a block of `X`
        /// read as its transpose, for a block copy.
        const TRANSPOSED = 1 << 3;
        /// With [`Self::BROADCAST_COL`]: tile `(i, 0)` is read plainly ([`op::READ`]), its column 0
        /// left for the kernel to broadcast.
        const AS_IT_LIES = 1 << 4;
        /// A `[m, 1]` tensor met by a `[m, n]` one whose kernel broadcasts column 0 itself.
        const COL_AS_IT_LIES = Self::BROADCAST_COL.bits() | Self::AS_IT_LIES.bits();
    }
}
/// A run of whole tiles' datums, L1 -> GDDR: `[WRITE_RUN, first, count, at,
/// 0, ct, 0, 0]` + `X`. Slot `n` from `at` (its datums, past the header) to
/// tile `first + n`, row-major over a grid `ct` tiles wide (`X`'s own when `ct` is 0). What a
/// kernel's packer wrote goes back.
pub const WRITE_RUN: u32 = 0x16;
words! {
    /// A [`WRITE_RUN`]'s header.
    pub struct WriteRun: WRITE_RUN {
        1 => first: u32,
        2 => count: u32,
        3 => at: u32,
        /// The grid's width, or 0 for the tensor's own.
        5 => ct: u32,
    }
}

/// The write half of [`FILL_PAD`], on the writer: `[PAD_WRITE, value, first,
/// count, rows, cols, stage, rt]` + `A`, the same header and tensor. Each edge
/// tile `first..first + count`, as [`FILL_PAD`] numbers them, goes from its
/// slot at `stage` (the reader filled it) back to its place in `A`.
pub const PAD_WRITE: u32 = 0x17;
ops! {
    /// Which half of a padding a [`Pad`] heads.
    pub enum PadOp {
        Fill = FILL_PAD,
        Write = PAD_WRITE,
    }
}

words! {
    /// A [`FILL_PAD`]'s header, and a [`PAD_WRITE`]'s.
    pub struct Pad: enum PadOp {
        1 => value: u32,
        2 => first: u32,
        3 => count: u32,
        /// The valid rows of the last tile row, or 0 for all.
        4 => rows: u32,
        /// The valid columns of the last tile column, or 0 for all.
        5 => cols: u32,
        6 => stage: u32,
        /// The tensor's tile rows.
        7 => rt: u32,
    }
}

/// [`FILL_PAD`]'s edge tiles (`WRITE` false: each read into its slot and
/// filled) or [`PAD_WRITE`]'s (`WRITE` true: each written back from it).
pub(super) fn pad<const WRITE: bool>(
    rec: &[[u32; 8]],
    emit: &mut impl FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    let h = &rec[0];
    let (value, first, count) = (Pad::value(h), Pad::first(h), Pad::count(h));
    let (rows, cols, stage, rt) = (Pad::rows(h), Pad::cols(h), Pad::stage(h), Pad::rt(h));
    let (count, rt) = (extent(count)?, extent(rt)?);
    let a = tensor(rec, 1)?;
    if a.ct == 0 || rows > 31 || cols > 31 {
        return Err(super::error::LENGTH);
    }
    let (ragged_r, ragged_c) = (rows != 0, cols != 0);
    let along_row = if ragged_r { a.ct } else { 0 };
    let down_col = if ragged_c {
        rt - u32::from(ragged_r)
    } else {
        0
    };
    if first + count > along_row + down_col {
        return Err(super::error::LENGTH);
    }
    for n in 0..count {
        let e = first + n;
        let (i, j) = if e < along_row {
            (rt - 1, e)
        } else {
            (e - along_row, a.ct - 1)
        };
        let (channel, offset) = a.tile(i, j)?;
        let port = n % PORTS;
        let at = stage + n * TILE_SLOT as u32;
        if WRITE {
            emit(
                Move {
                    op: MoveOp::Write,
                    channel,
                    port,
                    offset: offset + TILE_DATA as u32,
                    l1: at + TILE_DATA as u32,
                    len: 4096,
                }
                .encode(),
            )?;
        } else {
            emit(
                Move {
                    op: MoveOp::Read,
                    channel,
                    port,
                    offset,
                    l1: at,
                    len: TILE_SLOT as u32,
                }
                .encode(),
            )?;
            let vr = if i == rt - 1 { rows } else { 0 };
            let vc = if j == a.ct - 1 { cols } else { 0 };
            emit(
                Fill {
                    op: FillOp::Words,
                    value,
                    valid: vr | vc << 8,
                    dst: at,
                }
                .encode(),
            )?;
        }
    }
    Ok(())
}
