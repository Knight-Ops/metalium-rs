//! A tensor as a record names it, and where its tiles lie.

use super::*;
use bitflags::bitflags;

/// A tensor as the mover addresses it: FP32 tiles in [`TILE_SLOT`] slots,
/// interleaved over `n` channels, row-major over a grid `ct` tiles wide --
/// tile `t` (counted from `first`, for a view) on `channels[t % n]` at slot
/// `t / n` of the region starting at `base` there. The same placement
/// `tt_kernels::tensor::Placement` keeps.
///
/// **By column** (`col_tiles != 0`, [`RefMarks::BY_COLUMN`]; `docs/guide/storage-formats.md`):
/// a weight stored for its decode readers and still read by any [`GATHER`]. Tile `t`
/// is row `r = t / ct` and column `c = t % ct` of the grid; column `c`'s `col_tiles` tiles are
/// consecutive slots on `channels[c % n]`, from slot `(c / n) * col_tiles` of the region there,
/// row `r` at slot `(c / n) * col_tiles + r`. The tiles are the same as interleaved ones; only
/// where they sit differs. Every other record refuses such a reference ([`MoverError::LAYOUT`]).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TensorRef {
    pub n: u8,
    pub channels: [u8; 8],
    pub base: [u32; 8],
    pub first: u32,
    pub ct: u32,
    /// `0`: interleaved. Otherwise laid by column, each column this many tiles long.
    pub col_tiles: u32,
    /// The bytes of each tile's slot in GDDR: `0` for [`TILE_SLOT`] (an FP32 tile), or
    /// [`BF16_TILE_SLOT`] for a tensor of BF16 tiles in slots of their own size. [`READ_RUN`],
    /// [`WRITE_RUN`], [`SCATTER`] and [`GATHER`] step and size their GDDR accesses by it (a BF16
    /// tile is read whole, its 2,112 bytes, and written as its 2,048 bytes of data); L1 keeps its
    /// [`TILE_SLOT`] stride, so a kernel's slots do not move. [`SELECT_ROWS`] reads one with
    /// [`SelectRowsFlags::BF16`]. Every other record, and the moves that work on FP32 datums
    /// ([`op::READ_TRANSPOSED`], [`op::READ_BROADCAST_COL`]), refuse a BF16 slot
    /// ([`MoverError::RANGE`]).
    pub slot: u32,
}

bitflags! {
    /// Word 4 of a tensor reference's first entry. [`Self::BY_COLUMN`] is the tensor's own
    /// ([`TensorRef::encode`]); the others are its reader's, added to the entry
    /// ([`Self::add_to`]). A reader passes over a mark that is not its own, and over a bit without
    /// a name.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    #[repr(transparent)]
    pub struct RefMarks: u32 {
        /// Retired: it marked a one-channel `B` laid out for its reader, in a two-copy weight
        /// layout (`docs/learnings/failed-approaches.md`), and nothing sets it. An interleaved `B`
        /// carrying it is read a tile at a time, the same bytes into the same slots the pieces
        /// moved, so the hot arm spends nothing on it; beside a `B` laid by column it is refused
        /// ([`MoverError::LAYOUT`]).
        const LAID_FOR_READER = 1;
        /// The tensor is laid by column ([`TensorRef::col_tiles`], in word 5).
        const BY_COLUMN = 2;
        /// Of a [`GATHER`]'s `B`: this reader takes `B` into L1 by column, tile `(kk, j)` at
        /// `b_at + (j * kt + kk) * slot`, rather than by row (`(kk * cols + j)`). Only for a `B`
        /// laid by column ([`Self::BY_COLUMN`]), untransposed and not resident: each of its columns
        /// is then one run in GDDR and in L1, read in large pieces ([`super::by_column::BSpan`]). A
        /// matmul whose pairs name `B` by column reads it so
        /// (`tt_kernels::matmul::slots_layout`); the sum's order is unchanged.
        const L1_BY_COLUMN = 4;
    }
}

impl RefMarks {
    /// The marks of the reference whose first entry is `entry`.
    pub const fn of(entry: &[u32; 8]) -> Self {
        Self::from_bits_retain(entry[4])
    }

    /// Mark the reference whose first entry is `entry` with these too.
    pub const fn add_to(self, entry: &mut [u32; 8]) {
        entry[4] |= self.bits();
    }
}

impl TensorRef {
    /// `[n, channels (four bits each), first, ct, marks, col_tiles, slot, 0]` and the bases:
    /// `marks` is [`RefMarks::BY_COLUMN`] for a tensor laid by column, else 0, as is `col_tiles`;
    /// `slot` is [`TensorRef::slot`] (0 for [`TILE_SLOT`]).
    pub fn encode(&self) -> [[u32; 8]; 2] {
        let mut packed = 0u32;
        for (i, c) in self.channels.iter().enumerate() {
            packed |= (u32::from(*c) & 0xF) << (4 * i);
        }
        let mut marks = RefMarks::empty();
        marks.set(RefMarks::BY_COLUMN, self.col_tiles != 0);
        [
            [
                u32::from(self.n),
                packed,
                self.first,
                self.ct,
                marks.bits(),
                self.col_tiles,
                self.slot,
                0,
            ],
            self.base,
        ]
    }

    /// The inverse of [`TensorRef::encode`]. `n` may be 0 only for a tensor
    /// that is never read (a record's absent operand); whether each channel is one
    /// the chip has is checked on every entry the tensor produces. Of word 4 only
    /// [`RefMarks::BY_COLUMN`] is the tensor's; the other bits are its reader's.
    pub fn decode(w: [[u32; 8]; 2]) -> Result<Self, MoverError> {
        let [m, base] = w;
        if m[0] > 8 || m[3] > MAX_EXTENT {
            return Err(MoverError::RANGE);
        }
        let col_tiles = if RefMarks::of(&m).contains(RefMarks::BY_COLUMN) {
            // A column of no tiles, or a grid of no columns, names nothing.
            if m[5] == 0 || m[5] > MAX_EXTENT || m[3] == 0 {
                return Err(MoverError::RANGE);
            }
            m[5]
        } else {
            0
        };
        // A slot is FP32's (0) or BF16's; a BF16 tensor is interleaved.
        if m[6] != 0 && (m[6] != BF16_TILE_SLOT as u32 || col_tiles != 0) {
            return Err(MoverError::RANGE);
        }
        let mut channels = [0u8; 8];
        for (i, c) in channels.iter_mut().enumerate() {
            *c = ((m[1] >> (4 * i)) & 0xF) as u8;
        }
        Ok(TensorRef {
            n: m[0] as u8,
            channels,
            base,
            first: m[2],
            ct: m[3],
            col_tiles,
            slot: m[6],
        })
    }

    /// The bytes of a tile's slot in GDDR ([`TensorRef::slot`]).
    pub const fn slot_bytes(&self) -> u64 {
        if self.slot == 0 {
            TILE_SLOT
        } else {
            self.slot as u64
        }
    }

    /// The bytes of a tile's data, after its [`crate::dm::TILE_DATA`] header: 4,096 for FP32, 2,048 for BF16.
    pub(super) const fn data_bytes(&self) -> u32 {
        if self.slot == 0 {
            4096
        } else {
            2048
        }
    }

    /// `(channel, offset)` of tile `(i, j)`'s slot, in FP32 slots: a [`GATHER`]'s (whose packed
    /// operands name their slot in its flags). [`READ_RUN`] and its kin step by the tensor's own
    /// ([`TensorRef::tile_in`] with [`TensorRef::slot_bytes`]).
    pub(super) fn tile(&self, i: u32, j: u32) -> Result<(u32, u32), MoverError> {
        self.tile_in(i, j, TILE_SLOT)
    }

    /// [`TensorRef::tile`] in slots of `slot` bytes.
    pub(super) fn tile_in(&self, i: u32, j: u32, slot: u64) -> Result<(u32, u32), MoverError> {
        if self.n == 0 {
            return Err(MoverError::RANGE);
        }
        let t = self.first + i * self.ct + j;
        let (s, c) = (t / u32::from(self.n), t % u32::from(self.n));
        let offset = u64::from(self.base[c as usize]) + u64::from(s) * slot;
        let offset = u32::try_from(offset).map_err(|_| MoverError::RANGE)?;
        Ok((u32::from(self.channels[c as usize]), offset))
    }
}

/// A walk along a tensor's tiles in their storage order ([`TensorRef`]'s channels in turn, a
/// slot further each round): what a gather's row steps ([`Sink::row`]).
pub struct Cursor<'a> {
    x: &'a TensorRef,
    slot: u32,
    c: u32,
}

impl TensorRef {
    /// [`TensorRef::tile`] for consecutive tiles of a row, from `(i, j)` on: one division to find
    /// the first, then each next is the next channel, its slot advancing when the channels wrap: a
    /// few cycles a tile, against a divide's 6-33 (`BabyRISCV/README.md`). The mover's gathers and
    /// scatters walk rows.
    pub(super) fn cursor(&self, i: u32, j: u32) -> Result<Cursor<'_>, MoverError> {
        if self.n == 0 {
            return Err(MoverError::RANGE);
        }
        let t = self.first + i * self.ct + j;
        let (slot, c) = (t / u32::from(self.n), t % u32::from(self.n));
        Ok(Cursor { x: self, slot, c })
    }
}

impl Cursor<'_> {
    /// The next tile's channel and offset, tiles `stride` bytes apart in a channel.
    #[inline(always)]
    pub fn next_with_slot(&mut self, stride: u64) -> Result<(u32, u32), MoverError> {
        let c = self.c as usize;
        let offset = u64::from(self.x.base[c]) + u64::from(self.slot) * stride;
        let offset = u32::try_from(offset).map_err(|_| MoverError::RANGE)?;
        let at = (u32::from(self.x.channels[c]), offset);
        self.c += 1;
        if self.c == u32::from(self.x.n) {
            self.c = 0;
            self.slot += 1;
        }
        Ok(at)
    }
}

pub(super) const PORTS: u32 = crate::dram::PORTS as u32;

/// Whether the reference at `rec[at]` carries [`RefMarks::LAID_FOR_READER`].
pub(super) fn laid_for_reader(rec: &[[u32; 8]], at: usize) -> bool {
    RefMarks::of(&rec[at]).contains(RefMarks::LAID_FOR_READER)
}

/// Whether the reference at `rec[at]` carries [`RefMarks::L1_BY_COLUMN`].
pub(super) fn l1_by_column(rec: &[[u32; 8]], at: usize) -> bool {
    RefMarks::of(&rec[at]).contains(RefMarks::L1_BY_COLUMN)
}

/// The reference at `rec[at]`, interleaved: every record but a [`GATHER`]'s `B` reads only
/// those, and refuses one laid by column ([`MoverError::LAYOUT`]) rather than misaddress it.
/// Its slots are FP32's: a BF16 slot ([`TensorRef::slot`]) is refused ([`MoverError::RANGE`]).
pub(super) fn tensor(rec: &[[u32; 8]], at: usize) -> Result<TensorRef, MoverError> {
    tensor_of(rec, at, false, false)
}

/// [`tensor`] in slots of either size: [`READ_RUN`], [`WRITE_RUN`] and [`SCATTER`]'s tensor.
pub(super) fn tensor_slotted(rec: &[[u32; 8]], at: usize) -> Result<TensorRef, MoverError> {
    tensor_of(rec, at, false, true)
}

/// The reference at `rec[at]` in either layout and slot: a [`GATHER`]'s operands.
pub(super) fn tensor_any(rec: &[[u32; 8]], at: usize) -> Result<TensorRef, MoverError> {
    tensor_of(rec, at, true, true)
}

/// Whether a [`GATHER`] operand's slot agrees with the one its format flags give it: a reference
/// that names no slot (0) takes the flags'; one that names BF16's must be read as BF16.
pub(super) fn slot_agrees(x: &TensorRef, slot: u64) -> bool {
    x.slot == 0 || x.slot_bytes() == slot
}

/// [`tensor`], [`tensor_slotted`] or [`tensor_any`]: one body (the B image's room).
#[inline(never)]
fn tensor_of(
    rec: &[[u32; 8]],
    at: usize,
    any: bool,
    slotted: bool,
) -> Result<TensorRef, MoverError> {
    let x = TensorRef::decode([rec[at], rec[at + 1]])?;
    if !any && (x.col_tiles != 0 || l1_by_column(rec, at)) {
        return Err(MoverError::LAYOUT);
    }
    if !slotted && x.slot != 0 {
        return Err(MoverError::RANGE);
    }
    Ok(x)
}
