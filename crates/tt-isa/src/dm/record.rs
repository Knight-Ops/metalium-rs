//! Op records: a whole op's mover work in a few list entries, expanded on the
//! tile.
//!
//! A plain list entry ([`super::Entry`]) moves or computes one tile, so a list
//! is as long as the op is big, and its bytes -- not the round trips -- were
//! what a GDDR op spent its host time on (the host's MMIO is uncached here,
//! `docs/learnings/ttsim-divergence.md` measurement M). A record names the tensors
//! instead ([`TensorRef`]: a handful of words for any size) and what to do with
//! them, and [`expand`] produces the entries the host used to send, one at a
//! time, for the mover to run as it ran them. The host expands every record
//! first too, so a record the mover would refuse is refused before it crosses
//! PCIe -- and `tt_kernels::tensor`'s tests hold the expansion to the list
//! builders it replaced, entry for entry.
//!
//! A record is a header entry, whose first word is one of the record ops
//! below, followed by two entries per tensor; [`len`] says how many entries in
//! all. Records sit in a list among plain entries, and a list never splits one.

use super::{op, BF16_TILE_SLOT, TILE_DATA, TILE_SLOT};

/// One matmul block's operands, GDDR -> L1: `[GATHER, flags, a_at, b_at, i0,
/// rows, j0, cols]` + `A` + `B`. Row `i` of the block's `A` tiles, `K` tile
/// `kk`, goes to `a_at + (i * kt + kk) * TILE_SLOT`; `K` tile `kk` of its
/// column `j` of `B` to `b_at + (kk * cols + j) * TILE_SLOT`. `flags`: bit 0
/// `A` is read transposed, bit 1 `B`, bits 8..=21 `kt` ([`gather_kt`]), bits 22-24 `A`'s format
/// ([`gather_a_format`]), bit 25 [`GATHER_A_RESIDENT`], bit 26 [`GATHER_B_UNPACK_TRANSPOSE`], bit
/// 27 [`GATHER_PREFETCH`], bit 28 [`GATHER_STREAM`], bits 29-31 `B`'s format ([`gather_b_format`]).
/// Bit 2 [`GATHER_B_RESIDENT`] (once packed BF16, retired). A packed operand's tiles
/// are slots of its format in GDDR and L1 alike: `B`'s ([`gather_b_format`]) at
/// `b_at + (kk * cols + j) * slot`, `A`'s ([`gather_a_format`]) at `a_at + (i * kt + kk) * slot`.
/// Bits 3-7 ([`gather_rows`], F32, `A` untransposed): `r`, 1..=16, the rows of
/// `A`'s last tile row of the block that the product uses, which is then read
/// as its datums up to row `r` of face 1 (one `1024 + 64 r`-byte read a tile:
/// face 0 whole, face 1's first `r` rows) instead of whole tiles. Its other
/// rows in L1 keep whatever they held, and face 0's rows past `r` hold `A`'s
/// padding; either reaches only the same rows of the output -- its padding,
/// then undefined. 0: whole tiles.
pub const GATHER: u32 = 0x10;
/// [`GATHER`]'s flag for a block whose `B` is already in its slots, [`GATHER_A_RESIDENT`]'s
/// mirror: only `A` is read, and `B`'s slots keep what they hold (a strip copied there from
/// another unit's L1 first, `tt_kernels::tile_op::reuse`). With [`GATHER_A_RESIDENT`] the record
/// reads nothing. Not with [`GATHER_PREFETCH`] or [`GATHER_STREAM`], whose reads are `B`'s.
/// Bit 2 was packed BF16 with its ragged lanes filled on the card, retired when any pair of edge
/// formats became one product (`docs/completed-plans/dataflow-compiler.md` F1d).
pub const GATHER_B_RESIDENT: u32 = 1 << 2;
/// [`GATHER`]'s flag for a block whose `A` is already in its slots: the same
/// unit's previous gather of the op read the same `A` block to the same `a_at`,
/// and nothing since wrote there (a product's later rounds on a unit, under one
/// staging). Only `B` is read; `A`'s slots keep what they hold.
pub const GATHER_A_RESIDENT: u32 = 1 << 25;
/// [`GATHER`]'s flag for a transposed `B` (bit 1) whose tiles the kernel's unpacker transposes:
/// tile `(kk, j)` of `op(B)` is `B`'s tile `(j, kk)` read as it lies (`op::READ`, not
/// `op::READ_TRANSPOSED`), so the mover moves whole tiles and transposes nothing. Refused
/// without bit 1. With a packed `B` only for BF16, each tile read whole from its own slot
/// (roadmap W1: a tied table's head `last @ table^T`, a BF16 cache's `q k^T`).
pub const GATHER_B_UNPACK_TRANSPOSE: u32 = 1 << 26;
/// [`GATHER`]'s flag for a prefetch: RISCV B issues the record's reads on
/// [`super::TXN_PREFETCH`], not its own ID, so nothing but an [`super::op::WAIT`] with
/// [`super::WAIT_PREFETCH`] waits for them, and they stay in flight under the ops queued after
/// them on the unit. The reads are the record's as without it.
pub const GATHER_PREFETCH: u32 = 1 << 27;
/// [`GATHER`]'s flag for a weight stream: one of the many units of a product that streams its
/// weights reads its share. RISCV B issues the record's reads at [`super::STREAM_CAP`] in flight,
/// not its own cap: a low cap evens out the NoC's service between the units reading together
/// (`docs/completed-plans/decode-to-bandwidth.md` Phase 8, "The stream's rate"). The reads are the
/// record's as without it. Not with [`GATHER_PREFETCH`], whose reads have a cap of their own.
pub const GATHER_STREAM: u32 = 1 << 28;
/// [`GATHER`]'s bits 29-31: the format of a packed `B` beside an FP32 `A`, by code
/// ([`GATHER_FORMATS`]). Code 0 is an FP32 `B` in [`TILE_SLOT`]s. Any other code names a
/// weight stored in fewer bytes: `B`'s tiles are images of that format in GDDR slots of
/// [`crate::format::TileFormat::slot_bytes`], each read whole into an L1 slot of the same size
/// (`b_at + (kk * cols + j) * slot`: more tiles in a ring than an FP32 `B`'s,
/// `docs/completed-plans/bf16-weight-storage.md` A5b), where the kernel unpacks it in its own format
/// (`tt_kernels::matmul::SrcRoute::Tf32WithB`). A packed `B` is untransposed only (not bit 1),
/// but for BF16 transposed by the kernel ([`GATHER_B_UNPACK_TRANSPOSE`]); with every other flag, and in a [`PrefetchCursor`], as an FP32 `B` is. Its tensor's padding is
/// the writer's (zero for a stored weight): nothing is filled.
pub const GATHER_B_FORMAT_SHIFT: u32 = 29;
/// [`GATHER`]'s bits that hold `B`'s format code.
pub const GATHER_B_FORMAT_MASK: u32 = 0b111 << GATHER_B_FORMAT_SHIFT;
/// [`GATHER`]'s bits 22-24: the format of a packed `A`, by code ([`GATHER_FORMATS`]), as bits
/// 29-31 name `B`'s. Code 0 is an FP32 `A` in [`TILE_SLOT`]s. Any other code names an operand
/// stored in fewer bytes: `A`'s tiles are images of that format in GDDR slots of
/// [`crate::format::TileFormat::slot_bytes`], each read whole into an L1 slot of the same size
/// (`a_at + (i * kt + kk) * slot`), where the kernel unpacks it in its own format
/// (`docs/learnings/dataflow-compiler.md` §4: one product for every edge format). A packed `A` is
/// untransposed only (not bit 0), read as whole tiles (not [`gather_rows`]), and not with packed
/// BF16 (bit 2). Its tensor's padding is the writer's: nothing is filled.
pub const GATHER_A_FORMAT_SHIFT: u32 = 22;
/// [`GATHER`]'s bits that hold `A`'s format code.
pub const GATHER_A_FORMAT_MASK: u32 = 0b111 << GATHER_A_FORMAT_SHIFT;
/// The operand formats a [`GATHER`] names, by code, for `A` and `B` alike
/// (`docs/learnings/dataflow-compiler.md` §4: a format is an edge's, and its slot is its
/// descriptor's).
pub const GATHER_FORMATS: [crate::tile::L1Format; 5] = {
    use crate::tile::L1Format as F;
    [F::Fp32, F::Bf16, F::Bfp8, F::Bfp4, F::Bfp2]
};
/// [`GATHER_FORMATS`]' code of `format`, or `None` for a format a gather cannot read.
const fn gather_format_code(format: crate::tile::L1Format) -> Option<u32> {
    let mut code = 0;
    while code < GATHER_FORMATS.len() {
        if GATHER_FORMATS[code] as u32 == format as u32 {
            return Some(code as u32);
        }
        code += 1;
    }
    None
}
/// The format [`GATHER_FORMATS`] gives the code in `flags` under `mask` at `shift`, or a refusal
/// for a code no format has.
const fn gather_tile_format(
    flags: u32,
    mask: u32,
    shift: u32,
) -> Result<crate::format::TileFormat, u32> {
    let code = ((flags & mask) >> shift) as usize;
    if code >= GATHER_FORMATS.len() {
        return Err(super::error::RANGE);
    }
    Ok(crate::format::TileFormat::new(GATHER_FORMATS[code]))
}
/// [`GATHER`]'s flags for a `B` of `format`, or `None` for a format a gather cannot read.
pub const fn gather_b_format(format: crate::tile::L1Format) -> Option<u32> {
    match gather_format_code(format) {
        Some(code) => Some(code << GATHER_B_FORMAT_SHIFT),
        None => None,
    }
}
/// [`GATHER`]'s flags for an `A` of `format`, or `None` for a format a gather cannot read.
pub const fn gather_a_format(format: crate::tile::L1Format) -> Option<u32> {
    match gather_format_code(format) {
        Some(code) => Some(code << GATHER_A_FORMAT_SHIFT),
        None => None,
    }
}
/// The format of [`GATHER`]'s `B` under `flags`, or a refusal for a code no format has.
pub const fn gather_b_tile_format(flags: u32) -> Result<crate::format::TileFormat, u32> {
    gather_tile_format(flags, GATHER_B_FORMAT_MASK, GATHER_B_FORMAT_SHIFT)
}
/// The format of [`GATHER`]'s `A` under `flags`, or a refusal for a code no format has.
pub const fn gather_a_tile_format(flags: u32) -> Result<crate::format::TileFormat, u32> {
    gather_tile_format(flags, GATHER_A_FORMAT_MASK, GATHER_A_FORMAT_SHIFT)
}
/// Whether [`GATHER`]'s `B` is packed (any format but FP32).
pub const fn gather_b_packed(flags: u32) -> bool {
    flags & GATHER_B_FORMAT_MASK != 0
}
/// Whether [`GATHER`]'s `A` is packed (any format but FP32).
pub const fn gather_a_packed(flags: u32) -> bool {
    flags & GATHER_A_FORMAT_MASK != 0
}
/// Whether `flags` name a transposed packed `B` that a [`GATHER`] refuses: one is read only as
/// BF16, as it lies, for the kernel's unpacker to transpose ([`GATHER_B_UNPACK_TRANSPOSE`]; a BF16
/// face is moved to `SrcA` as is and transposed there as an FP32 one is, roadmap W1).
const fn gather_b_transpose_refused(flags: u32) -> bool {
    gather_b_packed(flags)
        && flags & 2 != 0
        && (flags & GATHER_B_UNPACK_TRANSPOSE == 0 || flags & GATHER_B_FORMAT_MASK != GATHER_B_BF16)
}
/// [`GATHER`]'s flags for a `B` stored BF16 (a weight in half the bytes) beside an FP32 `A`:
/// [`gather_b_format`] of BF16, code 1.
pub const GATHER_B_BF16: u32 = 1 << GATHER_B_FORMAT_SHIFT;
const _: () = assert!(matches!(
    gather_b_format(crate::tile::L1Format::Bf16),
    Some(GATHER_B_BF16)
));
/// [`GATHER`]'s flag bits that are not `kt`.
const GATHER_FLAG_BITS: u32 = GATHER_A_RESIDENT
    | GATHER_B_UNPACK_TRANSPOSE
    | GATHER_PREFETCH
    | GATHER_STREAM
    | GATHER_B_FORMAT_MASK
    | GATHER_A_FORMAT_MASK
    | 0xff;

/// `B`'s slot under `flags`, in GDDR and L1 alike, and each read's length: its format's
/// ([`gather_b_tile_format`]), [`TILE_SLOT`] for an FP32 `B`.
const fn gather_b_slot(flags: u32) -> Result<u64, u32> {
    match gather_b_tile_format(flags) {
        Ok(format) => Ok(format.slot_bytes()),
        Err(e) => Err(e),
    }
}

/// `A`'s slot under `flags`, as [`gather_b_slot`] is `B`'s; and a refusal for a packed `A` with
/// what only an FP32 `A` takes: a transposed read (bit 0), thin rows ([`gather_rows`]).
const fn gather_a_slot(flags: u32) -> Result<u64, u32> {
    if gather_a_packed(flags) && (flags & 1 != 0 || (flags >> GATHER_ROWS_SHIFT) & 0x1f != 0) {
        return Err(super::error::RANGE);
    }
    match gather_a_tile_format(flags) {
        Ok(format) => Ok(format.slot_bytes()),
        Err(e) => Err(e),
    }
}

/// A prefetch [`GATHER`]'s reads one at a time: a record with [`GATHER_PREFETCH`] and
/// [`GATHER_A_RESIDENT`] reads only `B`, tile by tile, and a mover can issue them while it would
/// otherwise wait (`docs/completed-plans/decode-to-bandwidth.md` Phase 8, the prefetch pump). Its entries,
/// in order, are exactly what [`expand_reads`] gives the record, and it refuses what that
/// refuses, as soon as [`PrefetchCursor::new`] or the first [`PrefetchCursor::next`] would.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefetchCursor {
    b: TensorRef,
    b_at: u32,
    kt: u32,
    cols: u32,
    j0: u32,
    /// `B` read as it lies, transposed by the kernel ([`GATHER_B_UNPACK_TRANSPOSE`]).
    unpacked: bool,
    /// `B`'s slot in GDDR and L1, and each read's length ([`gather_b_format`]).
    slot: u32,
    /// A one-channel `B`, read in large pieces ([`BSpan`]), as [`expand_reads`] reads it.
    span: Option<BSpan>,
    next: u32,
}

impl PrefetchCursor {
    /// The cursor of `rec`, or `None` for a record that is not a resident-`A` prefetch
    /// [`GATHER`] (it expands as any record does). The checks are [`expand_reads`]'s, in its
    /// order, up to its first read of `B`.
    pub fn new(rec: &[[u32; 8]]) -> Result<Option<Self>, u32> {
        let h = rec[0];
        if h[0] != GATHER
            || h[1] & GATHER_PREFETCH == 0
            || h[1] & GATHER_A_RESIDENT == 0
            || rec.len() != len(GATHER)
        {
            return Ok(None);
        }
        let [_, flags, _, b_at, _, rows, j0, cols] = h;
        let (a_t, b_t, kt) = (flags & 1 != 0, flags & 2 != 0, extent(gather_kt(flags))?);
        if flags & GATHER_B_RESIDENT != 0 {
            return Err(super::error::RANGE);
        }
        let unpacked = flags & GATHER_B_UNPACK_TRANSPOSE != 0;
        if unpacked && !b_t {
            return Err(super::error::RANGE);
        }
        let slot = gather_b_slot(flags)? as u32;
        if gather_b_transpose_refused(flags) {
            return Err(super::error::RANGE);
        }
        gather_a_slot(flags)?;
        if (b_t && !unpacked) || flags & GATHER_STREAM != 0 {
            return Err(super::error::RANGE);
        }
        let (_, cols) = (extent(rows)?, extent(cols)?);
        let (_, b) = (tensor_any(rec, 1)?, tensor_any(rec, 3)?);
        if !slot_agrees(&b, slot as u64) {
            return Err(super::error::RANGE);
        }
        let span = gather_span(rec, &b, flags, b_at, kt, j0, cols, slot)?;
        let thin = (flags >> GATHER_ROWS_SHIFT) & 0x1f;
        if thin > 16 || (thin != 0 && a_t) {
            return Err(super::error::RANGE);
        }
        Ok(Some(PrefetchCursor {
            b,
            b_at,
            kt,
            cols,
            j0,
            unpacked,
            slot,
            span,
            next: 0,
        }))
    }

    /// Reads in all.
    fn reads(&self) -> u32 {
        match &self.span {
            Some(s) => s.count(),
            None => self.kt * self.cols,
        }
    }

    /// Reads not yet given.
    pub fn left(&self) -> u32 {
        self.reads() - self.next
    }
}

/// Each read in turn (a refusal where [`expand_reads`] would refuse), then `None`.
impl Iterator for PrefetchCursor {
    type Item = Result<[u32; 8], u32>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.reads() {
            return None;
        }
        if let Some(span) = &self.span {
            let read = span.read_by_column(&self.b, self.next);
            self.next += 1;
            return Some(Ok(read));
        }
        let (kk, j) = (self.next / self.cols, self.next % self.cols);
        self.next += 1;
        let at = if self.unpacked {
            self.b.tile_in(self.j0 + j, kk, self.slot as u64)
        } else {
            self.b.tile_in(kk, self.j0 + j, self.slot as u64)
        };
        Some(at.map(|(ch, off)| {
            [
                super::op::READ,
                ch,
                (kk + self.j0 + j) % PORTS,
                off,
                self.b_at + (kk * self.cols + j) * self.slot,
                self.slot,
                0,
                0,
            ]
        }))
    }
}

/// [`GATHER`]'s `kt`, from its flags: bits 8..=21, at most 16,383 tiles.
pub const fn gather_kt(flags: u32) -> u32 {
    (flags & !GATHER_FLAG_BITS) >> 8
}
/// Where [`GATHER`]'s `r` sits in its flags.
pub const GATHER_ROWS_SHIFT: u32 = 3;

/// [`GATHER`]'s flag bits for `A`'s last tile row read as its first `r` rows
/// (`0`: whole tiles).
pub const fn gather_rows(r: u32) -> u32 {
    r << GATHER_ROWS_SHIFT
}
/// One matmul block's outputs, L1 -> GDDR: `[SCATTER, out_at, out_stride, i0,
/// rows, j0, cols, 0]` + `C`. Output `(i, j)`'s datums are at `out_at + (i *
/// cols + j) * out_stride`.
pub const SCATTER: u32 = 0x11;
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
/// A run of whole tiles, GDDR -> L1: `[READ_RUN, first, count, at, flags, ct,
/// 0, 0]` + `X`. Tiles `first..first + count`, row-major over a grid `ct`
/// tiles wide (the output's; `X`'s own when it is not a broadcast), each into
/// the next tile slot from `at`. `flags` bit 0: `X` is one tile row broadcast
/// down -- tile `(0, j)` read for every `(i, j)` -- which is how a `[1, n]`
/// bias meets a `[m, n]` tensor; bit 1: `X` is one tile column broadcast
/// across -- tile `(i, 0)` read, its column 0 copied into every column
/// ([`op::READ_BROADCAST_COL`]) -- how a `[m, 1]` tensor meets one; bit 2:
/// the run counts column-major, down a grid `rt` tiles tall (word 6) -- tile
/// `n` is `((first + n) % rt, (first + n) / rt)` -- which is the order a
/// reduction over rows reads a column of tiles in; bit 3: each tile `(i, j)`
/// of the run is `X`'s tile `(j, i)` transposed ([`op::READ_TRANSPOSED`]) --
/// a block of `X` read as its transpose, for a block copy (not with bits
/// 0-2); bit 4, with bit 1: tile `(i, 0)` read as it lies ([`op::READ`]), its
/// column 0 left for the kernel to broadcast ([`READ_RUN_COL_AS_IT_LIES`]).
pub const READ_RUN: u32 = 0x15;
/// [`READ_RUN`]'s flags for a `[m, 1]` tensor met by a `[m, n]` one whose kernel
/// broadcasts column 0 itself: tile `(i, 0)` for every `(i, j)`, read plainly.
pub const READ_RUN_COL_AS_IT_LIES: u32 = 2 | 16;
/// A run of whole tiles' datums, L1 -> GDDR: `[WRITE_RUN, first, count, at,
/// 0, 0, 0, 0]` + `X`. Slot `n` from `at` (its datums, past the header) to
/// tile `first + n` of `X`, row-major. What a kernel's packer wrote goes back.
pub const WRITE_RUN: u32 = 0x16;
/// The write half of [`FILL_PAD`], on the writer: `[PAD_WRITE, value, first,
/// count, rows, cols, stage, rt]` + `A`, the same header and tensor. Each edge
/// tile `first..first + count`, as [`FILL_PAD`] numbers them, goes from its
/// slot at `stage` (the reader filled it) back to its place in `A`.
pub const PAD_WRITE: u32 = 0x17;
/// Whole rows of a table, chosen by indices already in L1, GDDR -> L1:
/// `[SELECT_ROWS, idx_at, count, bound, j0, cols, stage_at, flags]` + `X`.
/// The slot at `idx_at` holds one tile of I32 indices, in tile row 0 (a
/// `[1, n]` index tensor's tile): index `r` is the datum at `(0, r)`. Row `q`
/// of a slot is read as row 0 of one `idx_at` moved by that row's place in
/// the face layout, `(q / 16 * 512 + q % 16 * 16) * 4` bytes, which is how a
/// `[taps, n]` index tensor gives each tap its own row
/// (`tt_kernels::index::select_taps_jobs`, a convolution's im2col). For each
/// of the first `count` (1..=32) indices `v`, row `v` of `X` (a table of
/// `bound` rows) goes to row `r` of the output tile, for tile columns
/// `j0..j0 + cols` of `X`, into the slot `j - j0` from `stage_at` -- two
/// 64-byte face-row reads a tile column, as `tensor::gather_rows` makes them,
/// except that the source tile is found here, from the index the card holds.
/// The mover refuses an index at or past `bound` ([`super::error::DOMAIN`])
/// before it issues a read, the contract of [`op::INDEX_PICK`] (which reads
/// the index as `u32`, so a negative one is refused too). Rows `count..32` of
/// each output tile are left as the slot held them.
///
/// `flags` is `0` for 32-bit datums (F32, I32, Bool), or [`SELECT_ROWS_BF16`] with an aside
/// region for a table of BF16 slots (roadmap W1, the BF16 embedding lookup). A BF16 face-row is 32
/// bytes, so a source row and its output row are congruent mod 64 (what a GDDR read needs) only
/// when their face-rows have the same parity, which the index decides: such a row is read where it
/// goes, and any other into the aside region, at `aside + ((j * count + r) * 2 + h) * 64 +
/// from % 64`, then moved to its place by one [`op::COPY_HALFWORDS`] of 16 datums once every read
/// is issued (B waits for the reads before its first copy). The aside region is
/// `(flags >> SELECT_ROWS_ASIDE_SHIFT) * 64`, `cols x count x 128` bytes of the data arena.
/// The output tiles are BF16 tiles at the FP32 slots' stride from `stage_at`.
///
/// With [`select_rows_block`] in its flags an index names a **block** of 2, 4, 8 or 16 rows, aligned
/// to its size: `count` blocks (their rows at most 32), `bound` of them, block `v`'s rows `v` times
/// the size and on, going to the output tile's rows in order. Such rows are one piece of a face, so
/// each is one read of `size x 64` bytes a face (32 a row of BF16, which needs no aside region: two
/// rows or more keep every address's place mod 64).
///
/// The slots are not checked against the data arena here (the mover's image has
/// no room for it; `tt_kernels::index::select_rows_jobs` places them from its
/// plan and refuses any outside it); each read's L1 range is checked as any
/// read's is.
///
/// The one record whose expansion depends on L1 data: the reader the caller
/// gives [`expand_reads`] says what an index word holds. The host's
/// [`expand`] has no L1, reads every index as `0` and so checks the record's
/// geometry (alignment, range) and nothing about the indices.
pub const SELECT_ROWS: u32 = 0x18;
/// [`SELECT_ROWS`]'s flag for a table of BF16 slots: 32-byte face-rows, some moved through the
/// aside region its flags name ([`SELECT_ROWS_ASIDE_SHIFT`]).
pub const SELECT_ROWS_BF16: u32 = 1;
/// [`SELECT_ROWS`]'s flag for a table whose rows are laid dense
/// (`tt_kernels::index::dense_rows_jobs`): row `v` of the table is tile row `v` of `X`, its
/// 32-bit datums in order, 1,024 a slot. `j0` is then the slot (the tile column of `X`), and the
/// flags from [`SELECT_ROWS_ASIDE_SHIFT`] up the first of its `cols` columns of 32 datums
/// (`at + cols <= 32`); index `r`'s are one read of `cols x 128` bytes to `stage_at + r x cols x
/// 128`, a row-major block for [`op::TILIZE`] (`stage_at` its first datum, `TILE_DATA` mod 64 as
/// the slots' datums are). The host works out the slot, which keeps the mover's code small (`dm_b`
/// with the profile's stamps has little room).
///
/// With [`SELECT_ROWS_BF16`] the table's slots are BF16 ones and every length above is half: a whole
/// slot is one read of 2,048 bytes. No other flag bit goes with it, and neither form has an aside
/// region: a dense row's place mod 64 is its column's, not its index's.
pub const SELECT_ROWS_DENSE: u32 = 2;

/// Whether a [`SELECT_ROWS`] record's flags are [`SELECT_ROWS_DENSE`]'s (its upper bits a
/// column, not an aside region).
pub const fn select_rows_dense(flags: u32) -> bool {
    flags & ((1 << SELECT_ROWS_ASIDE_SHIFT) - 1) & !SELECT_ROWS_BF16 == SELECT_ROWS_DENSE
}

/// The indices whose rows lie in one tile row of the tensor of an indexed record (`head`
/// [`SELECT_ROWS`] or [`SCATTER_ROWS`]) with these flags: 32 rows in face order, or as many as a
/// slot holds dense. (A [`select_rows_block`] index is counted as its rows are.)
pub const fn indices_a_tile_row(head: u32, flags: u32) -> u32 {
    if head == SELECT_ROWS && select_rows_dense(flags) {
        1
    } else if head == SCATTER_ROWS && flags & SCATTER_ROWS_DENSE != 0 {
        1 << (flags >> SCATTER_ROWS_DENSE_SHIFT)
    } else {
        32
    }
}
/// [`SELECT_ROWS`]'s flags bits from which the aside region's address, in 64-byte units, is held
/// (with [`SELECT_ROWS_BF16`]; no other bit is defined).
pub const SELECT_ROWS_ASIDE_SHIFT: u32 = 8;
/// [`SELECT_ROWS`]'s flags bits that hold the base-2 logarithm of an index's rows, 0 for one row.
const SELECT_ROWS_BLOCK_SHIFT: u32 = 4;
const SELECT_ROWS_BLOCK: u32 = 7 << SELECT_ROWS_BLOCK_SHIFT;

/// [`SELECT_ROWS`]'s flags for indices of `rows` rows each: 1, 2, 4, 8 or 16.
pub const fn select_rows_block(rows: u32) -> u32 {
    assert!(rows.is_power_of_two() && rows <= 16);
    rows.trailing_zeros() << SELECT_ROWS_BLOCK_SHIFT
}
/// A run of consecutive words of one role's mailbox: `[POKE_RUN, address,
/// count, v0, v1, v2, v3, v4]` + `[v5, ..., v12]`, `count` in
/// `1..=`[`POKE_RUN_MAX`], the values past `count` zero. The same words
/// [`op::POKE`] writes one at a time and in the same order, so a descriptor
/// goes in two records (the live handshake words, `generation` and `ack`,
/// divide it) instead of seventeen entries, each of which fences. Neither a
/// GDDR read nor a write: RISCV B runs it, NC refuses it as a direction it
/// does not serve.
pub const POKE_RUN: u32 = 0x19;
/// Words one [`POKE_RUN`] carries: five in its header, eight in the entry after it.
pub const POKE_RUN_MAX: usize = 13;
/// Whole rows written over a tensor's rows chosen by indices already in L1,
/// L1 -> GDDR: [`SELECT_ROWS`] the other way, on the writer. `[SCATTER_ROWS,
/// idx_at, count, bound, j0, cols, stage_at, flags]` + `X`. For each of the
/// first `count` (1..=32) indices `v` (index `r` at `(0, r)` of the slot at
/// `idx_at`, or at `(r, 0)` with [`SCATTER_ROWS_COLUMN`]: an `[n, 1]` index
/// tensor's tile), row `r` of the slots `j - j0` from `stage_at` goes to row
/// `v` of `X` (a tensor of `bound` rows), for tile columns `j0..j0 + cols` --
/// two 64-byte face-row writes a tile column, as `tensor::write_rows` makes
/// them, except that the destination is found here, from the index the card
/// holds. Every other datum of `X` is left as it was.
///
/// An index at or past `bound`, or a negative one (read as `u32`), is
/// [`super::error::DOMAIN`] before any write is issued. When two of the
/// record's indices name one row, **the later one's row is written** and the
/// earlier one's is not: writes to one address through different ports are not
/// ordered, so the record, not the NoC, decides. Between records the writer's
/// credit pop waits for its writes (`Action::Pop`), so a later batch's row
/// lands after an earlier batch's.
///
/// `flags`: [`SCATTER_ROWS_COLUMN`], and a range of the indices to write
/// ([`scatter_rows_range`]): only the rows `r` in it are written, while a
/// repeated row is still written only from the last of all `count` indices,
/// so records that split one batch's indices between them write each address
/// once, from the same index one record would (a row's writer is the record
/// whose range holds its last index). With [`SCATTER_ROWS_BF16`], `X` and the
/// staged tiles are BF16 (`X` naming its BF16 slots, the staged ones at their
/// FP32 stride): two 32-byte face-row writes a tile column, which need no
/// aside region (a write's addresses need only 16-byte congruence, and every
/// BF16 face-row sits at 16 or 48 mod 64). Any other bit is
/// [`super::error::RANGE`].
///
/// **A whole tile row:** when all 32 indices are written by this record (32 of
/// them and no range short of all) and they are `v0, v0 + 1, ..., v0 + 31`
/// with `v0` a multiple of 32, the staged tiles are the destination tiles of
/// tile row `v0 / 32` row for row, so each tile column is one write of its data
/// (4,096 bytes, or 2,048 BF16) instead of 64 face-row writes: the same bytes
/// to the same addresses (a prefill chunk's keys or values into a
/// position-major cache, whose start the card holds). Decided per record from
/// the indices read here, so a trace replayed at other indices takes whichever
/// form those make. As with [`SELECT_ROWS`], the
/// slots are not checked against the data arena here
/// (`tt_kernels::index::scatter_rows_jobs` places them from its plan); each
/// write's L1 range is checked as any write's is. The host's [`expand`] reads
/// every index as `0`, so it checks the geometry only.
pub const SCATTER_ROWS: u32 = 0x1A;
/// One matmul block's operands with `B` moved by an index already in L1, GDDR -> L1: a
/// [`GATHER`]'s header, `A` and `B`, then `[idx_at, r, block, bound, mode, skip, 0, 0]`. The mover
/// reads `v`, index `r` (`0..32`) of the I32 tile at `idx_at` (the datum at `(0, r)`, as
/// [`SELECT_ROWS`] reads its indices), refuses `v >= bound` ([`super::error::DOMAIN`]) before any
/// read, and expands the [`GATHER`] with `B` moved by `v` blocks of `block` tiles:
///
/// - [`GATHER_INDEXED_COLUMNS`]: `B`'s first column `j0` becomes `v block + j0`. The record's columns
///   lie in one block (`j0 + cols <= block`), and the moved ones in `B` (`<= B`'s `ct`).
/// - [`GATHER_INDEXED_ROWS`]: `B`'s first tile (its reference's `first`) moves down `v block`
///   tile rows. The record's `K` tiles lie in one block (`first / ct + kt <= block`); with `B`
///   transposed, its columns do (`first / ct + j0 + cols <= block`): op(B)'s tile `(kk, j)` is
///   `B`'s `(j0 + j, kk)`.
///
/// A mixture-of-experts layer's routed products (`docs/completed-plans/sparse-moe.md`): `[1, hidden] @
/// [hidden, experts ff]`'s column blocks, or `[experts ff, hidden]`'s row blocks, at the experts a
/// top-k on the card chose; and attention's keys and values at a block of positions the card
/// chose (a sliding layer's window, `docs/plans/inkling-codesign-loop/slice-8-attention.md` item 3),
/// the keys `B` transposed by the unpacker. Everything else is the [`GATHER`]'s: its flags, checks,
/// reads and L1 slots. `B` is read from GDDR, and not by a prefetch (its reads are issued here,
/// after the index is read): [`GATHER_B_RESIDENT`] and [`GATHER_PREFETCH`] are
/// [`super::error::RANGE`], and so is bit 1 (`B` transposed) but with
/// [`GATHER_B_UNPACK_TRANSPOSE`] (its tiles read as they lie) in [`GATHER_INDEXED_ROWS`]. As [`SELECT_ROWS`], the host's [`expand`] reads the index as `0`, and
/// [`expand_reads`] reads it with the caller's reader.
///
/// **Skipped blocks** (word 5 of the sixth row, `skip`; 0: none, every index below `bound` read;
/// `docs/plans/operand-reuse.md` R1): an index at or past `skip` (`1..=bound`) names a block
/// that holds no work -- a grouped product's page of no tokens -- and the record reads **nothing**,
/// neither `A` nor `B` (the [`GATHER`] with [`GATHER_A_RESIDENT`] and [`GATHER_B_RESIDENT`],
/// [`GATHER_STREAM`] cleared), refusing nothing: the slots keep whatever they hold, and the
/// kernels that read them compute rows nobody reads. Its geometry is still checked as block 0's.
/// A `skip` past `bound` is [`super::error::RANGE`].
pub const GATHER_INDEXED: u32 = 0x1B;
/// [`GATHER_INDEXED`]'s mode: the index moves `B`'s columns.
pub const GATHER_INDEXED_COLUMNS: u32 = 0;
/// [`GATHER_INDEXED`]'s mode: the index moves `B`'s tile rows.
pub const GATHER_INDEXED_ROWS: u32 = 1;

/// [`GATHER_INDEXED`] as the [`GATHER`] its index makes (`index` reads an L1 word), or its
/// refusal before any read. [`expand`] and [`expand_reads`] resolve one so; [`expand_reads_into`]'s
/// caller resolves it first (the B mover, in its own copy of the record), so the expansion's code,
/// every model's gathers among it, is the same with or without it.
pub fn indexed_gather(
    rec: &[[u32; 8]],
    index: &mut impl FnMut(u32) -> u32,
) -> Result<[[u32; 8]; 5], u32> {
    if rec.len() != len(GATHER_INDEXED) || rec[0][0] != GATHER_INDEXED {
        return Err(super::error::OP);
    }
    let [idx_at, r, block, bound, mode, skip, w6, w7] = rec[5];
    if w6 | w7 != 0 || mode > GATHER_INDEXED_ROWS || r >= 32 {
        return Err(super::error::RANGE);
    }
    if block == 0 || block > MAX_EXTENT || bound == 0 || bound > MAX_EXTENT {
        return Err(super::error::LENGTH);
    }
    if skip > bound {
        return Err(super::error::RANGE);
    }
    let flags = rec[0][1];
    // A transposed `B` only as the unpacker transposes it (its tiles read as they lie) and moved by
    // rows: its tile rows are op(B)'s columns, `j0..j0 + cols` (attention's keys, a block of
    // positions at the offset the index names).
    let b_t = flags & 2 != 0;
    if flags & (GATHER_B_RESIDENT | GATHER_PREFETCH) != 0
        || b_t && (flags & GATHER_B_UNPACK_TRANSPOSE == 0 || mode != GATHER_INDEXED_ROWS)
    {
        return Err(super::error::RANGE);
    }
    let v = index(idx_at + TILE_DATA as u32 + (r / 16 * 256 + r % 16) * 4);
    // A skipped block: block 0's geometry checked below, then nothing read.
    let skipped = skip != 0 && v >= skip;
    if v >= bound && !skipped {
        return Err(super::error::DOMAIN);
    }
    let v = if skipped { 0 } else { v };
    // Both at most 2^16: the product fits.
    let shift = v * block;
    let mut g = [rec[0], rec[1], rec[2], rec[3], rec[4]];
    g[0][0] = GATHER;
    // `B`'s reference: `[n, channels, first, ct, ..]`, its words moved in place so the marks
    // a reader sets on it stay.
    let (first, ct) = (g[3][2], g[3][3]);
    if mode == GATHER_INDEXED_COLUMNS {
        let (j0, cols) = (g[0][6], g[0][7]);
        let moved = j0.checked_add(cols).filter(|&end| end <= block);
        if moved
            .and_then(|end| end.checked_add(shift))
            .is_none_or(|end| end > ct)
        {
            return Err(super::error::RANGE);
        }
        g[0][6] = j0 + shift;
    } else {
        let rows = if b_t {
            g[0][6].checked_add(g[0][7]).ok_or(super::error::RANGE)?
        } else {
            gather_kt(flags)
        };
        if ct == 0 || (first / ct).checked_add(rows).is_none_or(|end| end > block) {
            return Err(super::error::RANGE);
        }
        g[3][2] = shift
            .checked_mul(ct)
            .and_then(|s| s.checked_add(first))
            .ok_or(super::error::RANGE)?;
    }
    if skipped {
        // Nothing read: `A` and `B` both stand as their slots hold them.
        g[0][1] = (flags | GATHER_A_RESIDENT | GATHER_B_RESIDENT) & !GATHER_STREAM;
    }
    Ok(g)
}

/// [`SCATTER_ROWS`]'s indices are a column, `(r, 0)` of the slot: an `[n, 1]`
/// index tensor, read where it is with no repack.
pub const SCATTER_ROWS_COLUMN: u32 = 1 << 1;
/// [`SCATTER_ROWS`]'s flag for a tensor of BF16 slots (a BF16 KV cache): 32-byte face-rows.
pub const SCATTER_ROWS_BF16: u32 = 1;
/// [`SCATTER_ROWS`]'s flag for a tensor whose slots hold rows laid dense, `2^k` rows of
/// `1,024 / 2^k` datums each ([`scatter_rows_dense`]; `tt_kernels::blocks`, a cache of blocks of
/// positions): index `v` names row `v % 2^k` of the slots of tile row `v / 2^k`. Row `r`'s part for
/// slot `j0 + j` is staged at `stage_at + (r x cols + j) x len`, `len` a part's bytes (4,096 / 2^k,
/// or half with [`SCATTER_ROWS_BF16`]), and is one write. Ranges and repeated indices are as in face
/// order.
pub const SCATTER_ROWS_DENSE: u32 = 1 << 2;
/// [`SCATTER_ROWS`]'s flags bits from which a dense tensor's `k` is held.
const SCATTER_ROWS_DENSE_SHIFT: u32 = 24;

/// [`SCATTER_ROWS`]'s flags for a tensor of `rows` rows a slot laid dense: 1, 2, 4, 8 or 16.
pub const fn scatter_rows_dense(rows: u32) -> u32 {
    assert!(rows.is_power_of_two() && rows <= 16);
    SCATTER_ROWS_DENSE | rows.trailing_zeros() << SCATTER_ROWS_DENSE_SHIFT
}
/// The bits of a [`SCATTER_ROWS`] index range ([`scatter_rows_range`]).
const SCATTER_ROWS_RANGE: u32 = 0x3f << 8 | 0x3f << 16;

/// [`SCATTER_ROWS`]'s flags for writing only indices `rows` (within `0..32`,
/// not empty) of its `count`: the first at bits 8..14, the end at bits 16..22.
/// No range (both zero) is every index.
pub const fn scatter_rows_range(rows: core::ops::Range<u32>) -> u32 {
    rows.start << 8 | rows.end << 16
}

/// A [`POKE_RUN`] of `values` into the words from `address`, which the caller
/// has checked is a role mailbox's (`Entry::decode` refuses what is not, of
/// every word the record expands to).
///
/// # Panics
/// If `values` is empty or longer than [`POKE_RUN_MAX`].
pub fn poke_run(address: u32, values: &[u32]) -> [[u32; 8]; 2] {
    assert!(
        !values.is_empty() && values.len() <= POKE_RUN_MAX,
        "a POKE_RUN carries 1..={POKE_RUN_MAX} words, not {}",
        values.len()
    );
    let mut rec = [[0u32; 8]; 2];
    rec[0][0] = POKE_RUN;
    rec[0][1] = address;
    rec[0][2] = values.len() as u32;
    for (k, &v) in values.iter().enumerate() {
        let (entry, slot) = if k < 5 { (0, 3 + k) } else { (1, k - 5) };
        rec[entry][slot] = v;
    }
    rec
}

/// The `k`th word a [`POKE_RUN`] carries, by the layout [`poke_run`] writes.
#[inline(always)]
pub const fn poke_run_word(rec: &[[u32; 8]], k: usize) -> u32 {
    if k < 5 {
        rec[0][3 + k]
    } else {
        rec[1][k - 5]
    }
}

/// Does a record's expansion read GDDR (so B runs it) or write it (so NC
/// does)? `None` for a plain entry.
pub const fn direction(op: u32) -> Option<Direction> {
    match op {
        GATHER | GATHER_INDEXED | READ_RUN | FILL_PAD | SELECT_ROWS => Some(Direction::Read),
        SCATTER | WRITE_RUN | PAD_WRITE | SCATTER_ROWS => Some(Direction::Write),
        _ => None,
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Direction {
    /// GDDR to L1: RISCV B's.
    Read,
    /// L1 to GDDR: RISCV NC's.
    Write,
}

/// Most tiles a record may name along any one of its loops: far more than any
/// list holds, and few enough that a corrupt record cannot keep the mover busy
/// for long.
pub const MAX_EXTENT: u32 = 1 << 16;

/// Entries in the record whose header word 0 is `op`: 1 for a plain entry.
pub const fn len(op: u32) -> usize {
    match op {
        GATHER => 5,
        GATHER_INDEXED => 6,
        SCATTER | FILL_PAD | PAD_WRITE | READ_RUN | WRITE_RUN | SELECT_ROWS | SCATTER_ROWS => 3,
        POKE_RUN => 2,
        _ => 1,
    }
}

/// Is `op` a record header?
pub const fn is_record(op: u32) -> bool {
    len(op) > 1
}

/// A tensor as the mover addresses it: FP32 tiles in [`TILE_SLOT`] slots,
/// interleaved over `n` channels, row-major over a grid `ct` tiles wide --
/// tile `t` (counted from `first`, for a view) on `channels[t % n]` at slot
/// `t / n` of the region starting at `base` there. The same placement
/// `tt_kernels::tensor::Placement` keeps.
///
/// **By column** (`col_tiles != 0`, [`REF_BY_COLUMN`]; `docs/plans/decode-bytes-in-flight.md`
/// Phase C1): a weight stored for its decode readers and still read by any [`GATHER`]. Tile `t`
/// is row `r = t / ct` and column `c = t % ct` of the grid; column `c`'s `col_tiles` tiles are
/// consecutive slots on `channels[c % n]`, from slot `(c / n) * col_tiles` of the region there,
/// row `r` at slot `(c / n) * col_tiles + r`. The tiles are the same as interleaved ones; only
/// where they sit differs. Every other record refuses such a reference ([`super::error::LAYOUT`]).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TensorRef {
    pub n: u8,
    pub channels: [u8; 8],
    pub base: [u32; 8],
    pub first: u32,
    pub ct: u32,
    /// `0`: interleaved. Otherwise laid by column, each column this many tiles long.
    pub col_tiles: u32,
    /// The bytes of each tile's slot in GDDR: `0` for [`TILE_SLOT`] (an FP32 tile, and every
    /// tensor before slots were named), or [`BF16_TILE_SLOT`] for a tensor of BF16 tiles in
    /// slots of their own size (roadmap W1, native BF16 arithmetic). [`READ_RUN`], [`WRITE_RUN`],
    /// [`SCATTER`] and [`GATHER`] step and size their GDDR accesses by it (a BF16 tile is read
    /// whole, its 2,112 bytes, and written as its 2,048 bytes of data); L1 keeps its
    /// [`TILE_SLOT`] stride, so a kernel's slots do not move. [`SELECT_ROWS`] reads one with
    /// [`SELECT_ROWS_BF16`]. Every other record, and the moves that work on FP32 datums ([`op::READ_TRANSPOSED`], [`op::READ_BROADCAST_COL`]), refuse a
    /// BF16 slot ([`super::error::RANGE`]).
    pub slot: u32,
}

/// Word 4 of a tensor reference's first entry: the tensor is laid by column
/// ([`TensorRef::col_tiles`], in word 5).
pub const REF_BY_COLUMN: u32 = 2;

/// Word 4 of a [`GATHER`]'s `B` reference: this reader takes `B` into L1 by column, tile
/// `(kk, j)` at `b_at + (j * kt + kk) * slot`, rather than by row (`(kk * cols + j)`). Only for a
/// `B` laid by column ([`REF_BY_COLUMN`]), untransposed and not resident: each of its columns is
/// then one run in GDDR and in L1, read in large pieces ([`BSpan`]). A matmul whose pairs name
/// `B` by column reads it so (`tt_kernels::matmul::slots_layout`); the sum's order is unchanged.
pub const REF_L1_BY_COLUMN: u32 = 4;

impl TensorRef {
    /// `[n, channels (four bits each), first, ct, flags, col_tiles, slot, 0]` and the bases:
    /// `flags` is [`REF_BY_COLUMN`] for a tensor laid by column, else 0, as is `col_tiles`;
    /// `slot` is [`TensorRef::slot`] (0 for [`TILE_SLOT`]).
    pub fn encode(&self) -> [[u32; 8]; 2] {
        let mut packed = 0u32;
        for (i, c) in self.channels.iter().enumerate() {
            packed |= ((*c as u32) & 0xF) << (4 * i);
        }
        let flags = if self.col_tiles != 0 {
            REF_BY_COLUMN
        } else {
            0
        };
        [
            [
                self.n as u32,
                packed,
                self.first,
                self.ct,
                flags,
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
    /// [`REF_BY_COLUMN`] is the tensor's; the other bits are its reader's.
    pub fn decode(w: [[u32; 8]; 2]) -> Result<Self, u32> {
        let [m, base] = w;
        if m[0] > 8 || m[3] > MAX_EXTENT {
            return Err(super::error::RANGE);
        }
        let col_tiles = if m[4] & REF_BY_COLUMN != 0 {
            // A column of no tiles, or a grid of no columns, names nothing.
            if m[5] == 0 || m[5] > MAX_EXTENT || m[3] == 0 {
                return Err(super::error::RANGE);
            }
            m[5]
        } else {
            0
        };
        // A slot is FP32's (0) or BF16's; a BF16 tensor is interleaved.
        if m[6] != 0 && (m[6] != BF16_TILE_SLOT as u32 || col_tiles != 0) {
            return Err(super::error::RANGE);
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

    /// The bytes of a tile's data, after its [`TILE_DATA`] header: 4,096 for FP32, 2,048 for BF16.
    const fn data_bytes(&self) -> u32 {
        if self.slot == 0 {
            4096
        } else {
            2048
        }
    }

    /// `(channel, offset)` of tile `(i, j)`'s slot, in FP32 slots: a [`GATHER`]'s (whose packed
    /// operands name their slot in its flags). [`READ_RUN`] and its kin step by the tensor's own
    /// ([`TensorRef::tile_in`] with [`TensorRef::slot_bytes`]).
    fn tile(&self, i: u32, j: u32) -> Result<(u32, u32), u32> {
        self.tile_in(i, j, TILE_SLOT)
    }

    /// [`TensorRef::tile`] in slots of `slot` bytes.
    fn tile_in(&self, i: u32, j: u32, slot: u64) -> Result<(u32, u32), u32> {
        if self.n == 0 {
            return Err(super::error::RANGE);
        }
        let t = self.first + i * self.ct + j;
        let (s, c) = (t / self.n as u32, t % self.n as u32);
        let offset = (self.base[c as usize] as u64) + s as u64 * slot;
        let offset = u32::try_from(offset).map_err(|_| super::error::RANGE)?;
        Ok((self.channels[c as usize] as u32, offset))
    }
}

/// [`TensorRef::tile`] for consecutive tiles of a row, from `(i, j)` on:
/// one division to find the first, then each next is the next channel, its
/// slot advancing when the channels wrap: a few cycles a tile, against a
/// divide's 6-33 (`BabyRISCV/README.md:51`). The mover's gathers and
/// scatters walk rows. (Before the firmware could divide, the software
/// division this replaced was most of a gathered tile's cost, checklist 9.14.)
/// A walk along a tensor's tiles in their storage order ([`TensorRef`]'s channels in turn, a
/// slot further each round): what a gather's row steps ([`Sink::row`]).
pub struct Cursor<'a> {
    x: &'a TensorRef,
    slot: u32,
    c: u32,
}

impl TensorRef {
    fn cursor(&self, i: u32, j: u32) -> Result<Cursor<'_>, u32> {
        if self.n == 0 {
            return Err(super::error::RANGE);
        }
        let t = self.first + i * self.ct + j;
        let (slot, c) = (t / self.n as u32, t % self.n as u32);
        Ok(Cursor { x: self, slot, c })
    }
}

impl Cursor<'_> {
    /// The tile [`TensorRef::tile`] would give for this position, and on to
    /// the next.
    #[inline(always)]
    fn next(&mut self) -> Result<(u32, u32), u32> {
        self.next_with_slot(TILE_SLOT)
    }

    /// The next tile's channel and offset, tiles `stride` bytes apart in a channel.
    #[inline(always)]
    pub fn next_with_slot(&mut self, stride: u64) -> Result<(u32, u32), u32> {
        let c = self.c as usize;
        let offset = (self.x.base[c] as u64) + self.slot as u64 * stride;
        let offset = u32::try_from(offset).map_err(|_| super::error::RANGE)?;
        let at = (self.x.channels[c] as u32, offset);
        self.c += 1;
        if self.c == self.x.n as u32 {
            self.c = 0;
            self.slot += 1;
        }
        Ok(at)
    }
}

const PORTS: u32 = crate::dram::PORTS as u32;

/// Word 4 of a tensor reference's first entry ([`TensorRef::encode`] leaves this bit 0, and
/// [`TensorRef::decode`] does not read it). **Retired 2026-11-06** with X9's two-copy weight
/// layout (`docs/plans/decode-bytes-in-flight.md` Phase B): it marked a one-channel `B` laid out
/// for its reader, which the mover read in large pieces. Nothing sets it now. An interleaved `B`
/// carrying it is read a tile at a time, the same bytes into the same slots the pieces moved, so
/// the hot arm spends nothing on it; beside a `B` laid by column it is refused
/// ([`super::error::LAYOUT`]), as it always was.
pub const REF_LAID_FOR_READER: u32 = 1;

/// Whether the reference at `rec[at]` carries [`REF_LAID_FOR_READER`].
fn laid_for_reader(rec: &[[u32; 8]], at: usize) -> bool {
    rec[at][4] & REF_LAID_FOR_READER != 0
}

/// Whether the reference at `rec[at]` carries [`REF_L1_BY_COLUMN`].
fn l1_by_column(rec: &[[u32; 8]], at: usize) -> bool {
    rec[at][4] & REF_L1_BY_COLUMN != 0
}

/// A [`GATHER`]'s `B` laid by column ([`TensorRef::col_tiles`]) and taken into L1 by column
/// ([`REF_L1_BY_COLUMN`]; `docs/plans/decode-bytes-in-flight.md` Phase C1): run `r` is column
/// `ch + r` (`ch` the first column), on that column's channel of `B`'s reference, from its base
/// there plus `(column / n) * stride` (`stride` a column's bytes) and `off` (the record's first
/// row), into `l1 + r * bytes`. Each run is read in pieces of
/// [`crate::noc::niu::MAX_REQUEST_BYTES`] ([`BSpan::piece`]; one request each, so the in-flight caps
/// count what they did), the port rotating as a tile's would: the same bytes into the same slots
/// as a read a tile, in a few large reads (X10). A read ahead ([`GATHER_PREFETCH`]) too, under its
/// own cap. It rides in every read ahead ([`PrefetchCursor`]), so it is kept small.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BSpan {
    ch: u32,
    /// GDDR offset and L1 address of the first run's first byte.
    off: u64,
    l1: u32,
    /// Runs, each `bytes` long; GDDR advances `stride` from one run to the next, L1 `bytes`.
    runs: u32,
    bytes: u32,
    stride: u64,
    /// Pieces a run, and each piece's bytes (the last of a run may be shorter).
    pieces: u32,
    piece: u32,
}

impl BSpan {
    /// The piece of a record with `flags`: one request, for a stream and a read ahead alike.
    /// (A read ahead a slot a piece was measured too: its small ops were faster, its products
    /// slower by more, `docs/plans/decode-bytes-in-flight.md` Phase B.)
    fn piece(_flags: u32, _slot: u32) -> u32 {
        crate::noc::niu::MAX_REQUEST_BYTES
    }

    /// The span of a `B` laid by column ([`TensorRef::col_tiles`]) that its reader takes into L1
    /// by column ([`REF_L1_BY_COLUMN`]): column `j0 + j`'s rows `kt` long, one run each, at
    /// `b_at + j * kt * slot`. Refuses a block that leaves its grid's row or its columns' length,
    /// or whose last byte on any channel is past what an offset names.
    #[cold]
    #[inline(never)]
    fn of_columns(
        b: &TensorRef,
        b_at: u32,
        kt: u32,
        j0: u32,
        cols: u32,
        slot: u32,
        piece: u32,
    ) -> Result<Self, u32> {
        if b.n == 0 || b.col_tiles == 0 || piece == 0 {
            return Err(super::error::LAYOUT);
        }
        let (r0, c0) = (b.first / b.ct, b.first % b.ct + j0);
        let ends = |a: u32, n: u32| a.checked_add(n).ok_or(super::error::RANGE);
        if ends(c0, cols)? > b.ct || ends(r0, kt)? > b.col_tiles {
            return Err(super::error::RANGE);
        }
        let bytes = kt.checked_mul(slot).ok_or(super::error::RANGE)?;
        let (n, slot64) = (b.n as u32, slot as u64);
        let col_bytes = b.col_tiles as u64 * slot64;
        // Each channel's furthest byte is in its last column of the block.
        for k in 0..cols.min(n) {
            let c = c0 + cols - 1 - k;
            let end = b.base[(c % n) as usize] as u64
                + (c / n) as u64 * col_bytes
                + r0 as u64 * slot64
                + bytes as u64;
            if end > u32::MAX as u64 + 1 {
                return Err(super::error::RANGE);
            }
        }
        Ok(BSpan {
            ch: c0,
            off: r0 as u64 * slot64,
            l1: b_at,
            runs: cols,
            bytes,
            stride: col_bytes,
            pieces: bytes.div_ceil(piece),
            piece,
        })
    }

    /// Reads in all.
    fn count(&self) -> u32 {
        self.runs * self.pieces
    }

    /// Read `n` of [`BSpan::count`], of `B` (`b`, its reference), by column: the runs' pieces in turn (piece 0 of each column, then piece 1,
    /// ...). A unit's columns sit on consecutive channels, and units whose runs start on the same
    /// channel would otherwise all read it at once (a two-channel hotspot at four columns a run,
    /// `docs/plans/decode-bytes-in-flight.md` C1 results). The same bytes to the same slots, in
    /// another order. Out of line, as [`walk_by_column`] is.
    #[cold]
    #[inline(never)]
    fn read_by_column(&self, b: &TensorRef, n: u32) -> [u32; 8] {
        let (run, piece) = (n % self.runs, n / self.runs);
        let at = piece * self.piece;
        let (c, nb) = (self.ch + run, b.n as u32);
        let k = (c % nb) as usize;
        let column = b.base[k] as u64 + (c / nb) as u64 * self.stride;
        [
            op::READ,
            b.channels[k] as u32,
            n % PORTS,
            (column + self.off + at as u64) as u32,
            self.l1 + run * self.bytes + at,
            (self.bytes - at).min(self.piece),
            0,
            0,
        ]
    }
}

/// The reference at `rec[at]`, interleaved: every record but a [`GATHER`]'s `B` reads only
/// those, and refuses one laid by column ([`super::error::LAYOUT`]) rather than misaddress it.
/// Its slots are FP32's: a BF16 slot ([`TensorRef::slot`]) is refused ([`super::error::RANGE`]).
fn tensor(rec: &[[u32; 8]], at: usize) -> Result<TensorRef, u32> {
    tensor_of(rec, at, false, false)
}

/// [`tensor`] in slots of either size: [`READ_RUN`], [`WRITE_RUN`] and [`SCATTER`]'s tensor.
fn tensor_slotted(rec: &[[u32; 8]], at: usize) -> Result<TensorRef, u32> {
    tensor_of(rec, at, false, true)
}

/// The reference at `rec[at]` in either layout and slot: a [`GATHER`]'s operands.
fn tensor_any(rec: &[[u32; 8]], at: usize) -> Result<TensorRef, u32> {
    tensor_of(rec, at, true, true)
}

/// Whether a [`GATHER`] operand's slot agrees with the one its format flags give it: a reference
/// that names no slot (0) takes the flags'; one that names BF16's must be read as BF16.
fn slot_agrees(x: &TensorRef, slot: u64) -> bool {
    x.slot == 0 || x.slot_bytes() == slot
}

/// [`tensor`], [`tensor_slotted`] or [`tensor_any`]: one body (the B image's room).
#[inline(never)]
fn tensor_of(rec: &[[u32; 8]], at: usize, any: bool, slotted: bool) -> Result<TensorRef, u32> {
    let x = TensorRef::decode([rec[at], rec[at + 1]])?;
    if !any && (x.col_tiles != 0 || l1_by_column(rec, at)) {
        return Err(super::error::LAYOUT);
    }
    if !slotted && x.slot != 0 {
        return Err(super::error::RANGE);
    }
    Ok(x)
}

/// A [`GATHER`]'s `B` span, by its reference's marks: by column ([`BSpan::of_columns`]) where its
/// reader asks for that order, else none (a tile at a time, or resident: a resident `B`'s mark names
/// the order its slots hold). Refuses an order its `B` cannot take, a mark beside a layout it does
/// not describe, and a read ahead ([`GATHER_PREFETCH`]) of a `B` laid by column but read a tile
/// at a time: [`PrefetchCursor`] walks only interleaved tiles, so that its per-read code is the
/// interleaved code alone (the host reads such a record in place, `tile_op::ahead::split`).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn gather_span(
    rec: &[[u32; 8]],
    b: &TensorRef,
    flags: u32,
    b_at: u32,
    kt: u32,
    j0: u32,
    cols: u32,
    slot: u32,
) -> Result<Option<BSpan>, u32> {
    let (b_t, b_resident) = (flags & 2 != 0, flags & GATHER_B_RESIDENT != 0);
    if l1_by_column(rec, 1) || (b.col_tiles != 0 && laid_for_reader(rec, 3)) {
        return Err(super::error::LAYOUT);
    }
    if l1_by_column(rec, 3) {
        if b.col_tiles == 0 || b_t {
            return Err(super::error::LAYOUT);
        }
        // Resident, the mark names the order its slots already hold: nothing is read.
        if b_resident {
            return Ok(None);
        }
        let piece = BSpan::piece(flags, slot);
        return BSpan::of_columns(b, b_at, kt, j0, cols, slot, piece).map(Some);
    }
    if b.col_tiles != 0 && flags & GATHER_PREFETCH != 0 {
        return Err(super::error::LAYOUT);
    }
    Ok(None)
}

/// One operand of a [`GATHER`] with an operand laid by column, read a tile at a time as the
/// interleaved walk reads it. Laid by column ([`TensorRef::col_tiles`]), tile `(r, col)`, by tile
/// number as [`TensorRef::tile`] counts, is on channel `col % n` at slot `(col / n) * col_tiles +
/// r`; interleaved, where [`TensorRef::tile`] puts it (the other operand's walk): `outer`
/// rows of `inner` tiles, tile `(o, k)` op(X)'s `(r0 + o, c0 + k)` (`A`: `r0` is `i0`; `B`: `c0`
/// is `j0`), into `at + (o * inner + k) * slot` on port `(r0 + c0 + o + k) % PORTS`. Transposed,
/// it is `(c0 + k, r0 + o)` as it lies, moved by `transposed`'s op, whole; untransposed, the last
/// row's first `thin` rows alone where asked (an `A` of whole tiles). A walk stays in its row
/// (or, transposed, its column).
struct ColumnWalk {
    r0: u32,
    c0: u32,
    outer: u32,
    inner: u32,
    at: u32,
    slot: u32,
    transposed: Option<u32>,
    thin: u32,
}

/// [`SELECT_ROWS`] of a BF16 table, its indices checked: each index's two face-rows of every tile
/// column read where they go when their parity agrees, else into the aside region, then the aside
/// ones moved to their places (the record's documentation). Out of line, as its own code: the F32
/// arm's loop is the hot one.
#[inline(never)]
fn select_bf16_rows(
    table: &TensorRef,
    index: &mut dyn FnMut(u32) -> u32,
    [idx_at, count, j0, cols, stage_at, flags]: [u32; 6],
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    const DATA: u32 = TILE_DATA as u32;
    let aside = (flags >> SELECT_ROWS_ASIDE_SHIFT) * 64;
    let slot = table.slot_bytes();
    let word = |r: u32| idx_at + DATA + (r / 16 * 256 + r % 16) * 4;
    // A BF16 tile's face-row `h` of row `r`: 32 bytes, at 16 or 48 mod 64.
    let face_row = |r: u32, h: u32| DATA + ((r / 16 * 2 + h) * 16 + r % 16) * 32;
    // Where row `r`'s face-row `h` of tile column `j` lands (`from` its source), and whether that
    // is the aside region.
    let at = |from: u32, r: u32, j: u32, h: u32| {
        let to = stage_at + j * TILE_SLOT as u32 + face_row(r, h);
        if (from ^ to) % 64 == 0 {
            (to, to, false)
        } else {
            (aside + ((j * count + r) * 2 + h) * 64 + from % 64, to, true)
        }
    };
    let mut port = 0;
    for copies in [false, true] {
        for r in 0..count {
            let v = index(word(r));
            let mut row = table.cursor(v / 32, j0)?;
            for j in 0..cols {
                let (ch, off) = row.next_with_slot(slot)?;
                for h in 0..2 {
                    let from = off + face_row(v % 32, h);
                    let (got, to, aside) = at(from, r, j, h);
                    if !copies {
                        emit([op::READ, ch, port, from, got, 32, 0, 0])?;
                        port = if port + 1 == PORTS { 0 } else { port + 1 };
                    } else if aside {
                        emit([super::op::COPY_HALFWORDS, got, to, 16, 2, 2, 0, 0])?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// [`SELECT_ROWS`] of a table whose rows are laid dense ([`SELECT_ROWS_DENSE`]), checks and reads:
/// one read an index, every index checked before any. Out of line and called through trait objects,
/// as [`select_bf16_rows`].
#[inline(never)]
fn select_dense_rows(
    rec: &[[u32; 8]],
    index: &mut dyn FnMut(u32) -> u32,
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    let [_, idx_at, count, bound, j0, cols, stage_at, flags] = rec[0];
    let half = flags & SELECT_ROWS_BF16;
    // Its columns lie in slot `j0` from column `at`; its row is a tile row of its own.
    let at = flags >> SELECT_ROWS_ASIDE_SHIFT;
    if bound > i32::MAX as u32 / 32 {
        return Err(super::error::LENGTH);
    }
    let (table, _) = indexed_rows(rec, count, bound * 32, j0, 1)?;
    if (half != 0) != (table.slot != 0) || at + extent(cols)? > 32 {
        return Err(super::error::RANGE);
    }
    const DATA: u32 = TILE_DATA as u32;
    let word = |r: u32| idx_at + DATA + (r / 16 * 256 + r % 16) * 4;
    for r in 0..count {
        if index(word(r)) >= bound {
            return Err(super::error::DOMAIN);
        }
    }
    let (column, slot) = (128 >> half, table.slot_bytes());
    let len = cols * column;
    let mut port = 0;
    for r in 0..count {
        let v = index(word(r));
        let (ch, off) = table.cursor(v, j0)?.next_with_slot(slot)?;
        let (from, to) = (off + DATA + at * column, stage_at + r * len);
        emit([super::op::READ, ch, port, from, to, len, 0, 0])?;
        port = if port + 1 == PORTS { 0 } else { port + 1 };
    }
    Ok(())
}

/// [`SCATTER_ROWS`] of a tensor whose slots hold rows laid dense ([`SCATTER_ROWS_DENSE`]), checks
/// and writes: one write a row and slot, every index checked before any. Out of line, as
/// [`select_dense_rows`].
#[inline(never)]
fn scatter_dense_rows(
    rec: &[[u32; 8]],
    index: &mut dyn FnMut(u32) -> u32,
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    let [_, idx_at, count, bound, j0, cols, stage_at, flags] = rec[0];
    let half = flags & SCATTER_ROWS_BF16;
    let log = flags >> SCATTER_ROWS_DENSE_SHIFT;
    let known = SCATTER_ROWS_BF16
        | SCATTER_ROWS_COLUMN
        | SCATTER_ROWS_RANGE
        | SCATTER_ROWS_DENSE
        | log << SCATTER_ROWS_DENSE_SHIFT;
    if flags & !known != 0 || log > 4 {
        return Err(super::error::RANGE);
    }
    let (first, end) = scattered_range(flags)?;
    if bound > i32::MAX as u32 / 32 {
        return Err(super::error::LENGTH);
    }
    let (x, cols) = indexed_rows(rec, count, bound.div_ceil(1 << log) * 32, j0, cols)?;
    if (half != 0) != (x.slot != 0) {
        return Err(super::error::RANGE);
    }
    const DATA: u32 = TILE_DATA as u32;
    let word = |r: u32| idx_at + DATA + scattered_index(flags, r);
    for r in 0..count {
        if index(word(r)) >= bound {
            return Err(super::error::DOMAIN);
        }
    }
    let (len, slot) = (4096 >> half >> log, x.slot_bytes());
    let mut port = 0;
    for r in first..end.min(count) {
        let v = index(word(r));
        // A later index naming the same row is the one written.
        if (r + 1..count).any(|later| index(word(later)) == v) {
            continue;
        }
        let mut row = x.cursor(v >> log, j0)?;
        let within = DATA + (v & ((1 << log) - 1)) * len;
        for j in 0..cols {
            let (ch, off) = row.next_with_slot(slot)?;
            let from = stage_at + (r * cols + j) * len;
            emit([super::op::WRITE, ch, port, off + within, from, len, 0, 0])?;
            port = if port + 1 == PORTS { 0 } else { port + 1 };
        }
    }
    Ok(())
}

/// The indices a [`SCATTER_ROWS`] with these flags writes: a range of them, or (none given) all.
#[inline(always)]
fn scattered_range(flags: u32) -> Result<(u32, u32), u32> {
    match (flags >> 8 & 0x3f, flags >> 16 & 0x3f) {
        (0, 0) => Ok((0, 32)),
        (first, end) if first < end && end <= 32 => Ok((first, end)),
        _ => Err(super::error::RANGE),
    }
}

/// Index `r`'s byte within the datums of a [`SCATTER_ROWS`]' index slot: along row 0, or down
/// column 0 ([`SCATTER_ROWS_COLUMN`]).
#[inline(always)]
fn scattered_index(flags: u32, r: u32) -> u32 {
    if flags & SCATTER_ROWS_COLUMN != 0 {
        (r / 16 * 512 + r % 16 * 16) * 4
    } else {
        (r / 16 * 256 + r % 16) * 4
    }
}

/// [`SELECT_ROWS`] of blocks of rows ([`select_rows_block`]), checks and reads: every index before
/// any read. Out of line and called through trait objects, as [`select_bf16_rows`]: the one-row
/// loop is the hot one.
#[inline(never)]
fn select_row_blocks(
    rec: &[[u32; 8]],
    index: &mut dyn FnMut(u32) -> u32,
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    let [_, idx_at, count, bound, j0, cols, stage_at, flags] = rec[0];
    let half = flags & SELECT_ROWS_BF16;
    let log = flags >> SELECT_ROWS_BLOCK_SHIFT;
    // Nothing else goes with a block: `log` is the flags' last field.
    if log > 4 || flags != half | log << SELECT_ROWS_BLOCK_SHIFT {
        return Err(super::error::RANGE);
    }
    if count == 0 || bound > i32::MAX as u32 >> log {
        return Err(super::error::LENGTH);
    }
    let (table, cols) = indexed_rows(rec, count << log, bound << log, j0, cols)?;
    if (half != 0) != (table.slot != 0) {
        return Err(super::error::RANGE);
    }
    const DATA: u32 = TILE_DATA as u32;
    let word = |r: u32| idx_at + DATA + (r / 16 * 256 + r % 16) * 4;
    for r in 0..count {
        if index(word(r)) >= bound {
            return Err(super::error::DOMAIN);
        }
    }
    let row_bytes = 64 >> half;
    let slot = table.slot_bytes();
    let face_row = |r: u32| DATA + (r / 16 * 32 + r % 16) * row_bytes;
    let mut port = 0;
    for r in 0..count {
        let v = index(word(r)) << log;
        let mut row = table.cursor(v / 32, j0)?;
        for j in 0..cols {
            let (ch, off) = row.next_with_slot(slot)?;
            for h in 0..2 {
                let from = off + face_row(v % 32) + h * 16 * row_bytes;
                let to = stage_at + j * TILE_SLOT as u32 + face_row(r << log) + h * 16 * row_bytes;
                emit([super::op::READ, ch, port, from, to, row_bytes << log, 0, 0])?;
                port = if port + 1 == PORTS { 0 } else { port + 1 };
            }
        }
    }
    Ok(())
}

/// [`ColumnWalk`]'s reads of `x`, in a record [`gather_by_column`] took out of line, as every
/// by-column path is: [`TensorRef::tile`], [`Cursor`] and the [`GATHER`] arm stay the interleaved
/// code alone. The mover's per-tile loops are hot for every op, and a by-column branch in them, or
/// by-column code between their blocks, made every model 2-3% slower with no tensor laid by
/// column (`docs/plans/decode-bytes-in-flight.md`, C1 results). `emit` is a trait object, so the
/// mover's issue code is not copied in (the B image's room is `dm::IMAGE_MAX`). Each walk's first
/// tile takes one division; each next one a step (an interleaved operand down a column, which no
/// layout's product reads, [`TensorRef::tile_in`] each).
#[cold]
#[inline(never)]
fn walk_by_column(
    x: &TensorRef,
    w: &ColumnWalk,
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    let (size, n, by_column) = (TILE_SLOT as u32, x.n as u32, x.col_tiles != 0);
    if n == 0 {
        return Err(super::error::RANGE);
    }
    let down = w.transposed.is_some();
    // An operand's own slot, read whole: down a column too, where only an FP32 one or a BF16 `B`
    // the kernel transposes ([`GATHER_B_UNPACK_TRANSPOSE`]) goes.
    let slot = w.slot;
    // A tile's slot is `(g * per + r) * slot` on channel `c`: by column, `g` its column group,
    // `per` a column's tiles and `r` its row; interleaved, `g` its slot (`per` 1, `r` 0). Each
    // next tile is a step, the channel carrying into `g`: down a column by column, a row; along
    // a row, a channel; interleaved down a column, `ct` tiles. One loop body for every walk (the
    // B image's room).
    let (dr, dc, dg) = match (by_column, down) {
        (true, true) => (1, 0, 0),
        (false, true) => (0, x.ct % n, x.ct / n),
        (_, false) => (0, 1, 0),
    };
    let per = if by_column { x.col_tiles } else { 1 };
    for o in 0..w.outer {
        let (i, j) = if down {
            (w.c0, w.r0 + o)
        } else {
            (w.r0 + o, w.c0)
        };
        let t = x.first + i * x.ct + j;
        let (mut r, mut c, mut g) = if by_column {
            let (r, col) = (t / x.ct, t % x.ct);
            let (rows, cols) = if down { (w.inner, 1) } else { (1, w.inner) };
            let past = |a: u32, k: u32, end: u32| a.checked_add(k).is_none_or(|e| e > end);
            if past(r, rows, x.col_tiles) || past(col, cols, x.ct) {
                return Err(super::error::RANGE);
            }
            (r, col % n, col / n)
        } else {
            (0, t % n, t / n)
        };
        // Each read: whole tiles, or (the last row of an `A` of whole tiles, where asked) face
        // 0 whole and face 1's first `thin` rows, as the interleaved walk reads.
        let thin = if o + 1 == w.outer && !down && w.slot == size {
            w.thin
        } else {
            0
        };
        let (op, data, bytes) = match (w.transposed, thin) {
            (Some(op), _) => (op, 0, w.slot),
            (None, 0) => (op::READ, 0, w.slot),
            (None, thin) => (op::READ, TILE_DATA as u32, 1024 + 64 * thin),
        };
        for k in 0..w.inner {
            // `c < n <= 8` (`TensorRef::decode`), so the mask only spares a bounds check.
            let at = c as usize & 7;
            let off = (g.checked_mul(per))
                .and_then(|s| s.checked_add(r)?.checked_mul(slot))
                .and_then(|o| o.checked_add(x.base[at]))
                .ok_or(super::error::RANGE)?;
            let port = (w.r0 + w.c0 + o + k) % PORTS;
            let to = w.at + (o * w.inner + k) * w.slot;
            emit([
                op,
                x.channels[at] as u32,
                port,
                off + data,
                to + data,
                bytes,
                0,
                0,
            ])?;
            (r, c, g) = (r + dr, c + dc, g + dg);
            if c >= n {
                (c, g) = (c - n, g + 1);
            }
        }
    }
    Ok(())
}

/// A [`GATHER`] with an operand laid by column, or a mark of the L1 order (refused unless `B` is
/// laid by column and read by column), out of line: `B`'s marks checked before anything is read
/// ([`gather_span`]), then `A`'s reads and `B`'s, each operand in its own layout
/// ([`walk_by_column`]), or `B`'s span. The same reads the arm gives an interleaved record, at
/// each tile's place.
#[cold]
#[inline(never)]
fn gather_by_column(
    rec: &[[u32; 8]],
    a: &TensorRef,
    b: &TensorRef,
    [a_slot, b_slot]: [u32; 2],
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    // The header and the slots as its arm checked them.
    let [_, f, a_at, b_at, i0, rows, j0, cols] = rec[0];
    let (a_t, b_t, kt) = (f & 1 != 0, f & 2 != 0, gather_kt(f));
    let span = gather_span(rec, b, f, b_at, kt, j0, cols, b_slot)?;
    if f & GATHER_A_RESIDENT == 0 {
        let walk = ColumnWalk {
            r0: i0,
            c0: 0,
            outer: rows,
            inner: kt,
            at: a_at,
            slot: a_slot,
            transposed: a_t.then_some(op::READ_TRANSPOSED),
            thin: (f >> GATHER_ROWS_SHIFT) & 0x1f,
        };
        walk_by_column(a, &walk, emit)?;
    }
    if let Some(span) = span {
        for n in 0..span.count() {
            emit(span.read_by_column(b, n))?;
        }
        return Ok(());
    }
    if f & GATHER_B_RESIDENT != 0 {
        return Ok(());
    }
    // Unpacked, the kernel transposes the tile as it lies.
    let op = match f & GATHER_B_UNPACK_TRANSPOSE != 0 {
        true => op::READ,
        false => op::READ_TRANSPOSED,
    };
    let walk = ColumnWalk {
        r0: 0,
        c0: j0,
        outer: kt,
        inner: cols,
        at: b_at,
        slot: b_slot,
        transposed: b_t.then_some(op),
        thin: 0,
    };
    walk_by_column(b, &walk, emit)
}

/// A [`GATHER`]'s `B` span ([`gather_span`]) read beside an `A` its arm read in line, each piece
/// one request, by column. Out of line, so the arm's own code is the interleaved code with one
/// test between its loops.
#[cold]
#[inline(never)]
fn gather_span_reads(
    span: &BSpan,
    b: &TensorRef,
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    (0..span.count()).try_for_each(|n| emit(span.read_by_column(b, n)))
}

fn extent(v: u32) -> Result<u32, u32> {
    if v == 0 || v > MAX_EXTENT {
        Err(super::error::LENGTH)
    } else {
        Ok(v)
    }
}

/// Expand the record `rec` (exactly [`len`] entries) into list entries, handing
/// each to `emit` in order, and stop at the first error either returns.
///
/// The entries are what `tt_kernels::tensor`'s list builders produced before
/// records existed, with an [`op::WAIT`] wherever one of their lists ended
/// inside a job: exactly the list the session used to send.
///
/// The host's expansion, for validation: it has no L1, so a [`SELECT_ROWS`]
/// or [`SCATTER_ROWS`] index reads as `0` (see there).
pub fn expand(rec: &[[u32; 8]], emit: impl FnMut([u32; 8]) -> Result<(), u32>) -> Result<(), u32> {
    let mut zero = |_| 0;
    match rec.first() {
        Some(h) if h[0] == GATHER_INDEXED => {
            let g = indexed_gather(rec, &mut zero)?;
            expand_for::<true, true>(&g, &mut zero, &mut Entries(emit))
        }
        _ => expand_for::<true, true>(rec, &mut zero, &mut Entries(emit)),
    }
}

/// [`expand`] of the reading records only ([`Direction::Read`]): what RISCV
/// B's firmware calls, so the writing records' code is not in its image. A
/// writing record is [`super::error::DIRECTION`]. `index` reads the L1 word
/// at an address, for [`SELECT_ROWS`]; the caller has made the indices
/// visible (waited for the reads that fetched them) before it calls.
pub fn expand_reads(
    rec: &[[u32; 8]],
    mut index: impl FnMut(u32) -> u32,
    emit: impl FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    match rec.first() {
        Some(h) if h[0] == GATHER_INDEXED => {
            let g = indexed_gather(rec, &mut index)?;
            expand_for::<true, false>(&g, &mut index, &mut Entries(emit))
        }
        _ => expand_for::<true, false>(rec, &mut index, &mut Entries(emit)),
    }
}

/// [`expand_reads`] into a [`Sink`], which may take a gather's whole-tile reads as their words
/// ([`Sink::read`]) rather than as entries: what RISCV B's firmware calls. A [`GATHER_INDEXED`] is
/// the caller's to resolve first ([`indexed_gather`]); here it is [`super::error::OP`].
pub fn expand_reads_into(
    rec: &[[u32; 8]],
    mut index: impl FnMut(u32) -> u32,
    sink: &mut impl Sink,
) -> Result<(), u32> {
    expand_for::<true, false>(rec, &mut index, sink)
}

/// [`expand`] of the writing records only: what RISCV NC's firmware calls.
/// `index` reads the L1 word at an address, for [`SCATTER_ROWS`]; the caller
/// has made the indices visible before it calls.
pub fn expand_writes(
    rec: &[[u32; 8]],
    mut index: impl FnMut(u32) -> u32,
    emit: impl FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    expand_for::<false, true>(rec, &mut index, &mut Entries(emit))
}

/// Where a record's expansion goes ([`expand_reads_into`]): each entry in order, and a
/// [`GATHER`]'s whole-tile reads as the words of their [`op::READ`] entries, which by default
/// are those entries ([`Sink::read`]). A sink that takes the words makes the same reads from
/// them, in the same order among the entries, without the entry between.
pub trait Sink {
    fn entry(&mut self, e: [u32; 8]) -> Result<(), u32>;

    /// `[op::READ, channel, port, offset, to, len, 0, 0]`.
    #[inline(always)]
    fn read(&mut self, channel: u32, port: u32, offset: u32, to: u32, len: u32) -> Result<(), u32> {
        self.entry([op::READ, channel, port, offset, to, len, 0, 0])
    }

    /// `count` whole tiles of a tensor's row from `cursor`, `len` bytes each, tile `k` into
    /// `to + k len` through port `(port0 + k) % PORTS`: by default each a [`Sink::read`], in
    /// order. A sink may read the row its own way (RISCV B's, one call a row), making the same
    /// reads in the same order and refusing where these would.
    #[inline(always)]
    fn row(
        &mut self,
        cursor: &mut Cursor<'_>,
        count: u32,
        port0: u32,
        to: u32,
        len: u32,
    ) -> Result<(), u32> {
        let mut port = port0 % PORTS;
        for k in 0..count {
            let (ch, off) = cursor.next_with_slot(len as u64)?;
            self.read(ch, port, off, to + k * len, len)?;
            port = if port + 1 == PORTS { 0 } else { port + 1 };
        }
        Ok(())
    }
}

/// A closure that takes every entry, a gather's reads among them.
struct Entries<F>(F);

impl<F: FnMut([u32; 8]) -> Result<(), u32>> Sink for Entries<F> {
    #[inline(always)]
    fn entry(&mut self, e: [u32; 8]) -> Result<(), u32> {
        (self.0)(e)
    }
}

#[inline(always)]
fn expand_for<const READS: bool, const WRITES: bool>(
    rec: &[[u32; 8]],
    index: &mut impl FnMut(u32) -> u32,
    sink: &mut impl Sink,
) -> Result<(), u32> {
    let h = rec[0];
    if rec.len() != len(h[0]) || !is_record(h[0]) {
        return Err(super::error::OP);
    }
    match direction(h[0]) {
        Some(Direction::Read) if !READS => return Err(super::error::DIRECTION),
        Some(Direction::Write) if !WRITES => return Err(super::error::DIRECTION),
        _ => {}
    }
    match h[0] {
        GATHER => {
            let [_, flags, a_at, b_at, i0, rows, j0, cols] = h;
            let (a_t, b_t, kt) = (flags & 1 != 0, flags & 2 != 0, extent(gather_kt(flags))?);
            let resident = flags & GATHER_A_RESIDENT != 0;
            let b_resident = flags & GATHER_B_RESIDENT != 0;
            // A prefetch or a stream reads `B` with a cap of its own: it has `B` to read.
            if b_resident && flags & (GATHER_PREFETCH | GATHER_STREAM) != 0 {
                return Err(super::error::RANGE);
            }
            let b_unpacked = flags & GATHER_B_UNPACK_TRANSPOSE != 0;
            if b_unpacked && !b_t {
                return Err(super::error::RANGE);
            }
            let b_slot = gather_b_slot(flags)?;
            if gather_b_transpose_refused(flags) {
                return Err(super::error::RANGE);
            }
            let a_slot = gather_a_slot(flags)?;
            // A prefetch's reads stay in flight under the entries after it: plain reads only,
            // never a transposing move (through the scratch, after draining the mover's own ID).
            if flags & GATHER_PREFETCH != 0
                && ((a_t && !resident) || (b_t && !b_unpacked) || flags & GATHER_STREAM != 0)
            {
                return Err(super::error::RANGE);
            }
            let (rows, cols) = (extent(rows)?, extent(cols)?);
            let (a, b) = (tensor_any(rec, 1)?, tensor_any(rec, 3)?);
            if !slot_agrees(&a, a_slot) || !slot_agrees(&b, b_slot) {
                return Err(super::error::RANGE);
            }
            // Tile (i, j) of op(X), into L1 at `to`.
            let fetch =
                |x: &TensorRef, t: bool, i: u32, j: u32, to: u32| -> Result<[u32; 8], u32> {
                    let ((ch, off), op) = if t {
                        (x.tile(j, i)?, op::READ_TRANSPOSED)
                    } else {
                        (x.tile(i, j)?, op::READ)
                    };
                    Ok([op, ch, (i + j) % PORTS, off, to, TILE_SLOT as u32, 0, 0])
                };
            // An untransposed operand's row is consecutive tiles: a cursor steps along it, each
            // tile a whole read in its slot, port `(i + j) % PORTS` ([`Sink::read`]). A
            // transposed one is read down a column.
            let thin = (flags >> GATHER_ROWS_SHIFT) & 0x1f;
            if thin > 16 || (thin != 0 && a_t) {
                return Err(super::error::RANGE);
            }
            // A by-column operand the record reads, or a mark of the L1 order on one, goes out of
            // line once a record: what follows is the interleaved code as it was before the
            // layout, byte for byte (tests in its per-tile loops, or its blocks spread apart, cost
            // every model 2-3%: the movers' code shares L1 with the compute cores' instruction
            // fetches). A resident operand's layout names nothing read: a multicast sender of `A`
            // beside a resident weight reads its `A` here, inline. A mark on `A` is refused there.
            // A `B` taken into L1 by column ([`BSpan`]) beside an interleaved (or resident) `A`
            // stays too: `A`'s tiles take the loop below ([`Sink::read`]), and `B`'s span, checked
            // before anything is read, is read out of line after them ([`gather_span_reads`]).
            let b_span = !b_resident
                && l1_by_column(rec, 3)
                && !l1_by_column(rec, 1)
                && (resident || a.col_tiles == 0);
            if !b_span
                && (l1_by_column(rec, 1)
                    || (!resident && a.col_tiles != 0)
                    || (!b_resident && (b.col_tiles != 0 || l1_by_column(rec, 3))))
            {
                let slots = [a_slot as u32, b_slot as u32];
                return gather_by_column(rec, &a, &b, slots, &mut |e| sink.entry(e));
            }
            // Checked before anything is read; `Some` for a `B` read and marked.
            let span = match b_span {
                true => gather_span(rec, &b, flags, b_at, kt, j0, cols, b_slot as u32)?,
                false => None,
            };
            for i in (0..rows).filter(|_| !resident) {
                let mut row = if a_t {
                    None
                } else {
                    Some(a.cursor(i0 + i, 0)?)
                };
                let r = if i + 1 == rows { thin } else { 0 };
                // A whole row of whole tiles (a packed `A`'s, or an FP32 one not thin): one call.
                if let Some(c) = row.as_mut().filter(|_| a_slot != TILE_SLOT || r == 0) {
                    let to = a_at + i * kt * a_slot as u32;
                    sink.row(c, kt, (i0 + i) % PORTS, to, a_slot as u32)?;
                    continue;
                }
                for kk in 0..kt {
                    let to = a_at + (i * kt + kk) * a_slot as u32;
                    match row.as_mut() {
                        // A whole tile in its slot: a packed `A`'s (untransposed, whole tiles)
                        // its own, an FP32 one's `TILE_SLOT` (unless thin, below).
                        Some(c) if a_slot != TILE_SLOT || r == 0 => {
                            let (ch, off) = c.next_with_slot(a_slot)?;
                            sink.read(ch, (i0 + i + kk) % PORTS, off, to, a_slot as u32)?;
                        }
                        // One read of the datums through row `r - 1` of face 1:
                        // face 0 whole (its rows past `r` reach only the
                        // output's padding), then face 1's first `r` rows. One
                        // entry a tile, as a whole tile is: the mover's cost is
                        // per entry as much as per byte (two face-row reads a
                        // tile measured slower on small products).
                        Some(c) => {
                            let (ch, off) = c.next()?;
                            const DATA: u32 = TILE_DATA as u32;
                            let port = (i0 + i + kk) % PORTS;
                            sink.entry([
                                op::READ,
                                ch,
                                port,
                                off + DATA,
                                to + DATA,
                                1024 + 64 * r,
                                0,
                                0,
                            ])?;
                        }
                        None => sink.entry(fetch(&a, a_t, i0 + i, kk, to)?)?,
                    }
                }
            }
            if let Some(span) = span {
                return gather_span_reads(&span, &b, &mut |e| sink.entry(e));
            }
            for kk in (0..kt).filter(|_| !b_resident) {
                let mut row = if b_t { None } else { Some(b.cursor(kk, j0)?) };
                // An untransposed row of whole tiles: one call.
                if let Some(r) = row.as_mut() {
                    let to = b_at + kk * cols * b_slot as u32;
                    sink.row(r, cols, (kk + j0) % PORTS, to, b_slot as u32)?;
                    continue;
                }
                for j in 0..cols {
                    let to = b_at + (kk * cols + j) * b_slot as u32;
                    let port = (kk + j0 + j) % PORTS;
                    match row.as_mut() {
                        // Untransposed: a whole tile in its slot (a packed `B`'s its own).
                        Some(r) => {
                            let (ch, off) = r.next_with_slot(b_slot)?;
                            sink.read(ch, port, off, to, b_slot as u32)?;
                        }
                        // The kernel transposes it: the tile as it lies, in its own slot.
                        None if b_unpacked => {
                            let (ch, off) = b.tile_in(j0 + j, kk, b_slot)?;
                            sink.read(ch, port, off, to, b_slot as u32)?;
                        }
                        None => sink.entry(fetch(&b, b_t, kk, j0 + j, to)?)?,
                    }
                }
            }
        }
        SCATTER => {
            let [_, out_at, stride, i0, rows, j0, cols, _] = h;
            let (rows, cols) = (extent(rows)?, extent(cols)?);
            let c = tensor_slotted(rec, 1)?;
            let (whole, data) = (c.slot_bytes(), c.data_bytes());
            for i in 0..rows {
                let mut row = c.cursor(i0 + i, j0)?;
                for j in 0..cols {
                    let (ch, off) = row.next_with_slot(whole)?;
                    let out = out_at + (i * cols + j) * stride;
                    sink.entry([
                        op::WRITE,
                        ch,
                        (i + j) % PORTS,
                        off + TILE_DATA as u32,
                        out,
                        data,
                        0,
                        0,
                    ])?;
                }
            }
        }
        READ_RUN | WRITE_RUN => {
            let [_, first, count, at, flags, grid_ct, grid_rt, _] = h;
            let count = extent(count)?;
            let x = tensor_slotted(rec, 1)?;
            let read = READS && (!WRITES || h[0] == READ_RUN);
            let (row, col) = (read && flags & 1 != 0, read && flags & 2 != 0);
            // The grid the run counts over: the output's for a broadcast, the
            // tensor's own otherwise (and for every older record, whose word
            // 5 is zero).
            let ct = if grid_ct != 0 { grid_ct } else { x.ct };
            if ct == 0 || x.ct == 0 || (row && col) {
                return Err(super::error::LENGTH);
            }
            let column_major = read && flags & 4 != 0;
            if column_major && grid_rt == 0 {
                return Err(super::error::LENGTH);
            }
            let transposed = read && flags & 8 != 0;
            if transposed && (row || col || column_major) {
                return Err(super::error::LENGTH);
            }
            // The moves that work on FP32 datums take FP32 tiles only.
            if x.slot != 0 && (transposed || (col && flags & 16 == 0)) {
                return Err(super::error::RANGE);
            }
            let (whole, data) = (x.slot_bytes() as u32, x.data_bytes());
            let (mut i, mut j) = if column_major {
                let (q, r) = (first / grid_rt, first % grid_rt);
                (r, q)
            } else {
                (first / ct, first % ct)
            };
            // A plain run over the tensor's own grid is consecutive tiles.
            let mut run = if !row && !col && !column_major && !transposed && ct == x.ct {
                Some(x.cursor(i, j)?)
            } else {
                None
            };
            for n in 0..count {
                if n > 0 && column_major {
                    i += 1;
                    if i == grid_rt {
                        (i, j) = (0, j + 1);
                    }
                } else if n > 0 {
                    j += 1;
                    if j == ct {
                        (i, j) = (i + 1, 0);
                    }
                }
                let slot = at + n * TILE_SLOT as u32;
                let (ch, off) = match run.as_mut() {
                    Some(r) => r.next_with_slot(whole as u64)?,
                    None if transposed => x.tile(j, i)?,
                    None => x.tile_in(
                        if row { 0 } else { i },
                        if col { 0 } else { j },
                        whole as u64,
                    )?,
                };
                let op = if col && flags & 16 == 0 {
                    op::READ_BROADCAST_COL
                } else if transposed {
                    op::READ_TRANSPOSED
                } else {
                    op::READ
                };
                sink.entry(if read {
                    [op, ch, n % PORTS, off, slot, whole, 0, 0]
                } else {
                    [
                        op::WRITE,
                        ch,
                        n % PORTS,
                        off + TILE_DATA as u32,
                        slot + TILE_DATA as u32,
                        data,
                        0,
                        0,
                    ]
                })?;
            }
        }
        SELECT_ROWS => {
            let [_, idx_at, count, bound, j0, cols, stage_at, flags] = h;
            // A BF16 table names its slots; an FP32 one, and any other flag, none.
            let half = flags & SELECT_ROWS_BF16 != 0;
            if flags & SELECT_ROWS_BLOCK != 0 {
                return select_row_blocks(rec, index, &mut |e| sink.entry(e));
            }
            if select_rows_dense(flags) {
                return select_dense_rows(rec, index, &mut |e| sink.entry(e));
            }
            if flags & ((1 << SELECT_ROWS_ASIDE_SHIFT) - 1) & !SELECT_ROWS_BF16 != 0
                || (!half && flags != 0)
            {
                return Err(super::error::RANGE);
            }
            if count == 0 || count > 32 || bound == 0 || bound > i32::MAX as u32 {
                return Err(super::error::LENGTH);
            }
            let cols = extent(cols)?;
            let table = tensor_slotted(rec, 1)?;
            if half != (table.slot != 0) {
                return Err(super::error::RANGE);
            }
            // Every tile number a checked index can name fits a `u32` (the
            // cursor adds without checking: an index comes from L1).
            let tiles = bound
                .div_ceil(32)
                .checked_mul(table.ct)
                .and_then(|t| t.checked_add(table.first));
            if table.ct == 0
                || tiles.is_none()
                || j0.checked_add(cols).is_none_or(|end| end > table.ct)
            {
                return Err(super::error::RANGE);
            }
            // Every index is read, and checked, before any read is issued; each
            // is read again where it is used, which keeps the mover's image
            // free of a copy of them.
            // 32-bit arithmetic throughout: on this core a `u64` costs
            // instructions at every step.
            const DATA: u32 = TILE_DATA as u32;
            let word = |r: u32| idx_at + DATA + (r / 16 * 256 + r % 16) * 4;
            for r in 0..count {
                if index(word(r)) >= bound {
                    return Err(super::error::DOMAIN);
                }
            }
            if half {
                return select_bf16_rows(
                    &table,
                    index,
                    [idx_at, count, j0, cols, stage_at, flags],
                    &mut |e| sink.entry(e),
                );
            }
            // A tile row's face-row `h` of row `r`: two 64-byte reads a row a tile column, each
            // congruent to `TILE_DATA` mod 64 in every slot, face row 1 1,024 bytes past face row 0.
            let face_row = |r: u32| DATA + (r / 16 * 32 + r % 16) * 64;
            let mut port = 0;
            for r in 0..count {
                let v = index(word(r));
                let (from, to) = (face_row(v % 32), face_row(r));
                let mut row = table.cursor(v / 32, j0)?;
                for j in 0..cols {
                    let (ch, off) = row.next()?;
                    for half in 0..core::hint::black_box(2) {
                        let at = j * TILE_SLOT as u32 + half * 1024;
                        let to = stage_at + to + at;
                        sink.entry([op::READ, ch, port, off + from + half * 1024, to, 64, 0, 0])?;
                        port = if port + 1 == PORTS { 0 } else { port + 1 };
                    }
                }
            }
        }
        SCATTER_ROWS if WRITES => {
            let [_, idx_at, count, bound, j0, cols, stage_at, flags] = h;
            if flags & SCATTER_ROWS_DENSE != 0 {
                return scatter_dense_rows(rec, index, &mut |e| sink.entry(e));
            }
            if flags & !(SCATTER_ROWS_BF16 | SCATTER_ROWS_COLUMN | SCATTER_ROWS_RANGE) != 0 {
                return Err(super::error::RANGE);
            }
            let (first, end) = scattered_range(flags)?;
            let (x, cols) = indexed_rows(rec, count, bound, j0, cols)?;
            // A BF16 tensor names its slots, and only a BF16 one does.
            let half = flags & SCATTER_ROWS_BF16 != 0;
            if half != (x.slot != 0) {
                return Err(super::error::RANGE);
            }
            // A face-row's bytes: 64 for FP32, 32 for BF16; a tile's slot in `X` likewise.
            let (row_bytes, slot) = match half {
                true => (32, x.slot_bytes()),
                false => (64, TILE_SLOT),
            };
            // As `SELECT_ROWS`: every index checked before any write, each
            // read again where it is used, 32-bit arithmetic throughout.
            const DATA: u32 = TILE_DATA as u32;
            let word = |r: u32| idx_at + DATA + scattered_index(flags, r);
            for r in 0..count {
                if index(word(r)) >= bound {
                    return Err(super::error::DOMAIN);
                }
            }
            let mut port = 0;
            // A whole tile row: 32 consecutive indices from a multiple of 32, each written by
            // this record (a prefill chunk's keys or values into a position-major cache). The
            // staged tile is then the destination tile's data, row for row, so each tile column
            // is one write of it, decided here from the indices the card holds.
            if count == 32 && (first, end) == (0, 32) {
                let v0 = index(word(0));
                let mut r = 1;
                while r < 32 && index(word(r)) == v0 + r {
                    r += 1;
                }
                if r == 32 && v0 % 32 == 0 {
                    let mut row = x.cursor(v0 / 32, j0)?;
                    for j in 0..cols {
                        let (ch, off) = row.next_with_slot(slot)?;
                        let from = stage_at + j * TILE_SLOT as u32 + DATA;
                        sink.entry([op::WRITE, ch, port, off + DATA, from, x.data_bytes(), 0, 0])?;
                        port = if port + 1 == PORTS { 0 } else { port + 1 };
                    }
                    return Ok(());
                }
            }
            let face_row = |r: u32, h: u32| DATA + ((r / 16 * 2 + h) * 16 + r % 16) * row_bytes;
            for r in first..end.min(count) {
                let v = index(word(r));
                // A later index naming the same row is the one written.
                let mut later = r + 1;
                while later < count && index(word(later)) != v {
                    later += 1;
                }
                if later < count {
                    continue;
                }
                let mut row = x.cursor(v / 32, j0)?;
                for j in 0..cols {
                    let (ch, off) = row.next_with_slot(slot)?;
                    for half in 0..core::hint::black_box(2) {
                        let to = off + face_row(v % 32, half);
                        let from = stage_at + j * TILE_SLOT as u32 + face_row(r, half);
                        sink.entry([op::WRITE, ch, port, to, from, row_bytes, 0, 0])?;
                        port = if port + 1 == PORTS { 0 } else { port + 1 };
                    }
                }
            }
        }
        POKE_RUN => {
            // RISCV B's, as `Mover::permits` has it: it is not a write, so NC does not
            // reach the mailbox words through a record either.
            if !READS {
                return Err(super::error::DIRECTION);
            }
            let count = h[2] as usize;
            if count == 0 || count > POKE_RUN_MAX {
                return Err(super::error::RANGE);
            }
            // The words past the run are zero, so a record cannot carry a value
            // the expansion never writes and the card's own loop would.
            for k in count..POKE_RUN_MAX {
                if poke_run_word(rec, k) != 0 {
                    return Err(super::error::OP);
                }
            }
            for k in 0..count {
                let at = h[1].checked_add(4 * k as u32).ok_or(super::error::RANGE)?;
                // Every word through `op::POKE`, which bounds it to one role's mailbox.
                sink.entry([op::POKE, at, poke_run_word(rec, k), 0, 0, 0, 0, 0])?;
            }
        }
        FILL_PAD => pad::<false>(rec, &mut |e| sink.entry(e))?,
        PAD_WRITE => pad::<true>(rec, &mut |e| sink.entry(e))?,
        _ => return Err(super::error::OP),
    }
    Ok(())
}

/// [`SELECT_ROWS`]'s and [`SCATTER_ROWS`]'s shared header checks: `count`
/// indices of a tensor of `bound` rows, tile columns `j0..j0 + cols` of the
/// record's tensor, which this returns with the checked `cols`.
#[inline(always)]
fn indexed_rows(
    rec: &[[u32; 8]],
    count: u32,
    bound: u32,
    j0: u32,
    cols: u32,
) -> Result<(TensorRef, u32), u32> {
    if count == 0 || count > 32 || bound == 0 || bound > i32::MAX as u32 {
        return Err(super::error::LENGTH);
    }
    let cols = extent(cols)?;
    let x = tensor_slotted(rec, 1)?;
    // Every tile number a checked index can name fits a `u32` (the cursor
    // adds without checking: an index comes from L1).
    let tiles = bound
        .div_ceil(32)
        .checked_mul(x.ct)
        .and_then(|t| t.checked_add(x.first));
    if x.ct == 0 || tiles.is_none() || j0.checked_add(cols).is_none_or(|end| end > x.ct) {
        return Err(super::error::RANGE);
    }
    Ok((x, cols))
}

/// [`FILL_PAD`]'s edge tiles (`WRITE` false: each read into its slot and
/// filled) or [`PAD_WRITE`]'s (`WRITE` true: each written back from it).
fn pad<const WRITE: bool>(
    rec: &[[u32; 8]],
    emit: &mut impl FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    let [_, value, first, count, rows, cols, stage, rt] = rec[0];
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
        let (ch, off) = a.tile(i, j)?;
        let at = stage + n * TILE_SLOT as u32;
        if WRITE {
            emit([
                op::WRITE,
                ch,
                n % PORTS,
                off + TILE_DATA as u32,
                at + TILE_DATA as u32,
                4096,
                0,
                0,
            ])?;
        } else {
            emit([op::READ, ch, n % PORTS, off, at, TILE_SLOT as u32, 0, 0])?;
            let vr = if i == rt - 1 { rows } else { 0 };
            let vc = if j == a.ct - 1 { cols } else { 0 };
            emit([op::FILL, value, vr | vc << 8, at, 0, 0, 0, 0])?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;
    use std::vec::Vec;

    /// The POKEs a record expands to, or the error.
    fn poked(rec: &[[u32; 8]; 2]) -> Result<Vec<(u32, u32)>, u32> {
        let mut got = Vec::new();
        expand(rec, |e| {
            assert_eq!(e[0], op::POKE);
            assert_eq!(&e[3..], &[0; 5], "a POKE carries nothing past its value");
            got.push((e[1], e[2]));
            Ok(())
        })?;
        Ok(got)
    }

    /// The mailbox of role 1, whose words are the ones a trace pokes.
    fn mailbox_word(k: u32) -> u32 {
        (crate::mailbox::role::Mailbox::of(1).base() + 0x1C + 4 * k as u64) as u32
    }

    #[test]
    fn a_poke_run_expands_to_the_pokes_it_was_built_from() {
        for count in 1..=POKE_RUN_MAX {
            let values: Vec<u32> = (0..count as u32).map(|k| 0xA000_0000 + k).collect();
            let at = mailbox_word(0);
            let rec = poke_run(at, &values);
            assert_eq!(len(rec[0][0]), rec.len());
            let want: Vec<(u32, u32)> = values
                .iter()
                .enumerate()
                .map(|(k, &v)| (at + 4 * k as u32, v))
                .collect();
            assert_eq!(poked(&rec).unwrap(), want, "{count} words");
        }
    }

    #[test]
    fn a_poke_run_is_refused_for_a_count_or_a_stray_word_the_pokes_would_not_have() {
        let at = mailbox_word(0);
        let mut rec = poke_run(at, &[1, 2, 3]);
        assert!(poked(&rec).is_ok());
        // A value past the count: the card's own loop would not write it, so the
        // record is not one the host built.
        let mut stray = rec;
        stray[0][6] = 9;
        assert_eq!(poked(&stray), Err(super::super::error::OP));
        let mut stray = rec;
        stray[1][7] = 9;
        assert_eq!(poked(&stray), Err(super::super::error::OP));
        for count in [0, POKE_RUN_MAX as u32 + 1, u32::MAX] {
            rec[0][2] = count;
            assert_eq!(
                poked(&rec),
                Err(super::super::error::RANGE),
                "count {count}"
            );
        }
    }

    #[test]
    fn a_poke_run_outside_a_role_mailbox_is_refused_word_by_word() {
        let usable = 0xFF;
        let decode = |rec: &[[u32; 8]; 2]| -> Result<(), u32> {
            expand(rec, |e| super::super::Entry::decode(usable, e).map(|_| ()))
        };
        // The last word of role 2's mailbox: in, and one word past it: out.
        let last =
            (crate::mailbox::role::Mailbox::of(2).base() + crate::mailbox::MAILBOX_SIZE - 4) as u32;
        assert!(decode(&poke_run(last, &[7])).is_ok());
        assert!(decode(&poke_run(last + 4, &[7])).is_err());
        // A run that starts inside and runs past the end is refused, though its
        // first word is pokeable.
        assert!(decode(&poke_run(last - 4, &[7, 7])).is_ok());
        assert!(decode(&poke_run(last, &[7, 7])).is_err());
        // The mover's own mailbox and L1 are not pokeable at all.
        assert!(decode(&poke_run(0x2_0000, &[7, 7])).is_err());
    }

    #[test]
    fn only_the_reader_runs_a_poke_run() {
        let rec = poke_run(mailbox_word(0), &[1, 2]);
        assert_eq!(direction(POKE_RUN), None);
        assert!(super::super::Mover::B.permits(POKE_RUN));
        assert!(!super::super::Mover::NC.permits(POKE_RUN));
        assert_eq!(
            expand_writes(&rec, |_| 0, |_| Ok(())),
            Err(super::super::error::DIRECTION)
        );
        assert!(expand_reads(&rec, &mut |_| 0, |_| Ok(())).is_ok());
    }

    /// A gather with both operands resident reads nothing, and is still a whole record: its
    /// tensor references are checked as any gather's are, and a prefetch or a weight stream (whose
    /// reads are `B`'s) is refused with it.
    #[test]
    fn a_gather_with_both_operands_resident_reads_nothing() {
        let (a, b) = (t(3, 3), t(3, 2));
        let [a0, a1] = a.encode();
        let [b0, b1] = b.encode();
        let both = GATHER_A_RESIDENT | GATHER_B_RESIDENT;
        let head = |flags: u32| [GATHER, flags | 3 << 8, 0x20000, 0x60000, 0, 2, 0, 2];
        let mut reads = 0;
        assert_eq!(
            expand_reads(
                &[head(both), a0, a1, b0, b1],
                |_| 0,
                |_| {
                    reads += 1;
                    Ok(())
                }
            ),
            Ok(())
        );
        assert_eq!(reads, 0);
        for flags in [both | GATHER_PREFETCH, both | GATHER_STREAM] {
            assert_eq!(
                expand_reads(&[head(flags), a0, a1, b0, b1], |_| 0, |_| Ok(())),
                Err(super::super::error::RANGE),
                "{flags:#x}"
            );
        }
        let [mut x0, x1] = a.encode();
        x0[0] = 9;
        assert_eq!(
            expand_reads(&[head(both), x0, x1, b0, b1], |_| 0, |_| Ok(())),
            Err(super::super::error::RANGE),
            "a reference past eight channels is refused, read or not"
        );
    }

    /// Every tile a record names is the one `TensorRef::tile` gives: the
    /// cursor that steps along rows agrees with dividing per tile, across a
    /// channel wrap mid-row and a tensor that starts mid-grid.
    #[test]
    fn records_walk_rows_to_the_same_tiles_as_dividing_per_tile() {
        let mut a = t(3, 5);
        a.first = 2;
        let mut b = t(3, 7);
        b.first = 4;
        let [a0, a1] = a.encode();
        let [b0, b1] = b.encode();
        let (i0, rows, j0, cols, kt) = (1u32, 2u32, 2u32, 3u32, 4u32);
        for flags in [0u32, 1, 2, 3] {
            let head = [
                GATHER,
                flags | (kt << 8),
                0x2_0000,
                0x6_0000,
                i0,
                rows,
                j0,
                cols,
            ];
            let mut got = Vec::new();
            expand(&[head, a0, a1, b0, b1], |e| {
                got.push((e[1], e[3]));
                Ok(())
            })
            .unwrap();
            let mut want = Vec::new();
            for i in 0..rows {
                for kk in 0..kt {
                    let (r, c) = if flags & 1 != 0 {
                        (kk, i0 + i)
                    } else {
                        (i0 + i, kk)
                    };
                    want.push(a.tile(r, c).unwrap());
                }
            }
            for kk in 0..kt {
                for j in 0..cols {
                    let (r, c) = if flags & 2 != 0 {
                        (j0 + j, kk)
                    } else {
                        (kk, j0 + j)
                    };
                    want.push(b.tile(r, c).unwrap());
                }
            }
            assert_eq!(got, want, "flags {flags}");
        }
        // A scatter, and a plain run from mid-row.
        let head = [SCATTER, 0x2_0000, TILE_SLOT as u32, i0, rows, j0, cols, 0];
        let mut got = Vec::new();
        expand(&[head, b0, b1], |e| {
            got.push((e[1], e[3] - TILE_DATA as u32));
            Ok(())
        })
        .unwrap();
        let want: Vec<_> = (0..rows)
            .flat_map(|i| (0..cols).map(move |j| (i0 + i, j0 + j)))
            .map(|(i, j)| b.tile(i, j).unwrap())
            .collect();
        assert_eq!(got, want, "scatter");
        let head = [READ_RUN, 6, 11, 0x2_0000, 0, 0, 0, 0];
        let mut got = Vec::new();
        expand(&[head, a0, a1], |e| {
            got.push((e[1], e[3]));
            Ok(())
        })
        .unwrap();
        let want: Vec<_> = (6..17).map(|n| a.tile(n / 5, n % 5).unwrap()).collect();
        assert_eq!(got, want, "run");
        // Transposed, over a 3-wide grid: tile `(i, j)` is `(j, i)`, each
        // read through `READ_TRANSPOSED`.
        let head = [READ_RUN, 1, 5, 0x2_0000, 8, 3, 0, 0];
        let mut got = Vec::new();
        expand(&[head, a0, a1], |e| {
            assert_eq!(e[0], op::READ_TRANSPOSED);
            got.push((e[1], e[3]));
            Ok(())
        })
        .unwrap();
        let want: Vec<_> = (1..6).map(|n| a.tile(n % 3, n / 3).unwrap()).collect();
        assert_eq!(got, want, "transposed run");
        // A column broadcast over a 3-wide grid: tile `(i, 0)` for every
        // `(i, j)`, through `READ_BROADCAST_COL`, or read as it lies.
        for (flags, want_op) in [
            (2, op::READ_BROADCAST_COL),
            (READ_RUN_COL_AS_IT_LIES, op::READ),
        ] {
            let head = [READ_RUN, 1, 5, 0x2_0000, flags, 3, 0, 0];
            let mut got = Vec::new();
            expand(&[head, a0, a1], |e| {
                assert_eq!(e[0], want_op, "flags {flags}");
                got.push((e[1], e[3]));
                Ok(())
            })
            .unwrap();
            let want: Vec<_> = (1..6).map(|n| a.tile(n / 3, 0).unwrap()).collect();
            assert_eq!(got, want, "column run, flags {flags}");
        }
        // Not with a broadcast or column-major order.
        for flags in [9, 10, 12] {
            let head = [READ_RUN, 0, 1, 0x2_0000, flags, 3, 2, 0];
            assert!(
                expand(&[head, a0, a1], |_| Ok(())).is_err(),
                "flags {flags}"
            );
        }
    }

    /// A gather told `A`'s last tile row has `r` rows reads that row's tiles
    /// from their first datum through row `r - 1` of face 1 -- where the face
    /// layout puts it, at the same offset in GDDR and L1, one read a tile as a
    /// whole tile is -- and everything else as whole tiles,
    /// as before; `r` past 16, or with `A` transposed, is refused.
    #[test]
    fn a_thin_gather_reads_the_first_rows_of_a_last_tile_row() {
        let mut a = t(3, 5);
        a.first = 2;
        let mut b = t(3, 7);
        b.first = 4;
        let [a0, a1] = a.encode();
        let [b0, b1] = b.encode();
        let (i0, rows, j0, cols, kt) = (1u32, 2u32, 2u32, 3u32, 4u32);
        let (a_at, b_at) = (0x2_0000u32, 0x6_0000u32);
        let gather = |flags: u32| {
            let head = [GATHER, flags | kt << 8, a_at, b_at, i0, rows, j0, cols];
            let mut got = Vec::new();
            expand(&[head, a0, a1, b0, b1], |e| {
                got.push(e);
                Ok(())
            })
            .map(|_| got)
        };
        let whole = gather(0).unwrap();
        for r in [1u32, 2, 15, 16] {
            for b_t in [0, 2] {
                let got = gather(gather_rows(r) | b_t).unwrap();
                let whole = gather(b_t).unwrap();
                // Row 0's `A` tiles as before, then row 1's thin, then `B` as before.
                let k = kt as usize;
                assert_eq!(got[..k], whole[..k], "r {r}");
                for kk in 0..k {
                    let w = whole[k + kk];
                    let e = got[k + kk];
                    // From the first datum through row `r - 1` of face 1, whose
                    // 16 datums start where the face layout says.
                    let data = 16;
                    let row = crate::dm::face_index(r as usize - 1, 16) as u32;
                    let end = 16 + 4 * (row + 16);
                    assert_eq!(
                        [e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]],
                        [
                            op::READ,
                            w[1],
                            w[2],
                            w[3] + data,
                            w[4] + data,
                            end - data,
                            0,
                            0
                        ],
                        "r {r}, kk {kk}"
                    );
                    // Congruent mod 64 at both ends, as a read must be.
                    assert_eq!(e[3] % 64, e[4] % 64);
                }
                assert_eq!(got[2 * k..], whole[2 * k..], "r {r}: B unchanged");
            }
        }
        assert_eq!(gather(0).unwrap(), whole, "0 is whole tiles");
        for bad in [gather_rows(17), gather_rows(31), gather_rows(1) | 1] {
            assert_eq!(gather(bad), Err(super::super::error::RANGE), "{bad:#x}");
        }
    }

    /// A prefetch cursor gives a resident-`A` prefetch `GATHER`'s reads in [`expand_reads`]'s
    /// order, and refuses what it refuses; any other record is not its.
    #[test]
    fn a_prefetch_cursor_reads_what_the_expansion_does() {
        let mut cases = 0;
        for (n, ct, first) in [(1u8, 5u32, 0u32), (3, 7, 4), (8, 64, 9), (5, 1, 2)] {
            let mut b = t(n, ct);
            b.first = first;
            let a = t(2, 3);
            for (kt, cols, j0) in [(1u32, 1u32, 0u32), (4, 3, 2), (32, 2, 0), (7, 1, 0)] {
                if j0 + cols > ct {
                    continue;
                }
                for flags in [
                    GATHER_A_RESIDENT,
                    GATHER_A_RESIDENT | 1,
                    GATHER_A_RESIDENT | gather_rows(5),
                    GATHER_A_RESIDENT | 2 | GATHER_B_UNPACK_TRANSPOSE,
                    GATHER_A_RESIDENT | GATHER_B_BF16,
                    GATHER_A_RESIDENT | gather_rows(5) | GATHER_B_BF16,
                    GATHER_A_RESIDENT | GATHER_B_BF16 | 2 | GATHER_B_UNPACK_TRANSPOSE,
                ] {
                    let head = |f: u32| [GATHER, f | kt << 8, 0x2_0000, 0x6_0000, 0, 1, j0, cols];
                    let rec = |f: u32| {
                        let [a0, a1] = a.encode();
                        let [b0, b1] = b.encode();
                        [head(f), a0, a1, b0, b1]
                    };
                    let mut want = Vec::new();
                    let expanded = expand_reads(
                        &rec(flags | GATHER_PREFETCH),
                        |_| 0,
                        |e| {
                            want.push(e);
                            Ok(())
                        },
                    );
                    let mut c = PrefetchCursor::new(&rec(flags | GATHER_PREFETCH))
                        .map(|c| c.expect("a resident-A prefetch GATHER is the cursor's"));
                    let mut got = Vec::new();
                    let walked = match c.as_mut() {
                        Ok(c) => loop {
                            match c.next() {
                                None => break Ok(()),
                                Some(Ok(e)) => got.push(e),
                                Some(Err(code)) => break Err(code),
                            }
                        },
                        Err(&mut code) => Err(code),
                    };
                    assert_eq!(walked, expanded, "{flags:#x} kt {kt} cols {cols}");
                    if expanded.is_ok() {
                        assert_eq!(got, want, "{flags:#x} kt {kt} cols {cols}");
                    }
                    // Without the flag, or with `A` read, it is not the cursor's.
                    assert_eq!(PrefetchCursor::new(&rec(flags)), Ok(None));
                    let read_a = flags & !GATHER_A_RESIDENT & !1;
                    assert_eq!(
                        PrefetchCursor::new(&rec(read_a | GATHER_PREFETCH)),
                        Ok(None)
                    );
                    cases += 1;
                }
            }
        }
        assert!(cases > 40);
        // What the expansion refuses: an empty `B`, a transposing read, a resident `B`, a weight
        // stream's cap with a prefetch's, `kt` 0.
        let empty = TensorRef::default();
        for (flags, b) in [
            (GATHER_A_RESIDENT, empty),
            (GATHER_A_RESIDENT | 2, t(2, 4)),
            (GATHER_A_RESIDENT | GATHER_B_RESIDENT, t(2, 4)),
            (GATHER_A_RESIDENT | GATHER_STREAM, t(2, 4)),
            (GATHER_A_RESIDENT | GATHER_B_BF16 | 2, t(2, 4)),
            (
                GATHER_A_RESIDENT
                    | gather_b_format(crate::tile::L1Format::Bfp8).unwrap()
                    | 2
                    | GATHER_B_UNPACK_TRANSPOSE,
                t(2, 4),
            ),
        ] {
            let [a0, a1] = t(2, 4).encode();
            let [b0, b1] = b.encode();
            let rec = [
                [
                    GATHER,
                    flags | GATHER_PREFETCH | 2 << 8,
                    0x2_0000,
                    0x6_0000,
                    0,
                    1,
                    0,
                    2,
                ],
                a0,
                a1,
                b0,
                b1,
            ];
            let expanded = expand_reads(&rec, |_| 0, |_| Ok(()));
            assert!(expanded.is_err(), "{flags:#x}");
            let walked = PrefetchCursor::new(&rec).and_then(|c| {
                let mut c = c.expect("its");
                c.next().transpose().map(|_| ())
            });
            assert_eq!(walked, expanded, "{flags:#x}");
        }
    }

    /// A gather with `A` resident is the same gather without `A`'s entries -- whole, thin,
    /// transposed and packed BF16 -- with `B`'s unchanged, and one with `B` resident the same
    /// gather without `B`'s; `kt` is read past the flags; and a flag bit above it is refused.
    #[test]
    fn a_resident_gather_reads_only_b() {
        let mut a = t(3, 5);
        a.first = 2;
        let mut b = t(3, 7);
        b.first = 4;
        let [a0, a1] = a.encode();
        let [b0, b1] = b.encode();
        let (i0, rows, j0, cols, kt) = (1u32, 2u32, 2u32, 3u32, 4u32);
        let gather = |flags: u32, a0: [u32; 8], b0: [u32; 8]| {
            let head = [
                GATHER,
                flags | kt << 8,
                0x2_0000,
                0x6_0000,
                i0,
                rows,
                j0,
                cols,
            ];
            let mut got = Vec::new();
            expand(&[head, a0, a1, b0, b1], |e| {
                got.push(e);
                Ok(())
            })
            .map(|_| got)
        };
        let a_entries = (rows * kt) as usize;
        for flags in [0, 1, 2, 3, gather_rows(1), gather_rows(16) | 2] {
            let whole = gather(flags, a0, b0).unwrap();
            let resident = gather(flags | GATHER_A_RESIDENT, a0, b0).unwrap();
            assert_eq!(resident, whole[a_entries..], "flags {flags:#x}");
            assert!(resident.iter().all(|e| e[4] >= 0x6_0000), "only B's slots");
        }
        // `B` resident: `A`'s entries, unchanged, and nothing of `B`'s.
        for flags in [0, 1, 2, 3, gather_rows(1), gather_rows(16) | 2] {
            let whole = gather(flags, a0, b0).unwrap();
            let resident = gather(flags | GATHER_B_RESIDENT, a0, b0).unwrap();
            assert_eq!(resident, whole[..a_entries], "flags {flags:#x}");
            assert!(resident.iter().all(|e| e[4] < 0x6_0000), "only A's slots");
            assert_eq!(
                gather(flags | GATHER_A_RESIDENT | GATHER_B_RESIDENT, a0, b0),
                Ok(Vec::new()),
                "flags {flags:#x}"
            );
        }
        assert_eq!(gather_kt(GATHER_B_RESIDENT | 7 << 8), 7);
        assert_eq!(gather_kt(GATHER_A_RESIDENT | 7 << 8 | 0xff), 7);
        // A prefetch reads what the same record reads without the flag (only the ID differs),
        // and only as plain reads: not packed BF16, not a transposing move.
        assert_eq!(gather_kt(GATHER_PREFETCH | 7 << 8), 7);
        for flags in [
            0,
            GATHER_A_RESIDENT,
            GATHER_A_RESIDENT | 1,
            2 | GATHER_B_UNPACK_TRANSPOSE,
        ] {
            assert_eq!(
                gather(flags | GATHER_PREFETCH, a0, b0),
                gather(flags, a0, b0),
                "{flags:#x}"
            );
        }
        for flags in [
            GATHER_B_RESIDENT | GATHER_A_RESIDENT,
            GATHER_B_RESIDENT,
            1,
            2,
        ] {
            assert_eq!(
                gather(flags | GATHER_PREFETCH, a0, b0),
                Err(super::super::error::RANGE),
                "{flags:#x}"
            );
        }
        // A weight stream reads what the record reads; it is no prefetch.
        for flags in [0, GATHER_A_RESIDENT, 2 | GATHER_B_UNPACK_TRANSPOSE] {
            assert_eq!(
                gather(flags | GATHER_STREAM, a0, b0),
                gather(flags, a0, b0),
                "{flags:#x}"
            );
            assert_eq!(
                gather(flags | GATHER_STREAM | GATHER_PREFETCH, a0, b0),
                Err(super::super::error::RANGE),
                "{flags:#x}"
            );
        }
        // Bits 29-31 name `B`'s format: codes past the last format are refused, and each format
        // reads `B` whole in slots of its own size.
        for code in GATHER_FORMATS.len() as u32..8 {
            assert_eq!(
                gather(code << GATHER_B_FORMAT_SHIFT, a0, b0),
                Err(super::super::error::RANGE),
                "code {code}"
            );
        }
        for format in GATHER_FORMATS {
            let flags = gather_b_format(format).unwrap();
            let slot = crate::format::TileFormat::new(format).slot_bytes() as u32;
            let reads = gather(flags | GATHER_A_RESIDENT, a0, b0).unwrap();
            assert!(
                !reads.is_empty() && reads.iter().all(|e| e[5] == slot),
                "{format:?}"
            );
        }
        // Bits 22-24 name `A`'s, alike: each format reads `A` whole in slots of its own size, one
        // after another from `a_at`, and `B` as before; codes past the last are refused, and so is
        // a packed `A` with what only an FP32 one takes (a transposed read, thin rows, packed BF16).
        let fp32 = gather(0, a0, b0).unwrap();
        let a_entries = (rows * kt) as usize;
        for code in GATHER_FORMATS.len() as u32..8 {
            assert_eq!(
                gather(code << GATHER_A_FORMAT_SHIFT, a0, b0),
                Err(super::super::error::RANGE),
                "code {code}"
            );
        }
        for format in GATHER_FORMATS {
            let flags = gather_a_format(format).unwrap();
            let slot = crate::format::TileFormat::new(format).slot_bytes() as u32;
            let reads = gather(flags, a0, b0).unwrap();
            assert_eq!(reads[a_entries..], fp32[a_entries..], "{format:?}: B");
            for (n, e) in reads[..a_entries].iter().enumerate() {
                assert_eq!(e[5], slot, "{format:?}");
                assert_eq!(e[4], 0x2_0000 + n as u32 * slot, "{format:?}");
            }
            assert_eq!(
                gather(flags | GATHER_A_RESIDENT, a0, b0).unwrap(),
                fp32[a_entries..],
                "{format:?}: resident"
            );
            if format != crate::tile::L1Format::Fp32 {
                for bad in [1, gather_rows(3)] {
                    assert_eq!(
                        gather(flags | bad, a0, b0),
                        Err(super::super::error::RANGE),
                        "{format:?}, {bad:#x}"
                    );
                }
            }
        }
        assert_eq!(gather_kt(GATHER_A_FORMAT_MASK | 0x3fff << 8), 0x3fff);
    }

    /// A BF16 `B` ([`GATHER_B_BF16`]) is read from its own slots: each tile's whole
    /// [`super::super::BF16_TILE_SLOT`] from where a BF16 tensor keeps it (slot `t / n` of 2,112
    /// bytes on channel `t % n`), into a 2,112-byte L1 slot of its own (an FP32 `B`'s ring holds
    /// half the tiles in the same bytes), and `A`'s entries are untouched -- whole, thin, transposed, resident, streamed. A transposed BF16
    /// `B` is read as it lies for the kernel's unpacker to transpose ([`GATHER_B_UNPACK_TRANSPOSE`]);
    /// read transposed by the mover, or in another packed format, it is refused.
    #[test]
    fn a_bf16_b_reads_its_own_slots_whole() {
        use super::super::BF16_TILE_SLOT;
        let mut a = t(3, 5);
        a.first = 2;
        let mut b = t(3, 7);
        b.first = 4;
        let [a0, a1] = a.encode();
        let [b0, b1] = b.encode();
        let (i0, rows, j0, cols, kt) = (1u32, 2u32, 2u32, 3u32, 4u32);
        let gather = |flags: u32| {
            let head = [
                GATHER,
                flags | kt << 8,
                0x2_0000,
                0x6_0000,
                i0,
                rows,
                j0,
                cols,
            ];
            let mut got = Vec::new();
            expand(&[head, a0, a1, b0, b1], |e| {
                got.push(e);
                Ok(())
            })
            .map(|_| got)
        };
        let mut cases = 0;
        for flags in [
            0,
            1,
            gather_rows(5),
            GATHER_A_RESIDENT,
            GATHER_STREAM,
            GATHER_A_RESIDENT | GATHER_PREFETCH,
            // Transposed by the kernel's unpacker: tile `(kk, j)` of `op(B)` is `B`'s `(j, kk)`,
            // read as it lies in its own slot.
            2 | GATHER_B_UNPACK_TRANSPOSE,
            GATHER_A_RESIDENT | GATHER_PREFETCH | 2 | GATHER_B_UNPACK_TRANSPOSE,
        ] {
            let f32_b = gather(flags).unwrap();
            let bf16_b = gather(flags | GATHER_B_BF16).unwrap();
            assert_eq!(f32_b.len(), bf16_b.len(), "{flags:#x}");
            let first_b = f32_b.iter().position(|e| e[4] >= 0x6_0000).unwrap();
            assert_eq!(
                bf16_b[..first_b],
                f32_b[..first_b],
                "A's entries, {flags:#x}"
            );
            for (n, (got, was)) in bf16_b[first_b..].iter().zip(&f32_b[first_b..]).enumerate() {
                let (kk, j) = (n as u32 / cols, n as u32 % cols);
                let tile = if flags & 2 != 0 {
                    b.first + (j0 + j) * b.ct + kk
                } else {
                    b.first + kk * b.ct + j0 + j
                };
                let (slot, c) = (tile / b.n as u32, (tile % b.n as u32) as usize);
                let want = [
                    op::READ,
                    b.channels[c] as u32,
                    was[2],
                    b.base[c] + slot * BF16_TILE_SLOT as u32,
                    0x6_0000 + (kk * cols + j) * BF16_TILE_SLOT as u32,
                    BF16_TILE_SLOT as u32,
                    0,
                    0,
                ];
                assert_eq!(*got, want, "{flags:#x}, B tile {n}");
                assert_eq!(
                    got[4] - 0x6_0000,
                    (was[4] - 0x6_0000) / TILE_SLOT as u32 * BF16_TILE_SLOT as u32,
                    "the FP32 B's L1 slot, compacted"
                );
                cases += 1;
            }
        }
        assert!(cases > 50);
        let bfp8 = gather_b_format(crate::tile::L1Format::Bfp8).unwrap();
        for bad in [
            GATHER_B_BF16 | 2,
            bfp8 | 2,
            bfp8 | 2 | GATHER_B_UNPACK_TRANSPOSE,
        ] {
            assert_eq!(gather(bad), Err(super::super::error::RANGE), "{bad:#x}");
        }
    }

    /// A `B` the unpacker transposes is read as it lies: the same tiles, to the same slots, as
    /// the transposed gather, each a plain `READ` where that one is `READ_TRANSPOSED`. Refused
    /// without the transpose flag, and with packed BF16.
    #[test]
    fn an_unpacker_transposed_b_is_read_as_it_lies() {
        let a = t(3, 5);
        let b = t(7, 4);
        let [a0, a1] = a.encode();
        let [b0, b1] = b.encode();
        let (i0, rows, j0, cols, kt) = (1u32, 2u32, 2u32, 3u32, 4u32);
        let gather = |flags: u32| {
            let head = [
                GATHER,
                flags | kt << 8,
                0x2_0000,
                0x6_0000,
                i0,
                rows,
                j0,
                cols,
            ];
            let mut got = Vec::new();
            expand(&[head, a0, a1, b0, b1], |e| {
                got.push(e);
                Ok(())
            })
            .map(|_| got)
        };
        for a_flag in [0, 1] {
            let software = gather(a_flag | 2).unwrap();
            let unpacked = gather(a_flag | 2 | GATHER_B_UNPACK_TRANSPOSE).unwrap();
            assert_eq!(software.len(), unpacked.len());
            let mut b_reads = 0;
            for (s, u) in software.iter().zip(&unpacked) {
                if s[4] >= 0x6_0000 {
                    assert_eq!(s[0], op::READ_TRANSPOSED);
                    assert_eq!(u[0], op::READ);
                    assert_eq!(s[1..], u[1..], "the same tile to the same slot");
                    b_reads += 1;
                } else {
                    assert_eq!(s, u);
                }
            }
            assert_eq!(b_reads, kt * cols);
        }
        assert_eq!(
            gather(GATHER_B_UNPACK_TRANSPOSE),
            Err(super::super::error::RANGE)
        );
    }

    const IDX: u32 = 0x2_0000;
    const STAGE: u32 = 0x4_0000;

    /// An L1 holding `values` as the index tile at `IDX`: the reader a record
    /// is expanded with, which refuses any address but an index word's.
    fn l1_of(values: &[u32]) -> impl FnMut(u32) -> u32 {
        let mut words = std::collections::HashMap::new();
        for (r, &v) in values.iter().enumerate() {
            words.insert(IDX + 16 + crate::dm::face_index(0, r) as u32 * 4, v);
        }
        move |at| *words.get(&at).unwrap_or_else(|| panic!("read of {at:#x}"))
    }

    /// A `SELECT_ROWS` of `count` indices from `bound` rows, tile columns
    /// `j0..j0 + cols` of `table`.
    fn select(table: TensorRef, bound: u32, count: u32, j0: u32, cols: u32) -> [[u32; 8]; 3] {
        let [m0, m1] = table.encode();
        [[SELECT_ROWS, IDX, count, bound, j0, cols, STAGE, 0], m0, m1]
    }

    /// Each index's two face-rows of every tile column are read to the output
    /// row's, from the tile `TensorRef::tile` names, in an order and by an
    /// offset the face layout (`face_index`) gives independently of `expand`'s
    /// own arithmetic -- across a channel wrap mid-row, a view that starts
    /// mid-grid, the first and last rows, and a row either side of a tile.
    #[test]
    fn select_rows_reads_the_face_rows_of_each_index() {
        let mut table = t(3, 5);
        table.first = 2;
        let bound = 100; // four tile rows, the last ragged
        let values = [
            0u32, 99, 31, 32, 33, 5, 5, 64, 17, 16, 63, 95, 1, 2, 3, 4, 5, 6,
        ];
        let (j0, cols) = (1u32, 3u32);
        let rec = select(table, bound, values.len() as u32, j0, cols);
        let mut got = Vec::new();
        expand_reads(&rec, l1_of(&values), |e| {
            got.push(e);
            Ok(())
        })
        .unwrap();
        let mut want = Vec::new();
        for (r, &v) in values.iter().enumerate() {
            for j in 0..cols {
                let (ch, off) = table.tile(v / 32, j0 + j).unwrap();
                for h in 0..2usize {
                    let from = off as u64
                        + TILE_DATA
                        + 4 * crate::dm::face_index((v % 32) as usize, 16 * h) as u64;
                    let to = STAGE as u64
                        + j as u64 * TILE_SLOT
                        + TILE_DATA
                        + 4 * crate::dm::face_index(r, 16 * h) as u64;
                    let n = want.len() as u32;
                    want.push([op::READ, ch, n % PORTS, from as u32, to as u32, 64, 0, 0]);
                }
            }
        }
        assert_eq!(got, want);
        // What a GDDR read needs (`Descriptor::decode`): source and
        // destination congruent mod 64, whichever row either is.
        for e in &got {
            assert_eq!(e[3] % 64, e[4] % 64);
        }
        assert_eq!(got.len(), values.len() * cols as usize * 2);
    }

    /// A dense table's rows ([`SELECT_ROWS_DENSE`]): one read an index, of the slot
    /// `TensorRef::tile` names for the row and the column group, to the block row of its place.
    /// Refused: a group over two slots, one past the row, an index at the bound.
    #[test]
    fn select_rows_reads_a_dense_row_in_one_piece() {
        for half in [0, SELECT_ROWS_BF16] {
            dense_rows_read_in_one_piece(half);
        }
    }

    fn dense_rows_read_in_one_piece(half: u32) {
        let mut table = t(3, 2); // rows of 2 slots, 64 columns of 32 datums
        table.first = 5;
        table.slot = half * BF16_TILE_SLOT as u32;
        let (column, slot) = (128 >> half, table.slot_bytes());
        let values = [0u32, 99, 7, 7, 98];
        let rec = |bound, j0, cols| {
            let mut rec = select(table, bound, values.len() as u32, j0, cols);
            rec[0][4] = j0 / 32;
            rec[0][7] = half | SELECT_ROWS_DENSE | (j0 % 32) << SELECT_ROWS_ASIDE_SHIFT;
            rec
        };
        for (j0, cols) in [(0u32, 16u32), (16, 16), (48, 16), (33, 4), (32, 32)] {
            let mut got = Vec::new();
            expand_reads(&rec(100, j0, cols), l1_of(&values), |e| {
                got.push(e);
                Ok(())
            })
            .unwrap();
            let want: Vec<[u32; 8]> = (values.iter().enumerate())
                .map(|(r, &v)| {
                    let (ch, off) = table.tile_in(v, j0 / 32, slot).unwrap();
                    let from = off + TILE_DATA as u32 + j0 % 32 * column;
                    let to = STAGE + r as u32 * cols * column;
                    [
                        op::READ,
                        ch,
                        r as u32 % PORTS,
                        from,
                        to,
                        cols * column,
                        0,
                        0,
                    ]
                })
                .collect();
            assert_eq!(got, want, "{j0} + {cols}");
        }
        let refused = |rec: &[[u32; 8]; 3]| expand_reads(rec, l1_of(&values), |_| panic!("a read"));
        for (j0, cols) in [(24, 16), (64, 1), (60, 8), (u32::MAX, 2)] {
            let r = refused(&rec(100, j0, cols));
            assert_eq!(r, Err(crate::dm::error::RANGE), "{j0} + {cols}");
        }
        assert_eq!(refused(&rec(99, 0, 16)), Err(crate::dm::error::DOMAIN));
        // The flag and the table's slots agree.
        let mut other = rec(100, 0, 16);
        other[0][7] ^= SELECT_ROWS_BF16;
        assert_eq!(refused(&other), Err(crate::dm::error::RANGE));
    }

    /// Rows laid dense, `2^k` a slot ([`scatter_rows_dense`]): each index's row is one write a slot,
    /// at the place its row has among its slot's datums in memory order, from the staged rows' own
    /// dense places; ranges and repeated indices as in face order. Refused: more than 16 rows a slot,
    /// a slot past the row, an index at the bound, a datum size the tensor does not have.
    #[test]
    fn scatter_rows_writes_dense_rows_in_one_piece() {
        for (half, log) in [0, SCATTER_ROWS_BF16]
            .into_iter()
            .flat_map(|h| (0..=4).map(move |l| (h, l)))
        {
            let mut x = t(3, 5);
            x.first = 2;
            x.slot = half * BF16_TILE_SLOT as u32;
            let (per, len, slot) = (1u32 << log, (4096 >> half) >> log, x.slot_bytes());
            let values = [0u32, 99, 7, 6, 7, 98];
            let (j0, cols, count) = (1u32, 3u32, values.len() as u32);
            let flags = half | scatter_rows_dense(per);
            let writes = |rec: [[u32; 8]; 3], values: &[u32]| {
                let mut got = Vec::new();
                expand_writes(&rec, l1_of(values), |e| {
                    got.push((e[1], e[3], e[4], e[5]));
                    Ok(())
                })
                .map(|()| got)
            };
            let row = |r: usize| {
                (0..cols).map(move |j| {
                    let (ch, off) = x.tile_in(values[r] / per, j0 + j, slot).unwrap();
                    let to = off + TILE_DATA as u32 + values[r] % per * len;
                    (ch, to, STAGE + (r as u32 * cols + j) * len, len)
                })
            };
            // Index 2 names index 4's row: the later one's is written.
            let want: Vec<_> = [0, 1, 3, 4, 5].into_iter().flat_map(row).collect();
            let rec = |bound, flags| scatter(x, bound, count, j0, cols, flags);
            assert_eq!(
                writes(rec(100, flags), &values).unwrap(),
                want,
                "{half} {log}"
            );
            let mut split = writes(rec(100, flags | scatter_rows_range(0..3)), &values).unwrap();
            split.extend(writes(rec(100, flags | scatter_rows_range(3..6)), &values).unwrap());
            assert_eq!(split, want, "{half} {log}: two ranges");
            use crate::dm::error::{DOMAIN, RANGE};
            assert_eq!(writes(rec(99, flags), &values), Err(DOMAIN));
            assert_eq!(
                writes(rec(100, flags ^ SCATTER_ROWS_BF16), &values),
                Err(RANGE)
            );
            assert_eq!(writes(rec(100, flags | 1 << 3), &values), Err(RANGE));
            let five = half | SCATTER_ROWS_DENSE | 5 << 24;
            assert_eq!(writes(rec(100, five), &values), Err(RANGE));
            assert_eq!(
                writes(scatter(x, 100, count, 3, 3, flags), &values),
                Err(RANGE)
            );
        }
    }

    /// A BF16 table's rows (roadmap W1, the BF16 lookup): what the expansion's reads and copies
    /// do, run against a GDDR and an L1 of bytes, puts every datum of each index's row in its
    /// output row, bit for bit, where the face layout (`face_index`) says, independently of
    /// `expand`'s arithmetic, and touches no row past `count`. Every read is 32 bytes, congruent
    /// mod 64 at both ends; a row whose parity differs from its source's goes through the aside
    /// region, so both kinds occur, and every copy comes after every read.
    #[test]
    fn select_rows_moves_bf16_rows_whole_through_the_aside_region() {
        let mut table = t(3, 5);
        table.first = 2;
        table.slot = BF16_TILE_SLOT as u32;
        let bound = 100;
        let values = [
            0u32, 99, 31, 32, 33, 5, 5, 64, 17, 16, 63, 95, 1, 2, 3, 4, 5, 6,
        ];
        let (j0, cols, count) = (1u32, 3u32, values.len() as u32);
        let aside = 0x6_0000u32;
        let [m0, m1] = table.encode();
        let flags = SELECT_ROWS_BF16 | (aside / 64) << SELECT_ROWS_ASIDE_SHIFT;
        let rec = [
            [SELECT_ROWS, IDX, count, bound, j0, cols, STAGE, flags],
            m0,
            m1,
        ];
        let mut got = Vec::new();
        expand_reads(&rec, l1_of(&values), |e| {
            got.push(e);
            Ok(())
        })
        .unwrap();
        let gddr =
            |ch: u32, at: u32| (ch.wrapping_mul(7919) ^ at.wrapping_mul(2_654_435_761) >> 7) as u8;
        let mut l1 = std::collections::HashMap::<u32, u8>::new();
        let (mut reads, mut copies, mut moved) = (0, 0, 0);
        for e in &got {
            match e[0] {
                op::READ => {
                    assert_eq!(copies, 0, "a read after a copy");
                    assert_eq!((e[5], e[3] % 64), (32, e[4] % 64), "{e:x?}");
                    for b in 0..32 {
                        l1.insert(e[4] + b, gddr(e[1], e[3] + b));
                    }
                    moved += u32::from(e[4] >= aside);
                    reads += 1;
                }
                crate::dm::op::COPY_HALFWORDS => {
                    assert_eq!(e[3..6], [16, 2, 2]);
                    assert!(e[1] >= aside && e[2] < aside, "{e:x?}");
                    for b in 0..32 {
                        let v = l1[&(e[1] + b)];
                        l1.insert(e[2] + b, v);
                    }
                    copies += 1;
                }
                other => panic!("an entry {other:#x}"),
            }
        }
        assert_eq!(reads, count * cols * 2);
        assert_eq!(copies, moved);
        assert!(
            copies > 0 && copies < reads,
            "both kinds: {copies} of {reads}"
        );
        for (r, &v) in values.iter().enumerate() {
            for j in 0..cols {
                let (ch, off) = table.tile_in(v / 32, j0 + j, BF16_TILE_SLOT).unwrap();
                for c in 0..32 {
                    let from = off
                        + TILE_DATA as u32
                        + 2 * crate::dm::face_index((v % 32) as usize, c) as u32;
                    let to = STAGE
                        + j * TILE_SLOT as u32
                        + TILE_DATA as u32
                        + 2 * crate::dm::face_index(r, c) as u32;
                    for b in 0..2 {
                        assert_eq!(
                            l1.get(&(to + b)),
                            Some(&gddr(ch, from + b)),
                            "row {r} (index {v}), tile column {j}, column {c}"
                        );
                    }
                }
            }
        }
        // Rows past `count` are the slot's as it was.
        for j in 0..cols {
            for r in count as usize..32 {
                for c in 0..32 {
                    let to = STAGE
                        + j * TILE_SLOT as u32
                        + TILE_DATA as u32
                        + 2 * crate::dm::face_index(r, c) as u32;
                    assert!(!l1.contains_key(&to), "row {r} written");
                }
            }
        }
        // A BF16 flag with an FP32 table, an FP32 record of a BF16 table, an undefined flag bit.
        let fp32 = t(3, 5);
        let [f0, f1] = fp32.encode();
        for (flags, refs) in [
            (SELECT_ROWS_BF16, [f0, f1]),
            (0, [m0, m1]),
            (SELECT_ROWS_BF16 | SELECT_ROWS_DENSE, [f0, f1]),
            (SELECT_ROWS_DENSE, [m0, m1]),
            (SELECT_ROWS_DENSE | 4, [f0, f1]),
            (aside << 2, [f0, f1]),
        ] {
            let rec = [
                [SELECT_ROWS, IDX, 1, bound, 0, 1, STAGE, flags],
                refs[0],
                refs[1],
            ];
            assert_eq!(
                expand_reads(&rec, l1_of(&[0]), |_| Ok(())),
                Err(crate::dm::error::RANGE),
                "{flags:#x}"
            );
        }
    }

    /// Blocks of rows ([`select_rows_block`]): the reads put every datum of each block's rows in the
    /// output's rows, where the face layout says, for either datum size; each is one piece, its ends
    /// congruent mod 64, and only as many as the blocks' faces. Refused: a block of 32, more rows
    /// than a tile's, an aside region or the dense form with it, an index at the bound.
    #[test]
    fn select_rows_reads_a_block_of_rows_in_one_piece_a_face() {
        for (half, log) in [0u32, 1]
            .into_iter()
            .flat_map(|h| (1..=4).map(move |l| (h, l)))
        {
            let mut table = t(3, 5);
            table.first = 2;
            table.slot = [0, BF16_TILE_SLOT as u32][half as usize];
            let (size, bytes) = (1u32 << log, 4 >> half);
            let bound = 96 >> log;
            let values: Vec<u32> = (0..32 >> log).map(|r| (r * 5 + 2) % bound).collect();
            let (j0, cols, count) = (1u32, 3u32, values.len() as u32);
            let flags = (half * SELECT_ROWS_BF16) | select_rows_block(size);
            let rec = |count: u32, bound: u32, flags: u32| {
                let [m0, m1] = table.encode();
                [
                    [SELECT_ROWS, IDX, count, bound, j0, cols, STAGE, flags],
                    m0,
                    m1,
                ]
            };
            let mut l1 = std::collections::HashMap::<u32, (u32, u32)>::new();
            let mut reads = 0;
            expand_reads(&rec(count, bound, flags), l1_of(&values), |e| {
                assert_eq!((e[0], e[5]), (op::READ, 16 * bytes * size));
                assert_eq!(e[3] % 64, e[4] % 64, "{e:x?}");
                for b in 0..e[5] {
                    assert!(l1.insert(e[4] + b, (e[1], e[3] + b)).is_none());
                }
                reads += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(reads, count * cols * 2);
            for (r, j, c) in (0..count * size)
                .flat_map(|r| (0..cols).flat_map(move |j| (0..32).map(move |c| (r, j, c))))
            {
                let v = values[(r / size) as usize] * size + r % size;
                let slot = if half == 1 { BF16_TILE_SLOT } else { TILE_SLOT };
                let (ch, off) = table.tile_in(v / 32, j0 + j, slot).unwrap();
                let at = |row: u32| {
                    TILE_DATA as u32
                        + bytes * crate::dm::face_index(row as usize, c as usize) as u32
                };
                let to = STAGE + j * TILE_SLOT as u32 + at(r);
                assert_eq!(
                    l1.get(&to),
                    Some(&(ch, off + at(v % 32))),
                    "{size}: {r} {j} {c}"
                );
            }
            let refused = |rec: [[u32; 8]; 3]| {
                expand_reads(&rec, l1_of(&values), |_| panic!("a read")).unwrap_err()
            };
            use crate::dm::error::{DOMAIN, LENGTH, RANGE};
            assert_eq!(refused(rec(count + 1, bound, flags)), LENGTH);
            assert_eq!(refused(rec(0, bound, flags)), LENGTH);
            assert_eq!(refused(rec(count, u32::MAX, flags)), LENGTH);
            assert_eq!(
                refused(rec(count, *values.iter().max().unwrap(), flags)),
                DOMAIN
            );
            for bad in [5 << 4, flags | 1 << 8, flags | SELECT_ROWS_DENSE, flags ^ 1] {
                assert_eq!(refused(rec(1, bound, bad)), RANGE, "{bad:#x}");
            }
        }
    }

    /// An index at or past `bound`, or a negative one, is `DOMAIN` before a
    /// single read is issued -- whichever position it is in -- and the last
    /// row is the last that passes. The host's `expand` reads every index as 0
    /// and still checks the geometry.
    #[test]
    fn select_rows_refuses_an_index_out_of_range_before_any_read() {
        let table = t(4, 3);
        for (values, ok) in [
            ([0u32, 99, 5], true),
            ([0, 100, 5], false),
            ([0, 1, 100], false),
            ([u32::MAX, 1, 2], false),
            ([1, 2, 0x8000_0000], false),
        ] {
            let rec = select(table, 100, values.len() as u32, 0, 3);
            let mut issued = 0;
            let got = expand_reads(&rec, l1_of(&values), |_| {
                issued += 1;
                Ok(())
            });
            if ok {
                assert_eq!((got, issued), (Ok(()), 3 * 3 * 2), "{values:?}");
            } else {
                assert_eq!(
                    (got, issued),
                    (Err(crate::dm::error::DOMAIN), 0),
                    "{values:?}"
                );
            }
        }
        let rec = select(table, 100, 4, 0, 3);
        let mut issued = 0;
        expand(&rec, |_| {
            issued += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(issued, 4 * 3 * 2);
    }

    #[test]
    fn select_rows_refuses_what_it_should() {
        use crate::dm::error::{DIRECTION, LENGTH, RANGE};
        let table = t(3, 4);
        let ok = select(table, 64, 3, 1, 3);
        let run = |rec: &[[u32; 8]]| expand_reads(rec, |_| 0, |_| Ok(()));
        assert_eq!(run(&ok), Ok(()));
        // The writer's code does not hold it.
        assert_eq!(expand_writes(&ok, |_| 0, |_| Ok(())), Err(DIRECTION));
        assert_eq!(direction(SELECT_ROWS), Some(Direction::Read));
        assert_eq!(len(SELECT_ROWS), 3);
        for (word, value, want) in [
            (2, 0, LENGTH),       // no indices
            (2, 33, LENGTH),      // more than a tile of them
            (3, 0, LENGTH),       // no rows
            (3, 1 << 31, LENGTH), // more than an I32 names
            (5, 0, LENGTH),       // no tile columns
            (4, 2, RANGE),        // columns 2..5 of 4
            (5, 4, RANGE),        // columns 1..5 of 4
            (7, 1, RANGE),        // packed BF16 is not implemented
            (7, 8, RANGE),        // an unknown flag
        ] {
            let mut bad = ok;
            bad[0][word] = value;
            assert_eq!(run(&bad), Err(want), "word {word} = {value:#x}");
        }
        // A table so tall and wide that a tile number could pass a `u32`.
        let wide = TensorRef {
            ct: 1 << 16,
            ..t(3, 1)
        };
        let mut huge = select(wide, i32::MAX as u32, 3, 0, 3);
        assert_eq!(run(&huge), Err(RANGE));
        huge[0][3] = 1 << 10; // 32 tile rows of 65,536 tiles do fit
        assert_eq!(run(&huge), Ok(()));
        // No table: its channel count is zero.
        let mut none = ok;
        none[1][0] = 0;
        assert_eq!(run(&none), Err(RANGE));
    }

    /// An L1 holding `values` as an index tile at `IDX` in column 0 (an
    /// `[n, 1]` index tensor's tile), refusing any other address.
    fn l1_column_of(values: &[u32]) -> impl FnMut(u32) -> u32 {
        let mut words = std::collections::HashMap::new();
        for (r, &v) in values.iter().enumerate() {
            words.insert(IDX + 16 + crate::dm::face_index(r, 0) as u32 * 4, v);
        }
        move |at| *words.get(&at).unwrap_or_else(|| panic!("read of {at:#x}"))
    }

    /// A `SCATTER_ROWS` of `count` indices into `bound` rows, tile columns
    /// `j0..j0 + cols` of `x`.
    fn scatter(
        x: TensorRef,
        bound: u32,
        count: u32,
        j0: u32,
        cols: u32,
        flags: u32,
    ) -> [[u32; 8]; 3] {
        let [m0, m1] = x.encode();
        [
            [SCATTER_ROWS, IDX, count, bound, j0, cols, STAGE, flags],
            m0,
            m1,
        ]
    }

    /// The writes a `SCATTER_ROWS` of distinct `values` must make, from the
    /// face layout (`face_index`) and `TensorRef::tile`, independently of
    /// `expand`'s arithmetic: staged row `r`'s two face-rows of each tile
    /// column to row `values[r]`'s, the ports rotating.
    fn scattered(x: &TensorRef, values: &[u32], j0: u32, cols: u32) -> Vec<[u32; 8]> {
        let mut want = Vec::new();
        for (r, &v) in values.iter().enumerate() {
            for j in 0..cols {
                let (ch, off) = x.tile(v / 32, j0 + j).unwrap();
                for h in 0..2usize {
                    let to = off as u64
                        + TILE_DATA
                        + 4 * crate::dm::face_index((v % 32) as usize, 16 * h) as u64;
                    let from = STAGE as u64
                        + j as u64 * TILE_SLOT
                        + TILE_DATA
                        + 4 * crate::dm::face_index(r, 16 * h) as u64;
                    let n = want.len() as u32;
                    want.push([op::WRITE, ch, n % PORTS, to as u32, from as u32, 64, 0, 0]);
                }
            }
        }
        want
    }

    /// Each index's staged row goes to its two face-rows of every tile column
    /// of the destination -- across a channel wrap mid-row, a view that starts
    /// mid-grid, the first and last rows, and a row either side of a tile --
    /// with the indices in a row of their tile or in a column of it.
    #[test]
    fn scatter_rows_writes_the_face_rows_of_each_index() {
        let mut x = t(3, 5);
        x.first = 2;
        let bound = 100;
        let values = [
            0u32, 99, 31, 32, 33, 5, 64, 17, 16, 63, 95, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13,
            14, 15, 18, 19, 20, 21, 22, 23, 24,
        ];
        let (j0, cols) = (1u32, 3u32);
        let want = scattered(&x, &values, j0, cols);
        for (flags, l1) in [
            (
                0,
                std::boxed::Box::new(l1_of(&values)) as std::boxed::Box<dyn FnMut(u32) -> u32>,
            ),
            (
                SCATTER_ROWS_COLUMN,
                std::boxed::Box::new(l1_column_of(&values)),
            ),
        ] {
            let rec = scatter(x, bound, values.len() as u32, j0, cols, flags);
            let mut got = Vec::new();
            expand_writes(&rec, l1, |e| {
                got.push(e);
                Ok(())
            })
            .unwrap();
            assert_eq!(got, want, "flags {flags}");
            // What a GDDR write needs: congruent mod 16 (and these mod 64).
            for e in &got {
                assert_eq!(e[3] % 64, e[4] % 64);
            }
        }
    }

    /// A BF16 tensor's rows (roadmap W1, a BF16 KV cache's write): the expansion's writes, run
    /// against an L1 and a GDDR of bytes, put every datum of each staged row in its destination
    /// row, bit for bit, where the face layout (`face_index`) says, independently of `expand`'s
    /// arithmetic, and write nothing else. Every write is 32 bytes, congruent mod 16 (what a
    /// write needs); rows of both parities are written straight. A BF16 flag on an FP32 tensor,
    /// and an FP32 record on a BF16 one, are refused.
    #[test]
    fn scatter_rows_writes_bf16_rows_whole() {
        let mut x = t(3, 5);
        x.first = 2;
        x.slot = BF16_TILE_SLOT as u32;
        let bound = 100;
        let values = [0u32, 99, 31, 32, 33, 5, 64, 17, 16, 63, 95, 1, 2, 3, 4, 6];
        let (j0, cols, count) = (1u32, 3u32, values.len() as u32);
        let rec = scatter(x, bound, count, j0, cols, SCATTER_ROWS_BF16);
        let mut got = Vec::new();
        expand_writes(&rec, l1_of(&values), |e| {
            got.push(e);
            Ok(())
        })
        .unwrap();
        assert_eq!(got.len() as u32, count * cols * 2);
        let staged = |at: u32| (at.wrapping_mul(2_654_435_761) >> 11) as u8;
        let mut gddr = std::collections::HashMap::<(u32, u32), u8>::new();
        let mut parities = [0; 2];
        for e in &got {
            assert_eq!(e[0], op::WRITE);
            assert_eq!((e[5], e[3] % 16), (32, e[4] % 16), "{e:x?}");
            parities[usize::from((e[3] ^ e[4]) % 64 != 0)] += 1;
            for b in 0..32 {
                assert!(gddr.insert((e[1], e[3] + b), staged(e[4] + b)).is_none());
            }
        }
        assert!(parities[0] > 0 && parities[1] > 0, "{parities:?}");
        for (r, &v) in values.iter().enumerate() {
            for j in 0..cols {
                let (ch, off) = x.tile_in(v / 32, j0 + j, BF16_TILE_SLOT).unwrap();
                for c in 0..32 {
                    let to = off
                        + TILE_DATA as u32
                        + 2 * crate::dm::face_index((v % 32) as usize, c) as u32;
                    let from = STAGE
                        + j * TILE_SLOT as u32
                        + TILE_DATA as u32
                        + 2 * crate::dm::face_index(r, c) as u32;
                    for b in 0..2 {
                        assert_eq!(gddr[&(ch, to + b)], staged(from + b), "row {v} column {c}");
                    }
                }
            }
        }
        // The flag and the tensor's slots agree, or nothing is written.
        let mut fp32 = x;
        fp32.slot = 0;
        for rec in [
            scatter(fp32, bound, count, j0, cols, SCATTER_ROWS_BF16),
            scatter(x, bound, count, j0, cols, 0),
        ] {
            assert_eq!(
                expand_writes(&rec, l1_of(&values), |_| Ok(())),
                Err(crate::dm::error::RANGE)
            );
        }
    }

    /// When indices repeat, only the last of them is written -- its staged
    /// row, not an earlier one's -- whichever positions they are in.
    #[test]
    fn scatter_rows_writes_a_repeated_row_once_from_its_last_index() {
        let x = t(2, 2);
        let values = [5u32, 7, 5, 9, 7, 7, 40];
        let rec = scatter(x, 64, values.len() as u32, 0, 2, 0);
        let mut got = Vec::new();
        expand_writes(&rec, l1_of(&values), |e| {
            got.push(e);
            Ok(())
        })
        .unwrap();
        // The staged rows written: 2 (row 5), 3 (row 9), 5 (row 7), 6 (row 40).
        let mut want = Vec::new();
        for (r, v) in [(2usize, 5u32), (3, 9), (5, 7), (6, 40)] {
            for j in 0..2 {
                let (ch, off) = x.tile(v / 32, j).unwrap();
                for h in 0..2usize {
                    let to = off as u64
                        + TILE_DATA
                        + 4 * crate::dm::face_index((v % 32) as usize, 16 * h) as u64;
                    let from = STAGE as u64
                        + j as u64 * TILE_SLOT
                        + TILE_DATA
                        + 4 * crate::dm::face_index(r, 16 * h) as u64;
                    want.push((ch, to as u32, from as u32));
                }
            }
        }
        let got: Vec<_> = got.iter().map(|e| (e[1], e[3], e[4])).collect();
        assert_eq!(got, want);
    }

    /// Records that split one batch's indices into ranges make, between them,
    /// exactly the writes of one record over them all, each once: a repeated
    /// row only from its last index, whichever range that is in. A range that
    /// is empty, reversed or past 32 is refused.
    #[test]
    fn scatter_rows_ranges_split_one_records_writes() {
        let x = t(2, 3);
        let values = [5u32, 7, 5, 9, 7, 7, 40, 3, 9, 12, 5];
        let n = values.len() as u32;
        let writes = |flags: u32| {
            let rec = scatter(x, 64, n, 1, 2, flags);
            let mut got = Vec::new();
            expand_writes(&rec, l1_of(&values), |e| {
                got.push(e);
                Ok(())
            })
            .map(|()| got)
        };
        let whole = writes(0).unwrap();
        for cuts in [&[0u32, 11][..], &[0, 3, 11], &[0, 1, 6, 9, 11], &[0, 4, 32]] {
            let mut split = Vec::new();
            for w in cuts.windows(2) {
                split.extend(writes(scatter_rows_range(w[0]..w[1])).unwrap());
            }
            let addresses = |v: &[[u32; 8]]| {
                let mut a: Vec<_> = v.iter().map(|e| (e[1], e[3], e[4])).collect();
                a.sort_unstable();
                a
            };
            assert_eq!(addresses(&split), addresses(&whole), "{cuts:?}");
            let mut to: Vec<_> = split.iter().map(|e| (e[1], e[3])).collect();
            to.sort_unstable();
            to.dedup();
            assert_eq!(to.len(), split.len(), "{cuts:?}: an address written twice");
        }
        for bad in [(3, 3), (5, 2), (0, 33), (40, 41)] {
            assert_eq!(
                writes(bad.0 << 8 | bad.1 << 16),
                Err(crate::dm::error::RANGE),
                "{bad:?}"
            );
        }
    }

    /// What a `SCATTER_ROWS` of distinct `values` must leave in GDDR, datum by datum, from the
    /// face layout (`face_index`) and `TensorRef::tile_in` alone: each staged row's datums of
    /// every tile column at its index's row. `writes`, run against an L1 of patterned bytes and
    /// a GDDR of bytes, must put exactly those bytes there, write nothing else, and write no
    /// address twice. An `Err` names the first datum that differs.
    fn check_scatter_bytes(
        x: &TensorRef,
        values: &[u32],
        j0: u32,
        cols: u32,
        writes: &[[u32; 8]],
    ) -> Result<(), std::string::String> {
        let (elem, slot) = match x.slot {
            0 => (4u32, TILE_SLOT),
            s => (2, s as u64),
        };
        let staged = |at: u32| (at.wrapping_mul(2_654_435_761) >> 11) as u8;
        let mut gddr = std::collections::HashMap::<(u32, u32), u8>::new();
        for e in writes {
            if e[0] != op::WRITE || e[3] % 16 != e[4] % 16 {
                return Err(std::format!("not a congruent write: {e:x?}"));
            }
            for b in 0..e[5] {
                if gddr.insert((e[1], e[3] + b), staged(e[4] + b)).is_some() {
                    return Err(std::format!("{:x?} written twice", (e[1], e[3] + b)));
                }
            }
        }
        let mut want = 0;
        for (r, &v) in values.iter().enumerate() {
            for j in 0..cols {
                let (ch, off) = x.tile_in(v / 32, j0 + j, slot).unwrap();
                for c in 0..32 {
                    let to = off
                        + TILE_DATA as u32
                        + elem * crate::dm::face_index((v % 32) as usize, c) as u32;
                    let from = STAGE
                        + j * TILE_SLOT as u32
                        + TILE_DATA as u32
                        + elem * crate::dm::face_index(r, c) as u32;
                    for b in 0..elem {
                        want += 1;
                        if gddr.get(&(ch, to + b)) != Some(&staged(from + b)) {
                            return Err(std::format!("row {v} tile column {j} datum {c}"));
                        }
                    }
                }
            }
        }
        match gddr.len() == want {
            true => Ok(()),
            false => Err(std::format!("{} bytes written, {want} wanted", gddr.len())),
        }
    }

    /// A whole tile row (roadmap W2, a prefill chunk's cache write): 32 consecutive indices
    /// from a multiple of 32 are one write of each tile column's data, FP32 or BF16, across a
    /// channel wrap and from a view that starts mid-grid, and leave GDDR exactly as the face-row
    /// writes would. Indices that are not such a row -- misaligned, 31 of them, a gap, out of
    /// order, or a range short of all 32 -- keep the face-row writes, with the same bytes.
    #[test]
    fn scatter_rows_writes_a_whole_tile_row_as_tiles() {
        let (bound, j0, cols) = (128u32, 1u32, 4u32);
        let run = |x: TensorRef, values: &[u32], flags: u32| {
            let mut got = Vec::new();
            expand_writes(
                &scatter(x, bound, values.len() as u32, j0, cols, flags),
                l1_of(values),
                |e| {
                    got.push(e);
                    Ok(())
                },
            )
            .unwrap();
            got
        };
        let from = |v0: u32, n: u32| (v0..v0 + n).collect::<Vec<_>>();
        let mut gap = from(32, 32);
        gap[31] = 0;
        let mut swapped = from(64, 32);
        swapped.swap(3, 4);
        for (half, data) in [(false, 4096), (true, 2048)] {
            let mut x = t(3, 6);
            x.first = 2;
            let flag = if half {
                x.slot = BF16_TILE_SLOT as u32;
                SCATTER_ROWS_BF16
            } else {
                0
            };
            for v0 in [0u32, 32, 64, 96] {
                let values = from(v0, 32);
                for flags in [flag, flag | scatter_rows_range(0..32)] {
                    let got = run(x, &values, flags);
                    assert_eq!(got.len() as u32, cols, "{v0} {flags:#x}");
                    assert!(got.iter().all(|e| e[5] == data), "{got:x?}");
                    check_scatter_bytes(&x, &values, j0, cols, &got).unwrap();
                }
            }
            for values in [
                from(36, 32),
                from(48, 32),
                from(32, 31),
                gap.clone(),
                swapped.clone(),
            ] {
                let got = run(x, &values, flag);
                assert_eq!(got.len(), values.len() * cols as usize * 2, "{values:?}");
                check_scatter_bytes(&x, &values, j0, cols, &got).unwrap();
            }
            // A batch split between records keeps its face-rows, and the parts make the whole.
            let values = from(32, 32);
            let mut split = run(x, &values, flag | scatter_rows_range(0..16));
            split.extend(run(x, &values, flag | scatter_rows_range(16..32)));
            assert_eq!(split.len(), 32 * cols as usize * 2);
            check_scatter_bytes(&x, &values, j0, cols, &split).unwrap();
            // The check sees a tile write in the wrong place: misaligned indices written as
            // tile row 36 / 32 is the negative control.
            let values = from(36, 32);
            let wrong: Vec<_> = (0..cols)
                .map(|j| {
                    let slot = if half { BF16_TILE_SLOT } else { TILE_SLOT };
                    let (ch, off) = x.tile_in(1, j0 + j, slot).unwrap();
                    let from = STAGE + j * TILE_SLOT as u32 + TILE_DATA as u32;
                    [op::WRITE, ch, 0, off + TILE_DATA as u32, from, data, 0, 0]
                })
                .collect();
            assert!(check_scatter_bytes(&x, &values, j0, cols, &wrong).is_err());
        }
    }

    /// An index at or past `bound`, or a negative one, is `DOMAIN` before a
    /// single write is issued, wherever it is; the host's `expand` reads
    /// every index as 0 (one row, written once) and checks the geometry.
    #[test]
    fn scatter_rows_refuses_an_index_out_of_range_before_any_write() {
        let x = t(4, 3);
        for (values, ok) in [
            ([0u32, 99, 5], true),
            ([0, 100, 5], false),
            ([0, 1, 100], false),
            ([u32::MAX, 1, 2], false),
            ([1, 2, 0x8000_0000], false),
        ] {
            let rec = scatter(x, 100, values.len() as u32, 0, 3, 0);
            let mut issued = 0;
            let got = expand_writes(&rec, l1_of(&values), |_| {
                issued += 1;
                Ok(())
            });
            if ok {
                assert_eq!((got, issued), (Ok(()), 3 * 3 * 2), "{values:?}");
            } else {
                assert_eq!(
                    (got, issued),
                    (Err(crate::dm::error::DOMAIN), 0),
                    "{values:?}"
                );
            }
        }
        let rec = scatter(x, 100, 4, 0, 3, SCATTER_ROWS_COLUMN);
        let mut issued = 0;
        expand(&rec, |_| {
            issued += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(issued, 3 * 2);
    }

    #[test]
    fn scatter_rows_refuses_what_it_should() {
        use crate::dm::error::{DIRECTION, LENGTH, RANGE};
        let x = t(3, 4);
        let ok = scatter(x, 64, 3, 1, 3, 0);
        let run = |rec: &[[u32; 8]]| expand_writes(rec, |_| 0, |_| Ok(()));
        assert_eq!(run(&ok), Ok(()));
        // The reader's code does not hold it, nor does its mover run it.
        assert_eq!(expand_reads(&ok, |_| 0, |_| Ok(())), Err(DIRECTION));
        assert_eq!(direction(SCATTER_ROWS), Some(Direction::Write));
        assert_eq!(len(SCATTER_ROWS), 3);
        assert!(crate::dm::Mover::NC.permits(SCATTER_ROWS));
        assert!(!crate::dm::Mover::B.permits(SCATTER_ROWS));
        for (word, value, want) in [
            (2, 0, LENGTH),       // no indices
            (2, 33, LENGTH),      // more than a tile of them
            (3, 0, LENGTH),       // no rows
            (3, 1 << 31, LENGTH), // more than an I32 names
            (5, 0, LENGTH),       // no tile columns
            (4, 2, RANGE),        // columns 2..5 of 4
            (5, 4, RANGE),        // columns 1..5 of 4
            (7, 1, RANGE),        // 16-bit datums are not implemented
            (7, 8, RANGE),        // an unknown flag
        ] {
            let mut bad = ok;
            bad[0][word] = value;
            assert_eq!(run(&bad), Err(want), "word {word} = {value:#x}");
        }
        let wide = TensorRef {
            ct: 1 << 16,
            ..t(3, 1)
        };
        assert_eq!(run(&scatter(wide, i32::MAX as u32, 3, 0, 3, 0)), Err(RANGE));
        let mut none = ok;
        none[1][0] = 0;
        assert_eq!(run(&none), Err(RANGE));
    }

    fn t(n: u8, ct: u32) -> TensorRef {
        let mut r = TensorRef {
            n,
            ct,
            ..Default::default()
        };
        for i in 0..n as usize {
            r.channels[i] = i as u8;
            r.base[i] = 0x1000 * (i as u32 + 1);
        }
        r
    }

    #[test]
    fn a_tensor_ref_round_trips() {
        let mut r = t(8, 25);
        r.first = 7;
        r.channels = [7, 6, 5, 4, 3, 2, 1, 0];
        assert_eq!(TensorRef::decode(r.encode()), Ok(r));
        let mut bad = r.encode();
        bad[0][0] = 9;
        assert!(TensorRef::decode(bad).is_err());
    }

    #[test]
    fn tiles_interleave_over_the_channels() {
        let r = t(3, 4);
        // Tile 5 (row 1, column 1): channel 5 % 3 = 2, slot 5 / 3 = 1.
        assert_eq!(r.tile(1, 1), Ok((2, 0x3000 + TILE_SLOT as u32)));
        assert!(t(0, 4).tile(0, 0).is_err());
    }

    #[test]
    fn records_have_their_lengths_and_refuse_what_they_should() {
        let mut rec = [[0u32; 8]; 3];
        rec[0] = [SCATTER, 0x8_0010, TILE_SLOT as u32, 0, 1, 0, 2, 0];
        [rec[1], rec[2]] = t(1, 2).encode();
        let mut got = [[0u32; 8]; 4];
        let mut n = 0;
        expand(&rec, |e| {
            got[n] = e;
            n += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(n, 2);
        assert_eq!(got[1][4], 0x8_0010 + TILE_SLOT as u32);
        // A zero extent, a wrong length, and a plain entry are all refused.
        let mut zero = rec;
        zero[0][4] = 0;
        assert_eq!(expand(&zero, |_| Ok(())), Err(crate::dm::error::LENGTH));
        assert_eq!(expand(&rec[..2], |_| Ok(())), Err(crate::dm::error::OP));
        assert_eq!(
            expand(&[[op::READ, 0, 0, 0, 0, 0, 0, 0]], |_| Ok(())),
            Err(crate::dm::error::OP)
        );
        // `emit`'s error stops the expansion.
        assert_eq!(expand(&rec, |_| Err(42)), Err(42));
    }
    /// A gather of `B` only (`A` resident), `kt` terms of `cols` columns from `j0`, `B` in `b`,
    /// marked [`REF_LAID_FOR_READER`] where `laid`.
    fn b_gather(
        flags: u32,
        kt: u32,
        j0: u32,
        cols: u32,
        b: &TensorRef,
        laid: bool,
    ) -> Vec<[u32; 8]> {
        let a = TensorRef {
            n: 1,
            ct: 1,
            ..TensorRef::default()
        };
        let (a, mut b) = (a.encode(), b.encode());
        if laid {
            b[0][4] = REF_LAID_FOR_READER;
        }
        let b_at = 0x2_0000;
        Vec::from([
            [
                GATHER,
                flags | GATHER_A_RESIDENT | kt << 8,
                0x8_0000,
                b_at,
                0,
                1,
                j0,
                cols,
            ],
            a[0],
            a[1],
            b[0],
            b[1],
        ])
    }

    /// Each 64-byte unit a list of reads moves: `(channel, GDDR offset, L1 address)`, sorted.
    fn units_moved(reads: &[[u32; 8]]) -> Vec<(u32, u32, u32)> {
        let mut out = Vec::new();
        for r in reads {
            assert_eq!(r[0], op::READ, "{r:?}");
            assert_eq!(r[5] % 64, 0, "whole 64-byte units: {r:?}");
            for k in (0..r[5]).step_by(64) {
                out.push((r[1], r[3] + k, r[4] + k));
            }
        }
        out.sort_unstable();
        out
    }

    /// The retired mark of X9's two-copy layout ([`REF_LAID_FOR_READER`]) costs the hot arm
    /// nothing and changes nothing: a one-channel `B` carrying it, interleaved, is read a tile at a
    /// time, exactly the bytes to exactly the slots the record defines (the oracle: tile
    /// `(kk, j0 + j)` of a tensor `ct` wide at `base + (first + kk * ct + j0 + j) * slot`, into
    /// `b_at + (kk * cols + j) * slot`), as an unmarked one is; a read ahead and the pump's cursor
    /// give the same reads.
    #[test]
    fn the_retired_laid_for_reader_mark_reads_a_tile_at_a_time() {
        let bf16 = gather_b_format(crate::tile::L1Format::Bf16).unwrap();
        for (flags, slot) in [
            (GATHER_STREAM | bf16, 2112u32),
            (GATHER_STREAM, TILE_SLOT as u32),
        ] {
            for (kt, j0, cols, ct, first) in [(13u32, 0u32, 1u32, 1u32, 0u32), (7, 2, 3, 9, 5)] {
                let what = std::format!(
                    "slot {slot}, kt {kt}, j0 {j0}, cols {cols}, ct {ct}, first {first}"
                );
                let mut b = TensorRef {
                    n: 1,
                    first,
                    ct,
                    ..TensorRef::default()
                };
                (b.channels[0], b.base[0]) = (6, 0x40_0000);
                let mut oracle = Vec::new();
                for kk in 0..kt {
                    for j in 0..cols {
                        let t = first + kk * ct + j0 + j;
                        oracle.push([
                            op::READ,
                            6,
                            0,
                            0x40_0000 + t * slot,
                            0x2_0000 + (kk * cols + j) * slot,
                            slot,
                            0,
                            0,
                        ]);
                    }
                }
                let expanded = |rec: &[[u32; 8]]| {
                    let mut reads = Vec::new();
                    expand_reads(
                        rec,
                        |_| 0,
                        |e| {
                            reads.push(e);
                            Ok(())
                        },
                    )
                    .unwrap();
                    reads
                };
                let marked = expanded(&b_gather(flags, kt, j0, cols, &b, true));
                let plain = expanded(&b_gather(flags, kt, j0, cols, &b, false));
                assert_eq!(marked, plain, "{what}: the mark changes nothing");
                assert_eq!(marked.len() as u32, kt * cols, "{what}: a read a tile");
                assert_eq!(units_moved(&marked), units_moved(&oracle), "{what}: bytes");
                let mut ahead = b_gather(flags, kt, j0, cols, &b, true);
                ahead[0][1] = ahead[0][1] & !GATHER_STREAM | GATHER_PREFETCH;
                let reads = expanded(&ahead);
                assert_eq!(reads, marked, "{what}: ahead's reads are the stream's");
                let cursor = PrefetchCursor::new(&ahead).unwrap().unwrap();
                let pumped: Vec<_> = cursor.map(Result::unwrap).collect();
                assert_eq!(pumped, reads, "{what}: the cursor's reads");
            }
        }
    }

    /// A tensor laid by column over `n` channels, `ct` columns of `col_tiles` tiles: channel `c`
    /// at `0x40_0000 + 0x1_0000 * c`.
    fn by_column(n: u8, ct: u32, col_tiles: u32, first: u32) -> TensorRef {
        let mut x = TensorRef {
            n,
            first,
            ct,
            col_tiles,
            ..TensorRef::default()
        };
        for c in 0..n as usize {
            (x.channels[c], x.base[c]) = (7 - c as u8, 0x40_0000 + 0x1_0000 * c as u32);
        }
        x
    }

    /// Where tile `(r, c)` of [`by_column`]'s tensor sits, from the layout's definition
    /// (`docs/plans/decode-bytes-in-flight.md` Phase C1): column `c` on channel `c % n`, its
    /// row `r` at slot `(c / n) * col_tiles + r` there.
    fn by_column_oracle(x: &TensorRef, r: u32, c: u32, slot: u32) -> (u32, u32) {
        let n = x.n as u32;
        let k = (c % n) as usize;
        (
            x.channels[k] as u32,
            x.base[k] + ((c / n) * x.col_tiles + r) * slot,
        )
    }

    fn expanded_reads(rec: &[[u32; 8]]) -> Result<Vec<[u32; 8]>, u32> {
        let mut reads = Vec::new();
        expand_reads(
            rec,
            |_| 0,
            |e| {
                reads.push(e);
                Ok(())
            },
        )?;
        Ok(reads)
    }

    /// [`walk_by_column`]'s reads of `x`, untransposed: rows `r0..r0 + outer` from column `c0`.
    fn walked(
        x: &TensorRef,
        r0: u32,
        c0: u32,
        outer: u32,
        inner: u32,
        slot: u32,
    ) -> Result<Vec<[u32; 8]>, u32> {
        let w = ColumnWalk {
            r0,
            c0,
            outer,
            inner,
            at: 0,
            slot,
            transposed: None,
            thin: 0,
        };
        let mut reads = Vec::new();
        walk_by_column(x, &w, &mut |e| {
            reads.push(e);
            Ok(())
        })?;
        Ok(reads)
    }

    /// A reference laid by column survives its encoding; each tile along any row, from any
    /// column, is where the layout puts it; a walk past its row's end or the columns' length is
    /// refused, not read from the next; the reference is refused where it names nothing.
    #[test]
    fn a_tensor_laid_by_column_puts_each_column_in_one_channel() {
        for (n, ct, col_tiles, first) in [(8u8, 20u32, 6u32, 0u32), (3, 7, 4, 9), (1, 3, 5, 0)] {
            let x = by_column(n, ct, col_tiles, first);
            let w = x.encode();
            assert_eq!(w[0][4], REF_BY_COLUMN);
            assert_eq!(w[0][5], col_tiles);
            assert_eq!(TensorRef::decode(w), Ok(x));
            let (r_first, c_first) = (first / ct, first % ct);
            let rows = col_tiles - r_first;
            let range = Err(super::super::error::RANGE);
            for slot in [TILE_SLOT as u32, 2112] {
                for r0 in 0..rows {
                    for c0 in 0..ct - c_first {
                        let inner = ct - c_first - c0;
                        let got = walked(&x, r0, c0, 1, inner, slot).unwrap();
                        let want: Vec<_> = (0..inner)
                            .map(|k| by_column_oracle(&x, r_first + r0, c_first + c0 + k, slot))
                            .collect();
                        let at: Vec<_> = got.iter().map(|e| (e[1], e[3])).collect();
                        assert_eq!(at, want, "row {r0}, from {c0}, slot {slot}");
                        assert_eq!(
                            walked(&x, r0, c0, 1, inner + 1, slot),
                            range,
                            "past the row"
                        );
                    }
                }
                assert_eq!(
                    walked(&x, rows, 0, 1, 1, slot),
                    range,
                    "past the columns' length"
                );
            }
        }
        // Interleaved stays as it was: no flag, no length.
        let plain = TensorRef {
            n: 8,
            ct: 4,
            ..TensorRef::default()
        };
        assert_eq!(plain.encode()[0][4..6], [0, 0]);
        // A mark with no length, or over no columns, names nothing.
        let mut w = by_column(8, 4, 2, 0).encode();
        w[0][5] = 0;
        assert_eq!(TensorRef::decode(w), Err(super::super::error::RANGE));
        let mut w = by_column(8, 4, 2, 0).encode();
        w[0][3] = 0;
        assert_eq!(TensorRef::decode(w), Err(super::super::error::RANGE));
    }

    /// A block over a `B` laid by column, read by row as today's kernels read it: a read a
    /// tile, each tile from where the layout puts it into `b_at + (kk * cols + j) * slot`, in
    /// the interleaved walk's order. Transposed, each tile `(j0 + j, kk)` as it lies, moved
    /// transposed or (unpacked) as it lies. A row's walk past its last column is refused, and so
    /// is a read ahead of the record: [`PrefetchCursor`] walks interleaved tiles only.
    #[test]
    fn a_block_reads_a_b_laid_by_column_a_tile_at_a_time() {
        let bf16 = gather_b_format(crate::tile::L1Format::Bf16).unwrap();
        for flags in [0, bf16] {
            let slot = gather_b_slot(flags).unwrap() as u32;
            for (n, ct, col_tiles, first, kt, j0, cols) in [
                (8u8, 64u32, 64u32, 0u32, 16u32, 8u32, 12u32),
                (8, 20, 10, 40, 4, 3, 17),
                (3, 7, 5, 1, 3, 2, 4),
            ] {
                let what = std::format!("slot {slot}, n {n}, ct {ct}, first {first}, j0 {j0}");
                let b = by_column(n, ct, col_tiles, first);
                let rec = b_gather(flags, kt, j0, cols, &b, false);
                let reads = expanded_reads(&rec).unwrap();
                let mut oracle = Vec::new();
                for kk in 0..kt {
                    for j in 0..cols {
                        let t = first + kk * ct + j0 + j;
                        let (ch, off) = by_column_oracle(&b, t / ct, t % ct, slot);
                        let to = 0x2_0000 + (kk * cols + j) * slot;
                        oracle.push([op::READ, ch, (kk + j0 + j) % PORTS, off, to, slot, 0, 0]);
                    }
                }
                assert_eq!(reads, oracle, "{what}");
                let mut ahead = rec.clone();
                ahead[0][1] |= GATHER_PREFETCH;
                let layout = super::super::error::LAYOUT;
                assert_eq!(expanded_reads(&ahead), Err(layout), "{what}: ahead");
                let pump = PrefetchCursor::new(&ahead).map(|_| ());
                assert_eq!(pump, Err(layout), "{what}: pump");
                // One column past the row's end.
                let wide = b_gather(flags, kt, ct - cols, cols + 1, &b, false);
                let past = Err(super::super::error::RANGE);
                assert_eq!(expanded_reads(&wide), past, "{what}: past the row");
            }
        }
        // Transposed (whole tiles): tile `(kk, j0 + j)` of op(B) is `(j0 + j, kk)` as it lies.
        let b = by_column(8, 12, 40, 0);
        for (extra, op) in [
            (2, op::READ_TRANSPOSED),
            (2 | GATHER_B_UNPACK_TRANSPOSE, op::READ),
        ] {
            let (kt, j0, cols) = (12u32, 5u32, 9u32);
            let rec = b_gather(extra, kt, j0, cols, &b, false);
            let mut oracle = Vec::new();
            for kk in 0..kt {
                for j in 0..cols {
                    let (ch, off) = by_column_oracle(&b, j0 + j, kk, TILE_SLOT as u32);
                    let to = 0x2_0000 + (kk * cols + j) * TILE_SLOT as u32;
                    let slot = TILE_SLOT as u32;
                    oracle.push([op, ch, (kk + j0 + j) % PORTS, off, to, slot, 0, 0]);
                }
            }
            assert_eq!(
                expanded_reads(&rec).unwrap(),
                oracle,
                "transposed {extra:#x}"
            );
            // Down a column past its length (rows 5..14 of 13): refused, not read from the next.
            let short = by_column(8, 12, 13, 0);
            let rec = b_gather(extra, kt, j0, cols, &short, false);
            let past = Err(super::super::error::RANGE);
            assert_eq!(expanded_reads(&rec), past, "transposed {extra:#x}, past");
        }
    }

    /// A multicast sender of `A` beside a resident weight: a `B` laid by column (marked or not)
    /// that the record does not read leaves it inline, its `A` reads through [`Sink::read`] as an
    /// interleaved `B`'s record's are, entry for entry. Read, the same `B` sends it out of line.
    #[test]
    fn an_a_beside_a_b_laid_by_column_is_read_inline() {
        struct Counted(Vec<[u32; 8]>, usize);
        impl Sink for Counted {
            fn entry(&mut self, e: [u32; 8]) -> Result<(), u32> {
                self.0.push(e);
                Ok(())
            }
            fn read(&mut self, ch: u32, port: u32, off: u32, to: u32, len: u32) -> Result<(), u32> {
                self.1 += 1;
                self.entry([op::READ, ch, port, off, to, len, 0, 0])
            }
        }
        let a = TensorRef {
            n: 2,
            ct: 6,
            channels: [3, 5, 0, 0, 0, 0, 0, 0],
            base: [0x10_0000, 0x20_0000, 0, 0, 0, 0, 0, 0],
            ..TensorRef::default()
        };
        let interleaved = TensorRef {
            n: 1,
            ct: 4,
            ..TensorRef::default()
        };
        let (rows, kt) = (3u32, 6u32);
        let run = |flags: u32, b: &TensorRef, mark: bool| {
            let (ar, mut br) = (a.encode(), b.encode());
            if mark {
                br[0][4] |= REF_L1_BY_COLUMN;
            }
            let h = [GATHER, flags | kt << 8, 0x8_0000, 0x2_0000, 1, rows, 0, 2];
            let mut sink = Counted(Vec::new(), 0);
            expand_reads_into(&[h, ar[0], ar[1], br[0], br[1]], |_| 0, &mut sink).map(|_| sink)
        };
        let want = run(GATHER_B_RESIDENT, &interleaved, false).unwrap();
        assert_eq!(
            (want.0.len(), want.1),
            ((rows * kt) as usize, (rows * kt) as usize)
        );
        for mark in [false, true] {
            let got = run(GATHER_B_RESIDENT, &by_column(2, 4, kt, 0), mark).unwrap();
            assert_eq!(got.0, want.0, "marked {mark}");
            assert_eq!(got.1, want.1, "marked {mark}: every `A` read inline");
            // Read a tile at a time, `B` by column goes out of line: no read reaches
            // `Sink::read`. Read by column (marked), `A` stays in line, and the entries are the
            // out-of-line expansion's.
            let b = by_column(2, 4, kt, 0);
            let read = run(0, &b, mark).unwrap();
            if !mark {
                assert_eq!(read.1, 0, "read a tile at a time");
                continue;
            }
            assert_eq!(
                read.1,
                (rows * kt) as usize,
                "read by column: every `A` read inline"
            );
            let (ar, mut br) = (a.encode(), b.encode());
            br[0][4] |= REF_L1_BY_COLUMN;
            let h = [GATHER, kt << 8, 0x8_0000, 0x2_0000, 1, rows, 0, 2];
            let rec = [h, ar[0], ar[1], br[0], br[1]];
            let (mut oracle, slot) = (Vec::new(), TILE_SLOT as u32);
            gather_by_column(&rec, &a, &b, [slot, slot], &mut |e| {
                oracle.push(e);
                Ok(())
            })
            .unwrap();
            assert_eq!(read.0, oracle, "the out-of-line expansion's entries");
            assert!(read.0.len() > (rows * kt) as usize, "`B`'s span read too");
        }
    }

    /// A stored weight on a product's left: an `A` laid by column is read as an interleaved `A`
    /// is, a read a tile into `a_at + (i * kt + kk) * slot`, each from where the layout puts it:
    /// whole, packed (its own slot), its last row's first rows alone (`thin`), and transposed
    /// (tile `(kk, i0 + i)` as it lies, moved transposed).
    #[test]
    fn a_block_reads_an_a_laid_by_column_a_tile_at_a_time() {
        let bf16 = gather_a_format(crate::tile::L1Format::Bf16).unwrap();
        let a = by_column(8, 24, 30, 24 * 2);
        let b = TensorRef {
            n: 1,
            ct: 1,
            ..TensorRef::default()
        };
        let (i0, rows, kt, a_at) = (3u32, 5u32, 11u32, 0x8_0000u32);
        for (flags, t, thin) in [
            (0, false, 0),
            (bf16, false, 0),
            (gather_rows(5), false, 5),
            (1, true, 0),
        ] {
            let slot = gather_a_slot(flags).unwrap() as u32;
            let (ar, br) = (a.encode(), b.encode());
            let h = [
                GATHER,
                flags | GATHER_B_RESIDENT | kt << 8,
                a_at,
                0x2_0000,
                i0,
                rows,
                0,
                1,
            ];
            let rec = [h, ar[0], ar[1], br[0], br[1]];
            let mut oracle = Vec::new();
            for i in 0..rows {
                for kk in 0..kt {
                    let to = a_at + (i * kt + kk) * slot;
                    let port = (i0 + i + kk) % PORTS;
                    let (tr, tc) = if t {
                        let n = a.first + kk * a.ct + i0 + i;
                        (n / a.ct, n % a.ct)
                    } else {
                        let n = a.first + (i0 + i) * a.ct + kk;
                        (n / a.ct, n % a.ct)
                    };
                    let (ch, off) =
                        by_column_oracle(&a, tr, tc, if t { TILE_SLOT as u32 } else { slot });
                    oracle.push(if t {
                        [
                            op::READ_TRANSPOSED,
                            ch,
                            port,
                            off,
                            to,
                            TILE_SLOT as u32,
                            0,
                            0,
                        ]
                    } else if thin != 0 && i + 1 == rows {
                        let d = TILE_DATA as u32;
                        [op::READ, ch, port, off + d, to + d, 1024 + 64 * thin, 0, 0]
                    } else {
                        [op::READ, ch, port, off, to, slot, 0, 0]
                    });
                }
            }
            assert_eq!(expanded_reads(&rec).unwrap(), oracle, "flags {flags:#x}");
        }
    }

    /// A record with an operand laid by column goes out of line ([`gather_by_column`]), and its
    /// other, interleaved operand is read there exactly as the arm reads it: `A` whole, packed,
    /// thin and transposed beside a `B` laid by column, and `B` untransposed, packed, transposed
    /// and unpacked beside an `A` laid by column, each equal to the same record's reads with both
    /// interleaved (over 5 channels, so the walk wraps, from a `first` past 0).
    #[test]
    fn an_interleaved_operand_beside_one_laid_by_column_is_read_as_the_arm_reads_it() {
        let flat = |x: TensorRef| TensorRef {
            n: 5,
            col_tiles: 0,
            ..x
        };
        let (i0, rows, kt, j0, cols) = (3u32, 5u32, 11u32, 2u32, 6u32);
        let (a_at, b_at) = (0x8_0000u32, 0x2_0000u32);
        let record = |flags: u32, a: &TensorRef, b: &TensorRef| {
            let (ar, br) = (a.encode(), b.encode());
            let h = [GATHER, flags | kt << 8, a_at, b_at, i0, rows, j0, cols];
            [h, ar[0], ar[1], br[0], br[1]]
        };
        let a_reads = (rows * kt) as usize;
        // `A` interleaved (`ct` 30, `first` 7) beside `B` laid by column, and its twin.
        let (a, b) = (flat(by_column(8, 30, 40, 7)), by_column(8, 40, 12, 0));
        let bf16 = gather_a_format(crate::tile::L1Format::Bf16).unwrap();
        for flags in [0, bf16, gather_rows(5), 1] {
            let cold = expanded_reads(&record(flags, &a, &b)).unwrap();
            let arm = expanded_reads(&record(flags, &a, &flat(b))).unwrap();
            assert_eq!(cold[..a_reads], arm[..a_reads], "A, flags {flags:#x}");
            assert_ne!(
                cold[a_reads..],
                arm[a_reads..],
                "B read by column, flags {flags:#x}"
            );
        }
        // `B` interleaved (`ct` 40, `first` 3) beside `A` laid by column, and its twin.
        let (a, b) = (by_column(8, 16, 10, 0), flat(by_column(8, 40, 40, 3)));
        let packed = gather_b_format(crate::tile::L1Format::Bf16).unwrap();
        let unpacked = 2 | GATHER_B_UNPACK_TRANSPOSE;
        for flags in [0, packed, 2, unpacked] {
            let cold = expanded_reads(&record(flags, &a, &b)).unwrap();
            let arm = expanded_reads(&record(flags, &flat(a), &b)).unwrap();
            assert_eq!(cold[a_reads..], arm[a_reads..], "B, flags {flags:#x}");
            assert_eq!(cold.len(), arm.len(), "flags {flags:#x}");
            assert_ne!(
                cold[..a_reads],
                arm[..a_reads],
                "A read by column, flags {flags:#x}"
            );
        }
    }

    /// Phase C1's decode read: a `B` laid by column, taken into L1 by column
    /// ([`REF_L1_BY_COLUMN`], tile `(kk, j)` at `b_at + (j * kt + kk) * slot`), is read a run a
    /// column in pieces of at most one request, each run on its column's channel, and moves
    /// exactly the bytes, to exactly the slots, that a read a tile would (the oracle, from the
    /// layout's definition). A stream's chunk (`first` past row 0) and a view's columns (`j0`)
    /// alike; a read ahead reads the same pieces and the pump's cursor gives them.
    #[test]
    fn a_b_laid_by_column_read_by_column_comes_in_large_pieces() {
        let bf16 = gather_b_format(crate::tile::L1Format::Bf16).unwrap();
        let bfp8 = gather_b_format(crate::tile::L1Format::Bfp8).unwrap();
        for flags in [0, bf16, bfp8] {
            let slot = gather_b_slot(flags).unwrap() as u32;
            for (n, ct, col_tiles, first, kt, j0, cols) in [
                (8u8, 64u32, 64u32, 0u32, 64u32, 9u32, 2u32),
                (8, 64, 256, 64 * 32, 32, 13, 1),
                (8, 512, 64, 0, 64, 500, 5),
                (3, 7, 9, 7 * 2 + 1, 5, 1, 4),
                (1, 3, 600, 0, 600, 0, 3),
            ] {
                let what = std::format!(
                    "slot {slot}, n {n}, ct {ct}, col_tiles {col_tiles}, first {first}, kt {kt}, \
                     j0 {j0}, cols {cols}"
                );
                let b = by_column(n, ct, col_tiles, first);
                let mut rec = b_gather(flags | GATHER_STREAM, kt, j0, cols, &b, false);
                rec[3][4] |= REF_L1_BY_COLUMN;
                let reads = expanded_reads(&rec).unwrap();
                let mut oracle = Vec::new();
                for kk in 0..kt {
                    for j in 0..cols {
                        let t = first + kk * ct + j0 + j;
                        let (ch, off) = by_column_oracle(&b, t / ct, t % ct, slot);
                        oracle.push([
                            op::READ,
                            ch,
                            0,
                            off,
                            0x2_0000 + (j * kt + kk) * slot,
                            slot,
                            0,
                            0,
                        ]);
                    }
                }
                assert_eq!(
                    units_moved(&reads),
                    units_moved(&oracle),
                    "{what}: the bytes moved"
                );
                let per_column = (kt * slot).div_ceil(16384);
                assert_eq!(reads.len() as u32, cols * per_column, "{what}: reads");
                assert!(
                    reads.iter().all(|r| r[5] <= 16384 && r[2] < PORTS),
                    "{what}"
                );
                assert!(
                    reads.iter().all(|r| r[3] % 64 == r[4] % 64),
                    "{what}: congruent"
                );
                // Each column's pieces come from its own channel, the columns' pieces in turn.
                for (k, r) in reads.iter().enumerate() {
                    let c = (first % ct) + j0 + k as u32 % cols;
                    assert_eq!(
                        r[1],
                        b.channels[(c % n as u32) as usize] as u32,
                        "{what}: channel"
                    );
                }
                let mut ahead = rec.clone();
                ahead[0][1] = ahead[0][1] & !GATHER_STREAM | GATHER_PREFETCH;
                let expanded = expanded_reads(&ahead).unwrap();
                assert_eq!(expanded, reads, "{what}: ahead's reads are the stream's");
                let cursor = PrefetchCursor::new(&ahead).unwrap().unwrap();
                assert_eq!(
                    cursor.left(),
                    expanded.len() as u32,
                    "{what}: the cursor's count"
                );
                let pumped: Vec<_> = cursor.map(Result::unwrap).collect();
                assert_eq!(pumped, expanded, "{what}: the cursor's reads");
            }
        }
    }

    /// What a layout mark cannot describe is refused ([`super::super::error::LAYOUT`]) before
    /// anything is read: an L1 order by column over an interleaved, transposed or resident `B`
    /// or on `A`, a reader's piece mark beside a layout by column; and every record but a
    /// [`GATHER`] refuses a tensor laid by column, where the same record interleaved expands.
    /// A block past its columns or their length is out of range.
    #[test]
    fn what_a_layout_by_column_cannot_take_is_refused() {
        use super::super::error::{LAYOUT, RANGE};
        let by_col = by_column(8, 16, 8, 0);
        let interleaved = TensorRef {
            n: 8,
            ct: 16,
            channels: [0, 1, 2, 3, 4, 5, 6, 7],
            ..TensorRef::default()
        };
        let read = |rec: &[[u32; 8]]| expanded_reads(rec).map(|_| ());
        // The order by column over an interleaved `B`.
        let mut rec = b_gather(GATHER_STREAM, 4, 0, 2, &interleaved, false);
        rec[3][4] |= REF_L1_BY_COLUMN;
        assert_eq!(read(&rec), Err(LAYOUT));
        assert_eq!(
            PrefetchCursor::new(&{
                let mut r = rec.clone();
                r[0][1] = r[0][1] & !GATHER_STREAM | GATHER_PREFETCH;
                r
            }),
            Err(LAYOUT)
        );
        // Transposed, on `A`, or marked laid for its reader too. Resident, the mark names the
        // order the slots hold: nothing is read.
        let mut rec = b_gather(0, 4, 0, 2, &by_col, false);
        rec[0][1] |= 2;
        rec[3][4] |= REF_L1_BY_COLUMN;
        assert_eq!(read(&rec), Err(LAYOUT));
        let mut rec = b_gather(0, 4, 0, 2, &by_col, false);
        rec[0][1] |= GATHER_B_RESIDENT;
        rec[3][4] |= REF_L1_BY_COLUMN;
        assert_eq!(read(&rec), Ok(()), "resident and marked: nothing read");
        let mut rec = b_gather(0, 4, 0, 2, &interleaved, false);
        rec[0][1] |= GATHER_B_RESIDENT;
        rec[3][4] |= REF_L1_BY_COLUMN;
        // A `B` the record does not read is not checked: no read can land where the mark says.
        assert_eq!(
            read(&rec),
            Ok(()),
            "resident, marked over an interleaved `B`"
        );
        let mut rec = b_gather(0, 4, 0, 2, &by_col, false);
        rec[1][4] |= REF_L1_BY_COLUMN;
        assert_eq!(read(&rec), Err(LAYOUT));
        let mut rec = b_gather(GATHER_STREAM, 4, 0, 2, &by_col, false);
        rec[3][4] |= REF_LAID_FOR_READER;
        assert_eq!(read(&rec), Err(LAYOUT));
        // Past the grid's columns, or the columns' length.
        let mut rec = b_gather(GATHER_STREAM, 4, 15, 2, &by_col, false);
        rec[3][4] |= REF_L1_BY_COLUMN;
        assert_eq!(read(&rec), Err(RANGE));
        let mut rec = b_gather(GATHER_STREAM, 9, 0, 2, &by_col, false);
        rec[3][4] |= REF_L1_BY_COLUMN;
        assert_eq!(read(&rec), Err(RANGE));
        let mut rec = b_gather(0, 9, 0, 2, &by_col, false);
        assert_eq!(read(&rec), Err(RANGE), "a tile at a time, past the length");
        rec[0][1] |= GATHER_B_RESIDENT;
        assert_eq!(read(&rec), Ok(()), "resident: nothing of `B` read");
        // Every other record.
        for head in [
            [SCATTER, 0x2_0000, TILE_SLOT as u32, 0, 1, 0, 1, 0],
            [FILL_PAD, 0, 0, 1, 1, 0, 0x2_0000, 1],
            [PAD_WRITE, 0, 0, 1, 1, 0, 0x2_0000, 1],
            [READ_RUN, 0, 2, 0x2_0000, 0, 16, 0, 0],
            [WRITE_RUN, 0, 2, 0x2_0000, 0, 0, 0, 0],
            [SELECT_ROWS, 0x3_0000, 1, 32, 0, 2, 0x2_0000, 0],
            [SCATTER_ROWS, 0x3_0000, 1, 32, 0, 2, 0x2_0000, 0],
        ] {
            let rec_of = |x: &TensorRef| {
                let [x0, x1] = x.encode();
                [head, x0, x1]
            };
            assert_eq!(
                expand(&rec_of(&interleaved), |_| Ok(())),
                Ok(()),
                "op {:#x} interleaved",
                head[0]
            );
            assert_eq!(
                expand(&rec_of(&by_col), |_| Ok(())),
                Err(LAYOUT),
                "op {:#x} by column",
                head[0]
            );
            let mut marked = rec_of(&interleaved);
            marked[1][4] |= REF_L1_BY_COLUMN;
            assert_eq!(
                expand(&marked, |_| Ok(())),
                Err(LAYOUT),
                "op {:#x} marked",
                head[0]
            );
        }
    }

    use crate::dm::error::RANGE;

    /// `x` with BF16 slots ([`TensorRef::slot`]).
    fn bf16(x: TensorRef) -> TensorRef {
        TensorRef {
            slot: BF16_TILE_SLOT as u32,
            ..x
        }
    }

    fn entries<const READS: bool>(rec: &[[u32; 8]]) -> Result<Vec<[u32; 8]>, u32> {
        let mut out = Vec::new();
        let push = |e| {
            out.push(e);
            Ok(())
        };
        if READS {
            expand_reads(rec, |_| 0, push)?;
        } else {
            expand_writes(rec, |_| 0, push)?;
        }
        Ok(out)
    }

    #[test]
    fn a_tensor_ref_names_its_slot_and_refuses_any_other() {
        let x = bf16(t(3, 5));
        assert_eq!(x.encode()[0][6], BF16_TILE_SLOT as u32);
        assert_eq!(TensorRef::decode(x.encode()), Ok(x));
        assert_eq!(t(3, 5).encode()[0][6], 0, "an FP32 reference is unchanged");
        for bad in [1, 2048, TILE_SLOT as u32, 1088] {
            let mut w = x.encode();
            w[0][6] = bad;
            assert_eq!(TensorRef::decode(w), Err(RANGE), "slot {bad}");
        }
        let mut by_col = x.encode();
        by_col[0][4] = REF_BY_COLUMN;
        by_col[0][5] = 2;
        assert_eq!(TensorRef::decode(by_col), Err(RANGE), "BF16 laid by column");
    }

    #[test]
    fn a_run_steps_and_sizes_bf16_slots_as_their_own() {
        // Tiles 2..7 of a [2, 5]-tile tensor over 3 channels: the same channels and slot numbers
        // as an FP32 tensor's, 2,112 bytes apart in GDDR and read whole; L1 keeps TILE_SLOT apart.
        let (fp32, half) = (t(3, 5), bf16(t(3, 5)));
        let run = |x: &TensorRef, op: u32| {
            let [x0, x1] = x.encode();
            [[op, 2, 5, 0x2_0000, 0, 5, 0, 0], x0, x1]
        };
        let wide = entries::<true>(&run(&fp32, READ_RUN)).unwrap();
        let narrow = entries::<true>(&run(&half, READ_RUN)).unwrap();
        assert_eq!(narrow.len(), 5);
        for (n, (w, b)) in wide.iter().zip(&narrow).enumerate() {
            let tile = 2 + n as u32;
            let (slot, c) = (tile / 3, tile % 3);
            assert_eq!(b[1], w[1], "channel of tile {tile}");
            assert_eq!(w[3], fp32.base[c as usize] + slot * TILE_SLOT as u32);
            assert_eq!(b[3], half.base[c as usize] + slot * BF16_TILE_SLOT as u32);
            assert_eq!(b[4], w[4], "L1 slot of tile {tile}");
            assert_eq!((w[5], b[5]), (TILE_SLOT as u32, BF16_TILE_SLOT as u32));
        }
        // A write moves the data, 2,048 bytes of it, to the same places.
        let writes = entries::<false>(&run(&half, WRITE_RUN)).unwrap();
        for (w, r) in writes.iter().zip(&narrow) {
            assert_eq!(
                (w[0], w[3], w[5]),
                (op::WRITE, r[3] + TILE_DATA as u32, 2048)
            );
        }
        // A row broadcast and a column read as it lies are plain reads: taken.
        for flags in [1, 2 | 16] {
            let mut rec = run(&half, READ_RUN);
            rec[0][4] = flags;
            assert!(entries::<true>(&rec).is_ok(), "flags {flags}");
        }
        // The moves on FP32 datums are not.
        for flags in [2, 8] {
            let mut rec = run(&half, READ_RUN);
            rec[0][4] = flags;
            assert_eq!(entries::<true>(&rec), Err(RANGE), "flags {flags}");
        }
    }

    #[test]
    fn a_scatter_writes_a_bf16_tiles_data_into_its_own_slot() {
        let c = bf16(t(2, 4));
        let [c0, c1] = c.encode();
        let rec = [[SCATTER, 0x2_0000, TILE_SLOT as u32, 1, 1, 1, 2, 0], c0, c1];
        let writes = entries::<false>(&rec).unwrap();
        // Tiles (1, 1) and (1, 2): tile 5 and 6, slots 2 and 3 on channels 1 and 0.
        let want = [(1, 2, 0x2_0000), (0, 3, 0x2_0000 + TILE_SLOT as u32)];
        assert_eq!(writes.len(), 2);
        for (w, (ch, slot, from)) in writes.iter().zip(want) {
            let at = c.base[ch as usize] + slot * BF16_TILE_SLOT as u32 + TILE_DATA as u32;
            assert_eq!(
                [w[0], w[1], w[3], w[4], w[5]],
                [op::WRITE, ch, at, from, 2048]
            );
        }
    }

    #[test]
    fn records_that_move_fp32_tiles_refuse_bf16_slots() {
        let half = bf16(t(2, 2));
        let [x0, x1] = half.encode();
        for head in [
            [SELECT_ROWS, 0x3_0000, 1, 32, 0, 2, 0x2_0000, 0],
            [SCATTER_ROWS, 0x3_0000, 1, 32, 0, 2, 0x2_0000, 0],
        ] {
            assert_eq!(
                expand(&[head, x0, x1], |_| Ok(())),
                Err(RANGE),
                "op {:#x}",
                head[0]
            );
        }
        // A gather's operand: a BF16 slot needs the BF16 format flag.
        let fp32 = b_gather(0, 2, 0, 2, &half, false);
        assert_eq!(expanded_reads(&fp32), Err(RANGE), "an FP32 B in BF16 slots");
        let named = b_gather(GATHER_B_BF16, 2, 0, 2, &half, false);
        let unnamed = b_gather(GATHER_B_BF16, 2, 0, 2, &t(2, 2), false);
        assert_eq!(expanded_reads(&named), expanded_reads(&unnamed));
        assert!(expanded_reads(&named).is_ok());
    }

    /// `gather` (a [`b_gather`]) as a [`GATHER_INDEXED`] of index `r` at [`IDX`] over `block`-tile
    /// blocks of `bound`, in `mode`.
    fn indexed(gather: &[[u32; 8]], r: u32, block: u32, bound: u32, mode: u32) -> Vec<[u32; 8]> {
        let mut rec = gather.to_vec();
        rec[0][0] = GATHER_INDEXED;
        rec.push([IDX, r, block, bound, mode, 0, 0, 0]);
        rec
    }

    fn reads_with(rec: &[[u32; 8]], ids: &[u32]) -> Result<Vec<[u32; 8]>, u32> {
        let mut reads = Vec::new();
        expand_reads(rec, l1_of(ids), |e| {
            reads.push(e);
            Ok(())
        })?;
        Ok(reads)
    }

    /// Columns: the reads of a [`GATHER`] whose `j0` is moved by the index's blocks, for each
    /// index and each place of the record in its block, `B` interleaved and laid by column (read
    /// by column into L1, in spans).
    #[test]
    fn an_indexed_gather_reads_the_chosen_block_s_columns() {
        let (block, bound) = (3, 5);
        let interleaved = t(4, block * bound);
        let laid = by_column(4, block * bound, 2, 0);
        for b in [interleaved, laid] {
            for (j0, cols) in [(0, 3), (1, 2), (2, 1), (0, 1)] {
                let gather = b_gather(0, 2, j0, cols, &b, false);
                let mut gather_l1 = gather.clone();
                if b.col_tiles != 0 {
                    gather_l1[3][4] |= REF_L1_BY_COLUMN;
                }
                for r in [0u32, 5, 17, 31] {
                    for v in 0..bound {
                        let mut ids = vec![bound - 1; 32];
                        ids[r as usize] = v;
                        let rec = indexed(&gather_l1, r, block, bound, GATHER_INDEXED_COLUMNS);
                        let mut moved = gather_l1.clone();
                        moved[0][6] = v * block + j0;
                        assert_eq!(
                            reads_with(&rec, &ids),
                            expanded_reads(&moved),
                            "{b:?}: columns {j0}+{cols}, index {r} = {v}"
                        );
                        assert!(!reads_with(&rec, &ids).unwrap().is_empty());
                    }
                }
            }
        }
    }

    /// Rows: the reads of a [`GATHER`] whose `B` starts `v block` tile rows down.
    #[test]
    fn an_indexed_gather_reads_the_chosen_block_s_rows() {
        let (block, bound, ct) = (4, 6, 3);
        for (k_first, kt) in [(0, 4), (1, 3), (2, 2), (3, 1)] {
            for b in [t(2, ct), by_column(3, ct, block * bound, 0)] {
                let mut b = b;
                b.first = k_first * ct;
                let gather = b_gather(0, kt, 1, 2, &b, false);
                for v in 0..bound {
                    let mut ids = vec![0; 32];
                    ids[9] = v;
                    let rec = indexed(&gather, 9, block, bound, GATHER_INDEXED_ROWS);
                    let mut moved_b = b;
                    moved_b.first = (v * block + k_first) * ct;
                    let moved = b_gather(0, kt, 1, 2, &moved_b, false);
                    assert_eq!(
                        reads_with(&rec, &ids),
                        expanded_reads(&moved),
                        "{b:?}: K from {k_first} for {kt}, index {v}"
                    );
                }
            }
        }
    }

    /// Rows, `B` transposed by the unpacker (attention's keys, `[positions, head_dim]`: op(B)'s
    /// columns are its tile rows): the reads of a [`GATHER`] whose `B` starts `v block` tile rows
    /// down, for each index and each place of the record's columns in its block.
    #[test]
    fn an_indexed_gather_reads_the_chosen_block_s_rows_of_a_transposed_b() {
        let (block, bound, ct) = (4u32, 5u32, 2u32);
        let flags = 2 | GATHER_B_UNPACK_TRANSPOSE;
        for (j0, cols) in [(0, 4), (1, 3), (2, 2), (3, 1), (0, 1)] {
            let b = t(2, ct);
            let gather = b_gather(flags, ct, j0, cols, &b, false);
            for v in 0..bound {
                let mut ids = vec![0; 32];
                ids[7] = v;
                let rec = indexed(&gather, 7, block, bound, GATHER_INDEXED_ROWS);
                let mut moved_b = b;
                moved_b.first = v * block * ct;
                let moved = b_gather(flags, ct, j0, cols, &moved_b, false);
                let got = reads_with(&rec, &ids);
                assert_eq!(
                    got,
                    expanded_reads(&moved),
                    "columns {j0}+{cols}, index {v}"
                );
                assert!(!got.unwrap().is_empty());
            }
        }
    }

    /// Skipped blocks (`docs/plans/operand-reuse.md` R1): with `skip` in word 5, an index below it
    /// reads as without it, and one at or past it -- `bound` and past too -- reads nothing at all,
    /// neither `A` nor `B` (streamed, by column or not), in both modes; its geometry is still
    /// checked (a record past its block refused whatever the index). Without `skip` an index at
    /// `bound` is still refused.
    #[test]
    fn an_indexed_gather_reads_nothing_for_a_skipped_block() {
        use super::super::error::{DOMAIN, RANGE};
        let (block, bound) = (3, 5);
        let cases = [
            (
                GATHER_INDEXED_COLUMNS,
                b_gather(0, 2, 1, 2, &t(4, block * bound), false),
            ),
            (
                GATHER_INDEXED_COLUMNS,
                b_gather(GATHER_STREAM, 2, 0, 3, &t(4, block * bound), false),
            ),
            (GATHER_INDEXED_ROWS, b_gather(0, 2, 1, 2, &t(2, 3), false)),
            (
                GATHER_INDEXED_ROWS,
                b_gather(0, 3, 0, 3, &by_column(3, 3, block * bound, 0), false),
            ),
        ];
        for (mode, gather) in cases {
            for skip in 1..=bound {
                for v in [0, 1, skip - 1, skip, bound - 1, bound, bound + 7, u32::MAX] {
                    let mut ids = vec![0; 32];
                    ids[7] = v;
                    let mut rec = indexed(&gather, 7, block, bound, mode);
                    let plain = reads_with(&rec, &ids);
                    rec[5][5] = skip;
                    let got = reads_with(&rec, &ids);
                    if v >= skip {
                        assert_eq!(got, Ok(Vec::new()), "mode {mode}, skip {skip}, index {v}");
                    } else {
                        assert_eq!(got, plain, "mode {mode}, skip {skip}, index {v}");
                        assert!(!got.unwrap().is_empty());
                    }
                }
            }
            let rec = indexed(&gather, 7, block, bound, mode);
            let mut ids = vec![0; 32];
            ids[7] = bound;
            assert_eq!(
                reads_with(&rec, &ids),
                Err(DOMAIN),
                "no skip, index {bound}"
            );
        }
        // The geometry is checked for a skipped block too: columns 1..4 of a 3-column block.
        let mut over = indexed(
            &b_gather(0, 2, 1, 3, &t(4, block * bound), false),
            7,
            block,
            bound,
            GATHER_INDEXED_COLUMNS,
        );
        over[5][5] = 1;
        let mut ids = vec![0; 32];
        ids[7] = 4;
        assert_eq!(reads_with(&over, &ids), Err(RANGE));
    }

    /// The host's expansion has no L1: it reads the index as 0, so it checks the geometry.
    #[test]
    fn the_host_reads_an_indexed_gather_s_index_as_zero() {
        let gather = b_gather(0, 2, 1, 2, &t(2, 12), false);
        let rec = indexed(&gather, 3, 4, 3, GATHER_INDEXED_COLUMNS);
        let mut first = gather.clone();
        first[0][6] = 1;
        let mut host = Vec::new();
        expand(&rec, |e| {
            host.push(e);
            Ok(())
        })
        .unwrap();
        assert_eq!(Ok(host), expanded_reads(&first));
    }

    /// Every refusal before any read: an index at or past `bound` (a negative one is a large
    /// `u32`), a record past its block or its moved block past `B`, a transposed, resident or
    /// prefetched `B`, an unknown mode, stray words, a zero block or bound.
    #[test]
    fn an_indexed_gather_refuses_what_it_should_before_any_read() {
        use super::super::error::{DOMAIN, LENGTH, RANGE};
        let (block, bound) = (3, 4);
        let b = t(2, block * bound);
        let gather = b_gather(0, 2, 0, 3, &b, false);
        let ok = indexed(&gather, 2, block, bound, GATHER_INDEXED_COLUMNS);
        let with = |v: u32| {
            let mut ids = vec![0; 32];
            ids[2] = v;
            ids
        };
        let refused = |rec: &[[u32; 8]], ids: &[u32]| {
            let mut n = 0;
            let r = expand_reads(rec, l1_of(ids), |_| {
                n += 1;
                Ok(())
            });
            assert_eq!(n, 0, "nothing read before the refusal");
            r.unwrap_err()
        };
        assert!(reads_with(&ok, &with(bound - 1)).is_ok());
        assert_eq!(refused(&ok, &with(bound)), DOMAIN);
        assert_eq!(refused(&ok, &with(u32::MAX)), DOMAIN);
        assert_eq!(refused(&ok, &with(-5i32 as u32)), DOMAIN);
        // Past the block: columns 1..4 of a 3-column block; and a block moved past `B`'s columns.
        let over = indexed(&b_gather(0, 2, 1, 3, &b, false), 2, block, bound, 0);
        assert_eq!(refused(&over, &with(0)), RANGE);
        let short = indexed(&b_gather(0, 2, 0, 3, &t(2, 8), false), 2, block, bound, 0);
        assert!(reads_with(&short, &with(1)).is_ok());
        assert_eq!(refused(&short, &with(2)), RANGE);
        // Rows past the block: `K` of 2 from row 2 of a 3-row block.
        let mut deep = b;
        deep.first = 2 * deep.ct;
        let rows = indexed(&b_gather(0, 2, 0, 1, &deep, false), 2, block, bound, 1);
        assert_eq!(refused(&rows, &with(0)), RANGE);
        // `B` transposed, resident or prefetched.
        for flag in [2, GATHER_B_RESIDENT, GATHER_PREFETCH] {
            let rec = indexed(&b_gather(flag, 2, 0, 3, &b, false), 2, block, bound, 0);
            assert_eq!(refused(&rec, &with(0)), RANGE, "flag {flag:#x}");
        }
        // Transposed: only with the unpacker's transpose and moved by rows, its columns (`B`'s
        // tile rows) inside one block.
        let keys = t(2, 2);
        let unpacked = 2 | GATHER_B_UNPACK_TRANSPOSE;
        let fine = indexed(
            &b_gather(unpacked, 2, 0, 3, &keys, false),
            2,
            block,
            bound,
            1,
        );
        assert!(reads_with(&fine, &with(bound - 1)).is_ok());
        assert_eq!(refused(&fine, &with(bound)), DOMAIN);
        let moved = indexed(&b_gather(2, 2, 0, 3, &keys, false), 2, block, bound, 1);
        assert_eq!(refused(&moved, &with(0)), RANGE, "transposed by the mover");
        let by_cols = indexed(
            &b_gather(unpacked, 2, 0, 3, &keys, false),
            2,
            block,
            bound,
            0,
        );
        assert_eq!(
            refused(&by_cols, &with(0)),
            RANGE,
            "transposed, moved by columns"
        );
        let past = indexed(
            &b_gather(unpacked, 2, 1, 3, &keys, false),
            2,
            block,
            bound,
            1,
        );
        assert_eq!(
            refused(&past, &with(0)),
            RANGE,
            "columns 1..4 of a 3-row block"
        );
        let mut odd = ok.clone();
        odd[5][4] = 2;
        assert_eq!(refused(&odd, &with(0)), RANGE);
        for w in 6..8 {
            let mut stray = ok.clone();
            stray[5][w] = 1;
            assert_eq!(refused(&stray, &with(0)), RANGE, "word {w}");
        }
        // A skip past `bound`.
        let mut skip_past = ok.clone();
        skip_past[5][5] = bound + 1;
        assert_eq!(refused(&skip_past, &with(0)), RANGE, "skip past bound");
        let mut far = ok.clone();
        far[5][1] = 32;
        assert_eq!(refused(&far, &with(0)), RANGE);
        for (w, v) in [(2, 0), (3, 0), (2, MAX_EXTENT + 1)] {
            let mut zero = ok.clone();
            zero[5][w] = v;
            assert_eq!(refused(&zero, &with(0)), LENGTH, "word {w} = {v}");
        }
        assert_eq!(len(GATHER_INDEXED), 6);
        assert_eq!(direction(GATHER_INDEXED), Some(Direction::Read));
        // Unresolved, the sink's expansion refuses it: its caller resolves it first.
        struct Nothing;
        impl Sink for Nothing {
            fn entry(&mut self, _: [u32; 8]) -> Result<(), u32> {
                panic!("nothing is read")
            }
        }
        assert_eq!(
            expand_reads_into(&ok, l1_of(&with(0)), &mut Nothing),
            Err(super::super::error::OP)
        );
        assert_eq!(
            expand_writes(&ok, |_| 0, |_| Ok(())),
            Err(super::super::error::DIRECTION)
        );
    }
}
