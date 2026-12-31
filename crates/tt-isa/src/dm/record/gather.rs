//! [`GATHER`], one matmul block's operands, and [`GATHER_INDEXED`], the same for a weight block an index chooses.

use super::*;
use bitflags::bitflags;

/// One matmul block's operands, GDDR -> L1: `[GATHER, word, a_at, b_at, i0,
/// rows, j0, cols]` + `A` + `B`, `word` a [`GatherWord`]. Row `i` of the block's `A` tiles, `K` tile
/// `kk`, goes to `a_at + (i * kt + kk) * TILE_SLOT`; `K` tile `kk` of its
/// column `j` of `B` to `b_at + (kk * cols + j) * TILE_SLOT`. A packed operand's tiles
/// are slots of its format in GDDR and L1 alike: `B`'s ([`GatherWord::b_format`]) at
/// `b_at + (kk * cols + j) * slot`, `A`'s ([`GatherWord::a_format`]) at `a_at + (i * kt + kk) * slot`.
pub const GATHER: u32 = 0x10;

ops! {
    /// Which record a [`Gather`] heads.
    pub enum GatherOp {
        Gather = GATHER,
        /// With an [`IndexedBy`] after its tensors.
        Indexed = GATHER_INDEXED,
        /// With an [`IndexedBy`] and a host segment after its tensors ([`GATHER_HOST`]).
        Host = GATHER_HOST,
    }
}

words! {
    /// A [`GATHER`]'s header, and a [`GATHER_INDEXED`]'s.
    pub struct Gather: enum GatherOp {
        1 => word: GatherWord,
        2 => a_at: u32,
        3 => b_at: u32,
        4 => i0: u32,
        5 => rows: u32,
        6 => j0: u32,
        7 => cols: u32,
    }
}

bitflags! {
    /// The flags among a [`GatherWord`]'s fields.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    #[repr(transparent)]
    pub struct GatherFlags: u32 {
        /// `A` is read transposed.
        const A_TRANSPOSED = 1 << 0;
        /// `B` is read transposed.
        const B_TRANSPOSED = 1 << 1;
        /// `B` is already in its slots, [`Self::A_RESIDENT`]'s mirror: only `A` is read, and `B`'s
        /// slots keep what they hold (a strip copied there from another unit's L1 first,
        /// `tt_kernels::tile_op::reuse`). With [`Self::A_RESIDENT`] the record reads nothing. Not with
        /// [`Self::PREFETCH`] or [`Self::STREAM`], whose reads are `B`'s.
        const B_RESIDENT = 1 << 2;
        /// `A` is already in its slots: the same unit's previous gather of the op read the same `A`
        /// block to the same `a_at`, and nothing since wrote there (a product's later rounds on a
        /// unit, under one staging). Only `B` is read; `A`'s slots keep what they hold.
        const A_RESIDENT = 1 << 25;
        /// The kernel's unpacker transposes a transposed `B`'s tiles: tile `(kk, j)` of `op(B)` is
        /// `B`'s tile `(j, kk)` read as it lies (`op::READ`, not `op::READ_TRANSPOSED`), so the mover
        /// moves whole tiles and transposes nothing. Refused without [`Self::B_TRANSPOSED`]. With a
        /// packed `B` only for BF16, each tile read whole from its own slot (a tied table's head
        /// `last @ table^T`, a BF16 cache's `q k^T`).
        const B_UNPACK_TRANSPOSE = 1 << 26;
        /// A prefetch: RISCV B issues the record's reads on [`crate::dm::TXN_PREFETCH`], not its own
        /// ID, so nothing but an [`op::WAIT`] with [`crate::dm::WAIT_PREFETCH`] waits for
        /// them, and they stay in flight under the ops queued after them on the unit. The reads are
        /// the record's as without it.
        const PREFETCH = 1 << 27;
        /// A weight stream: one of the many units of a product that streams its weights reads its
        /// share. RISCV B issues the record's reads at [`crate::dm::STREAM_CAP`] in flight, not its
        /// own cap: a low cap evens out the NoC's service between the units reading together
        /// (`docs/guide/matmul.md`). The reads are the record's as without it. Not with
        /// [`Self::PREFETCH`], whose reads have a cap of their own.
        const STREAM = 1 << 28;
    }
}

/// A [`GATHER`]'s word 1: its [`GatherFlags`], `kt`, `A`'s last rows and each operand's format, packed
/// and unpacked here alone. Every bit is a flag's or a field's, so any word decodes; a format code
/// that names no format is refused where it is read ([`Self::a_format`]).
///
/// | Bits | |
/// |---|---|
/// | 0-2, 25-28 | [`GatherFlags`] |
/// | 3-7 | [`Self::rows`] |
/// | 8-21 | [`Self::kt`] |
/// | 22-24 | [`Self::a_format`] |
/// | 29-31 | [`Self::b_format`] |
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct GatherWord(u32);

/// A field of a [`GatherWord`]: its first bit and its largest value.
#[derive(Clone, Copy)]
struct Field {
    shift: u32,
    max: u32,
}

impl Field {
    const fn mask(self) -> u32 {
        self.max << self.shift
    }
}

impl GatherWord {
    const ROWS: Field = Field {
        shift: 3,
        max: 0x1f,
    };
    const KT: Field = Field {
        shift: 8,
        max: 0x3fff,
    };
    const A_FORMAT: Field = Field {
        shift: 22,
        max: 0b111,
    };
    const B_FORMAT: Field = Field {
        shift: 29,
        max: 0b111,
    };

    /// A gather of `kt` terms of two FP32 operands, both read whole and as they lie.
    pub const fn new(kt: u32) -> Self {
        Self(0).with_kt(kt)
    }

    /// The word of a record's header.
    pub const fn from_bits(word: u32) -> Self {
        Self(word)
    }

    /// The word for a record's header.
    pub const fn bits(self) -> u32 {
        self.0
    }

    const fn get(self, field: Field) -> u32 {
        (self.0 & field.mask()) >> field.shift
    }

    const fn set(self, field: Field, value: u32) -> Self {
        assert!(value <= field.max, "a gather's field holds its value");
        Self(self.0 & !field.mask() | value << field.shift)
    }

    pub const fn flags(self) -> GatherFlags {
        // The other bits are the other fields', not unknown flags.
        GatherFlags::from_bits_retain(self.0 & GatherFlags::all().bits())
    }

    /// Whether all of `flags` are set.
    pub const fn contains(self, flags: GatherFlags) -> bool {
        self.flags().contains(flags)
    }

    /// Whether any of `flags` is set.
    pub const fn intersects(self, flags: GatherFlags) -> bool {
        self.flags().intersects(flags)
    }

    /// This word with `flags` set too.
    pub const fn with(self, flags: GatherFlags) -> Self {
        Self(self.0 | flags.bits())
    }

    /// This word with `flags` clear.
    pub const fn without(self, flags: GatherFlags) -> Self {
        Self(self.0 & !flags.bits())
    }

    /// The record's `K` tiles, at most 16,383.
    pub const fn kt(self) -> u32 {
        self.get(Self::KT)
    }

    /// This word with [`Self::kt`] `kt`.
    pub const fn with_kt(self, kt: u32) -> Self {
        self.set(Self::KT, kt)
    }

    /// The rows of `A`'s last tile row of the block that the product uses, `1..=16`; 0: whole tiles.
    /// That tile row is then read as its datums up to this row `r` of face 1 (one read a tile,
    /// `1024 + 64 r` bytes of F32 and half that of BF16: face 0 whole, face 1's first `r` rows). Its
    /// other rows in L1 keep whatever they held, and face 0's rows past `r` hold `A`'s padding;
    /// either reaches only the same rows of the output -- its padding, then undefined. For an `A` of
    /// F32 or BF16, untransposed.
    pub const fn rows(self) -> u32 {
        self.get(Self::ROWS)
    }

    /// This word with [`Self::rows`] `r`.
    pub const fn with_rows(self, r: u32) -> Self {
        self.set(Self::ROWS, r)
    }

    /// `B`'s format, or a refusal for a code no format has. Code 0 is an FP32 `B` in [`TILE_SLOT`]s.
    /// Any other code ([`GATHER_FORMATS`]) names a weight stored in fewer bytes beside an `A` of any
    /// format: `B`'s tiles are images of that format in GDDR slots of
    /// [`crate::format::TileFormat::slot_bytes`], each read whole into an L1 slot of the same size
    /// (`b_at + (kk * cols + j) * slot`: more tiles in a ring than an FP32 `B`'s,
    /// `docs/guide/storage-formats.md`), where the kernel unpacks it in its own format
    /// (`tt_kernels::matmul::SrcRoute::Tf32WithB`). A packed `B` is untransposed only, but for BF16
    /// transposed by the kernel ([`GatherFlags::B_UNPACK_TRANSPOSE`]); with every other flag, and in
    /// a [`PrefetchCursor`], as an FP32 `B` is. Its tensor's padding is the writer's (zero for a
    /// stored weight): nothing is filled.
    pub const fn b_format(self) -> Result<crate::format::TileFormat, MoverError> {
        gather_format(self.get(Self::B_FORMAT))
    }

    /// `A`'s format, or a refusal for a code no format has, as [`Self::b_format`] is `B`'s: `A`'s tiles
    /// are read whole into L1 slots of its size (`a_at + (i * kt + kk) * slot`), where the kernel
    /// unpacks them in its own format (`docs/learnings/dataflow-compiler.md` §4: one product for every
    /// edge format). A packed `A` is untransposed only and read as whole tiles (but BF16:
    /// [`Self::rows`]). Its tensor's padding is the writer's: nothing is filled.
    pub const fn a_format(self) -> Result<crate::format::TileFormat, MoverError> {
        gather_format(self.get(Self::A_FORMAT))
    }

    /// This word with a `B` of `format`, or `None` for a format a gather cannot read.
    pub const fn with_b_format(self, format: crate::tile::L1Format) -> Option<Self> {
        match gather_format_code(format) {
            Some(code) => Some(self.set(Self::B_FORMAT, code)),
            None => None,
        }
    }

    /// This word with an `A` of `format`, or `None` for a format a gather cannot read.
    pub const fn with_a_format(self, format: crate::tile::L1Format) -> Option<Self> {
        match gather_format_code(format) {
            Some(code) => Some(self.set(Self::A_FORMAT, code)),
            None => None,
        }
    }

    /// Whether `B` is packed (any format but FP32).
    pub const fn b_packed(self) -> bool {
        self.0 & Self::B_FORMAT.mask() != 0
    }

    /// Whether `A` is packed (any format but FP32).
    pub const fn a_packed(self) -> bool {
        self.0 & Self::A_FORMAT.mask() != 0
    }

    /// What of this word says which of `A`'s tiles are read and how, whether they are read or not:
    /// transposed, `rows`, `kt` and its format. Gathers alike in it read alike.
    pub const fn of_a(self) -> Self {
        let fields = Self::ROWS.mask() | Self::KT.mask() | Self::A_FORMAT.mask();
        Self(self.0 & (fields | GatherFlags::A_TRANSPOSED.bits()))
    }

    /// [`Self::of_a`] for `B`: transposed, transposed by the unpacker, `kt` and its format.
    pub const fn of_b(self) -> Self {
        let flags = GatherFlags::B_TRANSPOSED.union(GatherFlags::B_UNPACK_TRANSPOSE);
        Self(self.0 & (Self::KT.mask() | Self::B_FORMAT.mask() | flags.bits()))
    }

    /// Whether this names a transposed packed `B` that a [`GATHER`] refuses: one is read only as
    /// BF16, as it lies, for the kernel's unpacker to transpose ([`GatherFlags::B_UNPACK_TRANSPOSE`]; a
    /// BF16 face is moved to `SrcA` as is and transposed there as an FP32 one is).
    // The bits are tested here, not by `contains`: `run_record` is laid out anew by the latter.
    pub(super) const fn b_transpose_refused(self) -> bool {
        self.b_packed()
            && self.0 & GatherFlags::B_TRANSPOSED.bits() != 0
            && (self.0 & GatherFlags::B_UNPACK_TRANSPOSE.bits() == 0
                || self.0 & Self::B_FORMAT.mask() != BF16_CODE << Self::B_FORMAT.shift)
    }

    /// `B`'s slot, in GDDR and L1 alike, and each read's length: its format's ([`Self::b_format`]),
    /// [`TILE_SLOT`] for an FP32 `B`.
    pub(super) const fn b_slot(self) -> Result<u64, MoverError> {
        match self.b_format() {
            Ok(format) => Ok(format.slot_bytes()),
            Err(e) => Err(e),
        }
    }

    /// `A`'s slot, as [`Self::b_slot`] is `B`'s; and a refusal for a packed `A` with what only an FP32
    /// `A` takes, a transposed read, or only an FP32 or a BF16 one, thin rows ([`Self::rows`]).
    pub(super) const fn a_slot(self) -> Result<u64, MoverError> {
        let thin = self.rows() != 0;
        match self.a_format() {
            Ok(format) => {
                let slot = format.slot_bytes();
                if self.a_packed()
                    && (self.0 & GatherFlags::A_TRANSPOSED.bits() != 0
                        || (thin && slot != BF16_TILE_SLOT))
                {
                    return Err(MoverError::RANGE);
                }
                Ok(slot)
            }
            Err(e) => Err(e),
        }
    }
}

// The fields and the flags share no bit and leave none.
const _: () = {
    let fields = [
        GatherWord::ROWS,
        GatherWord::KT,
        GatherWord::A_FORMAT,
        GatherWord::B_FORMAT,
    ];
    let (mut named, mut i) = (GatherFlags::all().bits(), 0);
    while i < fields.len() {
        assert!(named & fields[i].mask() == 0);
        named |= fields[i].mask();
        i += 1;
    }
    assert!(named == u32::MAX);
};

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
/// The format of code `code`, or a refusal for a code no format has.
const fn gather_format(code: u32) -> Result<crate::format::TileFormat, MoverError> {
    let code = code as usize;
    if code >= GATHER_FORMATS.len() {
        return Err(MoverError::RANGE);
    }
    Ok(crate::format::TileFormat::new(GATHER_FORMATS[code]))
}
/// BF16's code, the one packed format of a transposed `B`.
const BF16_CODE: u32 = 1;
const _: () = assert!(matches!(
    gather_format_code(crate::tile::L1Format::Bf16),
    Some(BF16_CODE)
));

/// The bytes of a tile's datums through row `r - 1` of face 1, in slots of `slot` bytes (FP32's
/// or BF16's: [`GatherWord::a_slot`]).
pub(super) const fn thin_bytes(slot: u32, r: u32) -> u32 {
    let bytes = 1024 + 64 * r;
    if slot == SLOT_BYTES {
        bytes
    } else {
        bytes / 2
    }
}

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
/// A mixture-of-experts layer's routed products (`docs/guide/mixture-of-experts.md`): `[1, hidden] @
/// [hidden, experts ff]`'s column blocks, or `[experts ff, hidden]`'s row blocks, at the experts a
/// top-k on the card chose; and attention's keys and values at a block of positions the card
/// chose (a sliding layer's window, `docs/guide/attention.md`),
/// the keys `B` transposed by the unpacker. Everything else is the [`GATHER`]'s: its flags, checks,
/// reads and L1 slots. `B` is read from GDDR, and not by a prefetch (its reads are issued here,
/// after the index is read): [`GatherFlags::B_RESIDENT`] and [`GatherFlags::PREFETCH`] are
/// [`super::error::RANGE`], and so is [`GatherFlags::B_TRANSPOSED`] but with
/// [`GatherFlags::B_UNPACK_TRANSPOSE`] (its tiles read as they lie) in [`GATHER_INDEXED_ROWS`]. As
/// [`SELECT_ROWS`], the host's [`expand`] reads the index as `0`, and [`expand_reads`] reads it
/// with the caller's reader.
///
/// **Skipped blocks** (word 5 of the sixth row, `skip`; 0: none, every index below `bound` read;
/// `docs/guide/mixture-of-experts.md`): an index at or past `skip` (`1..=bound`) names a block
/// that holds no work -- a grouped product's page of no tokens -- and the record reads **nothing**,
/// neither `A` nor `B` (the [`GATHER`] with [`GatherFlags::A_RESIDENT`] and [`GatherFlags::B_RESIDENT`],
/// [`GatherFlags::STREAM`] cleared), refusing nothing: the slots keep whatever they hold, and the
/// kernels that read them compute rows nobody reads. Its geometry is still checked as block 0's.
/// A `skip` past `bound` is [`super::error::RANGE`].
pub const GATHER_INDEXED: u32 = 0x1B;
/// A [`GATHER_INDEXED`]'s last entry, after its tensors: which index moves `B`, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexedBy {
    /// The slot of the indices' tile.
    pub idx_at: u32,
    /// Which of its row 0.
    pub r: u32,
    /// The tiles of a block.
    pub block: u32,
    /// The indices' end.
    pub bound: u32,
    /// [`GATHER_INDEXED_COLUMNS`] or [`GATHER_INDEXED_ROWS`].
    pub mode: u32,
    /// The first index that names a block of no work, or 0.
    pub skip: u32,
}

impl IndexedBy {
    /// The entry's words, which name no op: it is a record's last.
    pub const fn encode(self) -> [u32; 8] {
        let Self {
            idx_at,
            r,
            block,
            bound,
            mode,
            skip,
        } = self;
        [idx_at, r, block, bound, mode, skip, 0, 0]
    }

    /// The fields of a [`GATHER_INDEXED`]'s last entry.
    #[inline(always)]
    pub const fn of([idx_at, r, block, bound, mode, skip, ..]: &[u32; 8]) -> Self {
        Self {
            idx_at: *idx_at,
            r: *r,
            block: *block,
            bound: *bound,
            mode: *mode,
            skip: *skip,
        }
    }
}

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
) -> Result<[[u32; 8]; 5], MoverError> {
    if rec.len() != len(GATHER_INDEXED) || rec[0][0] != GATHER_INDEXED {
        return Err(MoverError::OP);
    }
    let IndexedBy {
        idx_at,
        r,
        block,
        bound,
        mode,
        skip,
    } = IndexedBy::of(&rec[5]);
    if rec[5][6] | rec[5][7] != 0 || mode > GATHER_INDEXED_ROWS || r >= 32 {
        return Err(MoverError::RANGE);
    }
    if block == 0 || block > MAX_EXTENT || bound == 0 || bound > MAX_EXTENT {
        return Err(MoverError::LENGTH);
    }
    if skip > bound {
        return Err(MoverError::RANGE);
    }
    let word = Gather::word(&rec[0]);
    // A transposed `B` only as the unpacker transposes it (its tiles read as they lie) and moved by
    // rows: its tile rows are op(B)'s columns, `j0..j0 + cols` (attention's keys, a block of
    // positions at the offset the index names).
    let b_t = word.contains(GatherFlags::B_TRANSPOSED);
    if word.intersects(GatherFlags::B_RESIDENT.union(GatherFlags::PREFETCH))
        || b_t && (!word.contains(GatherFlags::B_UNPACK_TRANSPOSE) || mode != GATHER_INDEXED_ROWS)
    {
        return Err(MoverError::RANGE);
    }
    let v = index(idx_at + SLOT_DATA + (r / 16 * 256 + r % 16) * 4);
    // A skipped block: block 0's geometry checked below, then nothing read.
    let skipped = skip != 0 && v >= skip;
    if v >= bound && !skipped {
        return Err(MoverError::DOMAIN);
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
            return Err(MoverError::RANGE);
        }
        g[0][6] = j0 + shift;
    } else {
        let rows = if b_t {
            g[0][6].checked_add(g[0][7]).ok_or(MoverError::RANGE)?
        } else {
            word.kt()
        };
        if ct == 0 || (first / ct).checked_add(rows).is_none_or(|end| end > block) {
            return Err(MoverError::RANGE);
        }
        g[3][2] = shift
            .checked_mul(ct)
            .and_then(|s| s.checked_add(first))
            .ok_or(MoverError::RANGE)?;
    }
    if skipped {
        // Nothing read: `A` and `B` both stand as their slots hold them.
        let both = GatherFlags::A_RESIDENT.union(GatherFlags::B_RESIDENT);
        g[0][1] = word.with(both).without(GatherFlags::STREAM).bits();
    }
    Ok(g)
}

/// A [`GATHER`] whose `B` is in host memory, chosen by an index in L1:
/// `[GATHER_HOST, flags, a_at, b_at, i0, rows, j0, cols]` + `A` + `B` +
/// `[idx_at, r, block, bound, mode, skip, 0, 0]` +
/// `[host_lo, host_hi, stride, 0, 0, 0, 0, 0]`.
///
/// `A` is read from GDDR as a [`GATHER`] reads it (or is already in its slots,
/// [`GATHER_A_RESIDENT`], which is how a probe reads only `B`). `B` is not in
/// GDDR: the tile chosen by index `v` (the word at `idx_at + TILE_DATA +
/// ((r / 16 * 256 + r % 16) * 4)`, as [`GATHER_INDEXED`] reads it) lives in host
/// memory pinned for the card, at `host + v * stride + tile * slot`. `stride` is
/// one block's bytes (`block` tiles: for [`GATHER_INDEXED_COLUMNS`] `block`
/// tile columns per tile row, for [`GATHER_INDEXED_ROWS`] `block` tile rows of
/// `B`'s `ct` columns). Tile numbering within the block is row-major:
/// `kk * block + j` for columns, `kk * B.ct + j` for rows.
///
/// The card reads `B`'s tiles from host memory with `op::HOST_READ` into the same
/// L1 slots a [`GATHER`] would fill, one request per K row. Its `B` reference is
/// geometry only (no GDDR is read there); an index at or past `bound` is refused
/// with [`MoverError::DOMAIN`] before any read, as [`GATHER_INDEXED`]'s is.
pub const GATHER_HOST: u32 = 0x1C;

/// A [`GATHER_HOST`] resolved by the index in L1: where the chosen expert's `B`
/// block is in host memory, the flags the gather runs with (skipped blocks read
/// nothing), and where the tiles this gather reads start.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HostGather {
    /// Host address of the chosen expert's first tile.
    pub host: u64,
    /// Row-major host layout: tile number inside the block of the first tile of K row 0.
    pub first_tile: u32,
    /// Row-major host layout: tiles between consecutive K rows.
    pub row_tiles: u32,
    /// The plan takes `B` into L1 by column (`REF_L1_BY_COLUMN`): host storage is
    /// column-major, `column * block_rows + row`, and each column is one contiguous run.
    pub by_column: bool,
    /// Column-major host layout: first K row and first `B` column of this gather.
    pub first_row: u32,
    pub first_col: u32,
    /// Column-major host layout: tiles in one column of the expert's block.
    pub block_rows: u32,
    /// The gather's word: the record's, or with A and B resident for a skipped block.
    pub flags: GatherWord,
}

/// [`GATHER_HOST`] resolved by `index`, or its refusal before any read:
/// - `index` reads the L1 word `[idx_at, r]` names;
/// - an index at or past `bound` is [`MoverError::DOMAIN`], unless skipped
///   (`skip` set and index `>= skip`), which reads nothing as [`GATHER_INDEXED`]'s
///   skipped blocks do;
/// - the computed host address and the whole `bound` blocks stay in one host
///   window, and the record's tiles stay inside one block's `stride`.
#[inline(never)]
pub fn host_gather(
    rec: &[[u32; 8]],
    index: &mut impl FnMut(u32) -> u32,
) -> Result<HostGather, MoverError> {
    if rec.len() != len(GATHER_HOST) || rec[0][0] != GATHER_HOST {
        return Err(MoverError::OP);
    }
    let [idx_at, r, block, bound, mode, skip, w6, w7] = rec[5];
    if w6 | w7 != 0 || mode > GATHER_INDEXED_ROWS || r >= 32 {
        return Err(MoverError::RANGE);
    }
    if block == 0 || block > MAX_EXTENT || bound == 0 || bound > MAX_EXTENT {
        return Err(MoverError::LENGTH);
    }
    if skip > bound || rec[6][3..].iter().any(|&v| v != 0) {
        return Err(MoverError::RANGE);
    }
    let word = Gather::word(&rec[0]);
    // `GATHER_STREAM` is a GDDR weight-stream cap setting; host reads keep B's own cap.
    if word.intersects(
        GatherFlags::B_TRANSPOSED
            | GatherFlags::B_RESIDENT
            | GatherFlags::B_UNPACK_TRANSPOSE
            | GatherFlags::PREFETCH,
    ) {
        return Err(MoverError::RANGE);
    }
    let b_slot = word.b_slot()?;
    let a_slot = word.a_slot()?;
    let (a, b) = (tensor_any(rec, 1)?, tensor_any(rec, 3)?);
    if !slot_agrees(&a, a_slot) || !slot_agrees(&b, b_slot) {
        return Err(MoverError::RANGE);
    }
    let by_column = l1_by_column(rec, 3);
    if a.col_tiles != 0 || l1_by_column(rec, 1) || (by_column && b.col_tiles == 0) {
        return Err(MoverError::LAYOUT);
    }
    let stride = rec[6][2];
    if stride == 0 || u64::from(stride) % b_slot != 0 {
        return Err(MoverError::RANGE);
    }
    let base = (u64::from(rec[6][1]) << 32) | u64::from(rec[6][0]);
    let span = u64::from(bound) * u64::from(stride);
    let end = base.wrapping_add(span);
    if end < base || !crate::dm::host_window(base) || (base >> 58) != ((end - 1) >> 58) {
        return Err(MoverError::OP);
    }
    let v = index(idx_at + SLOT_DATA + (r / 16 * 256 + r % 16) * 4);
    let skipped = skip != 0 && v >= skip;
    if v >= bound && !skipped {
        return Err(MoverError::DOMAIN);
    }
    let v = if skipped { 0 } else { v };
    let host = base + u64::from(v) * u64::from(stride);
    let kt = extent(word.kt())?;
    let cols = extent(rec[0][7])?;
    let b_slot_u32 = b_slot as u32;
    let (first_tile, row_tiles, first_row, first_col, block_rows, block_cols) =
        if mode == GATHER_INDEXED_COLUMNS {
            let j0 = rec[0][6];
            if j0.checked_add(cols).is_none_or(|end| end > block) {
                return Err(MoverError::RANGE);
            }
            // Columns are tile columns of the expert block; the gather reads kt K rows.
            (j0, block, 0, j0, kt, block)
        } else {
            let (first, ct) = (rec[3][2], rec[3][3]);
            if ct == 0 {
                return Err(MoverError::RANGE);
            }
            let row0 = first / ct;
            let col0 = first % ct;
            if row0.checked_add(kt).is_none_or(|end| end > block)
                || col0
                    .checked_add(rec[0][6])
                    .and_then(|x| x.checked_add(cols))
                    .is_none_or(|end| end > ct)
            {
                return Err(MoverError::RANGE);
            }
            let first_tile = first.checked_add(rec[0][6]).ok_or(MoverError::RANGE)?;
            (first_tile, ct, row0, col0 + rec[0][6], block, ct)
        };
    let last_tile = first_tile
        .checked_add((kt - 1).checked_mul(row_tiles).ok_or(MoverError::RANGE)?)
        .and_then(|x| x.checked_add(cols))
        .ok_or(MoverError::RANGE)?;
    if last_tile > stride / b_slot_u32 {
        return Err(MoverError::RANGE);
    }
    if by_column {
        let tiles = u64::from(block_rows)
            .checked_mul(u64::from(block_cols))
            .ok_or(MoverError::RANGE)?;
        if tiles
            .checked_mul(u64::from(b_slot_u32))
            .is_none_or(|bytes| bytes > u64::from(stride))
        {
            return Err(MoverError::RANGE);
        }
    }
    Ok(HostGather {
        host,
        first_tile,
        row_tiles,
        by_column,
        first_row,
        first_col,
        block_rows,
        flags: if skipped {
            word.with(GatherFlags::A_RESIDENT)
                .with(GatherFlags::B_RESIDENT)
                .without(GatherFlags::STREAM)
        } else {
            word
        },
    })
}
