//! The words of a list's entries, by name: what the host builds an entry from and reads one back
//! into, and what [`super::Entry::decode`] takes one apart with.
//!
//! An entry is stored, queued and sent as `[u32; 8]`. Here is, for each, which word is what, once:
//! a struct whose [`encode`](Credit::encode) puts its fields in their words and whose
//! [`of`](Credit::of) takes them out again; `edit` changes one where it stands. A record's header has its struct beside its op
//! ([`super::record`]).
//!
//! **Nothing is checked here:** `of` says which words an entry has, whatever they hold, and passes
//! over the words its op does not name. What a mover runs and what it refuses is
//! [`super::Entry::decode`]'s to say.

use super::op;
use crate::dataflow::{Action, Release, Stream};

/// The ops of entries of one shape: what is in word 0 of each.
macro_rules! ops {
    ($(#[$doc:meta])* pub enum $Op:ident {
        $($(#[$op_doc:meta])* $Variant:ident = $op:path,)*
    }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u32)]
        pub enum $Op {
            $($(#[$op_doc])* $Variant = $op,)*
        }

        impl $Op {
            /// The op `word` names, or `None` if it is none of these.
            #[inline(always)]
            pub const fn of(word: u32) -> Option<Self> {
                match word {
                    $($op => Some(Self::$Variant),)*
                    _ => None,
                }
            }

            /// The entry's word 0.
            #[inline(always)]
            pub const fn word(self) -> u32 {
                self as u32
            }
        }
    };
}
pub(super) use ops;

/// The fields of an entry, or of a record's header, by the word each is in. Word 0 is the op: one, or
/// the field `op` for the ops of one shape. The words not named are zero.
///
/// A field is a `u32` or a type of flags and fields that any word decodes to.
macro_rules! words {
    ($(#[$doc:meta])* pub struct $Name:ident: enum $Op:ident {
        $($(#[$field_doc:meta])* $at:literal => $field:ident: $ty:ident,)*
    }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $Name {
            pub op: $Op,
            $($(#[$field_doc])* pub $field: $ty,)*
        }

        impl $Name {
            /// The entry's words.
            #[inline(always)]
            pub const fn encode(self) -> [u32; 8] {
                [
                    self.op.word(),
                    self.word_at(1),
                    self.word_at(2),
                    self.word_at(3),
                    self.word_at(4),
                    self.word_at(5),
                    self.word_at(6),
                    self.word_at(7),
                ]
            }

            /// The fields of `w`, or `None` if it is another entry.
            #[inline(always)]
            pub const fn of(w: &[u32; 8]) -> Option<Self> {
                match $Op::of(w[0]) {
                    Some(op) => Some(Self { op, $($field: Self::$field(w),)* }),
                    None => None,
                }
            }

            words!(@edit);
            words!(@each $($at => $field: $ty,)*);
        }
    };
    ($(#[$doc:meta])* pub struct $Name:ident: $op:path {
        $($(#[$field_doc:meta])* $at:literal => $field:ident: $ty:ident,)*
    }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $Name {
            $($(#[$field_doc])* pub $field: $ty,)*
        }

        impl $Name {
            /// The entry's words.
            #[inline(always)]
            pub const fn encode(self) -> [u32; 8] {
                [
                    $op,
                    self.word_at(1),
                    self.word_at(2),
                    self.word_at(3),
                    self.word_at(4),
                    self.word_at(5),
                    self.word_at(6),
                    self.word_at(7),
                ]
            }

            /// The fields of `w`, or `None` if it is another entry.
            #[inline(always)]
            pub const fn of(w: &[u32; 8]) -> Option<Self> {
                if w[0] != $op {
                    return None;
                }
                Some(Self { $($field: Self::$field(w),)* })
            }

            words!(@edit);
            words!(@each $($at => $field: $ty,)*);
        }
    };
    (@edit) => {
        /// Change the fields of `w`, and say whether it is this entry: another stays as it is. The words
        /// no field names become zero.
        pub fn edit(w: &mut [u32; 8], change: impl FnOnce(&mut Self)) -> bool {
            let Some(mut fields) = Self::of(w) else {
                return false;
            };
            change(&mut fields);
            *w = fields.encode();
            true
        }
    };
    (@each $($at:literal => $field:ident: $ty:ident,)*) => {
        /// Word `at`, past the op: zero where no field is.
        #[inline(always)]
        const fn word_at(self, at: usize) -> u32 {
            match at {
                $($at => words!(@word $ty, self.$field),)*
                _ => 0,
            }
        }

        $(
            /// The field in the words of an entry whose op the caller has seen. The movers' decode reads
            /// each word where it first needs it.
            #[inline(always)]
            pub(crate) const fn $field(w: &[u32; 8]) -> $ty {
                words!(@field $ty, w[$at])
            }
        )*
    };
    (@word u32, $value:expr) => { $value };
    (@word $ty:ident, $value:expr) => { $value.bits() };
    (@field u32, $word:expr) => { $word };
    (@field ReadRunFlags, $word:expr) => { ReadRunFlags::from_bits_retain($word) };
    (@field $ty:ident, $word:expr) => { $ty::from_bits($word) };
}
pub(super) use words;

ops! {
    /// Which way a [`Move`] goes, and what it does to a tile it reads.
    pub enum MoveOp {
        Read = op::READ,
        Write = op::WRITE,
        ReadTransposed = op::READ_TRANSPOSED,
        ReadBroadcastCol = op::READ_BROADCAST_COL,
    }
}

words! {
    /// Bytes between GDDR and this tile's L1. [`super::Descriptor`] is one checked.
    pub struct Move: enum MoveOp {
        1 => channel: u32,
        2 => port: u32,
        /// The GDDR side: bytes into the channel.
        3 => offset: u32,
        /// The L1 side, whichever way the bytes go.
        4 => l1: u32,
        5 => len: u32,
    }
}

impl MoveOp {
    /// Whether it writes GDDR: every other reads it.
    pub const fn writes(self) -> bool {
        matches!(self, Self::Write)
    }

    /// Whether the bytes land as they lay: a tile read transposed or spread does not.
    pub const fn plain(self) -> bool {
        matches!(self, Self::Read | Self::Write)
    }
}

words! {
    /// Bytes from this tile's L1 to another's.
    pub struct L1Write: op::WRITE_L1 {
        1 => x: u32,
        2 => y: u32,
        /// In the L1 of the tile at `(x, y)`.
        3 => to: u32,
        /// In this tile's L1.
        4 => from: u32,
        5 => len: u32,
    }
}

words! {
    /// Bytes from another tile's L1, or this one's, to this tile's.
    pub struct L1Read: op::READ_L1 {
        1 => x: u32,
        2 => y: u32,
        /// In the L1 of the tile at `(x, y)`.
        3 => from: u32,
        /// In this tile's L1.
        4 => to: u32,
        5 => len: u32,
    }
}

/// An [`L1Multicast`]'s rectangle of tiles, both corners in it: `x0 | y0 << 8 | x1 << 16 | y1 << 24`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Corners {
    pub start: (u8, u8),
    pub end: (u8, u8),
}

impl Corners {
    /// The rectangle `word` names, which may be no rectangle (a start past its end).
    #[inline(always)]
    pub const fn from_bits(word: u32) -> Self {
        let [x0, y0, x1, y1] = word.to_le_bytes();
        Self {
            start: (x0, y0),
            end: (x1, y1),
        }
    }

    /// The word that names it.
    #[inline(always)]
    pub const fn bits(self) -> u32 {
        u32::from_le_bytes([self.start.0, self.start.1, self.end.0, self.end.1])
    }

    /// Whether the tile at `(x, y)` is in it.
    pub const fn contains(self, (x, y): (u8, u8)) -> bool {
        self.start.0 <= x && x <= self.end.0 && self.start.1 <= y && y <= self.end.1
    }
}

words! {
    /// Bytes from this tile's L1 to every tile of a rectangle.
    pub struct L1Multicast: op::WRITE_L1_MCAST {
        1 => corners: Corners,
        /// A credit word of this tile, raised by one and set on those tiles once the bytes have landed;
        /// 0 for none.
        2 => tell: u32,
        /// In the L1 of each tile of the rectangle.
        3 => to: u32,
        /// In this tile's L1.
        4 => from: u32,
        5 => len: u32,
        /// [`super::MCAST_RUN_ACKS`] for one of a run, else 0.
        6 => run: u32,
    }
}

words! {
    /// `value` added to the word at `addr` in the L1 of the tile at `(x, y)`.
    pub struct Credit: op::CREDIT {
        1 => x: u32,
        2 => y: u32,
        3 => addr: u32,
        4 => value: u32,
    }
}

words! {
    /// A wait for the word at `addr` in this tile's L1 to reach `target`.
    pub struct WaitCredit: op::WAIT_CREDIT {
        1 => addr: u32,
        2 => target: u32,
    }
}

ops! {
    /// The datums an [`L1Copy`] copies: of 32 bits or of 16.
    pub enum CopyOp {
        Words = op::COPY_WORDS,
        Halfwords = op::COPY_HALFWORDS,
    }
}

words! {
    /// Datums copied within L1, a stride apart on either side ([`op::COPY_WORDS`]).
    pub struct L1Copy: enum CopyOp {
        1 => src: u32,
        2 => dst: u32,
        /// Datums a repetition.
        3 => count: u32,
        /// Bytes from one datum to the next.
        4 => src_stride: u32,
        5 => dst_stride: u32,
        /// 0 for one copy, else 2 to [`op::COPY_REPS_MAX`].
        6 => reps: u32,
        /// [`RepSteps::NONE`] for one copy.
        7 => steps: RepSteps,
    }
}

/// Bytes from one repetition of an [`L1Copy`] to the next, on either side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepSteps {
    pub src: u16,
    pub dst: u16,
}

impl RepSteps {
    pub const NONE: Self = Self { src: 0, dst: 0 };

    #[inline(always)]
    pub const fn from_bits(word: u32) -> Self {
        Self {
            src: word as u16,
            dst: (word >> 16) as u16,
        }
    }

    #[inline(always)]
    pub const fn bits(self) -> u32 {
        self.src as u32 | (self.dst as u32) << 16
    }
}

ops! {
    /// The datums a [`Fill`] stores: of 32 bits or of 16.
    pub enum FillOp {
        Words = op::FILL,
        Halfwords = op::FILL_HALFWORDS,
    }
}

words! {
    /// A value stored at every datum of a tile slot outside its valid region.
    pub struct Fill: enum FillOp {
        1 => value: u32,
        /// The rows and columns left as they are ([`super::fill::param`]).
        2 => valid: u32,
        /// The slot.
        3 => dst: u32,
    }
}

words! {
    /// One datum a row chosen by indices in L1. [`super::IndexPick`] is one checked.
    pub struct Pick: op::INDEX_PICK {
        1 => indices: u32,
        2 => source: u32,
        3 => output: u32,
        /// The indices' end.
        4 => bound: u32,
        /// The column of the source's first.
        5 => first: u32,
        6 => rows: u32,
        7 => shape: PickShape,
    }
}

/// A [`Pick`]'s last word: a datum's bytes, the index columns and the source's tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct PickShape(u32);

impl PickShape {
    /// Datums of `bytes` (2 or 4), one index column and one source tile.
    pub const fn new(bytes: u32) -> Self {
        Self(bytes)
    }

    /// This shape with `columns` index columns (`1..=32`), each picking into the output's same one.
    pub const fn with_columns(self, columns: u32) -> Self {
        assert!(columns >= 1 && columns <= 32);
        Self(self.0 & !0xff00 | columns << 8)
    }

    /// This shape with a source of `tiles` consecutive tiles (`1..=32`).
    pub const fn with_tiles(self, tiles: u32) -> Self {
        assert!(tiles >= 1 && tiles <= 32);
        Self(self.0 & !0xff_0000 | tiles << 16)
    }

    #[inline(always)]
    pub const fn from_bits(word: u32) -> Self {
        Self(word)
    }

    #[inline(always)]
    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn bytes(self) -> u32 {
        self.0 & 0xff
    }

    /// The index columns: one where the word names none.
    pub const fn columns(self) -> u32 {
        Self::or_one(self.0 >> 8)
    }

    /// The source's tiles: one where the word names none.
    pub const fn tiles(self) -> u32 {
        Self::or_one(self.0 >> 16)
    }

    #[inline(always)]
    const fn or_one(field: u32) -> u32 {
        match field & 0xff {
            0 => 1,
            n => n,
        }
    }
}

words! {
    /// Status flags the writer checks before it writes a result.
    pub struct CheckFlags: op::CHECK_FLAGS {
        1 => slot: u32,
        2 => rows: u32,
        3 => cols: u32,
    }
}

/// An action on one of the tile's buffers ([`op::CB`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    pub stream: Stream,
    pub action: Action,
    pub capacity: u32,
}

impl Buffer {
    words!(@edit);

    /// The entry's words.
    pub const fn encode(self) -> [u32; 8] {
        let (stream, action) = (self.stream.word(), self.action.word());
        [op::CB, stream, action, self.capacity, 0, 0, 0, 0]
    }

    /// Whether it begins a batch: the input's next tiles reserved.
    pub const fn begins_batch(self) -> bool {
        matches!((self.stream, self.action), (Stream::Input, Action::Reserve))
    }

    /// The fields of `w`, or `None` if it is another entry or names no stream or no action.
    pub const fn of(w: &[u32; 8]) -> Option<Self> {
        if w[0] != op::CB {
            return None;
        }
        match (Self::stream(w), Self::action(w)) {
            (Some(stream), Some(action)) => Some(Self {
                stream,
                action,
                capacity: Self::capacity(w),
            }),
            _ => None,
        }
    }

    #[inline(always)]
    pub(in crate::dm) const fn stream(w: &[u32; 8]) -> Option<Stream> {
        Stream::decode(w[1])
    }

    #[inline(always)]
    pub(in crate::dm) const fn action(w: &[u32; 8]) -> Option<Action> {
        Action::decode(w[2])
    }

    #[inline(always)]
    pub(in crate::dm) const fn capacity(w: &[u32; 8]) -> u32 {
        w[3]
    }
}

/// B's wait for `target` batches to be released ([`op::RELEASED`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Released {
    pub target: u32,
    pub which: Release,
}

impl Released {
    words!(@edit);

    /// The entry's words.
    pub const fn encode(self) -> [u32; 8] {
        [op::RELEASED, self.target, self.which.word(), 0, 0, 0, 0, 0]
    }

    /// The fields of `w`, or `None` if it is another entry or names no release.
    #[inline(always)]
    pub const fn of(w: &[u32; 8]) -> Option<Self> {
        if w[0] != op::RELEASED {
            return None;
        }
        match Release::decode(w[2]) {
            Some(which) => Some(Self {
                target: w[1],
                which,
            }),
            None => None,
        }
    }
}

words! {
    /// A shared packet's header: the sections that follow it.
    pub struct Pair: op::PAIR {
        /// Entries of the reader's section, which comes first.
        1 => reader: u32,
        /// Entries of the writer's.
        2 => writer: u32,
        3 => capacity: u32,
        /// Barriers after both sections: 0 or 1.
        4 => barriers: u32,
    }
}

words! {
    /// A packet whose sections lie in GDDR.
    pub struct PairCall: op::PAIR_CALL {
        1 => read_channel: u32,
        2 => read_offset: u32,
        3 => read_count: u32,
        4 => write_channel: u32,
        5 => write_offset: u32,
        6 => write_count: u32,
        7 => capacity: u32,
    }
}

impl PairCall {
    /// Either section's channel, offset and count of entries, the reader's first.
    #[inline(always)]
    pub(in crate::dm) fn sections(w: &[u32; 8]) -> [&[u32]; 2] {
        [&w[1..4], &w[4..7]]
    }
}

/// The tile's three roles run once ([`op::KERNEL`]), or started ([`op::LAUNCH`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel {
    pub op: KernelOp,
    pub generation: u32,
    /// Per role, the address and the length word of its resident program, or two zeros.
    pub programs: [(u32, u32); 3],
}

ops! {
    /// Whether a [`Kernel`] waits for the roles.
    pub enum KernelOp {
        Run = op::KERNEL,
        /// Started alone: a [`KernelWait`] waits.
        Launch = op::LAUNCH,
    }
}

impl Kernel {
    words!(@edit);

    /// The entry's words.
    pub const fn encode(self) -> [u32; 8] {
        let [(t0, len0), (t1, len1), (t2, len2)] = self.programs;
        let op = self.op.word();
        [op, self.generation, t0, len0, t1, len1, t2, len2]
    }

    /// The fields of `w`, or `None` if it is another entry.
    pub const fn of(w: &[u32; 8]) -> Option<Self> {
        match KernelOp::of(w[0]) {
            Some(op) => Some(Self {
                op,
                generation: Self::generation(w),
                programs: [
                    Self::program(w, 0),
                    Self::program(w, 1),
                    Self::program(w, 2),
                ],
            }),
            None => None,
        }
    }

    #[inline(always)]
    pub(in crate::dm) const fn generation(w: &[u32; 8]) -> u32 {
        w[1]
    }

    /// Role `t`'s program.
    #[inline(always)]
    pub(in crate::dm) const fn program(w: &[u32; 8], t: usize) -> (u32, u32) {
        (w[2 + 2 * t], w[3 + 2 * t])
    }
}

words! {
    /// The wait for a [`KernelOp::Launch`].
    pub struct KernelWait: op::KERNEL_WAIT {
        1 => generation: u32,
    }
}

words! {
    /// A wait for the moves before it.
    pub struct Wait: op::WAIT {
        /// [`super::WAIT_PREFETCH`] to wait for the reads ahead too, else 0.
        1 => prefetch: u32,
    }
}

impl Wait {
    /// Every move but the reads ahead.
    pub const MOVES: Self = Self { prefetch: 0 };
    /// Every move and the reads ahead.
    pub const PREFETCH: Self = Self {
        prefetch: super::WAIT_PREFETCH,
    };
}

words! {
    /// An arrival at a barrier, or a wait for one.
    pub struct Barrier: op::BARRIER {
        1 => target: u32,
        /// The coordinator's tile.
        2 => x: u32,
        3 => y: u32,
        /// 1 to wait without arriving, else 0.
        4 => wait_only: u32,
        /// The barriers a wait stands for ([`super::BARRIER_STANDS_FOR`]).
        5 => stands_for: u32,
        /// 1 to wait for the coordinator's release ([`super::BARRIER_RELEASE`]), else 0.
        6 => release: u32,
    }
}

impl Barrier {
    /// Whether the mover arrives: it only waits otherwise.
    pub const fn arrives(self) -> bool {
        self.wait_only == 0
    }
}

words! {
    /// A list held in GDDR, run.
    pub struct Call: op::CALL {
        1 => channel: u32,
        2 => offset: u32,
        3 => count: u32,
        4 => generation_base: u32,
        5 => barrier_base: u32,
    }
}

words! {
    /// One word of a role's mailbox.
    pub struct Poke: op::POKE {
        1 => address: u32,
        2 => value: u32,
    }
}

words! {
    /// The rest of a batch skipped if the word at `at` says so against `bound`.
    pub struct SkipIf: op::SKIP_IF {
        1 => at: u32,
        2 => bound: u32,
    }
}

words! {
    /// A block's header: `deltas` and then `body` follow it.
    pub struct Loop: op::LOOP {
        /// Times the body runs.
        1 => reps: u32,
        /// Entries of the body.
        2 => body: u32,
        /// Entries of deltas.
        3 => deltas: u32,
        /// What each repeat adds to the generations of the body's kernels.
        4 => gen_step: u32,
    }
}

ops! {
    /// Which way a [`HostMove`] goes.
    pub enum HostOp {
        Read = op::HOST_READ,
        Write = op::HOST_WRITE,
    }
}

words! {
    /// Bytes between the host's memory and this tile's L1.
    pub struct HostMove: enum HostOp {
        1 => host_lo: u32,
        2 => host_hi: u32,
        4 => l1: u32,
        5 => len: u32,
    }
}

ops! {
    /// Which of the two a [`Tilize`] makes.
    pub enum TilizeOp {
        Tilize = op::TILIZE,
        Untilize = op::UNTILIZE,
    }
}

words! {
    /// A row-major block and a tile slot's datums, in L1, the one made from the other.
    pub struct Tilize: enum TilizeOp {
        /// The row-major side: read by a tilize, written by an untilize.
        1 => block: u32,
        /// Bytes from one of the block's rows to the next.
        2 => stride: u32,
        /// The tile's datums, past its header.
        3 => slot: u32,
        /// The block's rows and columns ([`super::fill::param`]).
        4 => valid: u32,
    }
}
