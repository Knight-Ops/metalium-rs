//! The kinds of move that touch a tensor.

use std::ops::{BitOr, BitOrAssign};

#[cfg(doc)]
use super::Use;

/// A set of kinds of move ([`Use::kinds`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kinds(u16);

impl Kinds {
    /// A move [`Use::plain`] counts as plain.
    pub const PLAIN: Self = Self(1 << 0);
    /// A product's `GATHER` reading its `A` operand.
    pub const GATHER_A: Self = Self(1 << 1);
    /// A product's `GATHER` reading its `B` operand (a weight stream's, or any other).
    pub const GATHER_B: Self = Self(1 << 2);
    /// A broadcasting read: a tile row or column met by a whole tensor (`ReadRunFlags::BROADCAST_ROW`
    /// or `_COL`, `READ_BROADCAST_COL`).
    pub const BROADCAST: Self = Self(1 << 3);
    /// A transposing read (`READ_TRANSPOSED`, `ReadRunFlags::TRANSPOSED`).
    pub const TRANSPOSED: Self = Self(1 << 4);
    /// A `READ_RUN` with other flags (a column of tiles for a reduction over rows).
    pub const COLUMN: Self = Self(1 << 5);
    /// A padding fill and its write back (`FILL_PAD`, `PAD_WRITE`).
    pub const PAD: Self = Self(1 << 6);
    /// Rows an index chooses (`SELECT_ROWS`, `SCATTER_ROWS`, `GATHER_INDEXED`, `POKE_RUN`).
    pub const ROWS: Self = Self(1 << 7);
    /// Anything else.
    pub const OTHER: Self = Self(1 << 8);

    /// The kind of move `w`, plain or expanded from the record `head`.
    pub fn of(head: Option<[u32; 8]>, w: [u32; 8]) -> Self {
        use tt_isa::dm::record::{self, GatherOp, ReadRunFlags};
        use tt_isa::dm::words::{self, MoveOp};
        let Some(h) = head else {
            return match MoveOp::of(w[0]) {
                Some(MoveOp::Read | MoveOp::Write) => Self::PLAIN,
                Some(MoveOp::ReadTransposed) => Self::TRANSPOSED,
                Some(MoveOp::ReadBroadcastCol) => Self::BROADCAST,
                None => Self::OTHER,
            };
        };
        if let Some(record::ReadRun { flags, .. }) = record::ReadRun::of(&h) {
            let spread = ReadRunFlags::BROADCAST_ROW | ReadRunFlags::BROADCAST_COL;
            return match flags {
                f if f.is_empty() => Self::PLAIN,
                f if f.intersects(spread) => Self::BROADCAST,
                f if f.contains(ReadRunFlags::TRANSPOSED) => Self::TRANSPOSED,
                _ => Self::COLUMN,
            };
        }
        if let Some(g) = record::Gather::of(&h).filter(|g| g.op == GatherOp::Gather) {
            // Which side of the higher operand's slots the read lands on says which it is of.
            let b = words::Move::of(&w).is_some_and(|m| match g.b_at >= g.a_at {
                true => m.l1 >= g.b_at,
                false => m.l1 < g.a_at,
            });
            return if b { Self::GATHER_B } else { Self::GATHER_A };
        }
        match h[0] {
            record::WRITE_RUN | record::SCATTER => Self::PLAIN,
            record::FILL_PAD | record::PAD_WRITE => Self::PAD,
            record::SELECT_ROWS
            | record::SCATTER_ROWS
            | record::GATHER_INDEXED
            | record::GATHER_HOST
            | record::POKE_RUN => Self::ROWS,
            _ => Self::OTHER,
        }
    }

    /// The set as a file holds it: a bit a kind.
    pub fn bits(self) -> u16 {
        self.0
    }

    /// What [`Kinds::bits`] gave.
    pub fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// The kinds of `self` that are not in `other`.
    pub fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for Kinds {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOrAssign for Kinds {
    fn bitor_assign(&mut self, other: Self) {
        *self = *self | other;
    }
}
