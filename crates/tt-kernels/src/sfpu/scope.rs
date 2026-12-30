//! What a program is built for: the datums of a tile it computes, and what is known of them.

use super::reduce;

/// The datums a [`super::Program`]'s whole-tile row loops (`for_each_row_group(64, ..)`) compute, and the domain of
/// its exponentials' arguments. Everything a kind's program is made of takes the one it was asked for.
///
/// Less than a [whole tile](Scope::TILE) is only for a program that never moves a value between row groups (a lanewise
/// kind, `ops::row_limited_at`): its loops run only the row groups that hold the datums asked for, unrolled, whose
/// datums keep their bits, and the others are left as `Dst` held them.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Scope {
    /// Tensor rows of the tile, 1..=32.
    rows: u32,
    columns: Columns,
    exponents: Exponents,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Columns {
    All,
    Zero,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Exponents {
    Any,
    Nonpositive,
}

impl Scope {
    /// Every datum, of any value.
    pub const TILE: Scope = Scope {
        rows: 32,
        columns: Columns::All,
        exponents: Exponents::Any,
    };

    /// The first `rows` (1..=32) tensor rows: the rows past them are padding.
    pub fn rows(rows: u32) -> Scope {
        assert!((1..=32).contains(&rows), "{rows} rows of a tile");
        Scope {
            rows,
            ..Scope::TILE
        }
    }

    /// Column 0 alone (the row groups of face 0's and face 2's even-column loads, 8 of 32: the bases
    /// `Program::broadcast_col0` reads), where every reader of the result reads no other: a column broadcast, a
    /// column's state.
    pub fn column_zero(self) -> Scope {
        Scope {
            columns: Columns::Zero,
            ..self
        }
    }

    /// The arguments of its exponentials (`EXP`, `SUB_EXP`, and what else runs `ops::exp_program`) known to be `<= 0`
    /// or `-inf`, never NaN or `+inf`: a softmax's scores less their row's maximum, a running maximum less a larger
    /// one. Their range keeps only its lower bound (below `ln 2^-126` a zero), since the upper bound (`+inf` from
    /// `88.72284`) and the NaN restore cannot fire on such an argument: bit for bit the whole range's result there
    /// (`nonpositive_exp_is_exp_bit_for_bit`), a few words a row group shorter. An argument outside that domain gets
    /// what the dropped checks would have replaced.
    pub fn nonpositive_exponents(self) -> Scope {
        Scope {
            exponents: Exponents::Nonpositive,
            ..self
        }
    }

    /// Its columns and domain over all 32 rows.
    pub(super) fn all_rows(self) -> Scope {
        Scope { rows: 32, ..self }
    }

    pub(super) fn row_count(self) -> u32 {
        self.rows
    }

    /// Whether it computes every datum of a tile.
    pub(super) fn is_whole_tile(self) -> bool {
        self.rows == 32 && self.columns == Columns::All
    }

    pub(super) fn exponents_are_nonpositive(self) -> bool {
        self.exponents == Exponents::Nonpositive
    }

    /// The `Dst` offsets in a tile of the row groups that hold its datums.
    pub(super) fn row_groups(self) -> impl Iterator<Item = u32> {
        reduce::row_offsets(self.rows)
            .into_iter()
            .filter(move |o| self.columns == Columns::All || holds_column_zero(*o))
    }
}

/// Whether the row group at `Dst` offset `o` of a tile holds column 0's datums.
fn holds_column_zero(o: u32) -> bool {
    o % 4 == 0 && o % 32 < 16
}
