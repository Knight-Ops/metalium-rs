//! The choices an op is asked for with, each by its name.

#[cfg(doc)]
use crate::server::engine::RoundedOps;
use burn_backend::DType;
use tt_kernels::tensor::Elem;

/// Where an op that changes a tensor, a delta rule's state or a cache, leaves the changed one.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Update {
    /// In a buffer of its own: the one read stays as it was.
    Fresh,
    /// Over the one it read.
    InPlace,
}

impl Update {
    /// `read`, the tensor read, where it is the one written over.
    pub(crate) fn over<T>(self, read: T) -> Option<T> {
        (self == Update::InPlace).then_some(read)
    }
}

/// What a float buffer is made as: 32-bit words, or two-byte ones rounded once.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Float {
    F32,
    Bf16,
}

impl Float {
    /// What a tensor of `dtype`, one of the two, is held as.
    pub(crate) fn of(dtype: DType) -> Self {
        match dtype {
            DType::BF16 => Float::Bf16,
            _ => Float::F32,
        }
    }

    pub(crate) fn elem(self) -> Elem {
        match self {
            Float::F32 => Elem::F32,
            Float::Bf16 => Elem::BF16,
        }
    }
}

/// Whether an element-wise op's result is rounded on its way out ([`RoundedOps`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// Left as the op makes it.
    None,
    /// An F32 result rounded once to BF16.
    Bf16,
}

impl Rounding {
    /// The result's element type, where it is not the op's own.
    pub(crate) fn elem(self) -> Option<Elem> {
        match self {
            Rounding::None => None,
            Rounding::Bf16 => Some(Elem::BF16),
        }
    }
}

/// The way of a conversion between F32 and a two-byte form of it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HalfCast {
    /// F32 to two bytes.
    Narrow,
    /// Two bytes back to F32.
    Widen,
}

/// How the row numbers of a row write lie in their buffer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IndexShape {
    /// `[1, n]`.
    Row,
    /// `[n, 1]`.
    Column,
}

impl IndexShape {
    /// The flag that the session's row writes take.
    pub(crate) fn is_column(self) -> bool {
        self == IndexShape::Column
    }

    /// The dims of `n` numbers.
    pub(crate) fn dims(self, n: usize) -> [usize; 2] {
        match self {
            IndexShape::Row => [1, n],
            IndexShape::Column => [n, 1],
        }
    }
}
