//! A number that ops read from GDDR instead of having it in their programs.

use super::padding::{OpPadding, Pad, PadNeed};
use super::DramTensor;

/// One F32 number in GDDR, as the operand of an element-wise op whose number changes from step to step, so that
/// neither the op's programs nor a trace of it hold the number (`Session::eltwise_with_number`).
///
/// It is [`Number::COPIES`] tiles with the number in every datum. Made and written by a session alone
/// (`Session::number`, `Session::write_number`), always whole: an op relies on the tiles being alike.
#[derive(Clone, Debug)]
pub struct Number(DramTensor);

impl Number {
    /// A tile on each of the card's channels: every unit of an op reads one as it starts, and one tile would
    /// have them all wait on one channel.
    pub(crate) const COPIES: usize = 8;

    /// The rows and columns of its tensor.
    pub(crate) const DIMS: [usize; 2] = [32, 32 * Self::COPIES];

    /// What its tensor holds for `v`.
    pub(crate) fn datums(v: f32) -> Vec<u32> {
        vec![v.to_bits(); Self::DIMS[0] * Self::DIMS[1]]
    }

    /// `tensor`, of [`Number::DIMS`] and filled with [`Number::datums`].
    pub(crate) fn of_filled(tensor: DramTensor) -> Self {
        debug_assert_eq!([tensor.rows, tensor.cols], Self::DIMS);
        Number(tensor)
    }

    pub(crate) fn tensor(&self) -> &DramTensor {
        &self.0
    }
}

/// Several numbers in one tensor, for the ops of one step: all are written in one transfer
/// (`Session::write_numbers`), and an op reads one of them as a [`Number`] ([`Numbers::at`]).
#[derive(Clone, Debug)]
pub struct Numbers(DramTensor);

impl Numbers {
    /// The rows and columns of the tensor of `n` numbers.
    pub fn dims(n: usize) -> [usize; 2] {
        [Number::DIMS[0] * n, Number::DIMS[1]]
    }

    /// What its tensor holds for `values`.
    pub(crate) fn datums(values: &[f32]) -> Vec<u32> {
        let each = Number::DIMS[0] * Number::DIMS[1];
        let one = |v: &f32| std::iter::repeat_n(v.to_bits(), each);
        values.iter().flat_map(one).collect()
    }

    /// `tensor`, of [`Numbers::dims`] and filled with [`Numbers::datums`].
    pub(crate) fn of_filled(tensor: DramTensor) -> Self {
        debug_assert_eq!(
            [tensor.rows % Number::DIMS[0], tensor.cols],
            [0, Number::DIMS[1]]
        );
        Numbers(tensor)
    }

    /// How many there are.
    pub fn count(&self) -> usize {
        self.0.rows / Number::DIMS[0]
    }

    /// Number `i`, which names these numbers' GDDR and does not hold it: they outlive every op and trace that
    /// reads it. An error where there is none.
    pub fn at(&self, i: usize) -> super::Result<Number> {
        let row = self.0.rows_view(i * Number::DIMS[0], Number::DIMS[0])?;
        Ok(Number::of_filled(row))
    }

    pub(crate) fn tensor(&self) -> &DramTensor {
        &self.0
    }
}

/// The padding rules of an op that reads a [`Number`]. The number is not known where the op is built, and a
/// replay may bring another: `0 * n` is no zero for an infinite one, nor `0 + n` for most.
pub struct NumberPadding;

impl OpPadding for NumberPadding {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, _: &[&DramTensor]) -> Pad {
        Pad::Undefined
    }
}
