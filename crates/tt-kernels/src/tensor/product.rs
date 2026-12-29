//! What a product is asked for: its operands, and how its arithmetic runs.

use super::DramTensor;
use crate::matmul::Arithmetic;

/// `op(T)`: a product's operand, a tensor read as it lies or transposed.
#[derive(Copy, Clone, Debug)]
pub struct Operand<'a> {
    pub tensor: &'a DramTensor,
    pub transposed: bool,
}

impl<'a> Operand<'a> {
    pub fn new(tensor: &'a DramTensor, transposed: bool) -> Self {
        Operand { tensor, transposed }
    }

    pub fn transposed(tensor: &'a DramTensor) -> Self {
        Operand::new(tensor, true)
    }

    /// `op(T)`'s rows and columns.
    pub fn dims(self) -> [usize; 2] {
        match self.transposed {
            true => [self.tensor.cols, self.tensor.rows],
            false => [self.tensor.rows, self.tensor.cols],
        }
    }
}

/// The tensor as it lies.
impl<'a> From<&'a DramTensor> for Operand<'a> {
    fn from(tensor: &'a DramTensor) -> Self {
        Operand::new(tensor, false)
    }
}

/// `op(A) @ op(B)`, and how it is computed.
#[derive(Copy, Clone, Debug)]
pub struct Product<'a> {
    pub a: Operand<'a>,
    pub b: Operand<'a>,
    pub how: Arithmetic,
}

impl<'a> Product<'a> {
    pub fn new(
        a: impl Into<Operand<'a>>,
        b: impl Into<Operand<'a>>,
        how: impl Into<Arithmetic>,
    ) -> Self {
        Product {
            a: a.into(),
            b: b.into(),
            how: how.into(),
        }
    }

    /// `[m, k, n]`, `k` as `op(A)` has it.
    pub(crate) fn mkn(self) -> [usize; 3] {
        let ([m, k], [_, n]) = (self.a.dims(), self.b.dims());
        [m, k, n]
    }

    /// Which operands are read transposed.
    pub(crate) fn transposed(self) -> [bool; 2] {
        [self.a.transposed, self.b.transposed]
    }
}
