//! What a product is asked for: its operands, how its arithmetic runs, and what its result is made of.

use super::eltwise::bf16_result;
use super::error::{Result, TensorError};
use super::{DramTensor, Elem};
use crate::matmul::{Arithmetic, Out};

/// How a product packs a result of `elem`, F32 or BF16; `what` is refused another.
pub(crate) fn product_out(elem: Elem, what: &str) -> Result<Out> {
    match elem {
        Elem::F32 => Ok(Out::Fp32),
        Elem::BF16 => Ok(bf16_result()),
        got => Err(TensorError::Elem {
            op: what.into(),
            got,
            wants: Elem::F32,
        }),
    }
}

/// [`product_out`] of a product whose result may be BFP8 too.
pub(crate) fn dense_product_out(elem: Elem, what: &str) -> Result<Out> {
    match elem {
        Elem::BFP8 => Ok(Out::Bfp8),
        elem => product_out(elem, what),
    }
}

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
