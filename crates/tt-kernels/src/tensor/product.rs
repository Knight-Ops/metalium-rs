//! What a product is asked for: its operands, how its arithmetic runs, and what its result is made of.

use super::eltwise::{bf16_result, bf16_result_by_packer};
use super::error::{Result, TensorError};
use super::{DramTensor, Elem};
use crate::matmul::{Arithmetic, Out};

/// How a product's BF16 result is rounded from its F32 sums, each to the nearest BF16 value: the two
/// differ where a sum lies halfway between two.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Bf16Rounding {
    /// To the even one, by the SFPU in `Dst`: bit for bit `Session::bf16_from_f32` of the F32 product.
    #[default]
    TiesEven,
    /// To the one of larger magnitude, by the packer as it reads `Dst`, which takes no instruction.
    TiesAway,
}

/// In which order a product may add along `K`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SumOrder {
    /// `K` ascending, every schedule to the same bits.
    #[default]
    Ascending,
    /// As the schedule likes, the same way each time: a schedule may round partial sums and add those
    /// ([`crate::compiled::Rotated`]). Leave to, not an order to: a session may still add in order.
    Any,
}

/// What a product's result is: its element, how one narrower than its sums is rounded, and how those are added.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResultAs {
    pub elem: Elem,
    /// A BF16 result's.
    pub rounding: Bf16Rounding,
    pub sums: SumOrder,
}

/// Ties to even where it is BF16, its sums added in order.
impl From<Elem> for ResultAs {
    fn from(elem: Elem) -> Self {
        ResultAs {
            elem,
            rounding: Bf16Rounding::default(),
            sums: SumOrder::default(),
        }
    }
}

/// How a product packs a result `of` F32 or BF16; `what` is refused another.
pub(crate) fn product_out(of: ResultAs, what: &str) -> Result<Out> {
    match of.elem {
        Elem::F32 => Ok(Out::Fp32),
        Elem::BF16 => Ok(match of.rounding {
            Bf16Rounding::TiesEven => bf16_result(),
            Bf16Rounding::TiesAway => bf16_result_by_packer(),
        }),
        got => Err(TensorError::Elem {
            op: what.into(),
            got,
            wants: Elem::F32,
        }),
    }
}

/// [`product_out`] of a product whose result may be BFP8 too.
pub(crate) fn dense_product_out(of: ResultAs, what: &str) -> Result<Out> {
    match of.elem {
        Elem::BFP8 => Ok(Out::Bfp8),
        _ => product_out(of, what),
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
