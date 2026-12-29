//! What a product is asked for: its operands, and how its arithmetic runs.

use super::DramTensor;
use crate::matmul::{Fidelity, SrcRoute};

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

/// How a product's arithmetic runs on the Matrix Unit: the way its operands reach `Src`, and the
/// fidelity phases each pair of tiles takes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Arithmetic {
    pub route: SrcRoute,
    pub fidelity: Fidelity,
}

impl Arithmetic {
    /// All four phases asked for become the ones that take in every mantissa bit of the route's
    /// formats ([`SrcRoute::full_precision`], `Session::set_derived_fidelity`).
    pub(crate) fn derived(self) -> Self {
        match self.fidelity {
            Fidelity::HiFi4 => Arithmetic {
                fidelity: self.route.full_precision(),
                ..self
            },
            _ => self,
        }
    }
}

impl From<(SrcRoute, Fidelity)> for Arithmetic {
    fn from((route, fidelity): (SrcRoute, Fidelity)) -> Self {
        Arithmetic { route, fidelity }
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
