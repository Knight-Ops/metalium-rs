//! What an operation of the stream is to a step of a chain: its operands, its scalar and its result.

use burn_backend::DType;
use burn_ir::{
    BaseOperationIr, FloatOperationIr, NumericOperationIr, OperationIr, ReduceDimOpIr, ScalarIr,
    TensorIr,
};

use super::patterns::{Arg, Expect, Step};

/// An operation as a step takes it.
pub(super) struct Taken<'a> {
    /// What it reads, in the order it is read, and which operand of the chain each must be.
    pub(super) reads: [Option<(Arg, &'a TensorIr)>; 2],
    pub(super) scalar: Option<(&'a ScalarIr, Expect)>,
    pub(super) out: &'a TensorIr,
}

impl<'a> Taken<'a> {
    /// An operation on the chain alone.
    fn unary(input: &'a TensorIr, out: &'a TensorIr) -> Self {
        Self {
            reads: [Some((Arg::Chain, input)), None],
            scalar: None,
            out,
        }
    }

    fn binary(first: (Arg, &'a TensorIr), second: (Arg, &'a TensorIr), out: &'a TensorIr) -> Self {
        Self {
            reads: [Some(first), Some(second)],
            scalar: None,
            out,
        }
    }

    fn with(mut self, scalar: &'a ScalarIr, expect: Expect) -> Self {
        self.scalar = Some((scalar, expect));
        self
    }

    /// A reduction of the chain over its last dimension.
    fn over_last(op: &'a ReduceDimOpIr) -> Option<Self> {
        match op.axis + 1 == op.input.shape.rank() {
            true => Some(Self::unary(&op.input, &op.out)),
            false => None,
        }
    }
}

impl Step {
    /// `operation` as this step, `None` where it is another. `first`: the dtype of the chain's input 0,
    /// once it is read.
    pub(super) fn takes(self, operation: &OperationIr, first: Option<DType>) -> Option<Taken<'_>> {
        match operation {
            OperationIr::BaseFloat(op) => self.takes_base(op, first),
            OperationIr::NumericFloat(_, op) => self.takes_numeric(op),
            OperationIr::Float(_, op) => self.takes_float(op),
            _ => None,
        }
    }

    fn takes_base(self, operation: &BaseOperationIr, first: Option<DType>) -> Option<Taken<'_>> {
        match (self, operation) {
            (Step::CastF32, BaseOperationIr::Cast(op))
                if op.input.dtype.is_float() && op.out.dtype == DType::F32 =>
            {
                Some(Taken::unary(&op.input, &op.out))
            }
            (Step::CastBack, BaseOperationIr::Cast(op)) if first == Some(op.out.dtype) => {
                Some(Taken::unary(&op.input, &op.out))
            }
            (Step::MaskFill(tensor, mask, expect), BaseOperationIr::MaskFill(op)) => {
                let filled = Taken::binary((tensor, &op.tensor), (mask, &op.mask), &op.out);
                Some(filled.with(&op.value, expect))
            }
            (Step::Gather(tensor, indices), BaseOperationIr::Gather(op))
                if op.dim + 1 == op.tensor.shape.rank() =>
            {
                Some(Taken::binary(
                    (tensor, &op.tensor),
                    (indices, &op.indices),
                    &op.out,
                ))
            }
            _ => None,
        }
    }

    fn takes_numeric(self, operation: &NumericOperationIr) -> Option<Taken<'_>> {
        use NumericOperationIr as Op;
        match (self, operation) {
            (Step::MulScalar(expect), Op::MulScalar(op))
            | (Step::AddScalar(expect), Op::AddScalar(op))
            | (Step::GreaterElem(expect), Op::GreaterElem(op)) => {
                Some(Taken::unary(&op.lhs, &op.out).with(&op.rhs, expect))
            }
            (Step::SumLast, Op::SumDim(op))
            | (Step::MaxLast, Op::MaxDim(op))
            | (Step::MeanLast, Op::MeanDim(op)) => Taken::over_last(op),
            (Step::SumRows, Op::SumDim(op)) if op.input.shape.rank() == 2 && op.axis == 0 => {
                Some(Taken::unary(&op.input, &op.out))
            }
            (Step::Mul(a, b), Op::Mul(op))
            | (Step::Add(a, b), Op::Add(op))
            | (Step::Sub(a, b), Op::Sub(op))
            | (Step::Div(a, b), Op::Div(op)) => {
                Some(Taken::binary((a, &op.lhs), (b, &op.rhs), &op.out))
            }
            _ => None,
        }
    }

    fn takes_float(self, operation: &FloatOperationIr) -> Option<Taken<'_>> {
        use FloatOperationIr as Op;
        match (self, operation) {
            (Step::Recip, Op::Recip(op))
            | (Step::Exp, Op::Exp(op))
            | (Step::Log, Op::Log(op))
            | (Step::Sqrt, Op::Sqrt(op)) => Some(Taken::unary(&op.input, &op.out)),
            _ => None,
        }
    }
}
