//! What is said of each operation apart from its program: one table, a row an operation.

use super::super::op_kind::{ApproxOp, BinaryOp, Comparison, ExactOp, IntOp, SfpuOp};
use super::{Accuracy, Sig, LONG_ROWS};
use crate::tensor::Elem::{self, Bool, F32, I32};

/// The tiles an operation's program may be built for ([`super::code_for_rows`]): one that computes each `Dst` row group
/// from the same group of its operands alone may leave the others out.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RowLimit {
    /// Whole tiles.
    None,
    /// Up to [`LONG_ROWS`] rows, or whole tiles: the lanewise operations whose whole-tile row loop is too long to
    /// replay (each row group's words pushed again, `crate::code::Loop`), so that built for fewer rows they push a
    /// subset of the same words: a decode step's `[1, W]` `tanh` 579 words a tile, not 4,615. Built for fewer rows, a
    /// row loop is unrolled, so only up to four row groups, where the longest (`GELU`, ~720 words a group) still fits
    /// a program slot (`long_kinds_limited_fit_a_slot_and_push_less`).
    Few,
    /// Any number of rows: the operations a decode step's `[1, W]` activations run.
    Any,
}

/// One operation's row. `row_limited_programs_keep_the_computed_rows` checks each row limit against the whole-tile
/// program, `links_leave_the_hold_rows_alone` each link, `operands_agrees_with_program` the operands.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Facts {
    pub sig: Sig,
    pub accuracy: Accuracy,
    /// Takes a broadcast second operand.
    pub broadcasts: bool,
    pub rows: RowLimit,
    /// May be a link of a chain ([`SfpuOp::links`]).
    pub links: bool,
}

impl Facts {
    /// Flex's bits, on whole tiles of one shape, never in a chain.
    const fn exact(inputs: &'static [Elem], out: Elem) -> Facts {
        Facts {
            sig: Sig { inputs, out },
            accuracy: Accuracy::Exact,
            broadcasts: false,
            rows: RowLimit::None,
            links: false,
        }
    }

    /// [`Facts::exact`] of `F32`s, but within a bound.
    const fn approximate(inputs: &'static [Elem]) -> Facts {
        Facts {
            accuracy: Accuracy::Approximate,
            ..Facts::exact(inputs, F32)
        }
    }

    const fn rows(self, rows: RowLimit) -> Facts {
        Facts { rows, ..self }
    }

    const fn links(self) -> Facts {
        Facts {
            links: true,
            ..self
        }
    }
}

impl SfpuOp {
    pub(crate) fn facts(self) -> Facts {
        use RowLimit::{Any, Few};
        use SfpuOp as Op;
        const ONE: &[Elem] = &[F32];
        const TWO: &[Elem] = &[F32, F32];
        const THREE: &[Elem] = &[F32, F32, F32];
        match self {
            Op::Chain(id) => id.facts(),
            Op::Binary(op) => Facts {
                broadcasts: true,
                ..binary(op)
            },
            Op::Exact(op) => match op {
                ExactOp::IntAbs => Facts::exact(&[I32], I32),
                ExactOp::Neg
                | ExactOp::Abs
                | ExactOp::Sign
                | ExactOp::Clamp
                | ExactOp::ClampMin
                | ExactOp::ClampMax
                | ExactOp::LeakyRelu
                | ExactOp::HardSigmoid => Facts::exact(ONE, F32),
                ExactOp::Compare(_) | ExactOp::IsNan | ExactOp::IsInf => Facts::exact(ONE, Bool),
            },
            Op::Approx(op) => match op {
                ApproxOp::Exp
                | ApproxOp::Log
                | ApproxOp::Recip
                | ApproxOp::Sigmoid
                | ApproxOp::Tanh
                | ApproxOp::Gelu => Facts::approximate(ONE),
                ApproxOp::SiluMul => Facts::approximate(TWO).rows(Any),
            },

            Op::MulScalar | Op::AddScalar => Facts::exact(ONE, F32).rows(Any).links(),
            Op::MulAdd => Facts::exact(THREE, F32).rows(Any).links(),
            Op::AddAdd => Facts::exact(THREE, F32).rows(Any),
            Op::Relu
            | Op::Fill
            | Op::RemScalar
            | Op::Round(_)
            | Op::HardwareRound(..)
            | Op::Pow2Floor
            | Op::Pow2FloorInv => Facts::exact(ONE, F32),
            Op::AddRow | Op::ReluBackward | Op::Rem | Op::SigmoidBackward => Facts::exact(TWO, F32),

            Op::MaskWhere => Facts::exact(&[F32, Bool, F32], F32),
            Op::IntMaskWhere => Facts::exact(&[I32, Bool, I32], I32),
            Op::BoolMaskWhere => Facts::exact(&[Bool, Bool, Bool], Bool),
            Op::BoolNot => Facts::exact(&[Bool], Bool),
            Op::IntNot => Facts::exact(&[I32], I32),
            Op::IntScalar(op) => Facts::exact(&[I32], int_result(op)),
            Op::F32ToI32 | Op::IndexToI32 => Facts::exact(ONE, I32),
            Op::I32ToF32 => Facts::exact(&[I32], F32),
            Op::BoolToF32 => Facts::exact(&[Bool], F32),
            Op::BoolToI32 => Facts::exact(&[Bool], I32),

            Op::DivScalar | Op::Recip | Op::Exp | Op::Log | Op::Sqrt | Op::Tanh => {
                Facts::approximate(ONE).rows(Few).links()
            }
            Op::Rsqrt
            | Op::Expm1
            | Op::Log1p
            | Op::Erf
            | Op::Gelu
            | Op::Sinh
            | Op::Cosh
            | Op::Atanh
            | Op::Sin
            | Op::Cos => Facts::approximate(ONE).rows(Few),
            Op::Sigmoid | Op::Silu => Facts::approximate(ONE).rows(Any).links(),
            Op::SiluMul => Facts::approximate(TWO).rows(Any).links(),
            Op::PowScalar
            | Op::LogSigmoid
            | Op::Asinh
            | Op::Acosh
            | Op::Tan
            | Op::Asin
            | Op::Acos
            | Op::Atan => Facts::approximate(ONE),
            Op::Pow | Op::LogSigmoidBackward | Op::GeluBackward | Op::Atan2 => {
                Facts::approximate(TWO)
            }
            Op::PowInt => Facts::approximate(&[F32, I32]),
        }
    }

    /// Whether its program is built for tiles of `rows` rows ([`super::code_for_rows`]): fewer than 32, and as many as
    /// it computes apart from the others ([`RowLimit`]).
    pub fn row_limited_at(self, rows: u32) -> bool {
        match self.facts().rows {
            RowLimit::None => false,
            RowLimit::Few => rows <= LONG_ROWS,
            RowLimit::Any => rows < 32,
        }
    }
}

fn binary(op: BinaryOp) -> Facts {
    use RowLimit::Any;
    const TWO: &[Elem] = &[F32, F32];
    match op {
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => Facts::exact(TWO, F32).rows(Any).links(),
        BinaryOp::Div | BinaryOp::SubExp => Facts::approximate(TWO).rows(Any),
        BinaryOp::AddRelu | BinaryOp::Prelu => Facts::exact(TWO, F32),
        BinaryOp::BoolAnd | BinaryOp::BoolOr | BinaryOp::BoolXor => {
            Facts::exact(&[Bool, Bool], Bool)
        }
        BinaryOp::Compare(_) => Facts::exact(TWO, Bool),
        BinaryOp::MaskFill => Facts::exact(&[F32, Bool], F32),
        BinaryOp::ScaleMaskFill => Facts::exact(&[F32, Bool], F32).rows(Any),
        BinaryOp::IntMaskFill => Facts::exact(&[I32, Bool], I32),
        BinaryOp::BoolMaskFill => Facts::exact(&[Bool, Bool], Bool),
        BinaryOp::Int(op) => Facts::exact(&[I32, I32], int_result(op)),
    }
}

fn int_result(op: IntOp) -> Elem {
    match op {
        IntOp::Compare(_) => Bool,
        IntOp::Add
        | IntOp::Sub
        | IntOp::Mul
        | IntOp::And
        | IntOp::Or
        | IntOp::Xor
        | IntOp::Shl
        | IntOp::Shr
        | IntOp::Div
        | IntOp::Rem => I32,
    }
}

impl Comparison {
    /// What it is for two `F32`s by IEEE, as Flex compares.
    pub fn holds(self, x: f32, y: f32) -> bool {
        match self {
            Comparison::Eq => x == y,
            Comparison::Ne => x != y,
            Comparison::Gt => x > y,
            Comparison::Ge => x >= y,
            Comparison::Lt => x < y,
            Comparison::Le => x <= y,
        }
    }
}
