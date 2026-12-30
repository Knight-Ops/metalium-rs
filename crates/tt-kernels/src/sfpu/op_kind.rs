//! The element-wise operations as a closed set.
//!
//! An operation is a number wherever it leaves this module: in `tensor::Eltwise`, in program keys, in saved traces and
//! in burn-tt ([`crate::kind`], [`kind_sfpu`], [`approx::kind`], and [`chain::FIRST`] on for interned chains).
//! [`SfpuOp`] is what such a number means, so that what is said of the operations is a `match` that does not compile
//! until a new one is answered for. A number that names none is refused where it is converted ([`UnknownOp`]).

use tt_isa::numerics::stochastic::{Precision, Rounding};

use super::chain::ChainId;
use super::ops::kind_sfpu;
use super::round::RoundOp;
use super::{approx, chain};
use crate::kind;

/// A comparison of two values: IEEE's of `F32`, or a signed integer's.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Comparison {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

/// An operation on two `I32`s, wrapping.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IntOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    /// Shifts by the low five bits of the count.
    Shl,
    Shr,
    Compare(Comparison),
    /// Truncated toward zero.
    Div,
    /// With the divisor's sign.
    Rem,
}

/// The fast approximate programs ([`approx`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ApproxOp {
    Exp,
    Log,
    Recip,
    Sigmoid,
    Tanh,
    Gelu,
    SiluMul,
}

/// An operation of two tensors whose second may be broadcast ([`super::ops::Broadcast`]): one row group's body
/// computes it from the same group of each. The other operations of two tensors take one shape alone.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    AddRelu,
    SubExp,
    BoolAnd,
    BoolOr,
    BoolXor,
    /// `F32` with `F32` to `Bool`.
    Compare(Comparison),
    MaskFill,
    IntMaskFill,
    BoolMaskFill,
    ScaleMaskFill,
    Prelu,
    Int(IntOp),
}

/// An operation of one tensor on raw bits, which so may run in place on a result before it is packed
/// ([`super::ops::exact_in_place`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExactOp {
    IntAbs,
    Neg,
    Abs,
    Sign,
    Clamp,
    ClampMin,
    ClampMax,
    LeakyRelu,
    HardSigmoid,
    /// `F32` with the first scalar, to `Bool`.
    Compare(Comparison),
    IsNan,
    IsInf,
}

/// An element-wise operation. Its number's constant ([`crate::kind`], [`kind_sfpu`]) says what it computes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SfpuOp {
    Binary(BinaryOp),
    Exact(ExactOp),
    /// [`BinaryOp::Add`] with a row ([`kind::ADD_ROW`]).
    AddRow,
    MulScalar,
    AddScalar,
    DivScalar,
    MulAdd,
    AddAdd,
    Relu,
    ReluBackward,
    Fill,
    MaskWhere,
    IntMaskWhere,
    BoolMaskWhere,
    BoolNot,
    IntNot,
    /// `I32` with the first scalar's raw bits.
    IntScalar(IntOp),
    /// `F32`'s remainder ([`kind_sfpu::REM`]).
    Rem,
    RemScalar,
    Round(RoundOp),
    /// The hardware's own rounding, its bugs preserved ([`kind_sfpu::HARDWARE_ROUND`]).
    HardwareRound(Precision, Rounding),
    Pow2Floor,
    Pow2FloorInv,
    F32ToI32,
    IndexToI32,
    I32ToF32,
    BoolToF32,
    BoolToI32,
    Recip,
    Sqrt,
    Rsqrt,
    Exp,
    Expm1,
    Log,
    Log1p,
    Pow,
    PowScalar,
    PowInt,
    Sigmoid,
    SigmoidBackward,
    LogSigmoid,
    LogSigmoidBackward,
    Silu,
    SiluMul,
    Tanh,
    Erf,
    Gelu,
    GeluBackward,
    Sinh,
    Cosh,
    Asinh,
    Acosh,
    Atanh,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    Approx(ApproxOp),
    /// Several operations in one program ([`chain`]).
    Chain(ChainId),
}

/// A number that names no element-wise operation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UnknownOp(pub u32);

impl std::fmt::Display for UnknownOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no element-wise op {:#x}", self.0)
    }
}

impl std::error::Error for UnknownOp {}

/// [`kind_sfpu::HARDWARE_ROUND`]'s six modes.
mod hardware_round {
    use super::kind_sfpu::HARDWARE_ROUND;
    pub const BF16_NEAREST: u32 = HARDWARE_ROUND;
    pub const BF16_STOCHASTIC: u32 = HARDWARE_ROUND + 1;
    pub const BF16_TOWARD_ZERO: u32 = HARDWARE_ROUND + 2;
    pub const TF32_NEAREST: u32 = HARDWARE_ROUND + 3;
    pub const TF32_STOCHASTIC: u32 = HARDWARE_ROUND + 4;
    pub const TF32_TOWARD_ZERO: u32 = HARDWARE_ROUND + 5;
}

/// The one table of operations and their numbers, read both ways: an operation missing here, or a number given twice,
/// does not compile.
macro_rules! numbers {
    ($($number:path => { $($op:tt)+ })+) => {
        impl SfpuOp {
            /// Every operation but the chains.
            pub const ALL: &'static [SfpuOp] = &[$($($op)+),+];

            /// The number it goes by outside.
            pub fn number(self) -> u32 {
                match self {
                    $($($op)+ => $number,)+
                    SfpuOp::Chain(id) => id.number(),
                }
            }
        }

        impl TryFrom<u32> for SfpuOp {
            type Error = UnknownOp;

            fn try_from(number: u32) -> Result<SfpuOp, UnknownOp> {
                Ok(match number {
                    $($number => $($op)+,)+
                    _ => SfpuOp::Chain(chain::interned(number).ok_or(UnknownOp(number))?),
                })
            }
        }
    };
}

numbers! {
    kind::ADD => { SfpuOp::Binary(BinaryOp::Add) }
    kind::SUB => { SfpuOp::Binary(BinaryOp::Sub) }
    kind::MUL => { SfpuOp::Binary(BinaryOp::Mul) }
    kind::MUL_SCALAR => { SfpuOp::MulScalar }
    kind::RELU => { SfpuOp::Relu }
    kind::RELU_BACKWARD => { SfpuOp::ReluBackward }
    kind::ADD_ROW => { SfpuOp::AddRow }
    kind::ADD_SCALAR => { SfpuOp::AddScalar }
    kind_sfpu::RECIP => { SfpuOp::Recip }
    kind_sfpu::DIV => { SfpuOp::Binary(BinaryOp::Div) }
    kind_sfpu::DIV_SCALAR => { SfpuOp::DivScalar }
    kind_sfpu::EXP => { SfpuOp::Exp }
    kind_sfpu::LOG => { SfpuOp::Log }
    kind_sfpu::BOOL_NOT => { SfpuOp::BoolNot }
    kind_sfpu::BOOL_AND => { SfpuOp::Binary(BinaryOp::BoolAnd) }
    kind_sfpu::BOOL_OR => { SfpuOp::Binary(BinaryOp::BoolOr) }
    kind_sfpu::BOOL_XOR => { SfpuOp::Binary(BinaryOp::BoolXor) }
    kind_sfpu::NEG => { SfpuOp::Exact(ExactOp::Neg) }
    kind_sfpu::ABS => { SfpuOp::Exact(ExactOp::Abs) }
    kind_sfpu::SIGN => { SfpuOp::Exact(ExactOp::Sign) }
    kind_sfpu::CLAMP => { SfpuOp::Exact(ExactOp::Clamp) }
    kind_sfpu::CLAMP_MIN => { SfpuOp::Exact(ExactOp::ClampMin) }
    kind_sfpu::CLAMP_MAX => { SfpuOp::Exact(ExactOp::ClampMax) }
    kind_sfpu::LEAKY_RELU => { SfpuOp::Exact(ExactOp::LeakyRelu) }
    kind_sfpu::HARD_SIGMOID => { SfpuOp::Exact(ExactOp::HardSigmoid) }
    kind_sfpu::EQ => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Eq)) }
    kind_sfpu::NE => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Ne)) }
    kind_sfpu::GT => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Gt)) }
    kind_sfpu::GE => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Ge)) }
    kind_sfpu::LT => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Lt)) }
    kind_sfpu::LE => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Le)) }
    kind_sfpu::EQ_S => { SfpuOp::Exact(ExactOp::Compare(Comparison::Eq)) }
    kind_sfpu::NE_S => { SfpuOp::Exact(ExactOp::Compare(Comparison::Ne)) }
    kind_sfpu::GT_S => { SfpuOp::Exact(ExactOp::Compare(Comparison::Gt)) }
    kind_sfpu::GE_S => { SfpuOp::Exact(ExactOp::Compare(Comparison::Ge)) }
    kind_sfpu::LT_S => { SfpuOp::Exact(ExactOp::Compare(Comparison::Lt)) }
    kind_sfpu::LE_S => { SfpuOp::Exact(ExactOp::Compare(Comparison::Le)) }
    kind_sfpu::IS_NAN => { SfpuOp::Exact(ExactOp::IsNan) }
    kind_sfpu::IS_INF => { SfpuOp::Exact(ExactOp::IsInf) }
    kind_sfpu::MASK_FILL => { SfpuOp::Binary(BinaryOp::MaskFill) }
    kind_sfpu::MASK_WHERE => { SfpuOp::MaskWhere }
    kind_sfpu::PRELU => { SfpuOp::Binary(BinaryOp::Prelu) }
    kind_sfpu::FILL => { SfpuOp::Fill }
    kind_sfpu::SQRT => { SfpuOp::Sqrt }
    kind_sfpu::RSQRT => { SfpuOp::Rsqrt }
    kind_sfpu::LOG1P => { SfpuOp::Log1p }
    kind_sfpu::POW => { SfpuOp::Pow }
    kind_sfpu::POW_S => { SfpuOp::PowScalar }
    kind_sfpu::POW_I => { SfpuOp::PowInt }
    kind_sfpu::I32_TO_F32 => { SfpuOp::I32ToF32 }
    kind_sfpu::EXPM1 => { SfpuOp::Expm1 }
    kind_sfpu::SIGMOID => { SfpuOp::Sigmoid }
    kind_sfpu::SIGMOID_BACKWARD => { SfpuOp::SigmoidBackward }
    kind_sfpu::TANH => { SfpuOp::Tanh }
    kind_sfpu::ERF => { SfpuOp::Erf }
    kind_sfpu::GELU => { SfpuOp::Gelu }
    kind_sfpu::GELU_BACKWARD => { SfpuOp::GeluBackward }
    kind_sfpu::SINH => { SfpuOp::Sinh }
    kind_sfpu::COSH => { SfpuOp::Cosh }
    kind_sfpu::ASINH => { SfpuOp::Asinh }
    kind_sfpu::ACOSH => { SfpuOp::Acosh }
    kind_sfpu::ATANH => { SfpuOp::Atanh }
    kind_sfpu::LOG_SIGMOID => { SfpuOp::LogSigmoid }
    kind_sfpu::LOG_SIGMOID_BACKWARD => { SfpuOp::LogSigmoidBackward }
    kind_sfpu::SIN => { SfpuOp::Sin }
    kind_sfpu::COS => { SfpuOp::Cos }
    kind_sfpu::TAN => { SfpuOp::Tan }
    kind_sfpu::ATAN => { SfpuOp::Atan }
    kind_sfpu::ATAN2 => { SfpuOp::Atan2 }
    kind_sfpu::ASIN => { SfpuOp::Asin }
    kind_sfpu::ACOS => { SfpuOp::Acos }
    kind_sfpu::BOOL_TO_F32 => { SfpuOp::BoolToF32 }
    kind_sfpu::BOOL_TO_I32 => { SfpuOp::BoolToI32 }
    kind_sfpu::REM => { SfpuOp::Rem }
    kind_sfpu::REM_S => { SfpuOp::RemScalar }
    kind_sfpu::INDEX_TO_I32 => { SfpuOp::IndexToI32 }
    kind_sfpu::INT_MASK_WHERE => { SfpuOp::IntMaskWhere }
    kind_sfpu::BOOL_MASK_WHERE => { SfpuOp::BoolMaskWhere }
    kind_sfpu::INT_MASK_FILL => { SfpuOp::Binary(BinaryOp::IntMaskFill) }
    kind_sfpu::BOOL_MASK_FILL => { SfpuOp::Binary(BinaryOp::BoolMaskFill) }
    kind_sfpu::INT_ABS => { SfpuOp::Exact(ExactOp::IntAbs) }
    kind_sfpu::INT_ADD => { SfpuOp::Binary(BinaryOp::Int(IntOp::Add)) }
    kind_sfpu::INT_SUB => { SfpuOp::Binary(BinaryOp::Int(IntOp::Sub)) }
    kind_sfpu::INT_MUL => { SfpuOp::Binary(BinaryOp::Int(IntOp::Mul)) }
    kind_sfpu::INT_AND => { SfpuOp::Binary(BinaryOp::Int(IntOp::And)) }
    kind_sfpu::INT_OR => { SfpuOp::Binary(BinaryOp::Int(IntOp::Or)) }
    kind_sfpu::INT_XOR => { SfpuOp::Binary(BinaryOp::Int(IntOp::Xor)) }
    kind_sfpu::INT_SHL => { SfpuOp::Binary(BinaryOp::Int(IntOp::Shl)) }
    kind_sfpu::INT_SHR => { SfpuOp::Binary(BinaryOp::Int(IntOp::Shr)) }
    kind_sfpu::INT_EQ => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Eq))) }
    kind_sfpu::INT_NE => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Ne))) }
    kind_sfpu::INT_GT => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Gt))) }
    kind_sfpu::INT_GE => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Ge))) }
    kind_sfpu::INT_LT => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Lt))) }
    kind_sfpu::INT_LE => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Le))) }
    kind_sfpu::INT_NOT => { SfpuOp::IntNot }
    kind_sfpu::INT_DIV => { SfpuOp::Binary(BinaryOp::Int(IntOp::Div)) }
    kind_sfpu::INT_REM => { SfpuOp::Binary(BinaryOp::Int(IntOp::Rem)) }
    kind_sfpu::INT_ADD_S => { SfpuOp::IntScalar(IntOp::Add) }
    kind_sfpu::INT_SUB_S => { SfpuOp::IntScalar(IntOp::Sub) }
    kind_sfpu::INT_MUL_S => { SfpuOp::IntScalar(IntOp::Mul) }
    kind_sfpu::INT_AND_S => { SfpuOp::IntScalar(IntOp::And) }
    kind_sfpu::INT_OR_S => { SfpuOp::IntScalar(IntOp::Or) }
    kind_sfpu::INT_XOR_S => { SfpuOp::IntScalar(IntOp::Xor) }
    kind_sfpu::INT_SHL_S => { SfpuOp::IntScalar(IntOp::Shl) }
    kind_sfpu::INT_SHR_S => { SfpuOp::IntScalar(IntOp::Shr) }
    kind_sfpu::INT_EQ_S => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Eq)) }
    kind_sfpu::INT_NE_S => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Ne)) }
    kind_sfpu::INT_GT_S => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Gt)) }
    kind_sfpu::INT_GE_S => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Ge)) }
    kind_sfpu::INT_LT_S => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Lt)) }
    kind_sfpu::INT_LE_S => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Le)) }
    kind_sfpu::INT_DIV_S => { SfpuOp::IntScalar(IntOp::Div) }
    kind_sfpu::INT_REM_S => { SfpuOp::IntScalar(IntOp::Rem) }
    kind_sfpu::ROUND => { SfpuOp::Round(RoundOp::Even) }
    kind_sfpu::FLOOR => { SfpuOp::Round(RoundOp::Floor) }
    kind_sfpu::CEIL => { SfpuOp::Round(RoundOp::Ceil) }
    kind_sfpu::TRUNC => { SfpuOp::Round(RoundOp::Trunc) }
    kind_sfpu::F32_TO_I32 => { SfpuOp::F32ToI32 }
    kind_sfpu::POW2_FLOOR => { SfpuOp::Pow2Floor }
    kind_sfpu::POW2_FLOOR_INV => { SfpuOp::Pow2FloorInv }
    hardware_round::BF16_NEAREST => { SfpuOp::HardwareRound(Precision::Bf16, Rounding::Nearest) }
    hardware_round::BF16_STOCHASTIC => { SfpuOp::HardwareRound(Precision::Bf16, Rounding::Stochastic) }
    hardware_round::BF16_TOWARD_ZERO => { SfpuOp::HardwareRound(Precision::Bf16, Rounding::TowardZero) }
    hardware_round::TF32_NEAREST => { SfpuOp::HardwareRound(Precision::Tf32, Rounding::Nearest) }
    hardware_round::TF32_STOCHASTIC => { SfpuOp::HardwareRound(Precision::Tf32, Rounding::Stochastic) }
    hardware_round::TF32_TOWARD_ZERO => { SfpuOp::HardwareRound(Precision::Tf32, Rounding::TowardZero) }
    approx::kind::EXP => { SfpuOp::Approx(ApproxOp::Exp) }
    approx::kind::LOG => { SfpuOp::Approx(ApproxOp::Log) }
    approx::kind::RECIP => { SfpuOp::Approx(ApproxOp::Recip) }
    approx::kind::SIGMOID => { SfpuOp::Approx(ApproxOp::Sigmoid) }
    approx::kind::TANH => { SfpuOp::Approx(ApproxOp::Tanh) }
    approx::kind::GELU => { SfpuOp::Approx(ApproxOp::Gelu) }
    approx::kind::SILU_MUL => { SfpuOp::Approx(ApproxOp::SiluMul) }
    kind_sfpu::ADD_RELU => { SfpuOp::Binary(BinaryOp::AddRelu) }
    kind_sfpu::SILU => { SfpuOp::Silu }
    kind_sfpu::SILU_MUL => { SfpuOp::SiluMul }
    kind_sfpu::SUB_EXP => { SfpuOp::Binary(BinaryOp::SubExp) }
    kind_sfpu::MUL_ADD => { SfpuOp::MulAdd }
    kind_sfpu::SCALE_MASK_FILL => { SfpuOp::Binary(BinaryOp::ScaleMaskFill) }
    kind_sfpu::ADD_ADD => { SfpuOp::AddAdd }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers reach saved traces and other crates, so each is the operation's for good: read back from its number, an
    /// operation is itself, and the numbers between are refused.
    #[test]
    fn an_operation_is_its_number_both_ways() {
        for &op in SfpuOp::ALL {
            assert_eq!(SfpuOp::try_from(op.number()), Ok(op));
        }
        let named = (0..0x1000).filter(|&n| SfpuOp::try_from(n).is_ok()).count();
        assert_eq!(named, SfpuOp::ALL.len());
        for n in [0, 8, 0x143, 0x197, 0x1b6, 0x1d7, chain::SUM_ROWS, u32::MAX] {
            assert_eq!(SfpuOp::try_from(n), Err(UnknownOp(n)));
        }
        let none_yet = chain::FIRST + chain::CAPACITY - 1;
        assert_eq!(SfpuOp::try_from(none_yet), Err(UnknownOp(none_yet)));
    }
}
