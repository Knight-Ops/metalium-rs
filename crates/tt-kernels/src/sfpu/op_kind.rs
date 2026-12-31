//! The element-wise operations as a closed set.
//!
//! [`SfpuOp`] is what an op computes, from burn-tt's calls down to the program: what is said of the operations is a
//! `match` that does not compile until a new one is answered for. Its constants, in [`crate::kind`], `ops::kind_sfpu`
//! and `approx::kind`, say what each computes. Each has a number too, which messages print and a fuser's saved state
//! holds; a number that names none is refused where it is read back ([`UnknownOp`]).

use tt_isa::numerics::stochastic::{Precision, Rounding};

use super::chain;
use super::chain::ChainId;
use super::round::RoundOp;

/// A comparison of two values: IEEE's of `F32`, or a signed integer's.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Comparison {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

/// An operation on two `I32`s, wrapping.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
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

/// The fast approximate programs ([`super::approx`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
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
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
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
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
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

/// An element-wise operation. Its constant ([`crate::kind`], `ops::kind_sfpu`, `approx::kind`) says what it computes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SfpuOp {
    Binary(BinaryOp),
    Exact(ExactOp),
    /// [`BinaryOp::Add`] with a row ([`crate::kind::ADD_ROW`]).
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
    /// `F32`'s remainder ([`super::ops::kind_sfpu::REM`]).
    Rem,
    RemScalar,
    Round(RoundOp),
    /// The hardware's own rounding, its bugs preserved: `SFPSTOCHRND` ([`tt_isa::numerics::stochastic::round`]).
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

/// By its number, as messages name it.
impl std::fmt::LowerHex for SfpuOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::LowerHex::fmt(&self.number(), f)
    }
}

/// The one table of operations and their numbers, read both ways: an operation missing here, or a number given twice,
/// does not compile.
macro_rules! numbers {
    ($($number:literal => { $($op:tt)+ })+) => {
        impl SfpuOp {
            /// Every operation but the chains, by number.
            pub const ALL: &'static [SfpuOp] = &[$($($op)+),+];

            /// Its number.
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
    1 => { SfpuOp::Binary(BinaryOp::Add) }
    2 => { SfpuOp::Binary(BinaryOp::Sub) }
    3 => { SfpuOp::Binary(BinaryOp::Mul) }
    4 => { SfpuOp::MulScalar }
    5 => { SfpuOp::Relu }
    6 => { SfpuOp::ReluBackward }
    7 => { SfpuOp::AddRow }
    11 => { SfpuOp::AddScalar }
    0x100 => { SfpuOp::Recip }
    0x101 => { SfpuOp::Binary(BinaryOp::Div) }
    0x102 => { SfpuOp::DivScalar }
    0x103 => { SfpuOp::Exp }
    0x104 => { SfpuOp::Log }
    0x105 => { SfpuOp::BoolNot }
    0x106 => { SfpuOp::Binary(BinaryOp::BoolAnd) }
    0x107 => { SfpuOp::Binary(BinaryOp::BoolOr) }
    0x108 => { SfpuOp::Binary(BinaryOp::BoolXor) }
    0x109 => { SfpuOp::Exact(ExactOp::Neg) }
    0x10a => { SfpuOp::Exact(ExactOp::Abs) }
    0x10b => { SfpuOp::Exact(ExactOp::Sign) }
    0x10c => { SfpuOp::Exact(ExactOp::Clamp) }
    0x10d => { SfpuOp::Exact(ExactOp::ClampMin) }
    0x10e => { SfpuOp::Exact(ExactOp::ClampMax) }
    0x10f => { SfpuOp::Exact(ExactOp::LeakyRelu) }
    0x110 => { SfpuOp::Exact(ExactOp::HardSigmoid) }
    0x111 => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Eq)) }
    0x112 => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Ne)) }
    0x113 => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Gt)) }
    0x114 => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Ge)) }
    0x115 => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Lt)) }
    0x116 => { SfpuOp::Binary(BinaryOp::Compare(Comparison::Le)) }
    0x117 => { SfpuOp::Exact(ExactOp::Compare(Comparison::Eq)) }
    0x118 => { SfpuOp::Exact(ExactOp::Compare(Comparison::Ne)) }
    0x119 => { SfpuOp::Exact(ExactOp::Compare(Comparison::Gt)) }
    0x11a => { SfpuOp::Exact(ExactOp::Compare(Comparison::Ge)) }
    0x11b => { SfpuOp::Exact(ExactOp::Compare(Comparison::Lt)) }
    0x11c => { SfpuOp::Exact(ExactOp::Compare(Comparison::Le)) }
    0x11d => { SfpuOp::Exact(ExactOp::IsNan) }
    0x11e => { SfpuOp::Exact(ExactOp::IsInf) }
    0x11f => { SfpuOp::Binary(BinaryOp::MaskFill) }
    0x120 => { SfpuOp::MaskWhere }
    0x121 => { SfpuOp::Binary(BinaryOp::Prelu) }
    0x122 => { SfpuOp::Fill }
    0x123 => { SfpuOp::Sqrt }
    0x124 => { SfpuOp::Rsqrt }
    0x125 => { SfpuOp::Log1p }
    0x126 => { SfpuOp::Pow }
    0x127 => { SfpuOp::PowScalar }
    0x128 => { SfpuOp::PowInt }
    0x129 => { SfpuOp::I32ToF32 }
    0x12a => { SfpuOp::Expm1 }
    0x12b => { SfpuOp::Sigmoid }
    0x12c => { SfpuOp::SigmoidBackward }
    0x12d => { SfpuOp::Tanh }
    0x12e => { SfpuOp::Erf }
    0x12f => { SfpuOp::Gelu }
    0x130 => { SfpuOp::GeluBackward }
    0x131 => { SfpuOp::Sinh }
    0x132 => { SfpuOp::Cosh }
    0x133 => { SfpuOp::Asinh }
    0x134 => { SfpuOp::Acosh }
    0x135 => { SfpuOp::Atanh }
    0x136 => { SfpuOp::LogSigmoid }
    0x137 => { SfpuOp::LogSigmoidBackward }
    0x138 => { SfpuOp::Sin }
    0x139 => { SfpuOp::Cos }
    0x13a => { SfpuOp::Tan }
    0x13b => { SfpuOp::Atan }
    0x13c => { SfpuOp::Atan2 }
    0x13d => { SfpuOp::Asin }
    0x13e => { SfpuOp::Acos }
    0x13f => { SfpuOp::BoolToF32 }
    0x140 => { SfpuOp::BoolToI32 }
    0x141 => { SfpuOp::Rem }
    0x142 => { SfpuOp::RemScalar }
    0x160 => { SfpuOp::IndexToI32 }
    0x161 => { SfpuOp::IntMaskWhere }
    0x162 => { SfpuOp::BoolMaskWhere }
    0x163 => { SfpuOp::Binary(BinaryOp::IntMaskFill) }
    0x164 => { SfpuOp::Binary(BinaryOp::BoolMaskFill) }
    0x165 => { SfpuOp::Exact(ExactOp::IntAbs) }
    0x170 => { SfpuOp::Binary(BinaryOp::Int(IntOp::Add)) }
    0x171 => { SfpuOp::Binary(BinaryOp::Int(IntOp::Sub)) }
    0x172 => { SfpuOp::Binary(BinaryOp::Int(IntOp::Mul)) }
    0x173 => { SfpuOp::Binary(BinaryOp::Int(IntOp::And)) }
    0x174 => { SfpuOp::Binary(BinaryOp::Int(IntOp::Or)) }
    0x175 => { SfpuOp::Binary(BinaryOp::Int(IntOp::Xor)) }
    0x176 => { SfpuOp::Binary(BinaryOp::Int(IntOp::Shl)) }
    0x177 => { SfpuOp::Binary(BinaryOp::Int(IntOp::Shr)) }
    0x178 => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Eq))) }
    0x179 => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Ne))) }
    0x17a => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Gt))) }
    0x17b => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Ge))) }
    0x17c => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Lt))) }
    0x17d => { SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Le))) }
    0x17e => { SfpuOp::IntNot }
    0x180 => { SfpuOp::IntScalar(IntOp::Add) }
    0x181 => { SfpuOp::IntScalar(IntOp::Sub) }
    0x182 => { SfpuOp::IntScalar(IntOp::Mul) }
    0x183 => { SfpuOp::IntScalar(IntOp::And) }
    0x184 => { SfpuOp::IntScalar(IntOp::Or) }
    0x185 => { SfpuOp::IntScalar(IntOp::Xor) }
    0x186 => { SfpuOp::IntScalar(IntOp::Shl) }
    0x187 => { SfpuOp::IntScalar(IntOp::Shr) }
    0x188 => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Eq)) }
    0x189 => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Ne)) }
    0x18a => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Gt)) }
    0x18b => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Ge)) }
    0x18c => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Lt)) }
    0x18d => { SfpuOp::IntScalar(IntOp::Compare(Comparison::Le)) }
    0x18e => { SfpuOp::Binary(BinaryOp::Int(IntOp::Div)) }
    0x18f => { SfpuOp::Binary(BinaryOp::Int(IntOp::Rem)) }
    0x190 => { SfpuOp::Round(RoundOp::Even) }
    0x191 => { SfpuOp::Round(RoundOp::Floor) }
    0x192 => { SfpuOp::Round(RoundOp::Ceil) }
    0x193 => { SfpuOp::Round(RoundOp::Trunc) }
    0x194 => { SfpuOp::F32ToI32 }
    0x195 => { SfpuOp::Pow2Floor }
    0x196 => { SfpuOp::Pow2FloorInv }
    0x1a0 => { SfpuOp::IntScalar(IntOp::Div) }
    0x1a1 => { SfpuOp::IntScalar(IntOp::Rem) }
    0x1b0 => { SfpuOp::HardwareRound(Precision::Bf16, Rounding::Nearest) }
    0x1b1 => { SfpuOp::HardwareRound(Precision::Bf16, Rounding::Stochastic) }
    0x1b2 => { SfpuOp::HardwareRound(Precision::Bf16, Rounding::TowardZero) }
    0x1b3 => { SfpuOp::HardwareRound(Precision::Tf32, Rounding::Nearest) }
    0x1b4 => { SfpuOp::HardwareRound(Precision::Tf32, Rounding::Stochastic) }
    0x1b5 => { SfpuOp::HardwareRound(Precision::Tf32, Rounding::TowardZero) }
    0x1d0 => { SfpuOp::Approx(ApproxOp::Exp) }
    0x1d1 => { SfpuOp::Approx(ApproxOp::Log) }
    0x1d2 => { SfpuOp::Approx(ApproxOp::Recip) }
    0x1d3 => { SfpuOp::Approx(ApproxOp::Sigmoid) }
    0x1d4 => { SfpuOp::Approx(ApproxOp::Tanh) }
    0x1d5 => { SfpuOp::Approx(ApproxOp::Gelu) }
    0x1d6 => { SfpuOp::Approx(ApproxOp::SiluMul) }
    0x1f0 => { SfpuOp::Binary(BinaryOp::AddRelu) }
    0x1f1 => { SfpuOp::Silu }
    0x1f2 => { SfpuOp::SiluMul }
    0x1f3 => { SfpuOp::Binary(BinaryOp::SubExp) }
    0x1f4 => { SfpuOp::MulAdd }
    0x1f5 => { SfpuOp::Binary(BinaryOp::ScaleMaskFill) }
    0x1f6 => { SfpuOp::AddAdd }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A number is its operation's for good: read back from its number, an
    /// operation is itself, and the numbers between are refused.
    #[test]
    fn an_operation_is_its_number_both_ways() {
        for &op in SfpuOp::ALL {
            assert_eq!(SfpuOp::try_from(op.number()), Ok(op));
        }
        let named = (0..0x1000).filter(|&n| SfpuOp::try_from(n).is_ok()).count();
        assert_eq!(named, SfpuOp::ALL.len());
        for n in [0, 8, 0x143, 0x197, 0x1b6, 0x1d7, u32::MAX] {
            assert_eq!(SfpuOp::try_from(n), Err(UnknownOp(n)));
        }
        let none_yet = chain::FIRST + chain::CAPACITY - 1;
        assert_eq!(SfpuOp::try_from(none_yet), Err(UnknownOp(none_yet)));
    }
}
