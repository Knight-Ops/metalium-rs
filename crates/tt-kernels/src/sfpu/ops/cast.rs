//! Rounding to integers and to powers of two, and the conversions between element types.

use tt_isa::numerics::stochastic::{Precision, Rounding};

use crate::code::Code;

use super::super::kernel::{A_ROW, OUT_ROW};
use super::super::round::{self, RoundOp};
use super::super::{Cond, Format, LReg, Program, Scope};
use super::power::i32_to_float;

/// `lanes` from `L0` to `L2` over the operand's raw words.
fn raw(scope: Scope, lanes: impl Fn(&mut Program)) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, A_ROW + o);
        lanes(p);
        p.store(LReg::L2, Format::Int32, OUT_ROW + o);
    });
    p.finish_code()
}

pub(super) fn round(op: RoundOp, scope: Scope) -> Code {
    raw(scope, |p| round::body(p, op))
}

pub(super) fn f32_to_i32(scope: Scope) -> Code {
    raw(scope, round::to_i32)
}

pub(super) fn hardware_round(precision: Precision, rounding: Rounding, scope: Scope) -> Code {
    raw(scope, |p| {
        p.hardware_round(LReg::L0, LReg::L2, precision, rounding);
    })
}

/// The exponent field alone.
pub(super) fn pow2_floor(scope: Scope) -> Code {
    raw(scope, |p| {
        p.loadi_bits(LReg::L3, 0x7f80_0000);
        p.and(LReg::L0, LReg::L3, LReg::L2);
    })
}

/// One over [`pow2_floor`].
pub(super) fn pow2_floor_inv(scope: Scope) -> Code {
    raw(scope, |p| {
        p.loadi_bits(LReg::L3, 0x7f80_0000);
        p.and(LReg::L0, LReg::L3, LReg::L1);
        p.loadi_bits(LReg::L4, 0x7f00_0000);
        p.mov(LReg::L1, LReg::L2);
        // `254 - e`, in the exponent field.
        p.isub_from(LReg::L4, LReg::L2);
        // `e >= 254` would make the field 0 or negative: 2^-126 instead.
        p.if_(Cond::LessEq(LReg::L4, LReg::L1), |p| {
            p.loadi_bits(LReg::L2, 0x0080_0000);
        });
    })
}

/// An `I32`, or a `Bool`'s `0`/`1`, as `F32`.
pub(super) fn i32_to_f32(scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L1, Format::Int32, A_ROW + o);
        i32_to_float(p, LReg::L1, LReg::L2, LReg::L3);
        p.store(LReg::L1, Format::Int32, OUT_ROW + o);
    });
    p.finish_code()
}

/// A `Bool`'s words are its `I32`'s.
pub(super) fn bool_to_i32(scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, A_ROW + o);
        p.store(LReg::L0, Format::Int32, OUT_ROW + o);
    });
    p.finish_code()
}

/// A whole `F32` in `0..2^23` as `I32`: `2^23` added leaves it in the low mantissa bits.
pub(super) fn index_to_i32(scope: Scope) -> Code {
    const TWO_23: u32 = 0x4b00_0000;
    let mut p = Program::over(scope);
    p.loadi(LReg::L3, f32::from_bits(TWO_23));
    p.loadi_bits(LReg::L4, TWO_23);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.add(LReg::L0, LReg::L3, LReg::L2);
        p.isub_from(LReg::L2, LReg::L4);
        p.store(LReg::L4, Format::Int32, OUT_ROW + o);
        p.loadi_bits(LReg::L4, TWO_23);
    });
    p.finish_code()
}
