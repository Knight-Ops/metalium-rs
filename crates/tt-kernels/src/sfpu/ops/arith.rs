//! Arithmetic with a scalar and with a third operand, and the activations and gradients made of a product or two.

use crate::code::Code;

use super::super::kernel::{A_ROW, B_ROW, C_ROW, OUT_ROW};
use super::super::{Cond, Format, LReg, Program, Scope};
use super::binary::divide;
use super::hyperbolic::{logistic, sigmoid_program};
use super::FIRST_NAN;

/// `op` from `L0`, a datum, and `L3`, the scalar, to `L2`.
pub(super) fn with_scalar(s: f32, scope: Scope, op: impl Fn(&mut Program)) -> Code {
    let mut p = Program::over(scope);
    p.loadi(LReg::L3, s);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        op(p);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

/// `op` from `L0` and `L1`, `a` and `b`, to `L2`, then `ADD`'s sum with `c` as its left operand: as the separate ops
/// compute `c + (a op b)`.
pub(super) fn then_add_to_c(scope: Scope, op: impl Fn(&mut Program)) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        op(p);
        p.load(LReg::L0, Format::Fp32, C_ROW + o);
        p.add(LReg::L0, LReg::L2, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

pub(super) fn recip(scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.loadi_bits(LReg::L6, f32::MAX.to_bits());
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.recip(LReg::L0, LReg::L2, LReg::L3, LReg::L4, LReg::L6);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

pub(super) fn div_scalar(s: f32, scope: Scope) -> Code {
    const TWO_100: u32 = 0x7180_0000;
    const TWO_MINUS_64: u32 = 0x1f80_0000;
    let mut p = Program::over(scope);
    p.loadi_bits(LReg::L6, f32::MAX.to_bits());
    p.loadi_bits(LReg::L7, 0x7f80_0000);
    // A divisor above `2^100`: both sides times `2^-64`, as
    // `scale_large_divisor` does, the scalar's here.
    let large = s.abs() > f32::from_bits(TWO_100);
    let divisor = if large {
        s * f32::from_bits(TWO_MINUS_64)
    } else {
        s
    };
    p.loadi(LReg::L1, divisor);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        if large {
            p.loadi_bits(LReg::L3, TWO_MINUS_64);
            p.mul(LReg::L0, LReg::L3, LReg::L0);
        }
        p.recip(LReg::L1, LReg::L2, LReg::L3, LReg::L4, LReg::L6);
        divide(
            p,
            [LReg::L0, LReg::L1],
            LReg::L2,
            LReg::L5,
            [LReg::L3, LReg::L4],
            LReg::L7,
        );
        p.store(LReg::L5, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

/// `max(x, 0)` as the mover has it: `x` where it is positive and not
/// NaN (`+0 < x <= +inf` in the total order), `+0` everywhere else --
/// and, for `relu_backward`, the gradient at `g_row` on the same lanes.
pub(super) fn relu(g_row: Option<u32>, scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.loadi_bits(LReg::L5, FIRST_NAN);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        let kept = match g_row {
            None => LReg::L0,
            Some(g) => {
                p.load(LReg::L1, Format::Fp32, g + o);
                LReg::L1
            }
        };
        p.mov(LReg::ZERO, LReg::L2);
        p.if_(Cond::Less(LReg::ZERO, LReg::L0), |p| {
            p.if_(Cond::Less(LReg::L0, LReg::L5), |p| p.mov(kept, LReg::L2));
        });
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

/// `SIGMOID`'s program, then `MUL`'s `x * s` (`SFPMAD(x, s, -0)`, the
/// operands in `MUL`'s order), and for `SILU_MUL` `MUL`'s `t * y`, `y` at `y_row`. The first product makes
/// a NaN of a NaN `x` whatever the sigmoid, which leaves its own out (`logistic`). The
/// sigmoid and the product stay in registers where the separate ops
/// store and reload them as FP32: neither is ever a denormal (every
/// `SFPMAD` result is flushed, and sigmoid's other results are 0.5 or a
/// NaN), so the store would change no bit.
pub(super) fn silu(y_row: Option<u32>, scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        logistic(p, LReg::L1);
        p.mul(LReg::L0, LReg::L7, LReg::L2);
        if let Some(y) = y_row {
            p.load(LReg::L1, Format::Fp32, y + o);
            p.mul(LReg::L2, LReg::L1, LReg::L2);
        }
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

/// Flex's `g * s * (1 - s)`, left to right: three roundings, as here.
pub(super) fn sigmoid_backward(scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        p.sub(LReg::ONE, LReg::L0, LReg::L2);
        p.mul(LReg::L1, LReg::L0, LReg::L3);
        p.mul(LReg::L3, LReg::L2, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

/// Flex's `g * sigmoid(-x)`: the sigmoid of the negated input (exact),
/// then one product.
pub(super) fn log_sigmoid_backward(scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L1, Format::Fp32, A_ROW + o);
        p.neg(LReg::L1, LReg::L0);
        sigmoid_program(p);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        p.mul(LReg::L1, LReg::L7, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}
