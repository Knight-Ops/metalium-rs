//! The operations that give the host's bits exactly on raw words: comparisons, fills, clamps, selects and the logic of
//! a `Bool`.

use tt_isa::isa::Instruction;

use crate::code::Code;

use super::super::kernel::{A_ROW, B_ROW, C_ROW, OUT_ROW};
use super::super::op_kind::{Comparison, ExactOp, SfpuOp};
use super::super::{Cond, ConfigLReg, Format, LReg, Program, Scope};

/// Every bit of a word but its sign.
const MAGNITUDE: u32 = 0x7fff_ffff;
const INF: u32 = 0x7f80_0000;

/// `L4` = [`MAGNITUDE`], `L5 = +inf`, `L6 = 1` (a `Bool`'s true): what the IEEE comparisons use.
pub(super) fn compare_constants(p: &mut Program) {
    p.loadi_bits(LReg::L4, MAGNITUDE);
    p.loadi_bits(LReg::L5, INF);
    p.loadi_bits(LReg::L6, 1);
}

/// What a comparison's right-hand side is.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Rhs {
    /// A datum, which may be a NaN.
    Tensor,
    /// A scalar the host has looked at: not a NaN.
    Scalar,
}

/// `L2 = x (cmp) y` as a `Bool`, by IEEE, `x` in `L0` and `y` in `L1` as raw
/// bits (clobbered), with [`compare_constants`] loaded. `SFPGT`/`SFPLE` order
/// sign-magnitude (`-0 < +0`, NaNs ranked), so both are first made canonical
/// -- a zero of either sign `+0` -- and a lane where either is a NaN takes the
/// unordered answer (false; true for `Ne`). Bit and flag operations
/// only: no arithmetic, so a denormal compares as itself, as on the host.
pub(super) fn compare_body(p: &mut Program, cmp: Comparison, rhs: Rhs) {
    let (x, y, out, ax, ay, one) = (LReg::L0, LReg::L1, LReg::L2, LReg::L3, LReg::L7, LReg::L6);
    let (mask, inf) = (LReg::L4, LReg::L5);
    p.and(x, mask, ax);
    p.if_(Cond::Eq0(ax), |p| p.mov(LReg::ZERO, x));
    p.and(y, mask, ay);
    p.if_(Cond::Eq0(ay), |p| p.mov(LReg::ZERO, y));
    let (unordered, holds) = if cmp == Comparison::Ne {
        (one, LReg::ZERO)
    } else {
        (LReg::ZERO, one)
    };
    p.mov(unordered, out);
    let ordered = move |p: &mut Program| match cmp {
        Comparison::Eq | Comparison::Ne => p.if_(Cond::LessEq(x, y), |p| {
            p.if_(Cond::LessEq(y, x), |p| p.mov(holds, out))
        }),
        Comparison::Gt => p.if_(Cond::Less(y, x), |p| p.mov(holds, out)),
        Comparison::Ge => p.if_(Cond::LessEq(y, x), |p| p.mov(holds, out)),
        Comparison::Lt => p.if_(Cond::Less(x, y), |p| p.mov(holds, out)),
        Comparison::Le => p.if_(Cond::LessEq(x, y), |p| p.mov(holds, out)),
    };
    p.if_(Cond::LessEq(ax, inf), |p| match rhs {
        Rhs::Tensor => p.if_(Cond::LessEq(ay, inf), ordered),
        Rhs::Scalar => ordered(p),
    });
}

/// `x > cap ? cap : x` in place on the lanes at `Dst` row `at` (one row group): Burn's
/// `clamp_max(cap)` as burn-fusion lowers it, `GT_S(cap)` then `MASK_FILL(mask, cap)`, each its
/// op's own instructions on raw bits (`Int32` loads and stores, as both ops move them), so a
/// NaN stays itself (it is not greater) where `CLAMP_MAX` gives `cap`. Uses every register;
/// `cap` must not be a NaN (a NaN `GT_S` is settled on the host, every lane false).
pub(crate) fn greater_fill_in_place(p: &mut Program, cap: f32, at: u32) {
    assert!(!cap.is_nan(), "a NaN bound compares false everywhere");
    compare_constants(p);
    p.loadi_bits(LReg::L1, canonical(cap.to_bits()));
    p.load(LReg::L0, Format::Int32, at);
    compare_body(p, Comparison::Gt, Rhs::Scalar);
    // `MASK_FILL`: `x` reloaded raw, the bound where the mask holds.
    p.load(LReg::L0, Format::Int32, at);
    p.loadi_bits(LReg::L3, cap.to_bits());
    p.mov(LReg::L0, LReg::L1);
    p.if_(Cond::Ne0(LReg::L2), |p| p.mov(LReg::L3, LReg::L1));
    p.store(LReg::L1, Format::Int32, at);
}

/// `bits` with a zero of either sign made `+0`: how a scalar meets the
/// canonical lanes of [`compare_body`].
fn canonical(bits: u32) -> u32 {
    if bits & MAGNITUDE == 0 {
        0
    } else {
        bits
    }
}

/// The exact program of `kind`, if it names an [`ExactOp`], in place on what `scope` holds of the tile at `Dst` row `row`: what a reduction
/// appends to its finish to apply the operation to its result before the pack, bit for bit the operation run on the
/// stored result (it moves raw bits, so no store or load between them changes one).
pub fn exact_in_place(
    kind: u32,
    scalars: [f32; 2],
    row: u32,
    scope: Scope,
) -> Option<Vec<Instruction>> {
    match SfpuOp::try_from(kind) {
        Ok(SfpuOp::Exact(op)) => Some(code_at(op, scalars, [row; 2], scope)?.expand()),
        _ => None,
    }
}

/// `op`'s program over a tile, or `None` for a `Clamp` whose bounds `f32::clamp` would refuse.
pub(super) fn code(op: ExactOp, scalars: [f32; 2], scope: Scope) -> Option<Code> {
    code_at(op, scalars, [A_ROW, OUT_ROW], scope)
}

/// [`code`] of the tile at `in_row` into the one at `out_row`.
fn code_at(
    op: ExactOp,
    [s, s2]: [f32; 2],
    [in_row, out_row]: [u32; 2],
    scope: Scope,
) -> Option<Code> {
    let (x, out, ax) = (LReg::L0, LReg::L2, LReg::L3);
    let (mask, inf) = (LReg::L4, LReg::L5);
    // `lanes` from `x` to `out`, each datum loaded as `fmt`.
    let each_as = |p: &mut Program, fmt: Format, lanes: &dyn Fn(&mut Program)| {
        p.for_each_row_group(64, |p, o| {
            p.load(x, fmt, in_row + o);
            lanes(p);
            p.store(out, Format::Int32, out_row + o);
        })
    };
    let each = |p: &mut Program, lanes: &dyn Fn(&mut Program)| each_as(p, Format::Int32, lanes);
    let mut p = Program::over(scope);
    match op {
        // Two's complement `|x|`: negate the negative lanes, wrapping, so
        // `i32::MIN` stays itself (`i32::wrapping_abs`).
        ExactOp::IntAbs => each(&mut p, &|p| {
            p.mov(x, out);
            p.if_(Cond::Lt0(x), |p| p.isub_from(LReg::ZERO, out));
        }),
        ExactOp::Neg => {
            // Unread: the program is `Abs`'s but for its one instruction.
            p.loadi_bits(mask, MAGNITUDE);
            each(&mut p, &|p| p.neg(x, out));
        }
        ExactOp::Abs => {
            p.loadi_bits(mask, MAGNITUDE);
            each(&mut p, &|p| p.and(x, mask, out));
        }
        ExactOp::Sign => {
            p.loadi_bits(mask, MAGNITUDE);
            p.loadi_bits(inf, INF);
            p.loadi(LReg::L6, 1.0);
            p.loadi(LReg::L7, -1.0);
            each(&mut p, &|p| {
                // A NaN is itself.
                p.mov(x, out);
                p.and(x, mask, ax);
                p.if_(Cond::LessEq(ax, inf), |p| {
                    p.if_else(
                        Cond::Eq0(ax),
                        |p| p.mov(LReg::ZERO, out),
                        |p| {
                            p.if_else(
                                Cond::Lt0(x),
                                |p| p.mov(LReg::L7, out),
                                |p| p.mov(LReg::L6, out),
                            )
                        },
                    )
                });
            });
        }
        // A NaN scalar: the other side, `x`, everywhere.
        ExactOp::ClampMin | ExactOp::ClampMax if s.is_nan() => each(&mut p, &|p| p.mov(x, out)),
        ExactOp::ClampMin | ExactOp::ClampMax => {
            p.loadi_bits(mask, MAGNITUDE);
            p.loadi_bits(inf, INF);
            p.loadi_bits(LReg::L1, s.to_bits());
            p.loadi_bits(LReg::L7, canonical(s.to_bits()));
            let beyond = if op == ExactOp::ClampMin {
                Cond::Less(LReg::L7, LReg::L6)
            } else {
                Cond::Less(LReg::L6, LReg::L7)
            };
            each(&mut p, &|p| {
                // The scalar, unless `x` is not NaN and beyond it.
                p.mov(LReg::L1, out);
                p.and(x, mask, ax);
                p.mov(x, LReg::L6);
                p.if_(Cond::Eq0(ax), |p| p.mov(LReg::ZERO, LReg::L6));
                p.if_(Cond::LessEq(ax, inf), |p| {
                    p.if_(beyond, |p| p.mov(x, out));
                });
            });
        }
        ExactOp::Clamp if s.is_nan() || s2.is_nan() || s > s2 => return None,
        ExactOp::Clamp => {
            // `f32::clamp`: below the low bound it, above the high one it,
            // else `x` -- a NaN, and a zero equal to a bound, included.
            p.constant(ConfigLReg::L11, s2.to_bits());
            p.constant(ConfigLReg::L12, canonical(s2.to_bits()));
            p.loadi_bits(mask, MAGNITUDE);
            p.loadi_bits(inf, INF);
            p.loadi_bits(LReg::L1, s.to_bits());
            p.loadi_bits(LReg::L7, canonical(s.to_bits()));
            each(&mut p, &|p| {
                p.mov(x, out);
                p.and(x, mask, ax);
                p.mov(x, LReg::L6);
                p.if_(Cond::Eq0(ax), |p| p.mov(LReg::ZERO, LReg::L6));
                p.if_(Cond::LessEq(ax, inf), |p| {
                    p.if_(Cond::Less(LReg::L6, LReg::L7), |p| p.mov(LReg::L1, out));
                    p.if_(Cond::Less(ConfigLReg::L12.lreg(), LReg::L6), |p| {
                        p.mov(ConfigLReg::L11.lreg(), out)
                    });
                });
            });
        }
        ExactOp::LeakyRelu => {
            // `x >= 0` holds for `-0` and for every non-negative non-NaN; the
            // rest -- negatives and NaNs -- take the product.
            p.loadi_bits(mask, MAGNITUDE);
            p.loadi_bits(inf, INF);
            p.loadi_bits(LReg::L6, s.to_bits());
            each(&mut p, &|p| {
                p.mul(x, LReg::L6, out);
                p.and(x, mask, ax);
                p.if_(Cond::Gte0(x), |p| {
                    p.if_(Cond::LessEq(ax, inf), |p| p.mov(x, out))
                });
                p.if_(Cond::Eq0(ax), |p| p.mov(x, out));
            });
        }
        ExactOp::HardSigmoid => {
            // Flex's `alpha * x + beta`: two roundings, as two instructions.
            p.loadi_bits(mask, MAGNITUDE);
            p.loadi_bits(inf, INF);
            p.loadi_bits(LReg::L6, s.to_bits());
            p.loadi_bits(LReg::L7, s2.to_bits());
            p.loadi(LReg::L1, 1.0);
            each_as(&mut p, Format::Fp32, &|p| {
                p.mul(LReg::L6, x, out);
                p.add(out, LReg::L7, out);
                // `.clamp(0, 1)`: a NaN stays, `-0` stays.
                p.and(out, mask, ax);
                p.if_(Cond::LessEq(ax, inf), |p| {
                    p.if_(Cond::Lt0(out), |p| {
                        p.if_(Cond::Ne0(ax), |p| p.mov(LReg::ZERO, out))
                    });
                    p.if_(Cond::Less(LReg::L1, out), |p| p.mov(LReg::L1, out));
                });
            });
        }
        // Against a NaN every lane gets the unordered answer.
        ExactOp::Compare(cmp) if s.is_nan() => {
            compare_constants(&mut p);
            let unordered = if cmp == Comparison::Ne {
                LReg::L6
            } else {
                LReg::ZERO
            };
            p.for_each_row_group(64, |p, o| {
                p.mov(unordered, out);
                p.store(out, Format::Int32, out_row + o);
            });
        }
        ExactOp::Compare(cmp) => {
            compare_constants(&mut p);
            p.loadi_bits(LReg::L1, canonical(s.to_bits()));
            each(&mut p, &|p| compare_body(p, cmp, Rhs::Scalar));
        }
        ExactOp::IsNan => {
            compare_constants(&mut p);
            each(&mut p, &|p| {
                p.mov(LReg::ZERO, out);
                p.and(x, mask, ax);
                p.if_(Cond::Less(inf, ax), |p| p.mov(LReg::L6, out));
            });
        }
        ExactOp::IsInf => {
            compare_constants(&mut p);
            each(&mut p, &|p| {
                p.mov(LReg::ZERO, out);
                p.and(x, mask, ax);
                p.if_(Cond::LessEq(inf, ax), |p| {
                    p.if_(Cond::LessEq(ax, inf), |p| p.mov(LReg::L6, out))
                });
            });
        }
    }
    Some(p.finish_code())
}

/// `mask ? value : a`, `a` at `A_ROW`, the mask at `B_ROW` and the value at `C_ROW`: a predicated move of raw words,
/// the same program for each element type.
pub(super) fn mask_where(scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, A_ROW + o);
        p.load(LReg::L1, Format::Int32, B_ROW + o);
        p.load(LReg::L3, Format::Int32, C_ROW + o);
        p.mov(LReg::L0, LReg::L2);
        p.if_(Cond::Ne0(LReg::L1), |p| p.mov(LReg::L3, LReg::L2));
        p.store(LReg::L2, Format::Int32, OUT_ROW + o);
    });
    p.finish_code()
}

/// `0`/`1` either way: `x ^ 1`.
pub(super) fn bool_not(scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.loadi_bits(LReg::L3, 1);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L2, Format::Int32, A_ROW + o);
        p.xor(LReg::L3, LReg::L2);
        p.store(LReg::L2, Format::Int32, OUT_ROW + o);
    });
    p.finish_code()
}

/// Every datum `v`, whatever the operand holds.
pub(super) fn fill(v: f32, scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.loadi_bits(LReg::L2, v.to_bits());
    p.for_each_row_group(64, |p, o| p.store(LReg::L2, Format::Int32, OUT_ROW + o));
    p.finish_code()
}
