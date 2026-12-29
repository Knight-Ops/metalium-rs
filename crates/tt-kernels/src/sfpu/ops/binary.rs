//! The programs of the [`BinaryOp`]s: a row group's body and constants, division, and the staged forms short enough to
//! replay.

use crate::code::Code;

use super::super::kernel::{bias_row, A_ROW, B_ROW, OUT_ROW};
use super::super::op_kind::{BinaryOp, SfpuOp};
use super::super::{integer, Cond, Format, LReg, Program, Scope};
use super::exact::{compare_body, compare_constants, Rhs};
use super::exp_log::{exp_poly, exp_program, exp_range, exp_reduce, exp_registers, EXP_MAGIC};
use super::FIRST_NAN;

/// `q = a / b` into `q`, from `a`, `b` and `y = 1/b` (`Program::recip`): the
/// product, then one correction `q += (a - b*q) * y` in the lanes where the
/// product is finite and not zero. The product is within `e_y + 2^-24`
/// (`< 1.8e-7`) of `a/b`; the remainder `a - b*q` is computed with one
/// rounding (`SFPMAD`) and is that error times `a`; adding `remainder * y`
/// leaves `a/b * (1 + O(e_y^2))` before the last rounding -- so within half an
/// ulp plus `~1e-13` relative, at most one ulp from the correct rounding.
/// `r`, `t` are scratch; `inf` holds `+inf`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn divide(
    p: &mut Program,
    a: LReg,
    b: LReg,
    y: LReg,
    q: LReg,
    r: LReg,
    t: LReg,
    inf: LReg,
) {
    p.mul(a, y, q);
    p.abs(q, t);
    p.if_(Cond::Less(LReg::ZERO, t), |p| {
        p.if_(Cond::Less(t, inf), |p| {
            p.nmad(b, q, a, r);
            p.mad(r, y, q, q);
        })
    });
}

/// Where `|b| > 2^100`, `a` and `b` both times `2^-64` (exact; the quotient
/// unchanged): the reciprocal and the correction then stay in range. An `a`
/// that flushes doing so had a quotient under `2^-162`, which flushes anyway.
/// `t`, `c` scratch.
pub(crate) fn scale_large_divisor(p: &mut Program, a: LReg, b: LReg, t: LReg, c: LReg) {
    p.abs(b, t);
    p.loadi_bits(c, 0x7180_0000); // 2^100
    p.if_(Cond::Less(c, t), |p| {
        p.loadi_bits(c, 0x1f80_0000); // 2^-64
        p.mul(a, c, a);
        p.mul(b, c, b);
    });
}

/// `op`'s program, its operands tiles of one shape; `None` where its fill is not [kept](fill_kept).
pub(super) fn code(op: BinaryOp, scalars: [f32; 2], scope: Scope) -> Option<Code> {
    if !fill_kept(op, scalars) {
        return None;
    }
    // Its zero divisors are flagged beside the quotients.
    if let BinaryOp::Int(op) = op {
        return Some(integer::code(op, scope));
    }
    if let Some(code) = staged_at(op, [A_ROW, B_ROW, OUT_ROW], STAGE_ROWS, scope) {
        return Some(code);
    }
    let mut p = Program::over(scope);
    binary_constants(&mut p, op, scalars);
    p.for_each_row_group(64, |p, o| {
        binary_body(p, op, A_ROW + o, B_ROW + o, OUT_ROW + o)
    });
    Some(p.finish_code())
}

/// [`code`] with `b` a row, which each row group reads from where the kernel laid its half.
pub(super) fn code_with_row(op: BinaryOp, scalars: [f32; 2], scope: Scope) -> Option<Code> {
    if !fill_kept(op, scalars) {
        return None;
    }
    let mut p = Program::over(scope).unrolled();
    binary_constants(&mut p, op, scalars);
    p.for_each_row_group(64, |p, o| {
        binary_body(p, op, A_ROW + o, bias_row(o / 4) + (o & 2), OUT_ROW + o)
    });
    Some(p.finish_code())
}

/// Whether `op` stores its fill as `MASK_FILL` does: `SCALE_MASK_FILL` stores
/// its result in FP32, which would change a denormal or a NaN's payload that `MASK_FILL` moves as
/// raw bits.
fn fill_kept(op: BinaryOp, [_, fill]: [f32; 2]) -> bool {
    op != BinaryOp::ScaleMaskFill || fill == 0.0 || fill.is_normal() || fill.is_infinite()
}

/// `out = a (op) b` for one row group, `a` from `Dst` at `a_at`, `b` at `b_at`,
/// the result stored at `out_at`, with [`binary_constants`] loaded.
pub(super) fn binary_body(p: &mut Program, op: BinaryOp, a_at: u32, b_at: u32, out_at: u32) {
    use BinaryOp as Op;
    use Format::{Fp32, Int32};
    use LReg as R;
    // A `Bool` is `0`/`1` as an integer -- a denormal to FP32's load and
    // store, which would flush it -- so the logic ops move raw bits.
    // The exact ops move raw bits too: an FP32 store would flush a
    // denormal Flex keeps.
    let [a_fmt, b_fmt, out_fmt] = match op {
        Op::Add | Op::AddRelu | Op::SubExp | Op::Sub | Op::Mul | Op::Div => [Fp32; 3],
        Op::ScaleMaskFill => [Fp32, Int32, Fp32],
        Op::BoolAnd
        | Op::BoolOr
        | Op::BoolXor
        | Op::Compare(_)
        | Op::MaskFill
        | Op::IntMaskFill
        | Op::BoolMaskFill
        | Op::Prelu
        | Op::Int(_) => [Int32; 3],
    };
    p.load(R::L0, a_fmt, a_at);
    p.load(R::L1, b_fmt, b_at);
    let mut out = R::L2;
    match op {
        Op::Int(op) => integer::body(p, op),
        Op::BoolAnd => p.and(R::L0, R::L1, R::L2),
        Op::BoolOr => p.or(R::L0, R::L1, R::L2),
        Op::BoolXor => {
            p.mov(R::L0, R::L2);
            p.xor(R::L1, R::L2);
        }
        Op::Compare(cmp) => compare_body(p, cmp, Rhs::Tensor),
        // As `LEAKY_RELU`, the slope `b`'s lane.
        Op::Prelu => {
            p.mul(R::L0, R::L1, R::L2);
            p.and(R::L0, R::L4, R::L3);
            p.if_(Cond::Gte0(R::L0), |p| {
                p.if_(Cond::LessEq(R::L3, R::L5), |p| p.mov(R::L0, R::L2))
            });
            p.if_(Cond::Eq0(R::L3), |p| p.mov(R::L0, R::L2));
        }
        // `mask ? value : a`, the value in `L3`.
        Op::MaskFill | Op::IntMaskFill | Op::BoolMaskFill => {
            p.mov(R::L0, R::L2);
            p.if_(Cond::Ne0(R::L1), |p| p.mov(R::L3, R::L2));
        }
        // `MUL_SCALAR`'s product, then `MASK_FILL`'s select on the raw mask.
        Op::ScaleMaskFill => {
            p.mul(R::L0, R::L4, R::L2);
            p.if_(Cond::Ne0(R::L1), |p| p.mov(R::L3, R::L2));
        }
        Op::Add => p.add(R::L0, R::L1, R::L2),
        Op::Sub => p.sub(R::L0, R::L1, R::L2),
        Op::Mul => p.mul(R::L0, R::L1, R::L2),
        Op::AddRelu => {
            p.add(R::L0, R::L1, R::L2);
            p.mov(R::ZERO, R::L3);
            p.if_(Cond::Less(R::ZERO, R::L2), |p| {
                p.if_(Cond::Less(R::L2, R::L5), |p| p.mov(R::L2, R::L3))
            });
            out = R::L3;
        }
        // `SUB`'s difference, then `EXP`'s program on it where `EXP` would load it.
        Op::SubExp => {
            p.sub(R::L0, R::L1, R::L2);
            exp_program(p, R::L2, R::L7);
            out = R::L7;
        }
        Op::Div => {
            scale_large_divisor(p, R::L0, R::L1, R::L3, R::L4);
            p.recip(R::L1, R::L2, R::L3, R::L4, R::L6);
            divide(p, R::L0, R::L1, R::L2, R::L5, R::L3, R::L4, R::L7);
            out = R::L5;
        }
    }
    p.store(out, out_fmt, out_at);
}

/// The constants [`binary_body`] needs for `op`, loaded once.
pub(crate) fn binary_constants(p: &mut Program, op: BinaryOp, scalars: [f32; 2]) {
    use BinaryOp as Op;
    match op {
        Op::Add
        | Op::Sub
        | Op::Mul
        | Op::SubExp
        | Op::BoolAnd
        | Op::BoolOr
        | Op::BoolXor
        | Op::Int(_) => {}
        Op::AddRelu => p.loadi_bits(LReg::L5, FIRST_NAN),
        Op::Div => {
            p.loadi_bits(LReg::L6, f32::MAX.to_bits());
            p.loadi_bits(LReg::L7, 0x7f80_0000);
        }
        Op::Compare(_) | Op::Prelu => compare_constants(p),
        Op::MaskFill | Op::IntMaskFill | Op::BoolMaskFill => {
            p.loadi_bits(LReg::L3, scalars[0].to_bits())
        }
        // The scale as `MUL_SCALAR` loads its scalar.
        Op::ScaleMaskFill => {
            p.loadi(LReg::L4, scalars[0]);
            p.loadi_bits(LReg::L3, scalars[1].to_bits());
        }
    }
}

/// `op`'s constants and then its body for one row group, `a` at `a_at` and `b` at `b_at` in
/// `Dst`, the result stored at `out_at`: one link of a chain of operations in one program
/// (`super::softmax`), each link the instructions the operation's own program runs on that row group.
pub(crate) fn chain_link(
    p: &mut Program,
    op: BinaryOp,
    scalars: [f32; 2],
    a_at: u32,
    b_at: u32,
    out_at: u32,
) {
    binary_constants(p, op, scalars);
    binary_body(p, op, a_at, b_at, out_at);
}

/// The `Dst` rows a [staged](staged_at) program hands its registers on through, a row group's at each
/// offset: free in a binary kernel, whose operands are at `A_ROW` and `B_ROW` and its result at
/// `OUT_ROW` (`super::kernel`).
const STAGE_ROWS: [u32; 3] = [
    super::kernel::C_ROW,
    super::kernel::SPILL_ROW,
    super::kernel::SPILL_ROW + 64,
];

/// Whether `kind`'s whole-tile program is [staged](staged_at) into replayed row loops.
pub fn is_staged(kind: u32) -> bool {
    matches!(
        SfpuOp::try_from(kind),
        Ok(SfpuOp::Binary(BinaryOp::SubExp | BinaryOp::Div))
    )
}

/// `op`'s whole-tile program as row loops short enough to replay, where its body is not
/// (`SUB_EXP`'s is 57 words, `DIV`'s 62, past the 32-entry replay buffer, so the role runner
/// would push every word of every row group: ~2,000 words and ~10 us a tile on silicon). Each stage
/// is a row loop over the whole tile running a part of [`binary_body`]'s instructions, in their
/// order, on the registers it uses; what a later stage reads it stores raw (`Format::Int32`) at
/// `stages` and loads raw, so every register holds the bits it held in one loop and the
/// result is [`binary_body`]'s bit for bit (`staged_programs_are_the_body_bit_for_bit`). A
/// constant a stage needs that an earlier one loaded is loaded again, the same value. `None` for
/// an operation with no staged form, and for less than a whole tile, where every row loop is
/// unrolled anyway and stages would only add their loads and stores.
///
/// Its operands are at `a_at` and `b_at` and its result at `out_at`; `stages` (each a row group's 64 rows) is clear of
/// the three: a streamed chain (`super::softmax`) keeps its statistics where [`STAGE_ROWS`] are.
pub(crate) fn staged_at(
    op: BinaryOp,
    at: [u32; 3],
    stages: [u32; 3],
    scope: Scope,
) -> Option<Code> {
    if !scope.is_whole_tile() {
        return None;
    }
    match op {
        BinaryOp::SubExp => Some(staged_sub_exp(at, stages, scope)),
        BinaryOp::Div => Some(staged_div(at, stages, scope)),
        _ => None,
    }
}

/// `SUB`, then `exp_program(L2 -> L7)`: `k, magic, t, nf, r, c` are `L0, L1, L3, L4, L5, L6`.
fn staged_sub_exp([a_at, b_at, out_at]: [u32; 3], [rx, ry, rz]: [u32; 3], scope: Scope) -> Code {
    use Format::{Fp32, Int32};
    use LReg as R;
    let mut p = Program::over(scope);
    let [k, magic, t, nf, r, c] = exp_registers(R::L2, R::L7);
    p.for_each_row_group(64, |p, o| {
        p.load(R::L0, Fp32, a_at + o);
        p.load(R::L1, Fp32, b_at + o);
        p.sub(R::L0, R::L1, R::L2);
        exp_reduce(p, R::L2, [k, magic, t, nf, r]);
        p.store(R::L2, Int32, rx + o);
        p.store(t, Int32, ry + o);
        p.store(r, Int32, rz + o);
    });
    p.for_each_row_group(64, |p, o| {
        p.load(t, Int32, ry + o);
        p.load(r, Int32, rz + o);
        p.loadi_bits(magic, EXP_MAGIC);
        exp_poly(p, R::L7, [magic, t, r, c]);
        p.store(R::L7, Int32, rz + o);
    });
    p.for_each_row_group(64, |p, o| {
        p.load(R::L2, Int32, rx + o);
        p.load(R::L7, Int32, rz + o);
        exp_range(p, R::L2, R::L7, [k, t]);
        p.store(R::L7, Fp32, out_at + o);
    });
    p.finish_code()
}

/// `scale_large_divisor`, `recip`'s steps, its specials, then `divide`, as
/// [`binary_body`]'s registers: `a, b, y, t, c, q` in `L0..L5`, `f32::MAX` in `L6` and
/// `+inf` in `L7` throughout ([`binary_constants`]).
fn staged_div([a_at, b_at, out_at]: [u32; 3], [rx, ry, rz]: [u32; 3], scope: Scope) -> Code {
    use Format::{Fp32, Int32};
    use LReg as R;
    let mut p = Program::over(scope);
    binary_constants(&mut p, BinaryOp::Div, [0.0; 2]);
    p.for_each_row_group(64, |p, o| {
        p.load(R::L0, Fp32, a_at + o);
        p.load(R::L1, Fp32, b_at + o);
        scale_large_divisor(p, R::L0, R::L1, R::L3, R::L4);
        p.store(R::L0, Int32, rx + o);
        p.store(R::L1, Int32, ry + o);
    });
    p.for_each_row_group(64, |p, o| {
        p.load(R::L1, Int32, ry + o);
        p.recip_steps(R::L1, R::L2, R::L3, R::L4, R::L6);
        p.store(R::L2, Int32, rz + o);
    });
    p.for_each_row_group(64, |p, o| {
        p.load(R::L1, Int32, ry + o);
        p.load(R::L2, Int32, rz + o);
        p.recip_specials(R::L1, R::L2, R::L3, R::L4, R::L6);
        p.store(R::L2, Int32, rz + o);
    });
    p.for_each_row_group(64, |p, o| {
        p.load(R::L0, Int32, rx + o);
        p.load(R::L1, Int32, ry + o);
        p.load(R::L2, Int32, rz + o);
        divide(p, R::L0, R::L1, R::L2, R::L5, R::L3, R::L4, R::L7);
        p.store(R::L5, Fp32, out_at + o);
    });
    p.finish_code()
}
