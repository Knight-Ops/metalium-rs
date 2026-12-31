//! Full-width two's-complement ALU programs. No integer operand passes
//! through floating-point arithmetic or a sign-magnitude conversion.
use crate::code::Code;

use super::kernel::{A_ROW, B_ROW, C_ROW, OUT_ROW};
use super::op_kind::{BinaryOp, Comparison, IntOp, SfpuOp};
use super::{Cond, Format, LReg, Program, Scope};

impl SfpuOp {
    /// Whether it is an integer division or remainder, which read whole tensors and not blocks of them.
    pub fn divides(self) -> bool {
        matches!(
            self,
            SfpuOp::Binary(BinaryOp::Int(IntOp::Div | IntOp::Rem))
                | SfpuOp::IntScalar(IntOp::Div | IntOp::Rem)
        )
    }
}

/// `op`'s program over two tiles.
pub(super) fn code(op: IntOp, scope: Scope) -> Code {
    each_tile(op, scope, |p, o| p.load(LReg::L1, Format::Int32, B_ROW + o))
}

/// `op`'s program over a tile and `b`.
pub(super) fn code_with_scalar(op: IntOp, b: u32, scope: Scope) -> Code {
    each_tile(op, scope, |p, _| p.loadi_bits(LReg::L1, b))
}

/// `op` of a tile and what `load_b` leaves in `L1`. A division also stores at `C_ROW` whether its divisor is not zero.
fn each_tile(op: IntOp, scope: Scope, load_b: impl Fn(&mut Program, u32)) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, A_ROW + o);
        load_b(p, o);
        if matches!(op, IntOp::Div | IntOp::Rem) {
            p.loadi_bits(LReg::L3, 1);
            p.if_(Cond::Eq0(LReg::L1), |p| p.mov(LReg::ZERO, LReg::L3));
            p.store(LReg::L3, Format::Int32, C_ROW + o);
        }
        body(p, op);
        p.store(LReg::L2, Format::Int32, OUT_ROW + o);
    });
    p.finish_code()
}

/// Every bit flipped.
pub(super) fn not(scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, A_ROW + o);
        p.not(LReg::L0, LReg::L2);
        p.store(LReg::L2, Format::Int32, OUT_ROW + o);
    });
    p.finish_code()
}

/// LReg::L2 = op(LReg::L0, LReg::L1), LReg::L3..LReg::L7 scratch. Counts wrap modulo 32.
pub(super) fn body(p: &mut Program, op: IntOp) {
    match op {
        IntOp::Add => {
            p.mov(LReg::L0, LReg::L2);
            p.iadd(LReg::L1, LReg::L2);
        }
        IntOp::Sub => {
            p.mov(LReg::L1, LReg::L2);
            p.isub_from(LReg::L0, LReg::L2);
        }
        IntOp::Mul => {
            // a*b mod 2^32 = alo*blo + ((ahi*blo + alo*bhi) << 16).
            // SFPMUL24 returns 23 bits, so reconstruct the full 16x16
            // low product from its LOW and UPPER modes (VC is constant zero).
            p.loadi_bits(LReg::L3, 0xffff);
            p.and(LReg::L0, LReg::L3, LReg::L4);
            p.and(LReg::L1, LReg::L3, LReg::L5);
            p.mul24_low(LReg::L4, LReg::L5, LReg::L2);
            p.mul24_high(LReg::L4, LReg::L5, LReg::L6);
            p.shl(LReg::L6, 23, LReg::L6);
            p.or(LReg::L6, LReg::L2, LReg::L2);
            p.loadi_bits(LReg::L3, (-16i32) as u32);
            p.shr_by(LReg::L3, LReg::L0);
            p.shr_by(LReg::L3, LReg::L1);
            p.mul24_low(LReg::L0, LReg::L5, LReg::L6);
            p.shl(LReg::L6, 16, LReg::L6);
            p.iadd(LReg::L6, LReg::L2);
            p.mul24_low(LReg::L1, LReg::L4, LReg::L6);
            p.shl(LReg::L6, 16, LReg::L6);
            p.iadd(LReg::L6, LReg::L2);
        }
        IntOp::And => p.and(LReg::L0, LReg::L1, LReg::L2),
        IntOp::Or => p.or(LReg::L0, LReg::L1, LReg::L2),
        IntOp::Xor => {
            p.mov(LReg::L0, LReg::L2);
            p.xor(LReg::L1, LReg::L2);
        }
        IntOp::Shl => {
            count_and_value(p);
            p.shl_by(LReg::L1, LReg::L2);
        }
        IntOp::Shr => {
            count_and_value(p);
            p.isub_from(LReg::ZERO, LReg::L1);
            p.shr_by(LReg::L1, LReg::L2);
            p.if_(Cond::Lt0(LReg::L0), |p| {
                p.not(LReg::ZERO, LReg::L3);
                p.shr_by(LReg::L1, LReg::L3);
                p.not(LReg::L3, LReg::L3);
                p.or(LReg::L3, LReg::L2, LReg::L2);
            });
        }
        IntOp::Compare(cmp) => compare(p, cmp),
        IntOp::Div => {
            divide(p);
            p.if_(Cond::Lt0(LReg::L6), |p| p.isub_from(LReg::ZERO, LReg::L2));
        }
        IntOp::Rem => {
            divide(p);
            p.if_(Cond::Lt0(LReg::L3), |p| p.isub_from(LReg::ZERO, LReg::L0));
            p.if_(Cond::Ne0(LReg::L0), |p| {
                p.if_(Cond::Lt0(LReg::L6), |p| p.iadd(LReg::L4, LReg::L0));
            });
            p.mov(LReg::L0, LReg::L2);
        }
    }
}

/// `L1` modulo 32 and `L0` copied to `L2`, for a shift of `L2` by `L1`.
fn count_and_value(p: &mut Program) {
    p.loadi_bits(LReg::L3, 31);
    p.and(LReg::L1, LReg::L3, LReg::L1);
    p.mov(LReg::L0, LReg::L2);
}

/// `L2 = L0 (cmp) L1` as a `Bool`, both signed.
fn compare(p: &mut Program, cmp: Comparison) {
    let (a, b, one) = (LReg::L0, LReg::L1, LReg::L4);
    // Invert the magnitude field of negative two's-complement words
    // to embed signed integer order in SFPGT's sign-magnitude order.
    p.loadi_bits(LReg::L3, 0x7fffffff);
    p.if_(Cond::Lt0(a), |p| p.xor(LReg::L3, a));
    p.if_(Cond::Lt0(b), |p| p.xor(LReg::L3, b));
    p.loadi_bits(one, 1);
    p.mov(LReg::ZERO, LReg::L2);
    if matches!(cmp, Comparison::Eq | Comparison::Ne) {
        p.xor(a, b);
    }
    let holds = match cmp {
        Comparison::Eq => Cond::Eq0(b),
        Comparison::Ne => Cond::Ne0(b),
        Comparison::Gt => Cond::Less(b, a),
        Comparison::Ge => Cond::LessEq(b, a),
        Comparison::Lt => Cond::Less(a, b),
        Comparison::Le => Cond::LessEq(a, b),
    };
    p.if_(holds, |p| p.mov(one, LReg::L2));
}

/// `|L0| / |L1|`: the quotient in `L2` and the remainder in `L0`, unsigned; the dividend in `L3`, the divisor in `L4`
/// and their signs' exclusive or in `L6`, from which the caller gives either its sign: a quotient truncated toward zero
/// (MIN/-1 wraps to MIN, matching the backend's I64 intermediate cast to I32), or Python's remainder. Zero
/// divisors are rejected by the writer using separately packed domain flags.
fn divide(p: &mut Program) {
    p.mov(LReg::L0, LReg::L3);
    p.mov(LReg::L1, LReg::L4);
    p.if_(Cond::Lt0(LReg::L0), |p| p.isub_from(LReg::ZERO, LReg::L0));
    p.if_(Cond::Lt0(LReg::L1), |p| p.isub_from(LReg::ZERO, LReg::L1));
    p.mov(LReg::ZERO, LReg::L2);
    for bit in (0..32).rev() {
        let step = |p: &mut Program| {
            p.shl(LReg::L1, bit, LReg::L5);
            p.mov(LReg::L5, LReg::L6);
            p.isub_from(LReg::L0, LReg::L6);
            let subtract = |p: &mut Program| {
                p.mov(LReg::L6, LReg::L0);
                p.loadi_bits(LReg::L7, 1u32 << bit);
                p.or(LReg::L7, LReg::L2, LReg::L2);
            };
            // Rem <= 2^31. A shifted divisor >= 2^31 can only fit when
            // equal; smaller divisors use a non-overflowing signed difference
            // except when Rem=2^31, which always fits such a divisor.
            p.if_else(
                Cond::Lt0(LReg::L5),
                |p| {
                    p.mov(LReg::L5, LReg::L7);
                    p.xor(LReg::L0, LReg::L7);
                    p.if_(Cond::Eq0(LReg::L7), subtract);
                },
                |p| {
                    p.if_else(Cond::Lt0(LReg::L0), subtract, |p| {
                        p.if_(Cond::Gte0(LReg::L6), subtract);
                    });
                },
            );
        };
        if bit == 0 {
            step(p);
        } else {
            // Discard no significant divisor bit while shifting left.
            p.mov(LReg::L1, LReg::L6);
            p.loadi_bits(LReg::L7, (-((32 - bit) as i32)) as u32);
            p.shr_by(LReg::L7, LReg::L6);
            p.if_(Cond::Eq0(LReg::L6), step);
        }
    }
    p.mov(LReg::L4, LReg::L6);
    p.xor(LReg::L3, LReg::L6);
}

#[cfg(test)]
mod tests {
    #[test]
    fn division_and_domain_flags_match_integer_oracle() {
        use crate::sfpu::{interp::Vector, kernel, ops};
        let cases = [i32::MIN, i32::MAX, -1, 0, 1, -3, 3, 0x40000000];
        let a: Vec<_> = (0..1024)
            .map(|i| cases[i / cases.len() % cases.len()] as u32)
            .collect();
        let b: Vec<_> = (0..1024).map(|i| cases[i % cases.len()] as u32).collect();
        for kind in [ops::kind_sfpu::INT_DIV, ops::kind_sfpu::INT_REM] {
            let (_, code) = ops::code_for(kind, [0.0; 2], ops::Broadcast::None).unwrap();
            let mut v = Vector::new();
            v.put_tile(kernel::A_ROW as usize, &a);
            v.put_tile(kernel::B_ROW as usize, &b);
            v.run(&code.expand()).unwrap();
            assert_eq!(
                v.tile(kernel::C_ROW as usize),
                b.iter().map(|&b| u32::from(b != 0)).collect::<Vec<_>>()
            );
            for (i, got) in v.tile(kernel::OUT_ROW as usize).into_iter().enumerate() {
                let (a, b) = (i64::from(a[i] as i32), i64::from(b[i] as i32));
                if b != 0 {
                    let want = if kind == ops::kind_sfpu::INT_DIV {
                        a / b
                    } else {
                        ((a % b) + b) % b
                    };
                    assert_eq!(got, want as u32, "kind {kind:x}, lane {i}, {a}/{b}");
                }
            }
        }
    }
}
