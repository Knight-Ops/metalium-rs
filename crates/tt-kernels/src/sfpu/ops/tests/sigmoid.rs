//! The sigmoid's short program against the one made of `exp_program` and `Program::recip` whole.

use super::*;
use crate::code::Code;
use crate::sfpu::kernel::SPILL_ROW;
use crate::sfpu::{Cond, Format, LReg, Program, Scope};

/// `1/(1 + e)` or `e/(1 + e)` of the operand at `A_ROW`, each part with its whole range and every special case.
fn general_parts() -> Code {
    use LReg as R;
    let mut p = Program::over(Scope::TILE);
    p.for_each_row_group(64, |p, o| {
        p.load(R::L0, Format::Fp32, A_ROW + o);
        p.store(R::L0, Format::Int32, SPILL_ROW + o);
        p.abs(R::L0, R::L1);
        p.neg(R::L1, R::L1);
        exp_program(p, R::L1, R::L2);
        p.add(R::L2, R::ONE, R::L3);
        p.loadi_bits(R::L6, f32::MAX.to_bits());
        p.recip(R::L3, R::L7, R::L4, R::L5, R::L6);
        p.load(R::L0, Format::Int32, SPILL_ROW + o);
        p.if_(Cond::Lt0(R::L0), |p| p.mul(R::L2, R::L7, R::L7));
        // `-0` is `>= 0`.
        p.if_(Cond::Lt0(R::L0), |p| {
            p.loadi_bits(R::L5, 0x7fff_ffff);
            p.and(R::L0, R::L5, R::L4);
            p.if_(Cond::Eq0(R::L4), |p| p.loadi(R::L7, 0.5));
        });
        p.store(R::L7, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

/// Of both signs and every exponent, subnormals, infinities and NaNs with their payloads among them: the first and
/// last mantissas and a spread of others; then every float near where `e^-|x|` flushes. Whole tiles.
fn sweep() -> Vec<u32> {
    let mut bits = Vec::new();
    for top in 0..512u32 {
        let mantissas = (0..8).chain(0x7f_fff8..0x80_0000);
        let spread = (0..240u32).map(|i| (i * 0x9e_3779 + top * 0x1_2345) & 0x7f_ffff);
        bits.extend(mantissas.chain(spread).map(|m| top << 23 | m));
    }
    for sign in [0, 1 << 31] {
        bits.extend((0x42ae_ac50 - 1024..0x42ae_ac50 + 1024).map(|b| b | sign));
    }
    assert_eq!(bits.len() % 1024, 0);
    bits
}

fn run(code: &Code, x: &[u32]) -> Vec<u32> {
    let program = code.expand();
    let tiles = x.chunks_exact(1024).flat_map(|tile| {
        let mut v = Vector::new();
        v.put_tile(A_ROW as usize, tile);
        v.run(&program).unwrap();
        v.tile(OUT_ROW as usize)
    });
    tiles.collect()
}

/// The words of `SIGMOID`'s program drop only what its operands never reach: the same bits for every exponent and
/// every special value, NaN payloads included, and the same through `SILU`'s product, which leaves the NaN's case
/// out as well.
#[test]
fn the_sigmoid_is_the_general_parts_bit_for_bit() {
    let x = sweep();
    let want = run(&general_parts(), &x);
    let built = |kind| code_for(kind, [0.0; 2], Broadcast::None).unwrap().1;
    let differ = |got: &[u32], want: &[u32]| {
        let pairs = x.iter().zip(got.iter().zip(want));
        pairs
            .filter(|(_, (g, w))| g != w)
            .map(|(x, (g, w))| format!("{x:#010x}: {g:#010x}, not {w:#010x}"))
            .collect::<Vec<_>>()
    };
    let wrong = differ(&run(&built(kind_sfpu::SIGMOID), &x), &want);
    assert!(wrong.is_empty(), "{} differ: {:?}", wrong.len(), wrong[0]);

    let f = f32::from_bits;
    let x_f: Vec<f32> = x.iter().map(|&b| f(b)).collect();
    let want_f: Vec<f32> = want.iter().map(|&b| f(b)).collect();
    let (rows, cols) = (x.len() / 32, 32);
    let product = reference(kind::MUL, 0.0, &x_f, Some(&want_f), rows, cols);
    let silu = reference(kind_sfpu::SILU, 0.0, &x_f, None, rows, cols);
    for ((x, got), want) in x.iter().zip(&silu).zip(&product) {
        assert_eq!(got.to_bits(), want.to_bits(), "silu of {x:#010x}");
    }

    // Controls: each part that stays is seen to be needed.
    let without = |nan_restored: bool, steps: usize, floored: bool| {
        use super::super::exp_log::{exp_floor, exp_poly, exp_reduce};
        use LReg as R;
        let mut p = Program::over(Scope::TILE);
        p.for_each_row_group(64, |p, o| {
            p.load(R::L0, Format::Fp32, A_ROW + o);
            p.set_sign(R::L0, true, R::L1);
            exp_reduce(p, R::L1, [R::L3, R::L4, R::L5, R::L6, R::L7]);
            exp_poly(p, R::L2, [R::L4, R::L5, R::L7, R::L6]);
            if floored {
                exp_floor(p, R::L1, R::L2, R::L3);
            }
            p.add(R::L2, R::ONE, R::L3);
            p.approx_recip(R::L3, R::L7);
            for _ in 0..steps {
                p.recip_step(R::L3, R::L7, R::L5);
            }
            p.if_(Cond::Lt0(R::L0), |p| p.mul(R::L2, R::L7, R::L7));
            if nan_restored {
                p.loadi_bits(R::L3, 0xff80_0000);
                p.if_(Cond::Less(R::L1, R::L3), |p| {
                    p.loadi_bits(R::L7, 0x7fc0_0000);
                });
            }
            p.store(R::L7, Format::Fp32, OUT_ROW + o);
        });
        differ(&run(&p.finish_code(), &x), &want).len()
    };
    assert_eq!(without(true, 2, true), 0, "the controls' own base");
    for (what, differing) in [
        ("the NaN's case", without(false, 2, true)),
        ("a step", without(true, 1, true)),
        ("the exponential's floor", without(true, 2, false)),
    ] {
        assert!(differing > 0, "without {what}, every bit the same");
    }
}
