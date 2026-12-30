//! A unit lower triangular solve in FP32 on the SFPU: `Y = (I + A)^-1 X` for one `[32, 32]` tile
//! `X` at `A_ROW` and a strictly lower triangular `[32, 32]` tile `A` at `B_ROW`, `Y` to
//! `OUT_ROW`, by forward substitution (`docs/learnings/prefill-prior-art.md` section 1: the chunkwise
//! delta rule's `T = (I + A)^-1` and its products with `T` in F32, not on the Matrix Unit, whose
//! group adder loses them for alike keys).
//!
//! Every column of `X` is its own solve. The program runs them right-looking, column `j` of `A`
//! at a time (`j` ascending): once row `j` of the working copy is final (every earlier column
//! subtracted), every row `i` below it takes `x_i = -(a_ij y_j) + x_i`, one `SFPMAD` a datum. So
//! row `i` is `x_i` less its terms `j = 0, 1, .., i - 1` in that order, each one `SFPMAD`
//! (`numerics::fma_bh`'s rounding: the product kept to four bits past FP32's, the sum rounded
//! once), and the result is a pure function of the two tiles, as [`model`] computes it.
//!
//! The lanes: an `SFPLOAD` holds four rows of eight columns (a lane row a tile row, its eight
//! lanes the even or odd columns of a face). So a step needs `a_ij` the same across its lane
//! row's eight lanes and `y_j` the same down its four lane rows:
//! - `y_j` for the tile's four eight-column blocks at once: each block `b`'s row group loaded in
//!   `L[b]`, transposed (`SFPTRANSP`: lane row `b` of `L[j % 4]` is then block `b`'s row `j`),
//!   that register copied to the rest of `L0..L3`, and transposed back: `L[b]` holds block `b`'s
//!   `y_j` in every lane row;
//! - `a_ij` for a row group: `A`'s row group loaded with column `j`'s lane held while seven
//!   rotations within each lane row (`SFPSHFT2` `SUBVEC_SHFLROR1`) carry its raw bits to the
//!   others, as [`super::Program::broadcast_col0`] carries column 0's.
//!
//! Only `A`'s entries below the diagonal are read: in the row group holding row `j` the step runs
//! in the lane rows past `j` alone, so what lies on and above the diagonal does not matter, and a
//! row with an infinity or NaN reaches only the rows below it, as the recurrence has it. Written
//! out, no loops: 3,690 instructions a tile, under the 4,095 a tile loop's body may have
//! (`tt_isa::mailbox::loops`).

use super::kernel::{A_ROW, B_ROW, OUT_ROW};
use super::{Cond, Format, LReg, LoopPolicy, Program};
use tt_isa::isa::Instruction;

/// The rows and columns of the tile solved.
pub const N: usize = 32;

std::thread_local! {
    static WRONG_LANE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Gate-only negative control of [`program`]: each step's `a_ij` broadcast from the lane beside
/// column `j`'s (another column of `A`), on this thread, which the solve's gate must catch.
#[doc(hidden)]
pub fn probe_wrong_lane(on: bool) {
    WRONG_LANE.with(|r| r.set(on));
}

/// Whether [`probe_wrong_lane`] is on, on this thread (the key of every kept program holds it).
pub(super) fn probing() -> bool {
    WRONG_LANE.with(|r| r.get())
}

/// The `Dst` address of row group `g` (rows `4 g .. 4 g + 4`) of the eight-column block `block`
/// (face column `block / 2`, odd columns if `block` is odd) of the tile at `base`.
fn group_at(base: u32, g: usize, block: usize) -> u32 {
    let (g, block) = (g as u32, block as u32);
    base + 32 * (g / 4) + 16 * (block / 2) + 4 * (g % 4) + 2 * (block % 2)
}

/// The block holding column `j`, and its lane in each lane row.
fn block_of(j: usize) -> (usize, u32) {
    (2 * (j / 16) + j % 2, ((j % 16) / 2) as u32)
}

/// The math program: `Y = (I + A)^-1 X` (see the module documentation).
pub fn program() -> Vec<Instruction> {
    let wrong = WRONG_LANE.with(|r| r.get());
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    // `y_j` of the four eight-column blocks, and what a step computes with.
    let held = [LReg::L0, LReg::L1, LReg::L2, LReg::L3];
    let (a, x, column, below) = (LReg::L4, LReg::L5, LReg::L6, LReg::L7);
    // The working copy: `X` to `OUT_ROW`, raw bits.
    for o in (0..64).step_by(4) {
        for half in [0, 2] {
            p.load(x, Format::Int32, A_ROW + o + half);
            p.store(x, Format::Int32, OUT_ROW + o + half);
        }
    }
    for j in 0..N - 1 {
        let (g0, r) = (j / 4, j % 4);
        // Each block's row `j` down all four lane rows of its own register.
        for (block, &y) in held.iter().enumerate() {
            p.load(y, Format::Fp32, group_at(OUT_ROW, g0, block));
        }
        p.transpose4();
        for (k, &y) in held.iter().enumerate() {
            if k != r {
                p.mov(held[r], y);
            }
        }
        p.transpose4();
        // `2 (lane & 7) - 2 lane_j`: zero only in column `j`'s lane of each lane row.
        let (ablock, lane) = block_of(j);
        let lane = if wrong { (lane + 1) % 8 } else { lane };
        p.loadi_bits(column, 14);
        p.and(LReg::LANE_X2, column, column);
        if lane > 0 {
            p.iadd_imm(column, -2 * lane as i32, column);
        }
        // At least 0 in the lane rows past row `j` of its own group (`LANE_X2` is `16 k` and up
        // in lane row `k`).
        if r < 3 {
            p.iadd_imm(LReg::LANE_X2, -16 * (r as i32 + 1), below);
        }
        for g in (j + 1) / 4..N / 4 {
            // `a_ij` of the group's four rows, each across its lane row.
            p.load(a, Format::Fp32, group_at(B_ROW, g, ablock));
            p.if_(Cond::Ne0(column), |p| {
                for _ in 0..7 {
                    p.rotate_row(a, a);
                }
            });
            let update = |p: &mut Program| {
                for (block, &y) in held.iter().enumerate() {
                    let at = group_at(OUT_ROW, g, block);
                    p.load(x, Format::Fp32, at);
                    p.nmad(a, y, x, x);
                    p.store(x, Format::Fp32, at);
                }
            };
            if g == g0 {
                p.if_(Cond::Gte0(below), update);
            } else {
                update(&mut p);
            }
        }
    }
    p.finish()
}

/// What [`program`] computes, datum for datum, from the tiles' datums in face order (as the
/// unpacker lays them in `Dst`, and [`super::interp::Vector::put_tile`] takes them): each row's
/// terms subtracted in ascending `j` by `numerics::fma_bh`, which reads a subnormal as a signed
/// zero and flushes a subnormal result to one. Row 0 is `X`'s, its bits as they are.
pub fn model(x: &[u32], a: &[u32]) -> Vec<u32> {
    use tt_isa::numerics::fma_bh;
    assert_eq!((x.len(), a.len()), (1024, 1024));
    let at = |r: usize, c: usize| 256 * (2 * (r / 16) + c / 16) + 16 * (r % 16) + c % 16;
    let mut y = x.to_vec();
    for j in 0..N - 1 {
        for i in j + 1..N {
            let neg = a[at(i, j)] ^ 0x8000_0000;
            for c in 0..N {
                y[at(i, c)] = fma_bh(neg, y[at(j, c)], y[at(i, c)]);
            }
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfpu::interp::Vector;

    fn at(r: usize, c: usize) -> usize {
        256 * (2 * (r / 16) + c / 16) + 16 * (r % 16) + c % 16
    }

    /// A strictly lower `A` whose rows are `-0.9 .. 0.9`-ish and an `X` of either sign.
    fn tiles(seed: u64) -> (Vec<u32>, Vec<u32>) {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let mut x = vec![0u32; 1024];
        let mut a = vec![0u32; 1024];
        for r in 0..N {
            for c in 0..N {
                x[at(r, c)] = (4.0 * next()).to_bits();
                a[at(r, c)] = if c < r { (0.3 * next()).to_bits() } else { 0 };
            }
        }
        (x, a)
    }

    /// The program on the interpreter is [`model`], bit for bit, and `(I + A) Y` gives `X` back
    /// to rounding.
    #[test]
    fn the_program_is_its_model() {
        let prog = program();
        println!("solve program: {} instructions", prog.len());
        // A tile loop's body, with the few instructions the kernel puts around it.
        assert!(prog.len() + 16 < 1 << tt_isa::mailbox::loops::LEN_BITS);
        // Pushed by fused code, a tile loop of it included (its body past a `bne`'s reach), not
        // word by word by the runner.
        let eight = crate::code::Code {
            loops: vec![crate::code::Loop {
                start: 0,
                len: prog.len() as u32,
                count: 8,
            }],
            ins: prog.clone(),
        };
        eight.fused().expect("a fused form of eight tiles");
        for seed in 1..4 {
            let (x, a) = tiles(seed);
            let mut v = Vector::new();
            v.put_tile(A_ROW as usize, &x);
            v.put_tile(B_ROW as usize, &a);
            v.run(&prog).unwrap();
            let got = v.tile(OUT_ROW as usize);
            let want = model(&x, &a);
            assert_eq!(got, want, "seed {seed}");
            let f = |v: &[u32], r: usize, c: usize| f32::from_bits(v[at(r, c)]) as f64;
            for r in 0..N {
                for c in 0..N {
                    let back: f64 =
                        f(&got, r, c) + (0..r).map(|j| f(&a, r, j) * f(&got, j, c)).sum::<f64>();
                    assert!((back - f(&x, r, c)).abs() < 1e-4, "seed {seed} ({r}, {c})");
                }
            }
        }
    }

    /// Signed zeros, subnormals, infinities, NaNs and extremes in either tile, and anything at all
    /// on and above `A`'s diagonal: the model's bits (any NaN for a NaN), and rows above the
    /// first non-finite one finite.
    #[test]
    fn specials_are_the_model_s_and_never_move_up() {
        let special = [
            0x0000_0000u32,
            0x8000_0000,
            0x0000_0001,
            0x807f_ffff,
            0x0080_0000,
            0x7f7f_ffff,
            0xff7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0xffc0_1234,
        ];
        let prog = program();
        for (n, &bits) in special.iter().enumerate() {
            let (mut x, mut a) = tiles(20 + n as u64);
            for r in 0..N {
                for c in r..N {
                    a[at(r, c)] = special[(r + c + n) % special.len()];
                }
            }
            x[at(9, 5)] = bits;
            x[at(0, 20)] = bits;
            a[at(22, 13)] = bits;
            let mut v = Vector::new();
            v.put_tile(A_ROW as usize, &x);
            v.put_tile(B_ROW as usize, &a);
            v.run(&prog).unwrap();
            let got = v.tile(OUT_ROW as usize);
            let want = model(&x, &a);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let nan = |b: u32| f32::from_bits(b).is_nan();
                assert!(
                    g == w || (nan(*g) && nan(*w)),
                    "{bits:#x} datum {i}: {g:#x} {w:#x}"
                );
            }
            for r in 0..9 {
                assert!(
                    f32::from_bits(got[at(r, 5)]).is_finite(),
                    "{bits:#x}: row {r}"
                );
            }
        }
    }

    /// The negative control broadcasts another column of `A`: its result is not the model's.
    #[test]
    fn the_wrong_lane_is_seen() {
        let (x, a) = tiles(7);
        probe_wrong_lane(true);
        let prog = program();
        probe_wrong_lane(false);
        let mut v = Vector::new();
        v.put_tile(A_ROW as usize, &x);
        v.put_tile(B_ROW as usize, &a);
        v.run(&prog).unwrap();
        assert_ne!(v.tile(OUT_ROW as usize), model(&x, &a));
    }
}
