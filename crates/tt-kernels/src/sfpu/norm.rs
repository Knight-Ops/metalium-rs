//! RMSNorm's statistic in one kernel (`docs/guide/kernel-fusion.md`): each row's
//! `sqrt(mean(x x) + eps)` over its columns, bit for bit the ops Burn composes it from on
//! `TtBackend` -- `MUL(x, x)`, the sum over columns, `MUL_SCALAR(1/n)`, `ADD_SCALAR(eps)` and
//! `SQRT` -- as the `[rows, 1]` tensor those leave, with none of their intermediate tensors. The
//! division by it stays `DIV`'s own op, which spreads a row's tiles over the units.
//!
//! A reduction's kernel (`sfpu::reduce`, one output tile a tile row) with two changes:
//!
//! 1. **The sum of squares**: each tile squared in `Dst` as it is accumulated
//!    ([`super::reduce::accumulate_squares`]), in the order a sum over columns adds `MUL(x, x)`'s
//!    tiles, then folded ([`super::reduce::finish`]).
//! 2. **The statistic** ([`statistic`]): `MUL_SCALAR`'s, `ADD_SCALAR`'s and `SQRT`'s bodies on
//!    the folded sums, lanewise, before the packer writes them. The fold leaves each lane its own
//!    rounding of the row's sum; the separate ops compute every lane too, and `DIV`'s column
//!    broadcast reads column 0's, so lane for lane the same instructions give the same tensor.
//!
//! A tile row with fewer than 32 rows (a decode step's `[1, n]`) runs all three over only the
//! row groups its rows occupy ([`super::reduce::row_offsets`]: one of eight for one row). No
//! value moves between rows, so the rows computed are the same bits; the output's other rows
//! are whatever `Dst` held, padding, as the output claims (`Pad::Undefined`).
//!
//! **Why not the division too.** A first version divided in the same kernel, the row's tiles
//! unpacked a second time: 640 us a 2048-wide norm on silicon, against 106 us for the five ops.
//! `DIV`'s body is too long for the replay buffer, so each of its instructions is pushed from
//! the role program, and one unit pushed all 64 tiles' (`performance-log.md`, 2026-10-16).

use tt_isa::isa::Instruction;

use super::kernel::OUT_ROW;
use super::ops::{greater_fill_in_place, sqrt_program, Root};
use super::reduce::{
    accumulate_rows, accumulate_squares, accumulate_squares_in_order, finish_rows, Axis, ReduceOp,
};
use super::{Format, LReg, LoopPolicy, Program};
use crate::memo::Scalar;

/// Most tiles a row may have: its slots fit the data arena and its role programs a program
/// slot (gate below).
pub const MAX_TILES: usize = 128;

/// Whether a row of `cols` columns is one job.
pub fn fits(cols: usize) -> bool {
    (1..=MAX_TILES).contains(&cols.div_ceil(32))
}

/// The tiles of a row one job of a split statistic squares and sums ([`math_part`]). Part of the
/// result, as the order of a sum is, so fixed by the shape and not by the card's units.
pub const PART_TILES: usize = 16;

/// Whether a row of `cols` columns takes a split statistic: whole tiles, more of them than one
/// job takes ([`fits`]), and no more parts than one job does.
pub fn splits(cols: usize) -> bool {
    cols % 32 == 0 && !fits(cols) && (cols / 32).div_ceil(PART_TILES) <= MAX_TILES
}

/// What a row's statistic is, from the folded sum `s` of its `n` columns' squares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Statistic {
    /// `sqrt(s (1/n) + eps)`: RMSNorm's (`MUL_SCALAR(1/n)`, `ADD_SCALAR(eps)`, `SQRT`).
    Rms { eps: f32 },
    /// `1 / sqrt(s (1/n) + eps)`: what an RMSNorm written as a product multiplies its row by
    /// ([`Statistic::Rms`]'s ops, then `RECIP`).
    InverseRms { eps: f32 },
    /// `min(scale / (sqrt(s) + eps), cap)`: an L2 clip's factor (`x min(t / (|x| + eps), 1)`,
    /// Inkling's `Inkling2LoopL2Clip`), as Burn composes it on `Tt` -- `SQRT`, `ADD_SCALAR(eps)`,
    /// `RECIP`, `MUL_SCALAR(scale)`, and `clamp_max(cap)` as burn-fusion lowers it, `GT_S(cap)`
    /// and `MASK_FILL(cap)` (a NaN kept, [`super::ops::greater_fill_in_place`]).
    L2Clip { eps: f32, scale: f32, cap: f32 },
}

/// A [`Statistic`] as a part of a key: its numbers by their bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum StatisticKey {
    Rms {
        eps: Scalar,
    },
    InverseRms {
        eps: Scalar,
    },
    L2Clip {
        eps: Scalar,
        scale: Scalar,
        cap: Scalar,
    },
}

impl From<Statistic> for StatisticKey {
    fn from(stat: Statistic) -> Self {
        match stat {
            Statistic::Rms { eps } => StatisticKey::Rms { eps: eps.into() },
            Statistic::InverseRms { eps } => StatisticKey::InverseRms { eps: eps.into() },
            Statistic::L2Clip { eps, scale, cap } => StatisticKey::L2Clip {
                eps: eps.into(),
                scale: scale.into(),
                cap: cap.into(),
            },
        }
    }
}

impl StatisticKey {
    pub(crate) fn get(self) -> Statistic {
        match self {
            StatisticKey::Rms { eps } => Statistic::Rms { eps: eps.get() },
            StatisticKey::InverseRms { eps } => Statistic::InverseRms { eps: eps.get() },
            StatisticKey::L2Clip { eps, scale, cap } => Statistic::L2Clip {
                eps: eps.get(),
                scale: scale.get(),
                cap: cap.get(),
            },
        }
    }
}

/// The statistic of `n` columns, in place on the folded sums at `OUT_ROW`:
/// `sqrt(sum (1/n) + eps)`, every lane of the row groups of the tile's first `rows` rows.
pub fn statistic(n: usize, eps: f32, rows: u32) -> Vec<Instruction> {
    statistic_of(n, Statistic::Rms { eps }, rows)
}

/// [`statistic`] of any [`Statistic`]: each op's body on the folded sums, lanewise, its result
/// where the next loads it from, stored at the four lanes `reduce::finish` stores each sum at.
pub fn statistic_of(n: usize, stat: Statistic, rows: u32) -> Vec<Instruction> {
    let (l0, l2, l3, l7) = (LReg::L0, LReg::L2, LReg::L3, LReg::L7);
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    let (eps, inverse) = match stat {
        Statistic::Rms { eps } => (eps, false),
        Statistic::InverseRms { eps } => (eps, true),
        Statistic::L2Clip { eps, scale, cap } => {
            for lower in [0, 32] {
                for g in 0..4 {
                    if lower / 2 + 4 * g >= rows {
                        continue;
                    }
                    let (left, right) = (lower + 4 * g, lower + 16 + 4 * g);
                    p.load(l0, Format::Fp32, OUT_ROW + left);
                    // `SQRT`, `ADD_SCALAR`, `RECIP` (`kind_sfpu::RECIP`'s body), `MUL_SCALAR`.
                    sqrt_program(&mut p, l0, l7, Root::Square);
                    p.mov(l7, l0);
                    p.loadi(l3, eps);
                    p.add(l0, l3, l2);
                    p.mov(l2, l0);
                    p.loadi_bits(LReg::L6, f32::MAX.to_bits());
                    p.recip(l0, l2, l3, LReg::L4, LReg::L6);
                    p.mov(l2, l0);
                    p.loadi(l3, scale);
                    p.mul(l0, l3, l2);
                    // Stored as `MUL_SCALAR` stores it, the clamp on its raw bits, and those
                    // bits copied to the other three lanes (one register stored them all).
                    p.store(l2, Format::Fp32, OUT_ROW + left);
                    greater_fill_in_place(&mut p, cap, OUT_ROW + left);
                    p.load(l0, Format::Int32, OUT_ROW + left);
                    for a in [left | 2, right, right | 2] {
                        p.store(l0, Format::Int32, OUT_ROW + a);
                    }
                }
            }
            return p.finish();
        }
    };
    // The scalars as `float_mean_dim` and `float_add_scalar` give them.
    let inv = 1.0 / n as f32;
    // Tensor rows 0..16 are in faces 0 and 1, 16..32 in faces 2 and 3; a group of four rows in
    // each, its even columns at `left`, its odd at `left | 2` (`reduce::finish` stores the same
    // lanes at all four).
    for lower in [0, 32] {
        for g in 0..4 {
            if lower / 2 + 4 * g >= rows {
                continue;
            }
            let (left, right) = (lower + 4 * g, lower + 16 + 4 * g);
            p.load(l0, Format::Fp32, OUT_ROW + left);
            // `MUL_SCALAR`, `ADD_SCALAR`, `SQRT`: each op's body, its result where the next
            // loads it from.
            p.loadi(l3, inv);
            p.mul(l0, l3, l2);
            p.mov(l2, l0);
            p.loadi(l3, eps);
            p.add(l0, l3, l2);
            p.mov(l2, l0);
            sqrt_program(&mut p, l0, l7, Root::Square);
            let made = match inverse {
                false => l7,
                true => {
                    // `RECIP` (`kind_sfpu::RECIP`'s body).
                    p.mov(l7, l0);
                    p.loadi_bits(LReg::L6, f32::MAX.to_bits());
                    p.recip(l0, l2, l3, LReg::L4, LReg::L6);
                    l2
                }
            };
            for a in [left, left | 2, right, right | 2] {
                p.store(made, Format::Fp32, OUT_ROW + a);
            }
        }
    }
    p.finish()
}

/// The math programs of a tile row of `rows` rows and `per` tiles, whose last has `valid`
/// columns: each tile's sum-of-squares program in order, then the fold and the statistic as one
/// finishing program (`sfpu::reduce::roles` runs them).
pub fn math(
    per: usize,
    valid: u32,
    eps: f32,
    rows: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    math_of(per, valid, Statistic::Rms { eps }, rows)
}

/// [`math`] of any [`Statistic`].
pub fn math_of(
    per: usize,
    valid: u32,
    stat: Statistic,
    rows: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    let cols = (per - 1) * 32 + valid as usize;
    let masked = valid < 32;
    let squares = (0..per)
        .map(|n| accumulate_squares(n == 0, (n + 1 == per && masked).then_some(valid), rows))
        .collect();
    let mut fin = finish_rows(ReduceOp::Sum, Axis::Cols, rows);
    fin.extend(statistic_of(cols, stat, rows));
    (squares, fin)
}

/// One part of a split statistic ([`splits`]): `tiles` whole tiles' squares summed, tile by tile,
/// into one tile, its 32 columns not folded. [`math_of_parts`] reads the parts of a row.
pub fn math_part(tiles: usize, rows: u32) -> Vec<Vec<Instruction>> {
    (0..tiles)
        .map(|n| accumulate_squares(n == 0, None, rows))
        .collect()
}

/// The statistic of a row of `cols` columns from its `parts` parts' sums ([`math_part`]), added in
/// order, then folded as [`math_of`] folds: the same squares as an unsplit row's, added in the
/// order of the parts, so equal to it within the rounding of the sum and not bit for bit.
pub fn math_of_parts(
    parts: usize,
    cols: usize,
    stat: Statistic,
    rows: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    let sums = (0..parts).map(|n| accumulate_rows(n == 0, rows)).collect();
    let mut fin = finish_rows(ReduceOp::Sum, Axis::Cols, rows);
    fin.extend(statistic_of(cols, stat, rows));
    (sums, fin)
}

/// [`math`] for one row of `cols` (whole tiles) laid out `[cols / 32, 32]`
/// (`tensor::pack_row`): its `cols / 1024` tiles' squares summed down their rows in order
/// ([`accumulate_squares_in_order`]), then row 0 folded and the statistic. The same sums in the
/// same order as [`math`]'s over the row's `cols / 32` tiles, so the same bits, from an
/// entry a packed tile where the row takes one a tile.
pub fn math_packed(cols: usize, eps: f32) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    assert!(
        cols % 32 == 0 && cols > 0,
        "a packed row is whole tiles, not {cols} columns"
    );
    let rows = cols / 32;
    let tiles = rows.div_ceil(32);
    let squares = (0..tiles)
        .map(|n| accumulate_squares_in_order(n == 0, (rows - 32 * n).min(32) as u32))
        .collect();
    let mut fin = finish_rows(ReduceOp::Sum, Axis::Cols, 1);
    fin.extend(statistic(cols, eps, 1));
    (squares, fin)
}

/// What the device computes for `x` (`[rows, cols]`, row-major): `[rows]`, each row's
/// statistic as column 0 holds it, the same programs run by the interpreter over each tile row.
/// Padding is a NaN, which no row's statistic may see.
pub fn reference(x: &[f32], rows: usize, cols: usize, eps: f32) -> Vec<f32> {
    reference_with(x, rows, cols, Statistic::Rms { eps }, |r| r)
}

/// [`reference`] of any [`Statistic`].
#[cfg(test)]
pub fn reference_of(x: &[f32], rows: usize, cols: usize, stat: Statistic) -> Vec<f32> {
    reference_with(x, rows, cols, stat, |r| r)
}

/// [`reference()`], each tile row's programs made for `programmed(r)` rows where it has `r`.
fn reference_with(
    x: &[f32],
    rows: usize,
    cols: usize,
    stat: Statistic,
    programmed: impl Fn(u32) -> u32,
) -> Vec<f32> {
    use super::interp::Vector;
    use tt_isa::dm::face_index;
    let (rt, per) = (rows.div_ceil(32), cols.div_ceil(32));
    let valid = match cols % 32 {
        0 => 32,
        v => v as u32,
    };
    let tile = |i: usize, j: usize| -> Vec<u32> {
        let mut t = vec![0x7fc0_dead_u32; 1024];
        for r in 0..32 {
            for c in 0..32 {
                let (gr, gc) = (32 * i + r, 32 * j + c);
                if gr < rows && gc < cols {
                    t[face_index(r, c)] = x[gr * cols + gc].to_bits();
                }
            }
        }
        t
    };
    let mut out = Vec::with_capacity(rows);
    for i in 0..rt {
        let (squares, fin) = math_of(per, valid, stat, programmed((rows - 32 * i).min(32) as u32));
        let mut v = Vector::new();
        for (j, program) in squares.iter().enumerate() {
            v.put_tile(super::kernel::A_ROW as usize, &tile(i, j));
            v.run(program)
                .unwrap_or_else(|e| panic!("sum of squares: {e}"));
        }
        v.run(&fin).unwrap_or_else(|e| panic!("statistic: {e}"));
        let t = v.tile(OUT_ROW as usize);
        for r in 0..32.min(rows - 32 * i) {
            out.push(f32::from_bits(t[face_index(r, 0)]));
        }
    }
    out
}

/// What the device computes for `x` by a split statistic ([`splits`]): each part's program, then
/// the parts', run by the interpreter over each tile row. Padding rows are NaN.
pub fn reference_split(x: &[f32], rows: usize, cols: usize, stat: Statistic) -> Vec<f32> {
    use super::interp::Vector;
    use tt_isa::dm::face_index;
    assert!(cols % 32 == 0 && x.len() == rows * cols);
    let per = cols / 32;
    let mut out = Vec::with_capacity(rows);
    for i in 0..rows.div_ceil(32) {
        let held = 32.min(rows - 32 * i);
        let mut parts = Vec::new();
        for first in (0..per).step_by(PART_TILES) {
            let tiles = PART_TILES.min(per - first);
            let mut v = Vector::new();
            for (n, program) in math_part(tiles, held as u32).iter().enumerate() {
                let mut t = vec![0x7fc0_dead_u32; 1024];
                for r in 0..held {
                    for c in 0..32 {
                        let at = (32 * i + r) * cols + 32 * (first + n) + c;
                        t[face_index(r, c)] = x[at].to_bits();
                    }
                }
                v.put_tile(super::kernel::A_ROW as usize, &t);
                v.run(program).unwrap_or_else(|e| panic!("a part: {e}"));
            }
            parts.push(v.tile(OUT_ROW as usize));
        }
        let (sums, fin) = math_of_parts(parts.len(), cols, stat, held as u32);
        let mut v = Vector::new();
        for (part, program) in parts.iter().zip(&sums) {
            v.put_tile(super::kernel::A_ROW as usize, part);
            v.run(program).unwrap_or_else(|e| panic!("the parts: {e}"));
        }
        v.run(&fin).unwrap_or_else(|e| panic!("statistic: {e}"));
        let t = v.tile(OUT_ROW as usize);
        out.extend((0..held).map(|r| f32::from_bits(t[face_index(r, 0)])));
    }
    out
}

/// What the device computes for one row `x` of whole tiles from its packed layout
/// ([`math_packed`]): the statistic as column 0 holds it, the packed tiles built as
/// `tensor::pack_row` lays them (row `kk` the row's columns `32 kk..32 kk + 32`), their unused
/// rows NaN.
pub fn reference_packed(x: &[f32], eps: f32) -> f32 {
    use super::interp::Vector;
    use tt_isa::dm::face_index;
    let cols = x.len();
    let (squares, fin) = math_packed(cols, eps);
    let mut v = Vector::new();
    for (n, program) in squares.iter().enumerate() {
        let mut t = vec![0x7fc0_dead_u32; 1024];
        for r in 0..32 {
            let kk = 32 * n + r;
            for c in 0..32 {
                if kk * 32 + c < cols {
                    t[face_index(r, c)] = x[kk * 32 + c].to_bits();
                }
            }
        }
        v.put_tile(super::kernel::A_ROW as usize, &t);
        v.run(program)
            .unwrap_or_else(|e| panic!("packed sum of squares: {e}"));
    }
    v.run(&fin).unwrap_or_else(|e| panic!("statistic: {e}"));
    f32::from_bits(v.tile(OUT_ROW as usize)[face_index(0, 0)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kind;
    use crate::sfpu::ops::{kind_sfpu, reference as op};

    /// Every special value among ordinary ones of several magnitudes, and a row of zeros.
    fn values(rows: usize, cols: usize, seed: u32) -> Vec<f32> {
        const SPECIAL: [u32; 10] = [
            0x0000_0000,
            0x8000_0000,
            0x0000_0001,
            0x807f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7fc1_2345,
            0x7f7f_ffff,
            0x1f80_0000,
            0x6080_0000,
        ];
        let mut s = seed | 1;
        (0..rows * cols)
            .map(|i| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let (r, c) = (i / cols, i % cols);
                if r == 1 {
                    // A row of signed zeros.
                    return if c % 2 == 0 { 0.0 } else { -0.0 };
                }
                // Rows 2 and 3 carry one special value each; the rest are ordinary.
                if (r == 2 || r == 3) && c == (s as usize >> 8) % cols {
                    return f32::from_bits(SPECIAL[(s >> 4) as usize % SPECIAL.len()]);
                }
                if r == 4 && c % 7 == 3 {
                    return f32::from_bits(SPECIAL[c % SPECIAL.len()]);
                }
                let scale = [1.0e-3f32, 1.0, 37.0, 1.0e4][r % 4];
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale
            })
            .collect()
    }

    /// The composition the kernel replaces, each op's own program on the interpreter.
    fn composed(x: &[f32], rows: usize, cols: usize, eps: f32) -> Vec<f32> {
        let squares = op(kind::MUL, 0.0, x, Some(x), rows, cols);
        let sums = super::super::reduce::reference(ReduceOp::Sum, Axis::Cols, &squares, rows, cols);
        let mean = op(kind::MUL_SCALAR, 1.0 / cols as f32, &sums, None, rows, 1);
        let shifted = op(kind::ADD_SCALAR, eps, &mean, None, rows, 1);
        op(kind_sfpu::SQRT, 0.0, &shifted, None, rows, 1)
    }

    /// The L2 clip's factor as `Tt` composes it, each op's own program on the interpreter.
    fn composed_clip(x: &[f32], rows: usize, cols: usize, [eps, scale, cap]: [f32; 3]) -> Vec<f32> {
        let squares = op(kind::MUL, 0.0, x, Some(x), rows, cols);
        let sums = super::super::reduce::reference(ReduceOp::Sum, Axis::Cols, &squares, rows, cols);
        let norm = op(kind_sfpu::SQRT, 0.0, &sums, None, rows, 1);
        let shifted = op(kind::ADD_SCALAR, eps, &norm, None, rows, 1);
        let inv = op(kind_sfpu::RECIP, 0.0, &shifted, None, rows, 1);
        let factor = op(kind::MUL_SCALAR, scale, &inv, None, rows, 1);
        let over = op(kind_sfpu::GT_S, cap, &factor, None, rows, 1);
        op(kind_sfpu::MASK_FILL, cap, &factor, Some(&over), rows, 1)
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// A split statistic is the exact one within the rounding of its sum: the squares are all
    /// positive, so a sum of `n` of them in any order is within `n - 1` roundings of the exact sum,
    /// and the longest chain here is a part's tiles, the parts and the 32 columns' fold. The square
    /// root halves that, and the statistic's own steps (the mean, epsilon, the root) add at most
    /// four units more. A part left out moves it far past that.
    #[test]
    fn a_split_statistic_is_the_exact_one_within_its_sum_s_rounding() {
        let cols = 32 * 208;
        assert!(splits(cols) && !splits(4096) && !splits(cols + 1));
        for rows in [1, 5, 32, 37] {
            let x: Vec<f32> = values(rows, cols, 7)
                .into_iter()
                .map(|v| {
                    if v.is_finite() && v.abs() < 1e6 {
                        v
                    } else {
                        1.5
                    }
                })
                .collect();
            let got = reference_split(&x, rows, cols, Statistic::Rms { eps: 1e-5 });
            let steps = PART_TILES + (cols / 32).div_ceil(PART_TILES) + 32;
            let bound = (steps as f64 / 2.0 + 4.0) * f64::from(f32::EPSILON);
            for (r, &got) in got.iter().enumerate() {
                let row = &x[r * cols..(r + 1) * cols];
                let sum = |row: &[f32]| row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                let of = |sum: f64| (sum / cols as f64 + f64::from(1e-5f32)).sqrt();
                let want = of(sum(row));
                let off = (f64::from(got) - want).abs() / want;
                assert!(
                    off <= bound,
                    "row {r} of {rows}: {got} against {want}, {off:e}"
                );
                if sum(&row[..512]) > 0.0 {
                    let short = of(sum(&row[512..]));
                    assert!(
                        (short - want).abs() / want > bound,
                        "row {r}: a lost part passes"
                    );
                }
            }
        }
    }

    #[test]
    fn the_statistic_is_the_composed_ops_bit_for_bit() {
        for (rows, cols) in [
            (1, 64),
            (5, 37),
            (33, 96),
            (2, 576),
            (1, 2048),
            (3, 4096),
            (4, 64),
            (16, 40),
            (17, 64),
            (31, 33),
            (32, 64),
            (49, 70),
        ] {
            for eps in [1e-5f32, 1e-6] {
                let x = values(rows, cols, (rows * 1000 + cols) as u32);
                let want = composed(&x, rows, cols, eps);
                let got = reference(&x, rows, cols, eps);
                assert_eq!(bits(&got), bits(&want), "[{rows}, {cols}], eps {eps:e}");
            }
        }
    }

    /// The L2 clip's factor is the ops `Tt` composes it from, bit for bit: the shapes above and a
    /// decode step's heads (`[16, 64]`, `[4, 128]`), its thresholds (Inkling's `qk_clip` and
    /// `rel_clip` among them) with rows whose factor is clamped and rows whose is not, every
    /// special value (a row with a NaN or an infinity: its factor NaN, kept, or zero), a row of
    /// zeros (`1 / eps` times the threshold, clamped). Control: `CLAMP_MAX` in place of the
    /// lowered clamp gives other bits on the NaN rows.
    #[test]
    fn the_l2_clip_factor_is_the_composed_ops_bit_for_bit() {
        let mut nan_rows = 0;
        for (rows, cols) in [
            (1, 64),
            (5, 37),
            (16, 64),
            (4, 128),
            (33, 96),
            (2, 576),
            (17, 64),
            (31, 33),
            (32, 128),
        ] {
            for (eps, scale) in [(1e-6f32, 1.0f32), (1e-6, 8.0), (1e-6, 0.03), (1e-5, 150.0)] {
                let x = values(rows, cols, (rows * 1000 + cols) as u32);
                let stat = Statistic::L2Clip {
                    eps,
                    scale,
                    cap: 1.0,
                };
                let want = composed_clip(&x, rows, cols, [eps, scale, 1.0]);
                let got = reference_of(&x, rows, cols, stat);
                assert_eq!(bits(&got), bits(&want), "[{rows}, {cols}], {stat:?}");
                let clamped = {
                    let sums = op(kind::MUL, 0.0, &x, Some(&x), rows, cols);
                    let sums = super::super::reduce::reference(
                        ReduceOp::Sum,
                        Axis::Cols,
                        &sums,
                        rows,
                        cols,
                    );
                    let norm = op(kind_sfpu::SQRT, 0.0, &sums, None, rows, 1);
                    let shifted = op(kind::ADD_SCALAR, eps, &norm, None, rows, 1);
                    let inv = op(kind_sfpu::RECIP, 0.0, &shifted, None, rows, 1);
                    let factor = op(kind::MUL_SCALAR, scale, &inv, None, rows, 1);
                    op(kind_sfpu::CLAMP_MAX, 1.0, &factor, None, rows, 1)
                };
                nan_rows += got
                    .iter()
                    .zip(&clamped)
                    .filter(|(g, c)| g.to_bits() != c.to_bits())
                    .inspect(|(g, _)| assert!(g.is_nan(), "only a NaN factor differs"))
                    .count();
            }
        }
        assert!(nan_rows > 0, "control: no row's factor was a NaN");
    }

    /// Control: the gate sees the sum's order. Summing the same squares in another order (the
    /// row's tiles reversed) gives a different statistic somewhere.
    #[test]
    fn a_sum_in_another_order_differs() {
        let (rows, cols) = (8, 2048);
        let x = values(rows, cols, 9);
        let reversed: Vec<f32> = x
            .chunks(cols)
            .flat_map(|row| row.chunks(32).rev().flatten().copied().collect::<Vec<_>>())
            .collect();
        assert_ne!(
            bits(&reference(&x, rows, cols, 1e-5)),
            bits(&reference(&reversed, rows, cols, 1e-5)),
            "the order of the sum changed no bit"
        );
    }

    /// Control: the gate sees the row groups. The last tile row's programs made for one group
    /// of rows fewer than it has leave its last rows' statistic undone, at a group boundary, at a
    /// face boundary, and past a whole tile row.
    #[test]
    fn a_row_group_too_few_differs() {
        for (rows, programmed) in [(5, 4), (17, 16), (37, 4)] {
            let (cols, last) = (96, (rows - 1) % 32 + 1);
            let x = values(rows, cols, 7);
            let want = bits(&reference(&x, rows, cols, 1e-5));
            let got = bits(&reference_with(
                &x,
                rows,
                cols,
                Statistic::Rms { eps: 1e-5 },
                |r| {
                    if r == last as u32 {
                        programmed
                    } else {
                        r
                    }
                },
            ));
            let kept = rows - last + programmed as usize;
            assert_ne!(
                got, want,
                "{rows} rows, the last {last} programmed as {programmed}"
            );
            assert_eq!(
                got[..kept],
                want[..kept],
                "{rows} rows: the rows programmed still run"
            );
        }
    }

    /// The longest row's role programs fit a program slot, and its slots the arena.
    #[test]
    fn the_longest_row_fits() {
        use crate::sfpu::reduce::{plan_layout, roles};
        let (squares, fin) = math(MAX_TILES, 32, 1e-5, 32);
        let layout = plan_layout(1, MAX_TILES).unwrap();
        for (role, p) in roles(&layout, &squares, &fin).iter().enumerate() {
            assert!(
                p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize,
                "role {role}: {} instructions",
                p.len()
            );
        }
        assert!(fits(32 * MAX_TILES) && !fits(32 * MAX_TILES + 1));
    }

    /// A row's statistic from its packed layout is the row's, bit for bit, at widths of 18 to
    /// 256 tiles (one packed tile, several, a ragged last one) over ordinary values, signed
    /// zeros, every special value, and two NaNs of different payloads in one row. Control: the
    /// packed rows summed bottom to top differ, on a row whose sum the order changes.
    #[test]
    fn a_packed_row_s_statistic_is_the_row_s() {
        let mut differ = 0;
        for cols in [576usize, 1024, 1056, 2048, 4096, 8192] {
            let rows = values(5, cols, cols as u32);
            let mut cases: Vec<Vec<f32>> = rows.chunks(cols).map(<[f32]>::to_vec).collect();
            let mut two_nans = cases[0].clone();
            two_nans[3] = f32::from_bits(0x7fc1_2345);
            two_nans[cols - 5] = f32::from_bits(0xffa0_0001);
            cases.push(two_nans);
            for (i, x) in cases.iter().enumerate() {
                for eps in [1e-5f32, 1e-6] {
                    let want = reference(x, 1, cols, eps)[0];
                    let got = reference_packed(x, eps);
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{cols} columns, row {i}, eps {eps}"
                    );
                    if i == 0 {
                        // The first tile's squares `2^24`, the rest `1`: each `1` is lost
                        // added to `2^24`, and not when the ones come first.
                        let x: Vec<f32> = (0..cols)
                            .map(|k| if k < 32 { 4096.0 } else { 1.0 })
                            .collect();
                        let want = reference(&x, 1, cols, eps)[0];
                        assert_eq!(reference_packed(&x, eps).to_bits(), want.to_bits());
                        let reversed: Vec<f32> =
                            x.chunks(32).rev().flat_map(|c| c.iter().copied()).collect();
                        differ += usize::from(
                            reference_packed(&reversed, eps).to_bits() != want.to_bits(),
                        );
                    }
                }
            }
        }
        assert_eq!(
            differ,
            12,
            "control: reversed rows matched in {} of 12",
            12 - differ
        );
    }
}
