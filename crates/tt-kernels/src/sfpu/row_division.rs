//! Each row of a run of tiles divided by its root mean square, whose reciprocal is worked out once for the run.
//!
//! `kind_sfpu::DIV` by a column works a row's reciprocal out again in every row group of every tile. Here a run
//! first [holds](hold) each row's divisor and its reciprocal in `Dst` rows that no tile after it is unpacked to,
//! and every tile then [divides](by_held) by them: `DIV`'s operations on `DIV`'s values, less the ones that
//! cannot act on a root.

use super::kernel::SPILL_ROW;
use super::ops::divide;
use super::{Format, LReg, Program, Scope};
use crate::code::Code;

/// The `Dst` tiles the divisors and their reciprocals are held in, a row's the same in every column.
const DIVISOR: u32 = SPILL_ROW;
const RECIPROCAL: u32 = SPILL_ROW + 64;

/// Column 0 of the tile at `at`, a divisor a row, held with its reciprocal; the tile itself is written over.
///
/// A divisor is a square root of a float (`norm::Statistic::Rms`), so at most `2^64`, an infinity or a NaN.
/// `DIV` scales both its sides where the divisor is past `2^100`; of these that is the infinity alone, whose
/// quotients are the same zeros and NaNs without.
pub(crate) fn hold(at: u32, scope: Scope) -> Code {
    use LReg as R;
    let mut p = Program::over(scope);
    p.broadcast_col0(at);
    p.loadi_bits(R::L6, f32::MAX.to_bits());
    p.for_each_first_column_group(|p, o| {
        p.load(R::L1, Format::Fp32, at + o);
        p.recip(R::L1, R::L2, R::L3, R::L4, R::L6);
        for (value, tile) in [(R::L1, DIVISOR), (R::L2, RECIPROCAL)] {
            for columns in [0, 2, 16, 18] {
                p.store(value, Format::Int32, tile + o + columns);
            }
        }
    });
    p.finish_code()
}

/// The tile at `a_at` divided by the held divisors, to `out_at`.
pub(crate) fn by_held(a_at: u32, out_at: u32, scope: Scope) -> Code {
    use LReg as R;
    let mut p = Program::over(scope);
    p.loadi_bits(R::L7, f32::INFINITY.to_bits());
    p.for_each_row_group(64, |p, o| {
        p.load(R::L0, Format::Fp32, a_at + o);
        p.load(R::L1, Format::Int32, DIVISOR + o);
        p.load(R::L2, Format::Int32, RECIPROCAL + o);
        divide(p, [R::L0, R::L1], R::L2, R::L5, [R::L3, R::L4], R::L7);
        p.store(R::L5, Format::Fp32, out_at + o);
    });
    p.finish_code()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfpu::interp::Vector;
    use crate::sfpu::kernel::{A_ROW, B_ROW, OUT_ROW};
    use crate::sfpu::norm;
    use crate::sfpu::ops::{code_for_rows, kind_sfpu, Broadcast};

    const SPECIAL: [u32; 14] = [
        0x0000_0000, // zeros
        0x8000_0000,
        0x0000_0001, // subnormals
        0x807f_ffff,
        0x0080_0000, // the least normal
        0x3f80_0000, // one and its neighbours
        0x3f7f_ffff,
        0xbf80_0001,
        0x7f7f_ffff, // the greatest
        0xff7f_ffff,
        0x7f80_0000, // infinities
        0xff80_0000,
        0x7fc0_0000, // NaNs
        0xffc0_1234,
    ];

    /// A tile's datum of tensor row `r` and column `c`, in face order.
    fn at(r: usize, c: usize) -> usize {
        256 * (2 * (r / 16) + c / 16) + 16 * (r % 16) + c % 16
    }

    fn random(state: &mut u64) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 20) as u32
    }

    /// Any bits at all, a special value in every third.
    fn dividends(state: &mut u64) -> Vec<u32> {
        let datum = |i: usize| match i % 3 {
            0 => SPECIAL[(i / 3) % SPECIAL.len()],
            _ => random(state),
        };
        (0..1024).map(datum).collect()
    }

    /// `divisors` in column 0, and in the others what no quotient may depend on.
    fn column(divisors: &[u32; 32], state: &mut u64) -> Vec<u32> {
        let mut tile: Vec<u32> = (0..1024).map(|_| random(state)).collect();
        (0..32).for_each(|r| tile[at(r, 0)] = divisors[r]);
        tile
    }

    fn rows_of(tile: &[u32], rows: u32) -> Vec<u32> {
        let datums = (0..rows as usize).flat_map(|r| (0..32).map(move |c| at(r, c)));
        datums.map(|i| tile[i]).collect()
    }

    /// Three tiles divided by what one [`hold`] keeps, and each by `kind_sfpu::DIV` by the column.
    fn both(divisors: &[u32; 32], rows: u32, state: &mut u64) -> [Vec<u32>; 2] {
        let scope = Scope::rows(rows);
        let (_, div) = code_for_rows(kind_sfpu::DIV, [0.0; 2], Broadcast::Col, rows).unwrap();
        let (div, tile) = (div.expand(), by_held(A_ROW, OUT_ROW, scope).expand());
        let b = column(divisors, state);
        let mut run = Vector::new();
        run.put_tile(B_ROW as usize, &b);
        run.run(&hold(B_ROW, scope).expand()).unwrap();
        // Read no more.
        run.put_tile(B_ROW as usize, &dividends(state));
        let mut got = [Vec::new(), Vec::new()];
        for _ in 0..3 {
            let a = dividends(state);
            run.put_tile(A_ROW as usize, &a);
            run.run(&tile).unwrap();
            let mut whole = Vector::new();
            whole.put_tile(A_ROW as usize, &a);
            whole.put_tile(B_ROW as usize, &b);
            whole.run(&div).unwrap();
            for (got, v) in got.iter_mut().zip([&run, &whole]) {
                got.extend(rows_of(&v.tile(OUT_ROW as usize), rows));
            }
        }
        got
    }

    /// Divisors a root can be (up to `2^64`, every special one): each quotient `kind_sfpu::DIV`'s, every bit, for
    /// whole tiles and for a few rows of them.
    #[test]
    fn rows_divided_by_a_held_root_are_div_s_bit_for_bit() {
        let mut state = 0x2545_f491_4f6c_dd1d;
        for round in 0..24 {
            let divisors: [u32; 32] = std::array::from_fn(|r| match (r + round) % 3 {
                0 => SPECIAL[(r + round) / 3 % SPECIAL.len()],
                // Every exponent up to `2^63`'s.
                _ => random(&mut state) % (190 << 23),
            });
            let root = |b: u32| f32::from_bits(b).is_finite() && f32::from_bits(b).abs() > 2e19;
            let divisors = divisors.map(|b| if root(b) { 0x5f7f_ffff } else { b });
            for rows in [1, 7, 32] {
                let [held, div] = both(&divisors, rows, &mut state);
                assert_eq!(held, div, "round {round}, {rows} rows");
            }
        }
    }

    /// The control: the step left out is what keeps the quotients of divisors from `2^127`, whose reciprocals flush.
    #[test]
    fn a_divisor_past_every_root_is_not_div_s() {
        let mut state = 0x9e37_79b9_7f4a_7c15;
        let past: [u32; 32] = std::array::from_fn(|r| 0x7f00_0000 + ((r as u32) << 17));
        let [held, div] = both(&past, 32, &mut state);
        assert_ne!(held, div);
    }

    /// No mean square, whatever its sum and epsilon, has a finite root past `2^64`.
    #[test]
    fn a_statistic_is_a_root() {
        let sums: Vec<u32> = (0..1024u32)
            .map(|i| match SPECIAL.get(i as usize) {
                Some(&bits) => bits,
                None => f32::MAX.to_bits() - (i - 14) * 0x1_0001,
            })
            .collect();
        for (n, eps) in [1, 2048]
            .iter()
            .flat_map(|n| [0.0, 1e-6, f32::MAX].map(|e| (*n, e)))
        {
            let mut v = Vector::new();
            v.put_tile(OUT_ROW as usize, &sums);
            v.run(&norm::statistic(n, eps, 32)).unwrap();
            for root in v.tile(OUT_ROW as usize).iter().map(|&b| f32::from_bits(b)) {
                assert!(
                    !root.is_finite() || root.abs() <= 1.8446744e19,
                    "{root} of {n}, {eps}"
                );
            }
        }
    }
}
