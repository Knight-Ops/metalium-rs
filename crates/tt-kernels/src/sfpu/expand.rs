//! A row's bits, one a block of positions, as its mask over the positions: each bit on its block's `block`
//! positions, and every position from the row's count on.
//!
//! The bits lie 32 to a word, a word a column of an I32 matrix (`crate::sfpu::choose::math`' result), the
//! counts in an I32 `[rows, 1]`. One word is `block` tiles of the mask. Its lane row holds the word in every lane, so a
//! lane finds its own bit by a shift, and its column is past the count where `count - 1 - column` is negative.

use tt_isa::isa::Bits;

use super::{Cond, Format, LReg, LoopPolicy, Program};
use crate::code::{Code, Loop};
use crate::datapath::{addr_mod_entry, thread_entry, CLEAR_DST_RWC};

/// The positions a bit may stand for: the mask tiles of one word, which share `Dst` with the operands.
pub(crate) const BLOCKS: [usize; 2] = [2, 4];

/// Rows of `Dst` a tile takes.
const TILE: u32 = 64;

/// Where the kernel keeps its tiles in `Dst`.
pub(crate) mod rows {
    use super::TILE;
    /// A word's tiles of the mask.
    pub(crate) const MASK: u32 = 0;
    pub(crate) const WORDS: u32 = 4 * TILE;
    /// The rows' counts, then [`super::counts`]' result.
    pub(crate) const COUNTS: u32 = 5 * TILE;
    /// The first position of the kernel's first word, in every datum but the first.
    pub(crate) const FIRST: u32 = 6 * TILE;
}

const INT: Format = Format::Int32;

/// Steps `Dst` by a group of four rows.
const GROUP_MOD: u32 = 6;

/// Twice the lane, `-(twice the lane) / block`, and 1: what [`counts`] sets and [`word`] uses.
const LANE_2: LReg = LReg::L4;
const TO_BIT: LReg = LReg::L5;
const ONE: LReg = LReg::L7;

/// `r` of the lanes where `away` is zero into every lane of their rows.
fn spread(p: &mut Program, away: LReg, r: LReg) {
    p.if_(Cond::Ne0(away), |p| {
        for _ in 0..7 {
            p.rotate_row(r, r);
        }
    });
}

/// Before a kernel's words: the constants, and each row's count less the first position and twice the lane.
pub(crate) fn counts(block: usize) -> Code {
    assert!(BLOCKS.contains(&block), "{block} positions a bit");
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.raw(CLEAR_DST_RWC);
    p.raw(thread_entry(addr_mod_entry(GROUP_MOD as usize).dst_incr, 4));
    p.loadi_bits(ONE, 14);
    p.and(LReg::LANE_X2, ONE, LANE_2);
    p.loadi_bits(ONE, block.ilog2().wrapping_neg());
    p.mov(LANE_2, TO_BIT);
    p.shr_by(ONE, TO_BIT);
    p.isub_from(LReg::ZERO, TO_BIT);
    p.loadi_bits(ONE, 1);
    p.load(LReg::L3, INT, rows::FIRST + 4);
    for group in [0, 4, 8, 12, 32, 36, 40, 44] {
        let at = rows::COUNTS + group;
        p.load(LReg::L0, INT, at);
        spread(&mut p, LANE_2, LReg::L0);
        p.mov(LReg::L3, LReg::L1);
        p.isub_from(LReg::L0, LReg::L1);
        p.mov(LANE_2, LReg::L0);
        p.isub_from(LReg::L1, LReg::L0);
        p.store(LReg::L0, INT, at);
    }
    Code::plain(p.finish())
}

/// The mask's tiles of the word in column `col` of the words' tile, the kernel's `n`-th, at [`rows::MASK`].
pub(crate) fn word(block: usize, col: usize, n: usize) -> Code {
    assert!(col < 32, "column {col} of a tile");
    let (bits, left, flag, past, shift) = (LReg::L0, LReg::L3, LReg::L1, LReg::L2, LReg::L6);
    let col = col as u32;
    let from = rows::WORDS + col / 16 * 16 + col % 2 * 2;
    let lane = (col % 16 / 2) as i32;
    let a_half = (16 / block) as i32;
    let halves = 2 * block as u32;
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.ins.clear();
    // A group of four rows of the upper faces and its like in the lower ones, which the last store steps past.
    for top in [0, 32] {
        p.load(bits, INT, from + top);
        p.iadd_imm(LANE_2, -2 * lane, shift);
        spread(&mut p, shift, bits);
        p.loadi_bits(shift, 31u32.wrapping_neg());
        p.load(left, INT, rows::COUNTS + top);
        if n > 0 {
            p.iadd_imm(left, -((32 * block * n) as i32), left);
        }
        for h in 0..halves {
            let at = rows::MASK + TILE * (h / 2) + 16 * (h % 2) + top;
            // Every bit but the block's own is cut off; a position past the count has the sign set.
            p.mov(bits, flag);
            p.shr_by(TO_BIT, flag);
            p.and(flag, ONE, flag);
            let next = if h + 1 < halves { -a_half } else { 32 - a_half };
            p.iadd_imm(TO_BIT, next, TO_BIT);
            for odd in 0..2 {
                p.iadd_imm(left, -1 - odd, past);
                p.shr_by(shift, past);
                p.or(flag, past, flag);
                let last = top > 0 && h + 1 == halves && odd == 1;
                let step = if last {
                    Bits::of::<GROUP_MOD>()
                } else {
                    Bits::ZERO
                };
                p.store_stepping(flag, INT, at + 2 * odd as u32, step);
            }
            p.iadd_imm(left, -16, left);
        }
    }
    let ins = p.finish();
    Code::plain(vec![CLEAR_DST_RWC])
        .then(Code {
            loops: vec![Loop {
                start: 0,
                len: ins.len() as u32,
                count: 4,
            }],
            ins,
        })
        .then(Code::plain(vec![CLEAR_DST_RWC]))
}

/// What [`counts`] and [`word`] make of a row: whether each of its `bits.len() * block` positions is masked.
pub fn reference(bits: &[bool], count: usize, block: usize) -> Vec<bool> {
    (0..bits.len() * block)
        .map(|p| bits[p / block] || p >= count)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::interp::Vector;
    use super::*;

    /// Where row `r`, column `c` of a tile lies in it.
    fn datum(r: usize, c: usize) -> usize {
        r / 16 * 512 + c / 16 * 256 + r % 16 * 16 + c % 16
    }

    /// The mask's rows a kernel makes of `words` (32 rows), its first in column `col` of a tile, `first` the first
    /// position.
    fn run(
        words: &[Vec<u32>],
        counts_of: &[usize],
        [block, col, first]: [usize; 3],
    ) -> Vec<Vec<u32>> {
        let mut tile = vec![0xdead_beef; 1024];
        let mut seen = vec![0x1234_5678; 1024];
        for r in 0..32 {
            for (i, &w) in words[r].iter().enumerate() {
                tile[datum(r, col + i)] = w;
            }
            seen[datum(r, 0)] = counts_of[r] as u32;
        }
        let mut base = vec![first as u32; 1024];
        base[0] = 77;
        let mut v = Vector::new();
        v.put_tile(rows::WORDS as usize, &tile);
        v.put_tile(rows::COUNTS as usize, &seen);
        v.put_tile(rows::FIRST as usize, &base);
        v.run(&counts(block).expand()).unwrap();
        let mut out = vec![Vec::new(); 32];
        for n in 0..words[0].len() {
            v.run(&word(block, col + n, n).expand()).unwrap();
            for t in 0..block {
                let made = v.tile(rows::MASK as usize + 64 * t);
                for (r, row) in out.iter_mut().enumerate() {
                    row.extend((0..32).map(|c| made[datum(r, c)]));
                }
            }
        }
        out
    }

    fn noise(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        }
    }

    #[test]
    fn each_bit_covers_its_block_and_the_count_ends_the_row() {
        for block in BLOCKS {
            for (col, first) in [
                (0, 0),
                (4, 512),
                (13, 8 * 32 * block),
                (28, 9216 - 128 * block),
            ] {
                let mut next = noise(col as u32 + 99);
                let n = 4;
                let words: Vec<Vec<u32>> = (0..32)
                    .map(|r| match r {
                        0 => vec![0; n],
                        1 => vec![u32::MAX; n],
                        _ => (0..n).map(|_| next()).collect(),
                    })
                    .collect();
                let span = 32 * block * n;
                // Ends before the kernel's positions, in each tile of them, at their ends and past them.
                let counts_of: Vec<usize> = (0..32)
                    .map(|r| (first + r * 29 * span / 800).saturating_sub(r % 3))
                    .collect();
                let made = run(&words, &counts_of, [block, col, first]);
                for r in 0..32 {
                    let bits: Vec<bool> = (0..32 * n)
                        .map(|b| words[r][b / 32] >> (b % 32) & 1 == 1)
                        .collect();
                    let left = counts_of[r].saturating_sub(first);
                    let want: Vec<u32> = reference(&bits, left, block)
                        .into_iter()
                        .map(u32::from)
                        .collect();
                    assert_eq!(made[r], want, "block {block}, column {col}, row {r}");
                }
            }
        }
    }

    /// A word read one column over is another mask.
    #[test]
    fn the_word_beside_is_caught() {
        let mut next = noise(5);
        let words: Vec<Vec<u32>> = (0..32).map(|_| vec![next(), next()]).collect();
        let shifted: Vec<Vec<u32>> = words.iter().map(|w| vec![w[1], w[0]]).collect();
        let (counts_of, at) = (vec![4096; 32], [4, 0, 0]);
        assert_ne!(run(&words, &counts_of, at), run(&shifted, &counts_of, at));
    }
}
