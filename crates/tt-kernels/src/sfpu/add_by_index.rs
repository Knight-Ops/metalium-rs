//! Rows added in order into the rows that an index names, 32 additions a tile: the kernel of Burn's
//! `select_add` along rows ([`crate::tensor`]'s `select_add_rows`, an embedding's gradient).
//!
//! `C_ROW` holds 32 rows to add, `B_ROW`'s column 0 the I32 index of each, and `A_ROW` the table's row at each
//! index, as it was before any of them. The loop is `for i in 0..32 { table[index[i]] += c[i] }`. An index may repeat,
//! and only the card knows which, so a row cannot simply take its own addition.
//!
//! The program makes addition `i`, `i` ascending, to every row `j` from `i`'s group of four on whose index is
//! `i`'s. Rows of one index begin alike (`A` has the same row of the table for each), and the last of them is past
//! every addition of its index, so it takes them all, in order: it is the table's row after the loop, bit for bit.
//! Rows before it hold part of that sum, and nothing reads them: of equal indices `SCATTER_ROWS` writes the last.
//!
//! As in [`super::solve`], a row is spread down the four lane rows of a register by two transposes, its four blocks
//! of eight columns in `L0..L4`. Each addition is the one `SFPADD` of `kind::ADD`.

use super::kernel::{A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
use super::{Cond, Format, LReg, LoopPolicy, Program};
use tt_isa::isa::Instruction;

/// The rows a tile adds.
pub const N: usize = 32;

/// The `Dst` address of row group `g` (rows `4 g .. 4 g + 4`) of the eight-column block `block` (face column
/// `block / 2`, odd columns if `block` is odd) of the tile at `base`.
fn group_at(base: u32, g: usize, block: usize) -> u32 {
    let (g, block) = (g as u32, block as u32);
    base + 32 * (g / 4) + 16 * (block / 2) + 4 * (g % 4) + 2 * (block % 2)
}

/// The math program (see the module documentation) for a tile whose first `count` rows are to be added. The rows past
/// them hold anything, in all three tiles: none is added, though its index be a row's.
pub fn program(count: usize) -> Vec<Instruction> {
    assert!((1..=N).contains(&count), "{count} rows of a tile");
    adding(0..count)
}

/// Gate-only negative control of [`program`]: the additions in descending order.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn backwards_program() -> Vec<Instruction> {
    adding((0..N).rev())
}

/// [`program`], its additions in the order of `rows`.
fn adding(rows: impl Iterator<Item = usize>) -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    let held = [LReg::L0, LReg::L1, LReg::L2, LReg::L3];
    let (index, differs, x) = (LReg::L4, LReg::L5, LReg::L6);
    // Each row's index in all its lanes, in `B`'s tile; then each row's index in all of a register, in the spill's.
    p.broadcast_col0(B_ROW);
    for g in 0..N / 4 {
        for &r in &held {
            p.load(r, Format::Int32, group_at(B_ROW, g, 0));
        }
        p.transpose4();
        for (k, &r) in held.iter().enumerate() {
            p.store(r, Format::Int32, group_at(SPILL_ROW, g, k));
        }
    }
    for o in (0..64).step_by(4) {
        for half in [0, 2] {
            p.load(x, Format::Int32, A_ROW + o + half);
            p.store(x, Format::Int32, OUT_ROW + o + half);
        }
    }
    for i in rows {
        let (own, r) = (i / 4, i % 4);
        // Row `i` of each block, down the four lane rows of its register.
        for (block, &c) in held.iter().enumerate() {
            p.load(c, Format::Fp32, group_at(C_ROW, own, block));
        }
        p.transpose4();
        for (k, &c) in held.iter().enumerate() {
            if k != r {
                p.mov(held[r], c);
            }
        }
        p.transpose4();
        p.load(index, Format::Int32, group_at(SPILL_ROW, own, r));
        for g in own..N / 4 {
            p.load(differs, Format::Int32, group_at(B_ROW, g, 0));
            p.xor(index, differs);
            p.if_(Cond::Eq0(differs), |p| {
                for (block, &c) in held.iter().enumerate() {
                    let at = group_at(OUT_ROW, g, block);
                    p.load(x, Format::Fp32, at);
                    p.add(x, c, x);
                    p.store(x, Format::Fp32, at);
                }
            });
        }
    }
    p.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfpu::interp::Vector;

    fn at(r: usize, c: usize) -> usize {
        256 * (2 * (r / 16) + c / 16) + 16 * (r % 16) + c % 16
    }

    fn run(program: &[Instruction], a: &[u32], index: &[u32], c: &[u32]) -> Vec<u32> {
        let mut v = Vector::new();
        // Past column 0 an index tile holds anything.
        let mut b = vec![0xdead_beef; 1024];
        for (r, &i) in index.iter().enumerate() {
            b[at(r, 0)] = i;
        }
        v.put_tile(A_ROW as usize, a);
        v.put_tile(B_ROW as usize, &b);
        v.put_tile(C_ROW as usize, c);
        v.run(program).unwrap();
        v.tile(OUT_ROW as usize)
    }

    /// The loop, an addition at a time by `kind::ADD`'s own program: the table's rows after it, by index.
    fn in_turn(a: &[u32], index: &[u32], c: &[u32]) -> Vec<u32> {
        use crate::sfpu::ops::{program_for, Broadcast};
        let (_, add) = program_for(crate::kind::ADD, [0.0; 2], Broadcast::None).unwrap();
        let mut rows = a.to_vec();
        for i in 0..N {
            let (mut v, mut by) = (Vector::new(), vec![0u32; 1024]);
            for r in 0..N {
                for col in 0..N {
                    by[at(r, col)] = c[at(i, col)];
                }
            }
            v.put_tile(A_ROW as usize, &rows);
            v.put_tile(B_ROW as usize, &by);
            v.run(&add).unwrap();
            let sums = v.tile(OUT_ROW as usize);
            for j in (0..N).filter(|&j| index[j] == index[i]) {
                for col in 0..N {
                    rows[at(j, col)] = sums[at(j, col)];
                }
            }
        }
        rows
    }

    /// 32 indices below `most`, a table's rows at them, and rows to add: every sixteenth datum one of the
    /// numbers that an addition treats apart.
    fn case(seed: u64, most: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        const APART: [u32; 10] = [
            0x8000_0000,
            0x0000_0000,
            0x0000_0001,
            0x807f_ffff,
            0x0080_0000,
            0x7f7f_ffff,
            0xff7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_1234,
        ];
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u32
        };
        let index: Vec<u32> = (0..N).map(|_| next() % most).collect();
        let mut datum = || {
            let w = next();
            match w % 16 {
                0 => APART[(w >> 8) as usize % APART.len()],
                _ => ((w >> 8) as f32 / (1u32 << 22) as f32 - 2.0).to_bits(),
            }
        };
        let table: Vec<u32> = (0..most as usize * N).map(|_| datum()).collect();
        let (mut a, mut c) = (vec![0u32; 1024], vec![0u32; 1024]);
        for r in 0..N {
            for col in 0..N {
                a[at(r, col)] = table[index[r] as usize * N + col];
                c[at(r, col)] = datum();
            }
        }
        (a, index, c)
    }

    /// The last row of each index.
    fn last_of(index: &[u32]) -> impl Iterator<Item = usize> + '_ {
        (0..N).filter(|&j| !index[j + 1..].contains(&index[j]))
    }

    #[test]
    fn the_last_row_of_an_index_is_the_loops() {
        let prog = program(N);
        // A tile loop's body, with the few instructions the kernel puts around it.
        assert!(prog.len() + 16 < 1 << tt_isa::mailbox::loops::LEN_BITS);
        // One row over and over, a few, mostly different ones, and the largest indices there are.
        for (seed, most) in [(1, 1), (2, 2), (3, 5), (4, 20), (5, 400)] {
            let (a, mut index, c) = case(seed, most);
            if most == 5 {
                index.iter_mut().for_each(|i| *i = i32::MAX as u32 - *i);
            }
            let (got, want) = (run(&prog, &a, &index, &c), in_turn(&a, &index, &c));
            for j in last_of(&index) {
                for col in 0..N {
                    let (g, w) = (got[at(j, col)], want[at(j, col)]);
                    assert_eq!(g, w, "{most} rows, ({j}, {col}): {g:#x} {w:#x}");
                }
            }
        }
    }

    /// A tile with fewer rows: those past them are not added, though they name the same row.
    #[test]
    fn rows_past_the_count_add_nothing() {
        for count in 1..N {
            let (a, mut index, c) = case(7, 1);
            index.iter_mut().for_each(|i| *i = 0);
            let got = run(&program(count), &a, &index, &c);
            // The same with the rows past them named apart.
            let mut own = index.clone();
            own[count..].iter_mut().for_each(|i| *i = 1);
            let want = in_turn(&a, &own, &c);
            let past = run(&program(N), &a, &index, &c);
            let row = |tile: &[u32]| {
                (0..N)
                    .map(|col| tile[at(count - 1, col)])
                    .collect::<Vec<_>>()
            };
            assert_eq!(row(&got), row(&want), "{count} rows");
            // The control: the whole tile's program adds the rest of the last group to it.
            assert_eq!(row(&past) == row(&want), count % 4 == 0, "{count} rows");
        }
    }

    /// The control: the same additions in the other order round otherwise.
    #[test]
    fn the_additions_backwards_are_not_the_loop() {
        let (a, index, c) = case(6, 3);
        let (got, want) = (
            run(&backwards_program(), &a, &index, &c),
            in_turn(&a, &index, &c),
        );
        let same = |j: usize| (0..N).all(|col| got[at(j, col)] == want[at(j, col)]);
        assert!(last_of(&index).all(|j| !same(j)));
    }
}
