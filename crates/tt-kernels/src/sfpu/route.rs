//! The three kernels of a grouped mixture-of-experts route table (`crate::route`), each one job over
//! whole numbers in 32-bit `Dst`.
//!
//! **An expert table** holds a number an expert, expert `e` at datum `e` of a tile: sixteen to a `Dst` row, so
//! four rows are 64 experts, the even ones a vector and the odd ones the next, and vector `v` lies at row `2 v`.
//! A tile holds [`MAX_EXPERTS`].
//!
//! **A token's picks against the table.** A token's picks lie in the eight lanes of a lane row, the same in all
//! four ([`spread_tokens`]). Eight rotations bring every pick to every lane, so a pick meets its expert's lane once:
//! `leading_zeros(pick ^ expert) >> 5` is 1 there and 0 elsewhere. No lane is ever switched off.
//!
//! 1. [`count`]: how many of up to 32 tokens' picks each expert has.
//! 2. [`starts`]: from each expert's picks in all, the page past its last one, and its first slot.
//! 3. [`slots`]: the tokens in turn, each pick taking its expert's next slot.

use tt_isa::isa::Bits;

use super::{Cond, Format, LReg, LoopPolicy, Program, ROW_LOOP_ADDR_MOD};
use crate::code::Code;
use crate::datapath::{addr_mod_entry, thread_entry, CLEAR_DST_RWC};
use crate::emit;

/// The experts a table has room for: a tile's.
pub(crate) const MAX_EXPERTS: usize = 1024;

/// The picks a token may have: a face's columns.
pub(crate) const MAX_PICKS: usize = 16;

/// Instructions the replay buffer holds.
const RECORDED: usize = tt_isa::frontend::REPLAY_BUFFER as usize;

/// What the mover lays where a token or a pick is missing: no expert.
pub(crate) const NO_PICK: u32 = u32::MAX;

/// What the experts' table names past the last expert: neither an expert nor [`NO_PICK`].
const NO_EXPERT: u32 = -2i32 as u32;

/// Rows of `Dst` a tile takes.
const TILE: u32 = 64;

/// Where each kernel keeps its tiles in `Dst`.
pub(crate) mod rows {
    use super::TILE;
    /// The tokens' picks, and where [`super::slots`] leaves their slots.
    pub(crate) const PICKS: u32 = 0;
    /// Which expert each lane of the table is.
    pub(super) const EXPERTS: u32 = TILE;
    /// [`super::count`]'s result.
    pub(crate) const COUNTS: u32 = 2 * TILE;
    /// [`super::slots`]': each expert's first slot, plus one; then its next one.
    pub(crate) const FIRST: u32 = 2 * TILE;
    /// The picks each expert has in the tile rows before.
    pub(crate) const BEFORE: u32 = 3 * TILE;
    /// A vector a token, and as many again for picks past the eighth.
    pub(super) const TOKENS: u32 = 4 * TILE;
    pub(super) const TAKEN: u32 = 6 * TILE;

    /// [`super::shared`]'s: each page's expert, the page's before it, and its result.
    pub(crate) const PAGE: u32 = 0;
    pub(crate) const PAGE_BEFORE: u32 = TILE;
    pub(crate) const SHARED: u32 = 2 * TILE;

    /// [`super::starts`]': each expert's picks in all, the page past its last, and its first slot plus one.
    pub(crate) const TOTALS: u32 = 0;
    pub(crate) const ENDS: u32 = TILE;
    pub(crate) const STARTS: u32 = 2 * TILE;
    pub(super) const PAGES: u32 = 3 * TILE;
    pub(super) const CARRY: u32 = 4 * TILE;
}

const INT: Format = Format::Int32;

/// The vectors of a table of `experts`: two for each 64 of them, or fewer.
fn vectors(experts: usize) -> u32 {
    assert!((1..=MAX_EXPERTS).contains(&experts), "{experts} experts");
    2 * experts.div_ceil(64) as u32
}

/// `-5`, which [`Program::shr_by`] takes: what makes 1 of 32 leading zeros and 0 of fewer.
const TO_ONE: u32 = -5i32 as u32;

/// Which vectors of eight lanes hold a token's picks: one for up to eight of them, the odd columns' beside the
/// even ones', else one for each.
fn halves(k: usize) -> u32 {
    assert!((1..=MAX_PICKS).contains(&k), "{k} picks");
    if k <= 8 {
        1
    } else {
        2
    }
}

/// The `Dst` row of the tokens' group of four `g` of the eight, in the tile's left faces.
fn token_group(g: u32) -> u32 {
    rows::PICKS + g % 4 * 4 + g / 4 * 32
}

/// A body run over a table's vectors in turn, held in the replay buffer as often as it fits.
struct Passes {
    vectors: u32,
    /// The instructions a vector takes, and the vectors the buffer holds.
    each: usize,
    held: u32,
}

impl Passes {
    /// The first pass, which records `body`. The body's last access to `Dst` steps it
    /// ([`ROW_LOOP_ADDR_MOD`]) to the next vector.
    fn first(p: &mut Program, vectors: u32, body: impl Fn(&mut Program)) -> Passes {
        let mut one = Program::with_policy(LoopPolicy::Unrolled);
        one.ins.clear();
        body(&mut one);
        let each = one.ins.len();
        let held = vectors.min((RECORDED / each) as u32);
        let recorded = one.ins.repeat(held as usize);
        p.raw(CLEAR_DST_RWC);
        p.raw(thread_entry(
            addr_mod_entry(ROW_LOOP_ADDR_MOD as usize).dst_incr,
            2,
        ));
        tt_isa::frontend::record(0, &recorded, true, &mut p.ins).expect("as many as it holds");
        let passes = Passes {
            vectors,
            each,
            held,
        };
        passes.replay(p, vectors - held);
        passes
    }

    /// Another pass.
    fn again(&self, p: &mut Program) {
        self.replay(p, self.vectors);
    }

    fn replay(&self, p: &mut Program, vectors: u32) {
        let mut left = vectors;
        while left > 0 {
            let n = left.min(self.held);
            p.raw(emit::built(tt_isa::frontend::replay(
                0,
                n as usize * self.each,
            )));
            left -= n;
        }
        p.raw(CLEAR_DST_RWC);
    }
}

/// `passes`' next one, the first of them recorded.
fn pass(passes: &mut Option<Passes>, p: &mut Program, vectors: u32, body: impl Fn(&mut Program)) {
    match passes {
        Some(passes) => passes.again(p),
        None => *passes = Some(Passes::first(p, vectors, body)),
    }
}

const STEP: Bits<3> = Bits::of::<ROW_LOOP_ADDR_MOD>();

/// The experts' own numbers at [`rows::EXPERTS`], [`NO_EXPERT`] past the last.
fn name_experts(p: &mut Program, experts: usize) {
    for v in 0..vectors(experts) {
        // `LANE_X2`: 16 a lane row and 2 a lane, which is how a vector's experts lie.
        p.loadi_bits(LReg::L0, 64 * (v / 2) + v % 2);
        p.iadd(LReg::LANE_X2, LReg::L0);
        if experts < (64 * (v / 2) + 64) as usize {
            p.iadd_imm(LReg::L0, -(experts as i32), LReg::L1);
            p.if_(Cond::Gte0(LReg::L1), |p| {
                p.loadi_bits(LReg::L0, NO_EXPERT);
            });
        }
        p.store(LReg::L0, INT, rows::EXPERTS + 2 * v);
    }
}

/// `L0..L4`: the picks of tokens `4 g..4 g + 4` in vector `half` of them, each token's in every lane row. Spoils
/// `L4..L8`.
fn spread_tokens(p: &mut Program, k: usize, g: u32, half: u32) {
    let at = token_group(g);
    if halves(k) == 1 {
        // The even columns' picks in lanes 0 to 3 and the odd ones' in 4 to 7. Every other lane of either is
        // `NO_PICK`, all ones.
        p.load(LReg::L0, INT, at);
        p.load(LReg::L1, INT, at + 2);
        for _ in 0..4 {
            p.rotate_row(LReg::L1, LReg::L1);
        }
        p.and(LReg::L0, LReg::L1, LReg::L0);
    } else {
        p.load(LReg::L0, INT, at + 2 * half);
    }
    for r in [LReg::L1, LReg::L2, LReg::L3] {
        p.mov(LReg::L0, r);
    }
    p.transpose4();
}

/// Each expert's picks among the tokens at [`rows::PICKS`] (`k` columns, [`NO_PICK`] where there is none), at
/// [`rows::COUNTS`].
pub(crate) fn count(k: usize, experts: usize) -> Code {
    const TOKENS: [LReg; 4] = [LReg::L0, LReg::L1, LReg::L2, LReg::L3];
    let (expert, picks, one, to_one) = (LReg::L4, LReg::L5, LReg::L6, LReg::L7);
    let n = vectors(experts);
    let mut p = Program::new();
    name_experts(&mut p, experts);
    for v in 0..n {
        p.store(LReg::ZERO, INT, rows::COUNTS + 2 * v);
    }
    let mut passes = None;
    for (half, g) in (0..halves(k)).flat_map(|half| (0..8).map(move |g| (half, g))) {
        spread_tokens(&mut p, k, g, half);
        p.loadi_bits(to_one, TO_ONE);
        for _ in 0..8 {
            pass(&mut passes, &mut p, n, |p| {
                p.load(expert, INT, rows::EXPERTS);
                p.load(picks, INT, rows::COUNTS);
                for token in TOKENS {
                    p.mov(expert, one);
                    p.xor(token, one);
                    p.leading_zeros(one, false, one);
                    p.shr_by(to_one, one);
                    p.iadd(one, picks);
                }
                p.store_stepping(picks, INT, rows::COUNTS, STEP);
            });
            for token in TOKENS {
                p.rotate_row(token, token);
            }
        }
    }
    p.finish_code()
}

/// From each expert's picks at [`rows::TOTALS`] (0 past the last expert): at [`rows::ENDS`] the page past its last
/// one, pages of 32 in the experts' order, and at [`rows::STARTS`] its first slot, plus one.
pub(crate) fn starts(experts: usize) -> Code {
    let (even, odd, sum, moved) = (LReg::L0, LReg::L1, LReg::L2, LReg::L3);
    let mut p = Program::new();
    p.store(LReg::ZERO, INT, rows::CARRY);
    for g in 0..vectors(experts) / 2 {
        let at = 4 * g;
        p.load(even, INT, rows::TOTALS + at);
        p.load(odd, INT, rows::TOTALS + at + 2);
        p.loadi_bits(LReg::L7, TO_ONE);
        for (r, half) in [(even, 0), (odd, 2)] {
            p.iadd_imm(r, 31, r);
            p.shr_by(LReg::L7, r);
            p.store(r, INT, rows::PAGES + at + half);
        }
        // Each pair's pages, then their sum up to each lane of its row.
        p.mov(even, sum);
        p.iadd(odd, sum);
        let lane = LReg::L6;
        p.loadi_bits(lane, 14);
        p.and(LReg::LANE_X2, lane, lane);
        for by in [1, 2, 4] {
            p.mov(sum, moved);
            for _ in 0..by {
                p.rotate_row(moved, moved);
            }
            p.iadd_imm(lane, -2 * by, LReg::L5);
            p.if_(Cond::Gte0(LReg::L5), |p| p.iadd(moved, sum));
        }
        p.store(sum, INT, rows::ENDS + at + 2);
        // The last lane holds its row's: to every lane of it.
        p.mov(LReg::ZERO, moved);
        p.iadd_imm(lane, -14, LReg::L5);
        p.if_(Cond::Eq0(LReg::L5), |p| p.mov(sum, moved));
        p.mov(moved, LReg::L0);
        for _ in 0..7 {
            p.rotate_row(moved, moved);
            p.iadd(moved, LReg::L0);
        }
        // What the rows before each hold, those of the groups before with them.
        for r in [LReg::L1, LReg::L2, LReg::L3] {
            p.mov(LReg::L0, r);
        }
        p.transpose4();
        let (own, before) = (LReg::L4, LReg::L5);
        p.load(before, INT, rows::CARRY);
        for row in [LReg::L0, LReg::L1, LReg::L2, LReg::L3] {
            p.mov(row, own);
            p.mov(before, row);
            p.iadd(own, before);
        }
        p.store(before, INT, rows::CARRY);
        p.transpose4();
        let before = LReg::L0;
        // `ends` of the odd experts; less their own pages those of the even ones, and so on down.
        let (end, pages) = (LReg::L1, LReg::L2);
        p.load(end, INT, rows::ENDS + at + 2);
        p.iadd(before, end);
        for half in [2, 0] {
            p.store(end, INT, rows::ENDS + at + half);
            p.load(pages, INT, rows::PAGES + at + half);
            // `pages` = `end - pages`, the expert's first page.
            p.isub_from(end, pages);
            p.mov(pages, end);
            p.shl(pages, 5, pages);
            p.iadd_imm(pages, 1, pages);
            p.store(pages, INT, rows::STARTS + at + half);
        }
    }
    p.finish_code()
}

/// From each page's expert at [`rows::PAGE`] and the one before's at [`rows::PAGE_BEFORE`], a row a page in
/// column 0: at [`rows::SHARED`] in column 0 the expert whose weights it reads, `none` where the page before has
/// them, and in column 1 whether it has nothing to copy, 1 or 0. A page of `none` reads and copies nothing.
pub(crate) fn shared(none: u32) -> Code {
    let (page, before, reads, alone, past) = (LReg::L0, LReg::L1, LReg::L2, LReg::L3, LReg::L4);
    let mut p = Program::new();
    for at in [0, 4, 8, 12, 32, 36, 40, 44] {
        p.load(page, INT, rows::PAGE + at);
        p.load(before, INT, rows::PAGE_BEFORE + at);
        p.mov(page, reads);
        p.loadi_bits(alone, 1);
        p.xor(page, before);
        p.if_(Cond::Eq0(before), |p| {
            p.loadi_bits(reads, none);
            p.loadi_bits(alone, 0);
        });
        p.iadd_imm(page, -(none as i32), past);
        p.if_(Cond::Gte0(past), |p| p.loadi_bits(alone, 1));
        p.store(reads, INT, rows::SHARED + at);
        p.store(alone, INT, rows::SHARED + at + 2);
    }
    p.finish_code()
}

/// Each pick's slot in place of it at [`rows::PICKS`]: its expert's first one (at [`rows::FIRST`], plus one), after
/// the picks that expert has before this tile row (at [`rows::BEFORE`]) and in the tokens before this one here.
/// `none` for a pick of no expert of the table.
pub(crate) fn slots(k: usize, experts: usize, none: u32) -> Code {
    let n = vectors(experts);
    let mut p = Program::new();
    name_experts(&mut p, experts);
    for v in 0..n {
        p.load(LReg::L0, INT, rows::FIRST + 2 * v);
        p.load(LReg::L1, INT, rows::BEFORE + 2 * v);
        p.iadd(LReg::L1, LReg::L0);
        p.store(LReg::L0, INT, rows::FIRST + 2 * v);
    }
    // A vector a token, those of the picks past the eighth a tile on.
    let token_at = |half: u32, t: u32| half * TILE + 2 * t;
    for (half, g) in (0..halves(k)).flat_map(|half| (0..8).map(move |g| (half, g))) {
        spread_tokens(&mut p, k, g, half);
        for (i, r) in [LReg::L0, LReg::L1, LReg::L2, LReg::L3].iter().enumerate() {
            p.store(*r, INT, rows::TOKENS + token_at(half, 4 * g + i as u32));
        }
    }
    let (token, taken, mine, next, to_one) = (LReg::L0, LReg::L1, LReg::L2, LReg::L3, LReg::L7);
    p.loadi_bits(to_one, TO_ONE);
    let mut passes = None;
    for (t, half) in (0..32).flat_map(|t| (0..halves(k)).map(move |half| (t, half))) {
        p.load(token, INT, rows::TOKENS + token_at(half, t));
        p.mov(LReg::ZERO, taken);
        for _ in 0..8 {
            pass(&mut passes, &mut p, n, |p| {
                p.load(mine, INT, rows::EXPERTS);
                p.xor(token, mine);
                p.leading_zeros(mine, false, mine);
                p.shr_by(to_one, mine);
                // All ones where the pick is the lane's expert.
                p.isub_from(LReg::ZERO, mine);
                p.load(next, INT, rows::FIRST);
                p.and(mine, next, LReg::L4);
                p.or(LReg::L4, taken, taken);
                p.isub_from(next, mine);
                p.store_stepping(mine, INT, rows::FIRST, STEP);
            });
            // The slots stay beside the picks that take them; eight rotations bring both home.
            p.rotate_row(token, token);
            p.rotate_row(taken, taken);
        }
        p.store(taken, INT, rows::TAKEN + token_at(half, t));
    }
    for (half, g) in (0..halves(k)).flat_map(|half| (0..8).map(move |g| (half, g))) {
        let of_rows = [LReg::L0, LReg::L1, LReg::L2, LReg::L3];
        for (i, r) in of_rows.iter().enumerate() {
            p.load(*r, INT, rows::TAKEN + token_at(half, 4 * g + i as u32));
        }
        // One lane row of a token's met the expert: the four of it together, token `i` to lane row `i`.
        p.transpose4();
        for r in &of_rows[1..] {
            p.or(*r, LReg::L0, LReg::L0);
        }
        p.iadd_imm(LReg::L0, -1, LReg::L0);
        p.loadi_bits(LReg::L1, none);
        p.if_(Cond::Lt0(LReg::L0), |p| p.mov(LReg::L1, LReg::L0));
        let at = token_group(g);
        p.store(LReg::L0, INT, at + 2 * half);
        if halves(k) == 1 {
            for _ in 0..4 {
                p.rotate_row(LReg::L0, LReg::L0);
            }
            p.store(LReg::L0, INT, at + 2);
        }
    }
    p.finish_code()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfpu::interp::Vector;

    /// A tile's datum of row `r` and column `c`.
    fn datum(r: usize, c: usize) -> usize {
        tt_isa::dm::face_index(r, c)
    }

    /// A token's picks in ascending order, distinct but for those of no expert here (`experts`).
    fn picks(tokens: usize, k: usize, experts: usize) -> Vec<Vec<u32>> {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut token = |_| {
            let mut of: Vec<usize> = Vec::new();
            while of.len() < k {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(0x9e37_79b9);
                // Half of them among a few, so that experts repeat.
                let pool = [experts + 2 * k, 2 * k][(seed >> 63) as usize];
                let e = (seed >> 33) as usize % pool;
                if !of.contains(&e) {
                    of.push(e);
                }
            }
            of.sort_unstable();
            of.iter().map(|&e| e.min(experts) as u32).collect()
        };
        (0..tokens).map(&mut token).collect()
    }

    fn picks_tile(picks: &[Vec<u32>]) -> Vec<u32> {
        let mut tile = vec![NO_PICK; 1024];
        for (r, row) in picks.iter().enumerate() {
            for (c, &e) in row.iter().enumerate() {
                tile[datum(r, c)] = e;
            }
        }
        tile
    }

    fn padded(mut table: Vec<u32>, with: u32) -> Vec<u32> {
        table.resize(1024, with);
        table
    }

    const SHAPES: [(usize, usize, usize); 9] = [
        (32, 8, 256),
        (32, 8, 64),
        (5, 8, 128),
        (1, 2, 4),
        (32, 2, 40),
        (17, 7, 100),
        (32, 16, 416),
        (32, 9, 1024),
        (32, 8, 1),
    ];

    #[test]
    fn it_counts_each_experts_picks() {
        for (tokens, k, experts) in SHAPES {
            let picks = picks(tokens, k, experts);
            let mut v = Vector::new();
            v.put_tile(rows::PICKS as usize, &picks_tile(&picks));
            v.run(&count(k, experts).expand()).unwrap();
            let mut want = vec![0; experts.next_multiple_of(32)];
            for &e in picks.iter().flatten().filter(|&&e| (e as usize) < experts) {
                want[e as usize] += 1;
            }
            let got = v.tile(rows::COUNTS as usize);
            assert_eq!(got[..want.len()], want, "{tokens} tokens, {k} of {experts}");
        }
    }

    #[test]
    fn it_gives_each_expert_its_pages() {
        for experts in [1, 4, 32, 40, 64, 100, 256, 1024] {
            let totals: Vec<u32> = (0..experts as u32)
                .map(|e| [0, 1, 31, 32, 33, 64, 2000, 7][(e * 5 % 8) as usize])
                .collect();
            let mut v = Vector::new();
            v.put_tile(rows::TOTALS as usize, &padded(totals.clone(), 0));
            v.run(&starts(experts).expand()).unwrap();
            let (ends, first) = (v.tile(rows::ENDS as usize), v.tile(rows::STARTS as usize));
            let mut page = 0;
            for (e, picks) in totals.iter().enumerate() {
                assert_eq!(first[e], 32 * page + 1, "expert {e} of {experts}");
                page += picks.div_ceil(32);
                assert_eq!(ends[e], page, "expert {e} of {experts}");
            }
        }
    }

    #[test]
    fn it_gives_each_pick_the_next_slot_of_its_expert() {
        const NONE: u32 = 99_999;
        for (tokens, k, experts) in SHAPES {
            let picks = picks(tokens, k, experts);
            let first: Vec<u32> = (0..experts as u32).map(|e| 3200 * e + 1).collect();
            let before: Vec<u32> = (0..experts as u32).map(|e| e * 7 % 61).collect();
            let mut v = Vector::new();
            v.put_tile(rows::PICKS as usize, &picks_tile(&picks));
            v.put_tile(rows::FIRST as usize, &padded(first.clone(), 0));
            v.put_tile(rows::BEFORE as usize, &padded(before.clone(), 0));
            v.run(&slots(k, experts, NONE).expand()).unwrap();
            let got = v.tile(rows::PICKS as usize);
            let mut next: Vec<u32> = first.iter().zip(&before).map(|(f, b)| f - 1 + b).collect();
            for (r, row) in picks.iter().enumerate() {
                for (c, &e) in row.iter().enumerate() {
                    let want = next.get_mut(e as usize).map_or(NONE, |next| {
                        *next += 1;
                        *next - 1
                    });
                    let shape = (tokens, k, experts);
                    assert_eq!(got[datum(r, c)], want, "token {r}, pick {c} of {shape:?}");
                }
            }
        }
    }

    /// A page reads its expert's weights unless the page before has the same; an unused one neither reads nor copies.
    #[test]
    fn a_page_reads_its_expert_unless_the_page_before_does() {
        const NONE: u32 = 256;
        let pages: Vec<u32> = (0..32)
            .map(|p| [0, 0, 7, 7, 7, 255, NONE, NONE][p / 4])
            .collect();
        let before = |p: usize| if p % 4 == 0 { NO_PICK } else { pages[p - 1] };
        let (mut of, mut above) = (vec![9; 1024], vec![9; 1024]);
        for p in 0..32 {
            of[datum(p, 0)] = pages[p];
            above[datum(p, 0)] = before(p);
        }
        // One expert ends inside a group.
        of[datum(2, 0)] = 3;
        above[datum(3, 0)] = 3;
        let mut v = Vector::new();
        v.put_tile(rows::PAGE as usize, &of);
        v.put_tile(rows::PAGE_BEFORE as usize, &above);
        v.run(&shared(NONE).expand()).unwrap();
        let got = v.tile(rows::SHARED as usize);
        for p in 0..32 {
            let (page, before) = (of[datum(p, 0)], above[datum(p, 0)]);
            let same = page == before;
            let want = [
                if same { NONE } else { page },
                u32::from(!same || page == NONE),
            ];
            assert_eq!([got[datum(p, 0)], got[datum(p, 1)]], want, "page {p}");
        }
    }

    /// The longest of them fit a role's slot, and a router's of 256 experts is well inside it.
    #[test]
    fn they_fit_a_role() {
        let words = |code: Code| code.ins.len();
        assert!(words(slots(MAX_PICKS, MAX_EXPERTS, 0)) < 8192);
        assert!(words(slots(8, 256, 0)) < 2500);
        assert!(words(count(MAX_PICKS, MAX_EXPERTS)) < 8192);
    }
}
