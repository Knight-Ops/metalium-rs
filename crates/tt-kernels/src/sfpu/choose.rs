//! Which of a row's scores are left out: of its complete columns all but the `k` largest, the
//! earliest first among equals (Qwen4's QSA indexer, `tt_models::qwen4::qsa`). One job is one row,
//! dense in `Dst` (in lines, [`crate::index::DenseRows`]' form: column `c` is datum `c` of its
//! slots), so nothing is read again.
//!
//! A column scores a block of `2^shift` positions, and the row's complete columns are those whole in its first
//! `limit` positions, an I32 at `(0, 0)` of the tile after the scores. Five steps ([`math`]):
//! 1. **Keys:** a score's magnitude, its bits an integer in the value's order; a column at or
//!    past the limit the smallest key, which no count holds.
//! 2. **The threshold:** the `k`-th largest key `v`, a bit a round from bit 30 down: the bit stays
//!    where at least `k` keys are at or above the candidate. With fewer than `k` complete, `v = 0`.
//! 3. **Places:** a column's place in the choice, as another key: `-c` (first of all) where its
//!    score is above `v` or it is not complete, `c` where its score is `v`, last where it is below.
//! 4. **The cut:** by the same rounds, the place from which `limit - k` places on are left out.
//! 5. **Out:** a bit a column, set where its place is at or past the cut: bit `c % 32` of word `c / 32`.
//!
//! [`super::choose_ids`] takes the same rounds over a row in faces ([`Lay`]).
//!
//! **Contract:** every complete column's score is at least 0 or a NaN; `-0.0` ties `+0.0`. A NaN
//! counts among the `k` largest but is never chosen itself, as a descending sort's threshold and an
//! IEEE comparison have it ([`reference()`]).

use tt_isa::backend::{self, Before};
use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::{Bits, Instruction};
use tt_isa::l1::SLOT_DATA;
use tt_isa::sync::{self, Semaphore, Unit};

use super::{Cond, Format, LReg, LoopPolicy, Program, ROW_LOOP_ADDR_MOD};
use crate::code::{Code, Loop};
use crate::datapath::{
    addr_mod_entry, pack_tile_from_dst, state_id, thread_entry, tile_unpack_prelude,
    unpack_datums_to_dst, unpack_tile_to_dst, CLEAR_DST_RWC,
};
use crate::emit;
use crate::job::slot;
use crate::l1::{PlanError, Requirements};
use crate::runtime::SemaphoreInit;

/// Most tiles of one dense row: they, the limit's tile and the state fit `Dst`'s 512 rows.
pub const MAX_TILES: usize = 6;

/// The key passes' address modifier: to the next half tile's rows.
const HALF_MOD: u32 = 6;

/// The smallest key in sign-magnitude order, and the largest.
pub(super) const NONE: u32 = 0xffff_ffff;
pub(super) const LAST: u32 = 0x7fff_ffff;

/// Vectors one recorded count body takes, three instructions each (the replay buffer holds 32).
const COUNTED: u32 = 8;

/// Where a row of `tiles` dense tiles keeps its limit, and the rounds their state.
#[derive(Copy, Clone)]
pub(super) struct At {
    pub limit: u32,
    pub value: u32,
    pub bit: u32,
    pub need: u32,
}

/// What a bisection's candidates count: its keys as they are, none below 0, or every key a score
/// has, by its rank ([`rank_key`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Order {
    Magnitudes,
    Ranks,
}

/// `r`, a rank, as its key: the sign-magnitude word that `r` words lie below. Uses `spare`.
pub(super) fn rank_key(p: &mut Program, r: LReg, spare: LReg) {
    p.loadi_bits(spare, 1 << 31);
    p.if_else(Cond::Lt0(r), |p| p.xor(spare, r), |p| p.not(r, r));
}

impl At {
    pub fn of(tiles: usize) -> At {
        let limit = 64 * tiles as u32;
        At {
            limit,
            value: limit + 64,
            bit: limit + 66,
            need: limit + 68,
        }
    }
}

/// Where a dense row's columns lie in its tiles, as `Dst` holds them.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Lay {
    /// Column `c` is datum `c` of row-major tiles ([`crate::tensor::pack_rows`]' form): 32 columns are a row of two
    /// faces.
    Faces,
    /// Column `c` is the slot's datum `c` ([`crate::index::DenseRows`]' form): 16 columns are a row of `Dst`.
    Lines,
}

impl Lay {
    /// The columns of a group of four `Dst` rows with its like in the next face, where that holds its neighbours.
    fn group(self) -> usize {
        match self {
            Lay::Faces => 128,
            Lay::Lines => 64,
        }
    }

    /// Groups in half a tile, 512 columns.
    fn in_half(self) -> u32 {
        (512 / self.group()) as u32
    }

    /// The `Dst` rows of a group's vectors, and the column each one's first lane holds.
    fn vectors(self) -> &'static [(u32, i32)] {
        match self {
            Lay::Faces => &[(0, 0), (2, 1), (16, 16), (18, 17)],
            Lay::Lines => &[(0, 0), (2, 1)],
        }
    }

    /// A dense row of `cols` columns in groups: whole half tiles, and the groups left.
    fn halves(self, cols: usize) -> (u32, u32) {
        let groups = cols.div_ceil(self.group()) as u32;
        (groups / self.in_half(), groups % self.in_half())
    }
}

/// Tiles of a dense row of `cols` columns.
pub fn tiles(cols: usize) -> usize {
    cols.div_ceil(1024)
}

/// `L0` = the sum over all 32 lanes of the integer in `L2`, in every lane. Uses `L0..L3`, and leaves
/// `L4..L7` transposed: their values are lost.
pub(super) fn fold(p: &mut Program) {
    p.mov(LReg::L2, LReg::L0);
    for _ in 0..7 {
        p.rotate_row(LReg::L2, LReg::L2);
        p.iadd(LReg::L2, LReg::L0);
    }
    // Each lane row holds its own sum eight times: lane row `i`'s to every row of `L[i]`.
    for r in [LReg::L1, LReg::L2, LReg::L3] {
        p.mov(LReg::L0, r);
    }
    p.transpose4();
    for r in [LReg::L1, LReg::L2, LReg::L3] {
        p.iadd(r, LReg::L0);
    }
}

/// `L2 -= 1` for each vector of the dense row whose key is above `L5`. Uses `L0`.
fn count_above(p: &mut Program, cols: usize, lay: Lay) {
    let count = |p: &mut Program, at: u32, modifier: Bits<3>| {
        p.load_stepping(LReg::L0, Format::Int32, at, modifier);
        p.mark_above(LReg::L5, LReg::L0);
        p.iadd(LReg::L0, LReg::L2);
    };
    let (halves, rest) = lay.halves(cols);
    if halves > 0 {
        let mut body = Program::with_policy(LoopPolicy::Unrolled);
        body.ins.clear();
        for _ in 0..COUNTED {
            count(&mut body, 0, Bits::of::<ROW_LOOP_ADDR_MOD>());
        }
        let body = body.finish();
        p.raw(CLEAR_DST_RWC);
        p.raw(thread_entry(
            addr_mod_entry(ROW_LOOP_ADDR_MOD as usize).dst_incr,
            2,
        ));
        tt_isa::frontend::record(0, &body, true, &mut p.ins).expect("a body the buffer holds");
        for _ in 1..16 * halves / COUNTED {
            p.raw(emit::built(tt_isa::frontend::replay(0, body.len())));
        }
        p.raw(CLEAR_DST_RWC);
    }
    for g in 0..rest {
        for &(o, _) in lay.vectors() {
            count(p, 32 * halves + 4 * g + o, Bits::ZERO);
        }
    }
}

/// One round: the candidate `value + bit` is kept where at least `need` keys are at or above it;
/// then the next bit.
fn round(cols: usize, lay: Lay, order: Order) -> Vec<Instruction> {
    let at = At::of(tiles(cols));
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.load(LReg::L5, Format::Int32, at.value);
    p.load(LReg::L4, Format::Int32, at.bit);
    p.iadd(LReg::L4, LReg::L5);
    p.iadd_imm(LReg::L5, -1, LReg::L5);
    if order == Order::Ranks {
        rank_key(&mut p, LReg::L5, LReg::L3);
    }
    p.loadi_bits(LReg::L2, 0);
    count_above(&mut p, cols, lay);
    fold(&mut p);
    // `need - count - 1 < 0`: at least `need`.
    p.load(LReg::L5, Format::Int32, at.need);
    p.iadd(LReg::L5, LReg::L0);
    p.iadd_imm(LReg::L0, -1, LReg::L0);
    p.load(LReg::L3, Format::Int32, at.value);
    p.load(LReg::L4, Format::Int32, at.bit);
    p.if_(Cond::Lt0(LReg::L0), |p| p.iadd(LReg::L4, LReg::L3));
    p.store(LReg::L3, Format::Int32, at.value);
    p.loadi_bits(LReg::L1, u32::MAX);
    p.shr_by(LReg::L1, LReg::L4);
    p.store(LReg::L4, Format::Int32, at.bit);
    p.finish()
}

/// `count` rounds from bit `count - 1`, stored once.
pub(super) fn rounds(cols: usize, lay: Lay, count: u32, order: Order) -> Code {
    let at = At::of(tiles(cols));
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi_bits(LReg::L0, 0);
    p.store(LReg::L0, Format::Int32, at.value);
    p.loadi_bits(LReg::L0, 1 << (count - 1));
    p.store(LReg::L0, Format::Int32, at.bit);
    let ins = round(cols, lay, order);
    let len = ins.len() as u32;
    Code::plain(p.finish()).then(Code {
        ins,
        loops: vec![Loop {
            start: 0,
            len,
            count,
        }],
    })
}

/// `each` over every vector of the dense row's half tiles (the last one whole), its key in `L0` and its column in `L1`, then `L0`
/// stored as its new key. `each` may use `L2`; `constants` sets `L3..L5` before. Uses `L6`, `L7`.
pub(super) fn keys(
    cols: usize,
    lay: Lay,
    constants: impl FnOnce(&mut Program),
    each: impl Fn(&mut Program),
) -> Code {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.raw(thread_entry(addr_mod_entry(HALF_MOD as usize).dst_incr, 32));
    p.raw(CLEAR_DST_RWC);
    constants(&mut p);
    // `L6` = a lane's column within its vector's: 2 a lane, and a lane row the columns of a row of `Dst` and its
    // like.
    match lay {
        Lay::Faces => {
            p.loadi_bits(LReg::L7, 14);
            p.and(LReg::LANE_X2, LReg::L7, LReg::L6);
            p.loadi_bits(LReg::L7, 48);
            p.and(LReg::LANE_X2, LReg::L7, LReg::L7);
            p.shl(LReg::L7, 1, LReg::L7);
            p.iadd(LReg::L7, LReg::L6);
        }
        Lay::Lines => p.mov(LReg::LANE_X2, LReg::L6),
    }
    p.loadi_bits(LReg::L7, 0);
    // Half a tile's groups, then the next half's.
    let mut h = Program::with_policy(LoopPolicy::Unrolled);
    h.ins.clear();
    for g in 0..lay.in_half() {
        for &(o, base) in lay.vectors() {
            let o = 4 * g + o;
            h.load(LReg::L0, Format::Int32, o);
            h.iadd_imm(LReg::L7, lay.group() as i32 * g as i32 + base, LReg::L1);
            h.iadd(LReg::L6, LReg::L1);
            each(&mut h);
            let step = if o == 30 {
                Bits::of::<HALF_MOD>()
            } else {
                Bits::ZERO
            };
            h.store_stepping(LReg::L0, Format::Int32, o, step);
        }
    }
    h.iadd_imm(LReg::L7, 512, LReg::L7);
    let ins = h.finish();
    let len = ins.len() as u32;
    Code::plain(p.finish())
        .then(Code {
            ins,
            loops: vec![Loop {
                start: 0,
                len,
                count: cols.div_ceil(512) as u32,
            }],
        })
        .then(Code::plain(vec![CLEAR_DST_RWC]))
}

/// Rounds of the cut: every place is below `2^13`, the rounds' widest candidate.
pub(super) const CUT_ROUNDS: u32 = 13;

/// Each place of a dense row of `cols` columns as a key, and at [`At`]'s `value` the cut: where a place is at or
/// past it, its column is left out, `k` of the complete ones kept. The row's limit is its slot's over `2^shift`.
fn places_and_cut(cols: usize, k: usize, shift: u32) -> Code {
    assert!(
        cols > 0 && tiles(cols) <= MAX_TILES,
        "a row of {cols} columns: at most {MAX_TILES} tiles in Dst"
    );
    assert!((1..2048).contains(&k), "{k} kept: 1 to 2,047");
    let at = At::of(tiles(cols));
    // The limit into every lane, and the threshold's need.
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.load(LReg::L4, Format::Int32, at.limit);
    p.loadi_bits(LReg::L2, 0);
    p.if_(Cond::Eq0(LReg::LANE_X2), |p| p.mov(LReg::L4, LReg::L2));
    fold(&mut p);
    if shift > 0 {
        p.loadi_bits(LReg::L1, shift.wrapping_neg());
        p.shr_by(LReg::L1, LReg::L0);
    }
    p.store(LReg::L0, Format::Int32, at.limit);
    p.loadi_bits(LReg::L0, k as u32);
    p.store(LReg::L0, Format::Int32, at.need);
    let scores = keys(
        cols,
        Lay::Lines,
        |p| {
            p.load(LReg::L5, Format::Int32, at.limit);
            p.loadi_bits(LReg::L4, NONE);
            p.loadi_bits(LReg::L3, LAST);
        },
        |p| {
            p.and(LReg::L0, LReg::L3, LReg::L0);
            p.if_(Cond::LessEq(LReg::L5, LReg::L1), |p| {
                p.mov(LReg::L4, LReg::L0);
            });
        },
    );
    // The cut's need: the complete columns past the `k`.
    let places = keys(
        cols,
        Lay::Lines,
        |p| {
            p.load(LReg::L0, Format::Int32, at.limit);
            p.iadd_imm(LReg::L0, -(k as i32), LReg::L0);
            p.store(LReg::L0, Format::Int32, at.need);
            p.load(LReg::L5, Format::Int32, at.value);
            p.loadi_bits(LReg::L4, 0x7f80_0000);
            p.loadi_bits(LReg::L3, LAST);
        },
        |p| {
            p.mov(LReg::L3, LReg::L2);
            p.if_(Cond::LessEq(LReg::L5, LReg::L0), |p| {
                // Not a NaN.
                p.if_(Cond::LessEq(LReg::L0, LReg::L4), |p| {
                    p.mov(LReg::L1, LReg::L2);
                    p.if_(Cond::Less(LReg::L5, LReg::L0), |p| {
                        p.neg(LReg::L1, LReg::L2);
                    });
                });
            });
            p.if_(Cond::Lt0(LReg::L0), |p| p.neg(LReg::L1, LReg::L2));
            p.mov(LReg::L2, LReg::L0);
        },
    );
    Code::plain(p.finish())
        .then(scores)
        .then(rounds(cols, Lay::Lines, 31, Order::Magnitudes))
        .then(places)
        .then(rounds(cols, Lay::Lines, CUT_ROUNDS, Order::Magnitudes))
}

/// The math role's program for a dense row of `cols` columns in lines, `k` of its complete ones kept. Its limit counts
/// positions, `2^shift` a column, and its result is a bit a column: bit `c % 32` of word `c / 32`, the words sixteen
/// to a row of `Dst`, a row every four from [`words_row`].
pub(crate) fn math(cols: usize, k: usize, shift: u32) -> Code {
    places_and_cut(cols, k, shift).then(words(cols))
}

/// The `Dst` row of the words from `16 g` on.
pub(crate) fn words_row(cols: usize, g: usize) -> u32 {
    At::of(tiles(cols)).limit + 4 * g as u32
}

/// [`math`]'s last stage: the columns whose place is at or past the cut, as bits.
///
/// A vector pair is four rows of `Dst`, 64 columns, two words: a lane row holds half of one. Each lane's bit is
/// put in its place and a lane row folded into all its lanes, of which the pair's own lane is kept, so eight pairs
/// fill eight lanes. A transpose then brings the four lane rows together.
fn words(cols: usize) -> Code {
    let (even, odd, made, cut) = (LReg::L0, LReg::L1, LReg::L2, LReg::L5);
    let (bit, own) = (LReg::L4, LReg::L6);
    let at = At::of(tiles(cols));
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.load(cut, Format::Int32, at.value);
    p.iadd_imm(cut, -1, cut);
    // An even column's bit: two a lane, and the second lane row of a word its upper half.
    p.loadi_bits(even, 14 | 16);
    p.and(LReg::LANE_X2, even, bit);
    p.loadi_bits(even, 14);
    p.and(LReg::LANE_X2, even, even);
    p.loadi_bits(own, 0);
    p.if_(Cond::Eq0(even), |p| p.loadi_bits(own, u32::MAX));
    let pairs = cols.div_ceil(Lay::Lines.group());
    for pair in 0..pairs {
        let (g, from) = (pair / 8, 4 * pair as u32);
        if pair % 8 == 0 {
            p.loadi_bits(made, 0);
        }
        p.load(even, Format::Int32, from);
        p.load(odd, Format::Int32, from + 2);
        for r in [even, odd] {
            p.mark_above(cut, r);
            p.isub_from(LReg::ZERO, r);
        }
        p.shl(odd, 1, odd);
        p.or(even, odd, even);
        p.shl_by(bit, even);
        p.mov(even, odd);
        for _ in 0..7 {
            p.rotate_row(odd, odd);
            p.or(even, odd, even);
        }
        p.and(even, own, even);
        p.or(made, even, made);
        p.rotate_row(own, own);
        if pair % 8 == 7 || pair + 1 == pairs {
            p.mov(made, LReg::L0);
            // Lane row `i` to the first of `L[i]`; again, for the constants it moves among themselves.
            p.transpose4();
            p.or(LReg::L0, LReg::L1, LReg::L0);
            p.or(LReg::L2, LReg::L3, LReg::L2);
            let row = words_row(cols, g);
            p.store(LReg::L0, Format::Int32, row);
            p.store(LReg::L2, Format::Int32, row + 2);
            p.transpose4();
        }
    }
    Code::plain(p.finish())
}

/// A job's slots and semaphores: the dense row's tiles, the limit's slot and the result's tiles.
#[derive(Clone, Debug)]
pub struct Layout {
    pub in_at: u32,
    pub limit_at: u32,
    pub out_at: u32,
    unpacked: Semaphore,
    computed: Semaphore,
    pub init: Vec<SemaphoreInit>,
}

/// [`Layout`] for a row of `tiles` dense tiles in `arena`.
pub(crate) fn plan_layout_in(tiles: usize, arena: tt_isa::l1::Region) -> Result<Layout, PlanError> {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    req.scratch("choose row", tiles as u64 * TILE_SLOT, align, 0..1);
    req.scratch("choose limit", TILE_SLOT, align, 0..1);
    req.scratch("choose result", TILE_SLOT, align, 0..1);
    req.semaphore("choose unpacked", 0, 0..1);
    req.semaphore("choose computed", 0, 0..1);
    let req = std::sync::Arc::new(req);
    let plan = req.plan(arena)?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    Ok(Layout {
        in_at: l1.addr("choose row"),
        limit_at: l1.addr("choose limit"),
        out_at: l1.addr("choose result"),
        unpacked: l1.semaphore("choose unpacked"),
        computed: l1.semaphore("choose computed"),
        init: l1.semaphore_init(),
    })
}

/// The job's three roles: the row's tiles and the limit's first face row (its other datums are never
/// read) into `Dst`, [`math`], the words' tile out.
pub(crate) fn roles(
    layout: &Layout,
    cols: usize,
    k: usize,
    shift: u32,
) -> crate::code::LoopedRoles {
    let n = tiles(cols);
    let mut unpack = tile_unpack_prelude(layout.in_at);
    for t in 0..n {
        unpack.extend(unpack_tile_to_dst(slot(layout.in_at, t), 64 * t as u32));
    }
    unpack.extend(unpack_datums_to_dst(
        layout.limit_at,
        0,
        64,
        At::of(n).limit,
    ));
    unpack.extend(sync::post_after(Unit::Unpacker0, layout.unpacked));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    let mut first = vec![state_id()];
    first.extend(sync::take(layout.unpacked, Before::SFPU));
    let mut math = Code::plain(first).then(math(cols, k, shift));
    math.ins
        .extend(sync::post_after(Unit::Sfpu, layout.computed));
    let mut pack = vec![state_id()];
    pack.extend(sync::take(layout.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst(
        layout.out_at + SLOT_DATA,
        words_row(cols, 0),
    ));
    pack.push(backend::wait_for_packer(Before::EVERYTHING));
    (
        [unpack, math.ins, pack],
        [Vec::new(), math.loops, Vec::new()],
    )
}

/// The columns left out of `row`, whose first `limit` are complete: the composition
/// `tt_models::qwen4::qsa` runs (a sort's `k`-th value, then IEEE comparisons and a running count).
pub fn reference(row: &[f32], limit: usize, k: usize) -> Vec<bool> {
    let key = |x: f32| x.to_bits() & LAST;
    let mut sorted: Vec<u32> = row[..limit].iter().map(|&x| key(x)).collect();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let v = f32::from_bits(sorted.get(k - 1).copied().unwrap_or(0));
    let mut room = k - row[..limit].iter().filter(|&&x| x > v).count();
    row.iter()
        .enumerate()
        .map(|(i, &x)| {
            if i >= limit || x > v {
                return false;
            }
            let chosen = x == v && room > 0;
            room -= usize::from(chosen);
            !chosen
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::interp::Vector;
    use super::*;

    fn scores(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 40) as f32 / (1u64 << 22) as f32
            })
            .collect()
    }

    /// Rows that test the order and the ties, each `n` columns.
    fn cases(n: usize, k: usize) -> Vec<(&'static str, Vec<f32>)> {
        let mut out = vec![("distinct", scores(n as u64, n))];
        let few: Vec<f32> = scores(5, n).iter().map(|x| x.floor()).collect();
        out.push(("few values, ties across the cut", few));
        out.push(("all equal", vec![1.5; n]));
        out.push(("all zero", vec![0.0; n]));
        let zeros = (0..n)
            .map(|i| match i % 5 {
                0 => 0.0,
                1 => -0.0,
                2 if i < k => 2.0,
                _ => 0.0,
            })
            .collect();
        out.push(("both zeros at the threshold", zeros));
        let mut extremes = scores(11, n);
        extremes[n / 2] = f32::INFINITY;
        extremes[n / 3] = f32::INFINITY;
        extremes[0] = f32::from_bits(1);
        extremes[n - 1] = f32::MAX;
        extremes[n / 5] = f32::MIN_POSITIVE;
        out.push(("infinities, subnormals, extremes", extremes));
        let mut nans = few_nans(n, 3);
        out.push(("three NaNs", nans));
        nans = few_nans(n, k + 1);
        out.push(("more NaNs than are kept", nans));
        out
    }

    fn few_nans(n: usize, count: usize) -> Vec<f32> {
        let mut v = scores(13, n);
        for i in 0..count.min(n) {
            v[(i * 7 + 2) % n] = f32::NAN;
        }
        v
    }

    /// [`math`]'s bits for a row whose first `seen` positions count, `2^shift` a column.
    fn run(row: &[f32], seen: usize, k: usize, shift: u32) -> Vec<bool> {
        let n = tiles(row.len());
        let mut dense: Vec<u32> = row.iter().map(|x| x.to_bits()).collect();
        dense.resize(1024 * n, f32::MAX.to_bits());
        let mut v = Vector::new();
        for (t, d) in dense.chunks(1024).enumerate() {
            v.put_tile(64 * t, d);
        }
        let mut limits = vec![0x1234_5678; 1024];
        limits[0] = seen as u32;
        v.put_tile(64 * n, &limits);
        v.run(&math(row.len(), k, shift).expand()).unwrap();
        let made = v.tile(64 * n);
        (0..row.len())
            .map(|c| {
                let word = c / 32;
                assert_eq!(
                    words_row(row.len(), word / 16) as usize,
                    64 * n + word / 16 * 4
                );
                made[word / 16 * 64 + word % 16] >> (c % 32) & 1 == 1
            })
            .collect()
    }

    #[test]
    fn the_program_leaves_out_what_the_reference_does() {
        for (n, k, shift) in [
            (2304, 512, 2),
            (64, 5, 1),
            (1024, 100, 0),
            (96, 64, 2),
            (6144, 512, 2),
        ] {
            let limits = [n, n - 1, k + 1, k, 1, 0];
            for (what, row) in cases(n, k) {
                for limit in limits.into_iter().filter(|&l| l <= n) {
                    // A block the row has not completed is not among its columns.
                    for seen in [limit << shift, (limit << shift) + (1 << shift) - 1] {
                        assert_eq!(
                            run(&row, seen, k, shift),
                            reference(&row, limit, k),
                            "{n} columns, {seen} positions, {k} kept: {what}"
                        );
                    }
                }
            }
        }
    }

    /// A program that keeps one more differs on every row with more complete than it keeps.
    #[test]
    fn a_cut_off_by_one_is_caught() {
        for (what, row) in cases(2176, 512) {
            if what == "more NaNs than are kept" {
                continue;
            }
            let wrong = run(&row, 2176, 513, 0);
            assert_ne!(wrong, reference(&row, 2176, 512), "{what}");
        }
    }

    #[test]
    fn the_program_s_loops_are_the_runner_s_and_its_length_is_known() {
        let widest = 1024 * MAX_TILES;
        for code in [math(2304, 512, 2), math(widest, 512, 2)] {
            let (stored, _) = code.stored().unwrap();
            code.fused().unwrap();
            println!(
                "{} words stored, {} pushed",
                stored.len(),
                code.expand().len()
            );
        }
    }
}
