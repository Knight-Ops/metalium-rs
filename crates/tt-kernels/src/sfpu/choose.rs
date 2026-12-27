//! Which of a row's scores are left out: of its complete columns all but the `k` largest, the
//! earliest first among equals (Qwen4's QSA indexer, `tt_models::qwen4::qsa`). One job is one row,
//! dense in `Dst` ([`crate::tensor::pack_rows`]' form: column `c` is datum `c` of row-major
//! tiles), so nothing is read again.
//!
//! The row's complete columns are its first `limit`, an I32 at `(0, 0)` of the tile after the
//! scores. Five steps ([`math`]):
//! 1. **Keys:** a score's magnitude, its bits an integer in the value's order; a column at or
//!    past the limit the smallest key, which no count holds.
//! 2. **The threshold:** the `k`-th largest key `v`, a bit a round from bit 30 down: the bit stays
//!    where at least `k` keys are at or above the candidate. With fewer than `k` complete, `v = 0`.
//! 3. **Places:** a column's place in the choice, as another key: `-c` (first of all) where its
//!    score is above `v` or it is not complete, `c` where its score is `v`, last where it is below.
//! 4. **The cut:** by the same rounds, the place from which `limit - k` places on are left out.
//! 5. **Out:** 1 where a place is at or past the cut, else 0 (an `Elem::Bool`). Padding in the last
//!    half tile is 0; a half tile past it is left as it was.
//!
//! **Contract:** every complete column's score is at least 0 or a NaN; `-0.0` ties `+0.0`. A NaN
//! counts among the `k` largest but is never chosen itself, as a descending sort's threshold and an
//! IEEE comparison have it ([`reference`]).

use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Semaphore, Unit};

use super::{Cond, Format, LReg, LoopPolicy, Program, ROW_LOOP_ADDR_MOD};
use crate::code::{Code, Loop};
use crate::datapath::{
    addr_mod_entry, clear_unpacker0_adcs, config_program, pack_tile_from_dst, state_id,
    thread_config, thread_entry, tile_unpack_config, unpack_datums_to_dst, unpack_tile_to_dst,
};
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

/// Four-row groups of a dense row of `cols` columns, 128 columns each: whole half tiles, and the
/// groups left.
fn halves(cols: usize) -> (u32, u32) {
    let groups = cols.div_ceil(128) as u32;
    (groups / 4, groups % 4)
}

/// Tiles of a dense row of `cols` columns.
pub fn tiles(cols: usize) -> usize {
    cols.div_ceil(1024)
}

fn set_rwc_zero() -> Instruction {
    encode::Setrwc::ZERO.dst(1).encode().unwrap()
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
fn count_above(p: &mut Program, cols: usize) {
    let count = |p: &mut Program, at: u32, modifier: u32| {
        p.raw(tt_isa::sfpu::load(0, Format::Int32.mod0(), modifier, at).unwrap());
        // `SFPGT_MOD1_SET_VD`: -1 where the key is above.
        p.raw(encode::sfpgt(LReg::L5.index(), 0, 8).unwrap());
        p.iadd(LReg::L0, LReg::L2);
    };
    let (halves, rest) = halves(cols);
    if halves > 0 {
        let mut body = Program::with_policy(LoopPolicy::Unrolled);
        body.ins.clear();
        for _ in 0..COUNTED {
            count(&mut body, 0, ROW_LOOP_ADDR_MOD);
        }
        let body = body.finish();
        p.raw(set_rwc_zero());
        p.raw(thread_entry(
            addr_mod_entry(ROW_LOOP_ADDR_MOD as usize).dst_incr,
            2,
        ));
        tt_isa::frontend::record(0, &body, true, &mut p.ins).expect("a body the buffer holds");
        for _ in 1..16 * halves / COUNTED {
            p.raw(tt_isa::frontend::replay(0, body.len()).unwrap());
        }
        p.raw(set_rwc_zero());
    }
    for g in 0..rest {
        for o in [0, 2, 16, 18] {
            count(p, 32 * halves + 4 * g + o, 0);
        }
    }
}

/// One round: the candidate `value + bit` is kept where at least `need` keys are at or above it;
/// then the next bit.
fn round(cols: usize, order: Order) -> Vec<Instruction> {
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
    count_above(&mut p, cols);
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
pub(super) fn rounds(cols: usize, count: u32, order: Order) -> Code {
    let at = At::of(tiles(cols));
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi_bits(LReg::L0, 0);
    p.store(LReg::L0, Format::Int32, at.value);
    p.loadi_bits(LReg::L0, 1 << (count - 1));
    p.store(LReg::L0, Format::Int32, at.bit);
    let ins = round(cols, order);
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
    constants: impl FnOnce(&mut Program),
    each: impl Fn(&mut Program),
) -> Code {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.raw(thread_entry(addr_mod_entry(HALF_MOD as usize).dst_incr, 32));
    p.raw(set_rwc_zero());
    constants(&mut p);
    // `L6` = a lane's column within its vector's first row's: 32 a lane row, 2 a lane.
    p.loadi_bits(LReg::L7, 14);
    p.and(LReg::LANE_X2, LReg::L7, LReg::L6);
    p.loadi_bits(LReg::L7, 48);
    p.and(LReg::LANE_X2, LReg::L7, LReg::L7);
    p.shl(LReg::L7, 1, LReg::L7);
    p.iadd(LReg::L7, LReg::L6);
    p.loadi_bits(LReg::L7, 0);
    // Half a tile: four groups of four rows, 128 columns each, then the next half's.
    let mut h = Program::with_policy(LoopPolicy::Unrolled);
    h.ins.clear();
    for g in 0..4 {
        for (o, base) in [(0, 0), (2, 1), (16, 16), (18, 17)] {
            let o = 4 * g + o;
            h.load(LReg::L0, Format::Int32, o);
            h.iadd_imm(LReg::L7, (128 * g) as i32 + base, LReg::L1);
            h.iadd(LReg::L6, LReg::L1);
            each(&mut h);
            let step = if o == 30 { HALF_MOD } else { 0 };
            h.raw(tt_isa::sfpu::store(0, Format::Int32.mod0(), step, o).unwrap());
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
        .then(Code::plain(vec![set_rwc_zero()]))
}

/// Rounds of the cut: every place is below `2^13`, the rounds' widest candidate.
pub(super) const CUT_ROUNDS: u32 = 13;

/// The math role's program for a dense row of `cols` columns, `k` of its complete ones kept.
pub fn math(cols: usize, k: usize) -> Code {
    assert!(
        cols > 0 && tiles(cols) <= MAX_TILES,
        "a row of {cols} columns: at most {} tiles in Dst",
        MAX_TILES
    );
    assert!((1..2048).contains(&k), "{k} kept: 1 to 2,047");
    let at = At::of(tiles(cols));
    // The limit into every lane, and the threshold's need.
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.load(LReg::L4, Format::Int32, at.limit);
    p.loadi_bits(LReg::L2, 0);
    p.if_(Cond::Eq0(LReg::LANE_X2), |p| p.mov(LReg::L4, LReg::L2));
    fold(&mut p);
    p.store(LReg::L0, Format::Int32, at.limit);
    p.loadi_bits(LReg::L0, k as u32);
    p.store(LReg::L0, Format::Int32, at.need);
    let scores = keys(
        cols,
        |p| {
            p.load(LReg::L5, Format::Int32, at.limit);
            p.loadi_bits(LReg::L4, NONE);
            p.loadi_bits(LReg::L3, LAST);
        },
        |p| {
            p.and(LReg::L0, LReg::L3, LReg::L0);
            p.if_(Cond::LessEq(LReg::L5, LReg::L1), |p| {
                p.mov(LReg::L4, LReg::L0)
            });
        },
    );
    // The cut's need: the complete columns past the `k`.
    let places = keys(
        cols,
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
                        p.neg(LReg::L1, LReg::L2)
                    });
                });
            });
            p.if_(Cond::Lt0(LReg::L0), |p| p.neg(LReg::L1, LReg::L2));
            p.mov(LReg::L2, LReg::L0);
        },
    );
    let mut out = Program::new();
    out.load(LReg::L5, Format::Int32, at.value);
    out.iadd_imm(LReg::L5, -1, LReg::L5);
    out.for_each_row_group(32 * cols.div_ceil(512) as u32, |p, o| {
        p.load(LReg::L0, Format::Int32, o);
        p.raw(encode::sfpgt(LReg::L5.index(), 0, 8).unwrap());
        p.isub_from(LReg::ZERO, LReg::L0);
        p.store(LReg::L0, Format::Int32, o);
    });
    Code::plain(p.finish())
        .then(scores)
        .then(rounds(cols, 31, Order::Magnitudes))
        .then(places)
        .then(rounds(cols, CUT_ROUNDS, Order::Magnitudes))
        .then(out.finish_code())
}

/// A job's slots and semaphores: the dense row's tiles, the limit's slot and the result's tiles.
#[derive(Clone, Debug)]
pub struct Layout {
    pub in_at: u64,
    pub limit_at: u64,
    pub out_at: u64,
    unpacked: Semaphore,
    computed: Semaphore,
    pub init: Vec<SemaphoreInit>,
}

/// [`Layout`] for a row of `tiles` dense tiles in `arena`.
pub fn plan_layout_in(tiles: usize, arena: tt_isa::l1::Region) -> Result<Layout, PlanError> {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    req.scratch("choose row", tiles as u64 * TILE_SLOT, align, 0..1);
    req.scratch("choose limit", TILE_SLOT, align, 0..1);
    req.scratch("choose result", tiles as u64 * TILE_SLOT, align, 0..1);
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
/// read) into `Dst`, [`math`], the result's tiles out of the scores' rows.
pub fn roles(layout: &Layout, cols: usize, k: usize) -> crate::code::LoopedRoles {
    let n = tiles(cols);
    let mut unpack = thread_config();
    unpack.extend(clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, layout.in_at);
    unpack.extend(config_program(&words));
    for t in 0..n {
        unpack.extend(unpack_tile_to_dst(
            layout.in_at + t as u64 * TILE_SLOT,
            64 * t as u32,
        ));
    }
    unpack.extend(unpack_datums_to_dst(
        layout.limit_at,
        0,
        64,
        At::of(n).limit,
    ));
    unpack.extend(sync::post_after(Unit::Unpacker0, layout.unpacked));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    let mut first = vec![state_id()];
    first.extend(sync::take(layout.unpacked, Before::SFPU));
    let mut math = Code::plain(first).then(math(cols, k));
    math.ins
        .extend(sync::post_after(Unit::Sfpu, layout.computed));
    let mut pack = vec![state_id()];
    pack.extend(sync::take(layout.computed, Before::PACKER));
    for t in 0..n {
        pack.extend(pack_tile_from_dst(
            layout.out_at + t as u64 * TILE_SLOT + TILE_DATA,
            64 * t as u32,
        ));
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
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

    /// A dense row's datums in the order `Dst` holds them (faces), from row-major ones.
    fn faces(dense: &[u32]) -> Vec<u32> {
        (0..1024)
            .map(|i| {
                let (f, r, c) = (i / 256, i / 16 % 16, i % 16);
                dense[(f / 2 * 16 + r) * 32 + f % 2 * 16 + c]
            })
            .collect()
    }

    fn run(row: &[f32], limit: usize, k: usize) -> Vec<bool> {
        run_program(&math(row.len(), k).expand(), row, limit)
    }

    fn run_program(program: &[Instruction], row: &[f32], limit: usize) -> Vec<bool> {
        let n = tiles(row.len());
        // Padding columns hold a value that would win if it were counted.
        let mut dense: Vec<u32> = row.iter().map(|x| x.to_bits()).collect();
        dense.resize(1024 * n, f32::MAX.to_bits());
        let mut v = Vector::new();
        for (t, d) in dense.chunks(1024).enumerate() {
            v.put_tile(64 * t, &faces(d));
        }
        // The limit's slot holds other datums beside it.
        let mut limits = vec![0x1234_5678; 1024];
        limits[0] = limit as u32;
        v.put_tile(64 * n, &limits);
        v.run(program).unwrap();
        let mut out = vec![0; 1024 * n];
        for t in 0..n {
            for (i, x) in v.tile(64 * t).into_iter().enumerate() {
                let (f, r, c) = (i / 256, i / 16 % 16, i % 16);
                out[1024 * t + (f / 2 * 16 + r) * 32 + f % 2 * 16 + c] = x;
            }
        }
        let written = &out[..row.len().next_multiple_of(512)];
        assert!(written.iter().all(|&x| x <= 1), "a Bool's datums");
        assert!(written[row.len()..].iter().all(|&x| x == 0), "padding");
        out[..row.len()].iter().map(|&x| x == 1).collect()
    }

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

    #[test]
    fn the_program_leaves_out_what_the_reference_does() {
        for (n, k) in [(2176, 512), (64, 5), (1024, 100), (130, 128), (512, 33)] {
            let limits = [n, n - 1, k + 1, k, k - 1, 1, 0];
            for (what, row) in cases(n, k) {
                for limit in limits.into_iter().filter(|&l| l <= n) {
                    assert_eq!(
                        run(&row, limit, k),
                        reference(&row, limit, k),
                        "{n} columns, {limit} complete, {k} kept: {what}"
                    );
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
            let wrong = run_program(&math(2176, 513).expand(), &row, 2176);
            assert_ne!(wrong, reference(&row, 2176, 512), "{what}");
        }
    }

    #[test]
    fn the_program_s_loops_are_the_runner_s_and_its_length_is_known() {
        let code = math(2176, 512);
        let (stored, _) = code.stored().unwrap();
        code.fused().unwrap();
        println!(
            "{} words stored, {} pushed",
            stored.len(),
            code.expand().len()
        );
    }
}
