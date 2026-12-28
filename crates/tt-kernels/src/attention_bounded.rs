//! Attention over many positions whose scores are bounded, one kernel a block of keys
//! ([`attention_bounded`]).
//!
//! A softmax subtracts its row's maximum so that no exponential overflows. Where the scores cannot
//! be large there is nothing to subtract: queries and keys of bounded norms give `|q k|` a bound
//! ([`MAX_SCORE`]) under which `e^s` and a sum of 2^20 of them are ordinary FP32 numbers. Then `softmax(S) V = (e^S V) / (e^S 1)`, both sums run over the keys in any order, and
//! blocks of keys (on one unit or several) combine by addition alone: no running maximum, no
//! rescale, no exponential of a difference of maxima.
//!
//! **A block** (`lb` keys, `g` items: a query head's tile row of positions each, all of one
//! key/value head) is one launch of the three roles, in two phases:
//!
//! 1. `P = exp((q K^T + bias) scale)`: the products of a tile of `P` accumulate in `Dst`, the SFPU
//!    exponentiates them there ([`exp_code`], in the role [`exp_on`] names), and the tile is packed to L1. The bias (a mask:
//!    zero for a key seen, [`MASKED`] for one that is not) is one more `K` tile of the same
//!    product: `S += E M^T`, `E` ones in column 0 where column 0 of `M` serves every row, or the
//!    identity where each row has its own.
//! 2. `O += P V` and `L += P 1`: one product by `V` with a tile of ones beside it, continuing from
//!    the partials in L1. `L` comes out in every column of its tile.
//!
//! The unpack role enters phase 2 once the pack role has packed all of `P` (`stored`). After a
//! chain's last block `O / L` is written, or, for a piece of a chain, `O` and `L` themselves, which
//! [`attention_bounded_merge`] adds up.
//!
//! **Reads.** A block's keys and values lie in one half of their slots while the kernel before works from
//! the other. Many units read the same blocks (every tile row of a chunk's positions, the same cache):
//! in groups of [`SHARED`] one reads them from GDDR and the others copy them from its L1, handed
//! over by credits (`shared_reads`). The session then takes the op as linked, a chain one job.
//!
//! **Contract.** The performance contract (ADR 0008): deterministic, not bit for bit the softmax
//! composed. Each step's arithmetic is a product's of the engine or an SFPU program's of this
//! crate, so a gate predicts the result exactly from their models (`step397_attention_bounded`).
//! The caller answers for the bound: [`MAX_SCORE`], and at least one key seen by every row.

use std::sync::Arc;

use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::cfg::generated::thcon;
use tt_isa::dm::{op, record, TILE_DATA, TILE_SLOT};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Semaphore, Unit};

use crate::code::{Code, Loop, LoopedRoles};
use crate::datapath::{pack_dest_units, tile_base_units as units};
use crate::kind;
use crate::l1::Requirements;
use crate::loops::Item;
use crate::matmul::{self, Fidelity, LiveRows, MatmulSemaphores, SrcRoute};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::{code_for_rows, kind_sfpu, Broadcast};
use crate::sfpu::{ConfigLReg, Format, LReg, Program};
use crate::tensor::{
    block_ref, share_semaphore_init, DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError,
    Work,
};
use crate::tile_op::dst::DstPlan;

/// The largest `|score|` (after the scale) a caller may bring: `e^60 < 2^87`, so a sum of 2^20 of
/// them times values below `2^20` is an FP32 number, and `e^-60 > 2^-87` a normal one.
pub const MAX_SCORE: f64 = 60.0;

/// The bias of a key a row does not see, for a scale of 1/4 or more: added to `q k` before the scale.
/// Exact in every format a bias comes in (a power of two), and below the exponential's floor
/// ([`EXP_FLOOR`]) for every score.
pub const MASKED: f32 = -1024.0;
/// The least scale [`MASKED`] serves.
pub const MASKED_SCALE: f32 = 0.25;

/// The base-2 exponent the exponential is held above: a masked key's weight is `2^-120`, at most
/// `2^(-120 + 87)` of the smallest seen one's.
pub const EXP_FLOOR: f64 = -120.0;

/// `2^-g` on `[-1/2, 1/2]` as `1 + g (C1 + g (C2 + g C3))`, relative error below [`EXP_ERROR`].
const EXP_C: [u32; 3] = [0xbf31_7afe, 0x3e78_062a, 0xbd61_510d];
/// The polynomial's largest relative error (`exp_is_within_its_bound` measures the program's).
pub const EXP_ERROR: f64 = 1.05e-4;
/// `1.5 * 2^23`: adding it rounds to an integer in the low mantissa bits.
const EXP_MAGIC: u32 = 0x4b40_0000;

/// The registers of the two row groups the exponential takes at once: the score and then its
/// polynomial, the rounded exponent, the fraction.
const GROUPS: [[LReg; 3]; 2] = [
    [LReg::L0, LReg::L1, LReg::L2],
    [LReg::L3, LReg::L4, LReg::L5],
];
const SCALE: LReg = LReg::L6;
const MAGIC: LReg = LReg::L7;
const C1: ConfigLReg = ConfigLReg::L11;
const C2: ConfigLReg = ConfigLReg::L12;
const C3: ConfigLReg = ConfigLReg::L13;
const FLOOR: ConfigLReg = ConfigLReg::L14;

/// The role that exponentiates a block's scores. The results are the same bits.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExpOn {
    /// The math role, after a subblock's products.
    Math,
    /// The pack role, before it packs them, while the math role multiplies into the other half of
    /// `Dst`; and in fewer instructions ([`Program::interleaved`], the floor in a register).
    Pack,
}

/// Where an op of `items` tile rows of queries, over all heads, exponentiates on `units` units. A row
/// whose keys are cut in pieces for several units is one item.
///
/// `Pack` makes the arithmetic shorter: 960 rows of 16 heads (480 items) over 4,800 to 263,040 keys
/// take 11 to 14% less. But a round's 15 items, whose units each read keys of their own, get slower,
/// by 7% from 66,240 keys (card 0, 120 units, 2026-12-25; `1798209515`..`1798209654`), at every block
/// length tried. Nothing between was timed: only an op with an item a unit or more takes `Pack`.
pub fn exp_on(items: usize, units: usize) -> ExpOn {
    match items >= units {
        true => ExpOn::Pack,
        false => ExpOn::Math,
    }
}

/// The registers [`exp_code`] reads, set once a kernel: nothing between two tiles writes them.
fn exp_constants(p: &mut Program, scale: f32, on: ExpOn) {
    p.constant(C1, EXP_C[0]);
    p.constant(C2, EXP_C[1]);
    p.constant(C3, EXP_C[2]);
    if on == ExpOn::Pack {
        p.constant(FLOOR, score_floor(scale).to_bits());
    }
    p.loadi_bits(MAGIC, EXP_MAGIC);
    p.loadi(SCALE, log2_scale(scale));
}

/// The factor a score takes to its base-2 exponent.
fn log2_scale(scale: f32) -> f32 {
    (f64::from(scale) * std::f64::consts::LOG2_E) as f32
}

/// The score [`exp_code`] holds its argument above: `EXP_FLOOR` over the factor, its low 16 bits
/// dropped (towards zero), so one instruction loads it.
fn score_floor(scale: f32) -> f32 {
    let x = (EXP_FLOOR / f64::from(log2_scale(scale))) as f32;
    f32::from_bits(x.to_bits() & 0xffff_0000)
}

/// `Dst` rows `at..at + 64`, `e^(x scale)` in place: `y = x scale log2 e`, `n = round(y)`, `g = n - y`,
/// `2^-g` by its cubic and `n` added to the exponent. Two row groups in turn, so that the
/// second's instruction fills the cycle the first's takes to land.
fn exp_rows(p: &mut Program, scale: f32, at: u32, on: ExpOn) {
    let floor = score_floor(scale);
    if on == ExpOn::Pack {
        p.interleaved();
    }
    p.for_each_two_row_groups(64, |p, o| {
        let both = |p: &mut Program, step: &dyn Fn(&mut Program, u32, [LReg; 3])| {
            for (o, r) in [at + o, at + o + 2].into_iter().zip(GROUPS) {
                step(p, o, r);
            }
        };
        both(p, &|p, o, [x, t, _]| {
            p.load(x, Format::Fp32, o);
            if on == ExpOn::Math {
                p.loadi(t, floor);
            }
        });
        both(p, &|p, _, [x, t, _]| match on {
            ExpOn::Math => p.min_max(t, x),
            ExpOn::Pack => p.at_least(x, FLOOR),
        });
        both(p, &|p, _, [x, t, _]| p.mad(x, SCALE, MAGIC, t));
        both(p, &|p, _, [_, t, g]| p.sub(t, MAGIC, g));
        // `n` into the exponent field: the magic number's own bits leave at the top.
        both(p, &|p, _, [_, t, _]| p.shl(t, 23, t));
        both(p, &|p, _, [x, _, g]| p.nmad(x, SCALE, g, g));
        both(p, &|p, _, [x, _, g]| p.mad(g, C3.lreg(), C2.lreg(), x));
        both(p, &|p, _, [x, _, g]| p.mad(x, g, C1.lreg(), x));
        both(p, &|p, _, [x, _, g]| p.mad(x, g, LReg::ONE, x));
        both(p, &|p, _, [x, t, _]| p.iadd(t, x));
        both(p, &|p, o, [x, ..]| p.store(x, Format::Fp32, o));
    });
}

/// The exponential of a tile at `Dst` rows 0..64 as one program, constants and rows: what a gate
/// interprets.
pub fn exp_code(scale: f32, on: ExpOn) -> Code {
    let mut p = Program::new();
    exp_constants(&mut p, scale, on);
    exp_rows(&mut p, scale, 0, on);
    p.finish_code()
}

/// How a block's keys are masked.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Bias {
    /// Every key is seen by every row.
    None,
    /// One column of the bias for every row: the one a chain's blocks name.
    One,
    /// A column a position: an item's row `r` its tile's column `r`.
    Each,
}

/// Keys, values and their bias that a chain's blocks index: a cache, or a chunk's own rows.
#[derive(Copy, Clone, Debug)]
pub struct Segment<'a> {
    pub k: &'a DramTensor,
    pub v: &'a DramTensor,
    /// Added to the scores, of the keys' dtype and a row a key: a column that every row of an item
    /// takes ([`Bias::One`]), or a column a position ([`Bias::Each`]).
    pub bias: Option<(&'a DramTensor, Bias)>,
}

/// One block of keys.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    pub segment: usize,
    /// Its keys, whole tiles of them: the op's `lb`, or fewer.
    pub keys: usize,
    /// `[row, col]` of the block's first key and value.
    pub k: [usize; 2],
    pub v: [usize; 2],
    /// `[row, col]` of its bias, where the segment has one: the column itself of a [`Bias::One`], the
    /// same `col % 32` in every such block of a chain, or the first of a tile of positions.
    pub bias: [usize; 2],
}

/// `g` items of one key/value head against `blocks` in order, on one unit.
#[derive(Clone, Debug)]
pub struct Chain {
    /// `[row, col]` of each item's tile row of queries, and of its result.
    pub q: Vec<[usize; 2]>,
    pub o: Vec<[usize; 2]>,
    pub blocks: Vec<Block>,
    /// Its place among the pieces of `partials`, where it writes `O` and `L` instead of `O / L`.
    pub partial: Option<usize>,
}

/// The pieces of one chain, and where its result goes.
#[derive(Clone, Debug)]
pub struct Merge {
    pub pieces: Vec<usize>,
    pub o: Vec<[usize; 2]>,
}

/// Most pieces of a chain that [`attention_bounded_merge`] adds one after another; more are laid side
/// by side ([`Partials::Beside`]) and accumulated in `Dst`.
pub const MERGED_IN_TURN: usize = 4;

/// Where the chains' pieces leave their `[O | L]`.
#[derive(Clone, Copy, Debug)]
pub enum Partials<'a> {
    /// A piece's item a tile row, [`partial_cols`] wide: [`attention_bounded_merge`]'s.
    Rows(&'a DramTensor),
    /// Tile `j` of a chain's item a tile row, the chain's `pieces` side by side in it: a reduction's
    /// terms (`Session::reduce_partials`), whose sums [`attention_bounded_divide`] takes.
    Beside(&'a DramTensor, usize),
}

impl<'a> Partials<'a> {
    fn tensor(self) -> &'a DramTensor {
        match self {
            Partials::Rows(t) | Partials::Beside(t, _) => t,
        }
    }

    /// Whether piece `piece` of chains of `g` items has its place.
    fn holds(self, piece: usize, g: usize, dv: usize) -> bool {
        let t = self.tensor();
        t.elem == Elem::F32
            && match self {
                Partials::Rows(t) => t.cols == partial_cols(dv) && (piece + 1) * g * 32 <= t.rows,
                Partials::Beside(t, n) => {
                    n > 0 && t.cols == n * 32 && (piece / n + 1) * g * partial_cols(dv) <= t.rows
                }
            }
    }

    /// Item `i`'s `O` (from slot `o`) and `L` (`l`) written as piece `piece`'s.
    fn writes(
        self,
        [piece, i, g]: [usize; 3],
        dvt: usize,
        [o, l]: [u64; 2],
    ) -> Result<Vec<[u32; 8]>> {
        let mut writes = Vec::new();
        match self {
            Partials::Rows(t) => {
                let row = (piece * g + i) * 32;
                writes.extend(row_run(t, [row, 0], dvt, o, true)?);
                writes.extend(row_run(t, [row, dvt * 32], 1, l, true)?);
            }
            Partials::Beside(t, n) => {
                let row = (piece / n * g + i) * (dvt + 1);
                let slots = (0..dvt).map(|j| o + j as u64 * TILE_SLOT).chain([l]);
                for (j, slot) in slots.enumerate() {
                    let at = [(row + j) * 32, piece % n * 32];
                    writes.extend(row_run(t, at, 1, slot, true)?);
                }
            }
        }
        Ok(writes)
    }
}

/// Columns a piece's item takes in `partials`: `O`, then `L`'s tile.
pub fn partial_cols(dv: usize) -> usize {
    dv + 32
}

/// A chain's L1.
#[derive(Clone, Debug)]
struct Slots {
    q: u64,
    first: u64,
    eye: u64,
    /// Keys (their bias's tiles after them) and values, a half a block in turn.
    k: [u64; 2],
    /// The tile of ones, both halves of the values in the slots after it.
    ones_b: u64,
    v: [u64; 2],
    p: u64,
    o: u64,
    l: u64,
    sems: MatmulSemaphores,
    cleared: Semaphore,
    loaded: Semaphore,
    stored: Semaphore,
    /// The quotient's own, starting at one where the blocks' starts at a section each: with one set
    /// of starting values it joins their region.
    quotient_free: Semaphore,
    init: Vec<crate::runtime::SemaphoreInit>,
}

fn error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("bounded attention: {what}"))
}

fn plan(tiles: [usize; 3], g: usize, kv_slot: u64) -> Option<Slots> {
    plan_in(crate::l1::arena(), tiles, g, kv_slot)
}

fn plan_in(
    arena: tt_isa::l1::Region,
    [kt, nt, dvt]: [usize; 3],
    g: usize,
    kv_slot: u64,
) -> Option<Slots> {
    let mut req = Requirements::new(1);
    let mut take = |name, tiles: usize, slot: u64| {
        req.scratch(name, tiles as u64 * slot, tt_isa::dram::ALIGN, 0..1)
    };
    let q = take("bounded q", g * kt, TILE_SLOT);
    let first = take("bounded first column", 1, TILE_SLOT);
    let eye = take("bounded identity", 1, TILE_SLOT);
    // The bias's tiles follow the keys'.
    let k = [0; 2].map(|_| take("bounded k", (kt + 1) * nt, kv_slot));
    let v = take("bounded ones and values", 1 + 2 * nt * dvt, kv_slot);
    let p = take("bounded p", g * nt.max(dvt), TILE_SLOT);
    let o = take("bounded o", g * dvt, TILE_SLOT);
    let l = take("bounded l", g, TILE_SLOT);
    let sems = MatmulSemaphores::declare(&mut req, 0..1);
    let cleared = req.semaphore("bounded cleared", 0, 0..1);
    let loaded = req.semaphore("bounded loaded", 0, 0..1);
    let stored = req.semaphore("bounded stored", 0, 0..1);
    let quotient_free = req.semaphore("bounded quotient free", 1, 0..1);
    let plan = req.plan(arena).ok()?;
    let sems = MatmulSemaphores::planned(&plan, sems);
    Some(Slots {
        q: plan.addr(q),
        first: plan.addr(first),
        eye: plan.addr(eye),
        k: k.map(|k| plan.addr(k)),
        ones_b: plan.addr(v),
        v: [0, 1].map(|half| plan.addr(v) + (1 + half * nt * dvt) as u64 * kv_slot),
        p: plan.addr(p),
        o: plan.addr(o),
        l: plan.addr(l),
        sems,
        cleared: plan.semaphore(cleared),
        loaded: plan.semaphore(loaded),
        stored: plan.semaphore(stored),
        quotient_free: plan.semaphore(quotient_free),
        init: matmul::subblock_init(&plan.semaphore_init(), sems, DstPlan::HALF),
    })
}

fn kv_route(kv: Elem) -> Option<SrcRoute> {
    use tt_isa::format::TileFormat;
    match kv {
        Elem::F32 => Some(SrcRoute::Tf32FromFp32),
        Elem::BF16 => SrcRoute::edges(TileFormat::FP32, TileFormat::BF16),
        _ => None,
    }
}

/// Whether a chain of `g` items of `d`, blocks of `lb` keys and values of `dv` in `kv` fits.
pub fn fits([d, lb, dv]: [usize; 3], g: usize, kv: Elem) -> bool {
    let whole = |x: usize| x > 0 && x % 32 == 0;
    g > 0
        && [d, lb, dv].into_iter().all(whole)
        && kv_route(kv).is_some_and(|r| plan([d / 32, lb / 32, dv / 32], g, r.b_slot()).is_some())
}

/// `chains` over blocks short enough for the arena as it is, and their length: each block that is longer
/// cut into some that are not, its keys in the same order. `None` where `lb` fits, or nothing does.
///
/// Whoever cut the chains may have done so for the whole arena, on a thread that does not know what of
/// it the capture on the card's own keeps for its plan ([`crate::l1::arena`]).
pub fn shortened(
    chains: &[Chain],
    [d, lb, dv]: [usize; 3],
    kv: Elem,
) -> Option<(Vec<Chain>, usize)> {
    let g = chains.first()?.q.len();
    if fits([d, lb, dv], g, kv) {
        return None;
    }
    let mut shorter = BLOCKS.into_iter().filter(|&shorter| shorter < lb);
    let most = shorter.find(|&shorter| fits([d, shorter, dv], g, kv))?;
    let cut = |b: &Block| {
        let b = *b;
        (0..b.keys).step_by(most).map(move |at| Block {
            segment: b.segment,
            keys: most.min(b.keys - at),
            k: [b.k[0] + at, b.k[1]],
            v: [b.v[0] + at, b.v[1]],
            bias: [b.bias[0] + at, b.bias[1]],
        })
    };
    let chains = chains.iter().map(|c| Chain {
        blocks: c.blocks.iter().flat_map(cut).collect(),
        ..c.clone()
    });
    Some((chains.collect(), most))
}

/// Whether such a block lies in the arena's first two thirds, clear of the ring's half that the next
/// product's first chunk of weights is read into (`matmul::BlockStreamLayout::placed`): its units
/// then read those weights under this op.
fn leaves_room([d, lb, dv]: [usize; 3], g: usize, kv: Elem) -> bool {
    let mut arena = crate::l1::arena();
    arena.end -= arena.len() / 3;
    let tiles = [d / 32, lb / 32, dv / 32];
    kv_route(kv)
        .is_some_and(|r| crate::l1::unnoted(|| plan_in(arena, tiles, g, r.b_slot())).is_some())
}

/// The longest block no longer than `lb` that leaves the next product room ([`leaves_room`]), or
/// `lb`.
///
/// For chains with a unit for every block, where shorter blocks cost the chain only more partials to
/// add up. A unit with several blocks would read its partials back more often, and at long contexts
/// lose more than the product gains.
fn with_room([d, lb, dv]: [usize; 3], g: usize, kv: Elem) -> usize {
    [lb].into_iter()
        .chain(BLOCKS)
        .find(|&shorter| shorter <= lb && leaves_room([d, shorter, dv], g, kv))
        .unwrap_or(lb)
}

/// Cycles of an item's part of a block: its partials read back and packed, and each tile of keys'
/// products and exponential. Fitted to `d = dv = 128`, BF16 keys and values, HiFi2, 30 tile rows of 16
/// heads over 8,192 and 65,536 keys (card 0, 2026-12-23): within 25% of all seven shapes measured. The
/// exponential's two row groups at a time then took 150 cycles off a tile of keys at three of them.
const ITEM_CYCLES: u64 = 3630;
const KEY_TILE_CYCLES: u64 = 810;
/// Bytes read a cycle of an op's time that the reads add beside the arithmetic: 0.55 of their time at
/// 450 GB/s. The same fit's.
const READ_BYTES_A_CYCLE: u64 = 606;

/// The keys a block may hold.
const BLOCKS: [usize; 11] = [384, 352, 320, 288, 256, 224, 192, 160, 128, 64, 32];

/// The `(g, lb)` expected to take least: `groups` query heads a key/value head, `rows` tile rows of
/// positions over all key/value heads, each against `segments` keys, on `units` units.
///
/// More heads a chain read the keys fewer times; more keys a block read the partials back fewer
/// times. Both take L1, and which binds depends on the units there are for the chains. Where a chain
/// is cut among units, the length that divides its keys evenly among them wins ([`BLOCKS`]).
pub fn shape(
    [d, dv]: [usize; 2],
    groups: usize,
    rows: usize,
    segments: &[usize],
    kv: Elem,
    units: usize,
) -> Option<(usize, usize)> {
    let slot = kv_route(kv)?.b_slot();
    let tiles = (d / 32 + 1 + dv / 32) as u64;
    let cycles = |g: usize, lb: usize| {
        let chains = rows * (groups / g);
        let blocks: usize = segments.iter().map(|l| l.div_ceil(lb)).sum();
        let pieces = (units / chains.max(1)).min(blocks).max(1);
        // `Session::attention_bounded` cuts chains only where there are units for the pieces.
        let deep = match pieces {
            1 => chains.div_ceil(units) * blocks,
            n => blocks.div_ceil(n),
        };
        let nt = (lb / 32) as u64;
        let work = (deep * g) as u64 * (ITEM_CYCLES + KEY_TILE_CYCLES * nt);
        work + (chains * blocks) as u64 * nt * tiles * slot / READ_BYTES_A_CYCLE
    };
    let (g, lb) = (1..=groups)
        .rev()
        .filter(|g| groups % g == 0)
        .flat_map(|g| BLOCKS.map(|lb| (g, lb)))
        .filter(|&(g, lb)| fits([d, lb, dv], g, kv))
        .min_by_key(|&(g, lb)| cycles(g, lb))?;
    let chains = rows * (groups / g);
    let blocks: usize = segments.iter().map(|l| l.div_ceil(lb)).sum();
    Some(match chains * blocks <= units {
        true => (g, with_room([d, lb, dv], g, kv)),
        false => (g, lb),
    })
}

/// Keys a block of [`shape_of_rows`]'s chains where each has blocks enough for its units.
const SHORT_BLOCK: usize = 96;
/// Pieces a chain, and keys over all chains' rows, from which and up to which tile rows are left a
/// chain each ([`shape_of_rows`]).
const APART_PIECES: usize = 12;
const APART_KEYS: usize = 2 * 17_280;

/// How `rows` stacks of `deep` tile rows, a stack's all behind the same columns of every mask, are
/// made chains: `(tile rows a chain, items a chain, lb)`, an item a query head's tile row.
///
/// One chain a stack reads its keys once. A chain a tile row leaves them to be read by a unit in
/// [`SHARED`] of those that want them, but cuts a short cache into fewer pieces to add up. Rounds of
/// five tile rows of one head, `d = dv = 128`, BF16, 120 units, performance contract (card 0,
/// 2026-12-25, us, one run a shape; `1798166917`, `1798168649`..`1798169111`):
///
/// | keys, stacks | a chain a tile row | one a stack, 384 keys a block | 96 |
/// |---|--:|--:|--:|
/// | 4,800 x 2, x 3 | 102, 170 | 117, 123 | |
/// | 17,280 x 1, x 2, x 3 | 144, 185, 417 | 142, 193, 278 | 190, 205, 244 |
/// | 66,240 x 1, x 3 | 304, 1,374 | 305, 520 | 268, 433 |
/// | 263,040 x 1, x 3 | 890, 5,266 | 607, 1,523 | 524, 1,198 |
///
/// So a chain a stack, but where a chain a row has [`APART_PIECES`] and the keys are few. Its blocks
/// are the longest that leave the next product room ([`with_room`]) where the longest leave it units
/// without one, for there are fewer pieces then;
/// where every unit has several, short ones, whose reads and arithmetic overlap sooner.
/// Where L1 does not hold a stack's items at once, [`shape`]'s chains of one tile row.
pub fn shape_of_rows(
    [d, dv]: [usize; 2],
    [groups, deep]: [usize; 2],
    rows: usize,
    segments: &[usize],
    kv: Elem,
    units: usize,
) -> Option<(usize, usize, usize)> {
    let (g, lb) = shape([d, dv], groups, rows * deep, segments, kv, units)?;
    let apart = Some((1, g, lb));
    let chains = rows * deep * (groups / g);
    let keys: usize = segments.iter().sum();
    let few = units / chains.max(1) >= APART_PIECES && rows * keys <= APART_KEYS;
    if deep == 1 || few || rows > units {
        return apart;
    }
    let items = groups * deep;
    let holds = |lb: &usize| fits([d, *lb, dv], items, kv);
    let Some(longest) = BLOCKS.into_iter().find(holds) else {
        return apart;
    };
    let blocks: usize = segments.iter().map(|l| l.div_ceil(longest)).sum();
    let lb = match blocks < units / rows.max(1) {
        true => with_room([d, longest, dv], items, kv),
        false => longest.min(SHORT_BLOCK),
    };
    Some((deep, items, lb))
}

const SLOT: u32 = 28;
const A_ROW: u32 = 29;
const A_ROW_STEP: u32 = 30;
const O_PRIOR: u32 = 40;
const L_PRIOR: u32 = 42;
const FIXED: u32 = 44;
/// The pack role's.
const OUT: u32 = 40;
const OUT_L: u32 = 41;
const PACK_ROW: u32 = 50;

/// `n` tiles cut into subblocks of as many as a `Dst` section holds, the last the rest.
fn subblocks(n: usize) -> Vec<usize> {
    let most = DstPlan::HALF.capacity();
    (0..n).step_by(most).map(|at| most.min(n - at)).collect()
}

/// `body(item, section of its first subblock)` for `g` items of `each` subblocks, the sections in turn:
/// one item's words repeated, or two's where an item's subblocks are odd.
fn items(
    g: usize,
    each: usize,
    code: &mut Vec<Instruction>,
    loops: &mut Vec<Loop>,
    mut body: impl FnMut(&mut Vec<Instruction>, usize),
) {
    let period = 1 + each % 2;
    let start = code.len();
    if g >= period {
        (0..period).for_each(|i| body(code, i * each % 2));
        if g / period > 1 {
            loops.push(Loop {
                start: start as u32,
                len: (code.len() - start) as u32,
                count: (g / period) as u32,
            });
        }
    }
    (0..g % period).for_each(|i| body(code, i * each % 2));
}

/// The roles of one block whose keys and values lie in half `half`: see the module's documentation.
/// `first` starts `O` and `L`; a later block continues them.
///
/// `Dst` is handed over by halves (`tile_op::dst`): a subblock of up to four tiles of `P`, or of
/// `O`, accumulates in one while the pack role drains the other, and each step of its products
/// holds the left operand's tile in `SrcB` while the right's pass.
#[allow(clippy::too_many_arguments)]
fn block_roles(
    at: &Slots,
    half: usize,
    [g, kt, nt, dvt]: [usize; 4],
    route: SrcRoute,
    fidelity: Fidelity,
    scale: f32,
    first: bool,
    bias: Bias,
    on: ExpOn,
) -> Result<LoopedRoles> {
    let slots = route.slots();
    let fmts = route.src_formats();
    let slot = units(TILE_SLOT);
    let (at_k, at_v) = (at.k[half], at.v[half]);
    let dst = DstPlan::HALF;
    let add = |d: u32, a: u32, b: u32| encode::adddmareg(d, a, b).unwrap();
    let set =
        |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(backend::set_gpr(gpr, v).unwrap());
    let lowered = |items: Vec<Item>| crate::loops::lower_with(&items, false).words;
    let scores = matmul::pair_code((at.q, at_k), fmts, fidelity, true, LiveRows::All);
    let values = matmul::pair_code((at.p, at.ones_b), fmts, fidelity, false, LiveRows::All);
    // Ones have no low bits: one phase is their whole product, on the same address modifiers.
    let ones = matmul::pair_code((at.p, at.ones_b), fmts, Fidelity::Lo, false, LiveRows::All);
    assert_eq!(ones.math_mods, values.math_mods);
    let (keys, columns) = (subblocks(nt), subblocks(dvt));

    // Unpack. Both unpackers' `X` steps a slot, so their counters name the tile:
    // `FirstDatum = (Z YDim + Y) XDim + X`. An unpack latches them as it issues, so the next is aimed
    // with nothing drained and no configuration written. `A`'s row is its base's, its tile `Y`;
    // `B`'s row is `Z`, its tile in the row `Y`, `row` tiles a row.
    let aimed = |from: &tt_isa::backend::ConfigWords, row: usize| {
        let mut words = *from;
        let datums = |slot: u64| (slot / ((slot - TILE_DATA) / 1024)) as u32;
        let of = |x: u32, y: usize, format| {
            tt_isa::tile::TileDescriptor::zeroed()
                .with_x_dim(x)
                .with_y_dim(y as u32)
                .with_is_uncompressed(true)
                .with_in_data_format_raw(format)
        };
        let code = |f: tt_isa::tile::L1Format| f.code().expect("a measured format");
        words
            .set(thcon::THCON_SEC0_REG5_Tile_x_dim_cntx0, datums(slots.b))
            .unwrap();
        for (at, d) in [
            (
                thcon::THCON_SEC0_REG0_TileDescriptor,
                of(datums(slots.b), row, code(fmts.b)),
            ),
            (
                thcon::THCON_SEC1_REG0_TileDescriptor,
                of(datums(slots.a), 1, code(fmts.a)),
            ),
        ] {
            for (i, w) in d.words().iter().enumerate().take(2) {
                words.seed(at.addr32() + i as u16, *w).unwrap();
            }
        }
        let mut changed = tt_isa::backend::ConfigWords::new();
        for (&(a, new), &(b, old)) in words.words().iter().zip(from.words()) {
            assert_eq!(a, b, "a word `pair_code` writes");
            if new != old {
                changed.seed(a, new).unwrap();
            }
        }
        (words, crate::datapath::config_program(&changed))
    };
    let configured = || {
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap()
    };
    const Y: u32 = 1;
    const Z: u32 = 2;
    // `B`'s next tile: row `z`, tile `y`.
    let aim_b = |p: &mut Vec<Instruction>, z: usize, y: usize| {
        assert!(z < 256 && y < 256, "the input address takes eight bits");
        for (which, v) in [(Z, z), (Y, y)] {
            let to = encode::Setadc::ZERO.u0(1).xyzw(which).new_value(v as u32);
            p.push(to.encode().unwrap());
        }
    };
    let first_a = encode::Setadcxy::ZERO.u1(1).y0(1).encode().unwrap();
    // `A`'s row at the base in `gpr`, once unpacker 1 has read the one before.
    let row_a = |p: &mut Vec<Instruction>, gpr: u32| {
        p.push(backend::wait_for_unpacker1(Before::CONFIG).unwrap());
        p.push(crate::datapath::gpr_settled());
        let base = thcon::THCON_SEC1_REG3_Base_address.addr32();
        p.push(backend::write_word(gpr, base).unwrap());
        p.push(tt_isa::sfpu::nop());
        p.push(configured());
        p.push(first_a);
    };
    let one = encode::UnpacrRegular::ZERO.multi_context_mode(1);
    let (a, _) = tt_isa::matrix::Banks::after_reset()
        .unpack_b(one.ch0_y_inc(1))
        .unwrap();
    let b =
        |by: encode::UnpacrRegular| tt_isa::matrix::Banks::after_reset().unpack_a(by).unwrap().0;
    let (next_row, next_tile) = (b(one.ch0_z_inc(1)), b(one.ch0_y_inc(1)));
    let both = b(one.ch0_z_inc(1).ch0_y_inc(1));
    let back = |rows: bool| {
        use tt_isa::adc::{self, Coordinates, Targets, Xy, Zw, ZwCoordinates};
        let u = Targets::UNPACKER0;
        match rows {
            true => adc::advance_cursor_zw(
                u,
                ZwCoordinates {
                    z0: true,
                    w0: false,
                    z1: false,
                    w1: false,
                },
                Zw::default(),
            ),
            false => adc::advance_cursor(
                u,
                Coordinates {
                    x0: false,
                    y0: true,
                    x1: false,
                    y1: false,
                },
                Xy::default(),
            ),
        }
        .unwrap()
    };
    // `n` steps: `A`'s next tile, then `B`'s `w` from where its counters are, down its rows or along
    // one; the next step's `w` one tile, or one row, on.
    let run = |n: usize, w: usize, down: bool| {
        let within = if down { next_row } else { next_tile };
        let mut body = vec![a];
        body.extend(vec![within; w - 1]);
        body.push(both);
        body.push(back(down));
        lowered(vec![Item::Repeat {
            times: n as u32,
            body: body.into_iter().map(Item::I).collect(),
        }])
    };
    let drained = |p: &mut Vec<Instruction>, before: Before| {
        p.push(backend::wait_for_unpacker0(before).unwrap());
        p.push(backend::wait_for_unpacker1(before).unwrap());
    };
    let mut unpack = scores.prelude;
    let mut unpack_loops = Vec::new();
    unpack.extend(aimed(&scores.words, kt).1);
    set(&mut unpack, SLOT, slot);
    set(&mut unpack, A_ROW_STEP, units(kt as u64 * slots.a));
    set(&mut unpack, A_ROW, units(at.q) - units(kt as u64 * slots.a));
    let e = if bias == Bias::Each { at.eye } else { at.first };
    set(&mut unpack, FIXED, units(e));
    // Key `n`'s `kt` tiles lie together, its unpack transposing each: a strip crosses keys. The
    // bias's tiles follow the last key's.
    items(g, keys.len(), &mut unpack, &mut unpack_loops, |p, _| {
        p.push(add(A_ROW, A_ROW_STEP, A_ROW));
        let mut n = 0;
        for &w in &keys {
            row_a(p, A_ROW);
            aim_b(p, n, 0);
            p.extend(run(kt, w, true));
            if bias != Bias::None {
                row_a(p, FIXED);
                aim_b(p, nt, n);
                p.push(a);
                p.extend(vec![next_tile; w]);
            }
            n += w;
        }
    });
    drained(&mut unpack, Before::EVERYTHING);
    // All of `P` is in L1.
    unpack.extend(sync::take(at.stored, Before::UNPACKER));
    unpack.extend(values.prelude);
    let (value_words, to_values) = aimed(&values.words, dvt);
    unpack.extend(to_values);
    set(&mut unpack, A_ROW_STEP, units(nt as u64 * slots.a));
    set(&mut unpack, A_ROW, units(at.p) - units(nt as u64 * slots.a));
    set(&mut unpack, O_PRIOR, units(at.o) - slot);
    set(&mut unpack, L_PRIOR, units(at.l) - slot);
    // The block's values, in rows from the tile of ones.
    let rows = ((at_v - at.ones_b) / slots.b - 1) as usize / dvt;
    let (to_dst, to_src) = matmul::reload_switch(&value_words, at.o);
    // A later block's partials into the section the math role cleared, while no `MVMUL` runs.
    let reload = |p: &mut Vec<Instruction>, prior: u32, section: usize, w: usize| {
        if first {
            return;
        }
        p.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
        p.extend(sync::take(at.cleared, Before::UNPACKER));
        p.push(matmul::src_set_ovrd(false));
        p.extend(crate::datapath::clear_unpacker0_adcs());
        p.extend(crate::datapath::config_program(&to_dst));
        for t in 0..w {
            p.extend(crate::datapath::unpack_datums_to_dst_gpr(
                prior,
                Some(SLOT),
                crate::datapath::TILE_DATUMS,
                dst.row(section, t),
            ));
        }
        p.extend(sync::post_after(Unit::Unpacker0, at.loaded));
        p.push(matmul::src_set_ovrd(true));
        p.extend(crate::datapath::clear_unpacker0_adcs());
        p.extend(crate::datapath::config_program(&to_src));
        p.extend(values.adc.iter().copied());
        p.push(configured());
    };
    let each = columns.len() + 1;
    items(g, each, &mut unpack, &mut unpack_loops, |p, from| {
        p.push(add(A_ROW, A_ROW_STEP, A_ROW));
        row_a(p, A_ROW);
        let mut m = 0;
        for (s, &w) in columns.iter().enumerate() {
            reload(p, O_PRIOR, (from + s) % 2, w);
            aim_b(p, rows, 1 + m);
            p.push(first_a);
            p.extend(run(nt, w, false));
            m += w;
        }
        // The tile of ones, held for every key tile.
        reload(p, L_PRIOR, (from + columns.len()) % 2, 1);
        aim_b(p, 0, 0);
        p.push(first_a);
        p.push(next_tile);
        p.extend(lowered(vec![Item::Repeat {
            times: nt as u32,
            body: vec![Item::I(a)],
        }]));
    });
    drained(&mut unpack, Before::EVERYTHING);
    // Later programs on this thread take their counters from zero.
    for i in [
        encode::Setadcxy::ZERO.u0(1).u1(1).y0(1).encode(),
        encode::Setadczw::ZERO.u0(1).u1(1).z0(1).w0(1).encode(),
    ] {
        unpack.push(i.unwrap());
    }

    // Math.
    let offset = |row: u32| {
        crate::datapath::thread_entry(
            tt_isa::cfg::generated::thread::DEST_TARGET_REG_CFG_MATH_Offset,
            row as u16,
        )
    };
    // `n` steps of a subblock's products: `A`'s tile stays in `SrcB` until its last.
    let (release_a, _) = tt_isa::matrix::Banks::after_reset()
        .unpack_a(encode::UnpacrRegular::ZERO)
        .and_then(|(_, b)| b.release_a())
        .unwrap();
    let steps = |pair: &[Item], section: usize, w: usize, n: usize| {
        let [Item::I(reset), unit @ Item::Repeat { .. }, Item::I(release_both)] = pair else {
            panic!("a pair of whole tiles is a reset, its unit and a release")
        };
        let body = (0..w).flat_map(|t| {
            let last = if t + 1 < w { release_a } else { *release_both };
            [
                Item::I(offset(dst.row(section, t))),
                Item::I(*reset),
                unit.clone(),
                Item::I(last),
            ]
        });
        lowered(vec![Item::Repeat {
            times: n as u32,
            body: body.collect(),
        }])
    };
    // The sums' products: `B`'s tile of ones stays in `SrcA` for every step.
    let (release_b, _) = tt_isa::matrix::Banks::after_reset()
        .unpack_b(encode::UnpacrRegular::ZERO)
        .and_then(|(_, b)| b.release_b())
        .unwrap();
    let sums = |pair: &[Item], section: usize| {
        let [Item::I(reset), unit @ Item::Repeat { .. }, Item::I(release_both)] = pair else {
            panic!("a pair of whole tiles is a reset, its unit and a release")
        };
        let step = |last| [Item::I(*reset), unit.clone(), Item::I(last)];
        let mut all = vec![Item::I(offset(dst.row(section, 0)))];
        if nt > 1 {
            all.push(Item::Repeat {
                times: nt as u32 - 1,
                body: step(release_b).to_vec(),
            });
        }
        all.extend(step(*release_both));
        lowered(all)
    };
    let clear = |p: &mut Vec<Instruction>, section: usize, w: usize| {
        for t in 0..w {
            let block = dst.row(section, t) / 8;
            let blocks = block..block + matmul::dst_tile_blocks();
            p.extend(blocks.map(|b| encode::zeroacc(1, 0, 0, b).unwrap()));
        }
    };
    let mut math_loops = Vec::new();
    let mut math = matmul::math_prelude();
    math.extend(scores.math_mods);
    let constants = {
        let mut p = Program::new();
        exp_constants(&mut p, scale, on);
        p.finish()
    };
    // The exponential of a section's first `w` tiles, in whichever role: its rows are `Dst`'s own.
    let exponential = |p: &mut Vec<Instruction>, section: usize, w: usize| {
        p.push(offset(0));
        for t in 0..w {
            let mut rows = Program::new();
            exp_rows(&mut rows, scale, dst.row(section, t), on);
            let rows = rows.finish_code();
            assert!(rows.loops.is_empty(), "the exponential's rows are replayed");
            p.extend(rows.ins);
        }
    };
    if on == ExpOn::Math {
        math.extend(constants.iter().copied());
    }
    let terms = kt + usize::from(bias != Bias::None);
    items(g, keys.len(), &mut math, &mut math_loops, |p, from| {
        for (s, &w) in keys.iter().enumerate() {
            let section = (from + s) % 2;
            p.extend(sync::take(at.sems.free, Before::MATRIX));
            clear(p, section, w);
            p.extend(steps(&scores.pair_math, section, w, terms));
            if on == ExpOn::Pack {
                p.extend(sync::post_after(Unit::Matrix, at.sems.ready));
                continue;
            }
            p.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
            exponential(p, section, w);
            p.extend(sync::post_after(Unit::Sfpu, at.sems.ready));
        }
    });
    // Phase 2's prelude clears `Dst`: only once the last of `P` has left both halves.
    for _ in 0..dst.sections() {
        math.extend(sync::take(at.sems.free, Before::MATRIX));
    }
    math.extend(matmul::math_prelude());
    math.extend(values.math_mods);
    for _ in 0..dst.sections() {
        math.extend(sync::post_after(Unit::Matrix, at.sems.free));
    }
    items(g, each, &mut math, &mut math_loops, |p, from| {
        for (s, w) in columns.iter().copied().chain([1]).enumerate() {
            let section = (from + s) % 2;
            p.extend(sync::take(at.sems.free, Before::MATRIX));
            if first {
                clear(p, section, w);
            } else {
                p.extend(sync::post_after(Unit::Matrix, at.cleared));
                p.extend(sync::take(at.loaded, Before::MATRIX));
            }
            if s < columns.len() {
                p.extend(steps(&values.pair_math, section, w, nt));
            } else {
                p.extend(sums(&ones.pair_math, section));
            }
            p.extend(sync::post_after(Unit::Matrix, at.sems.ready));
        }
    });
    // Later programs on this thread take `Dst` from row 0.
    math.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
    math.push(offset(0));

    // Pack: the configuration once, then each tile's destination and `Dst` rows from their GPRs.
    let mut words = ConfigWords::new();
    crate::datapath::pack_config(&mut words, at.p + TILE_DATA);
    let mut pack = crate::datapath::config_program(&words);
    set(&mut pack, SLOT, slot);
    let offset_word = tt_isa::cfg::generated::global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset;
    let row_word = |row: u32| {
        let mut w = words;
        w.set(offset_word, row).unwrap();
        let mut found = w.words().iter().filter(|w| w.0 == offset_word.addr32());
        found
            .next()
            .expect("pack_config writes the offset's word")
            .1
    };
    let row_gpr = |section: usize, t: usize| PACK_ROW + (section * dst.capacity() + t) as u32;
    for section in 0..dst.sections() as usize {
        for t in 0..dst.capacity() {
            let row = dst.row(section, t);
            set(&mut pack, row_gpr(section, t), row_word(row));
        }
    }
    let drain = |p: &mut Vec<Instruction>, out: u32, section: usize, w: usize| {
        for t in 0..w {
            p.push(backend::wait_for_packer(Before::CONFIG).unwrap());
            p.push(add(out, SLOT, out));
            p.push(crate::datapath::gpr_settled());
            let dest = thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32();
            p.push(backend::write_word(out, dest).unwrap());
            p.push(backend::write_word(row_gpr(section, t), offset_word.addr32()).unwrap());
            p.push(tt_isa::sfpu::nop());
            p.push(
                backend::stallwait(
                    backend::block::PACKER | backend::block::CONFIG,
                    backend::cond::CONFIG_BUSY,
                )
                .unwrap(),
            );
            p.extend(lowered(crate::datapath::pack_rows_items(
                crate::datapath::TILE_DST_ROWS,
            )));
        }
        p.extend(sync::post_after(Unit::Packer, at.sems.free));
    };
    let dest = |slot0: u64| pack_dest_units(slot0 + TILE_DATA) - slot;
    if on == ExpOn::Pack {
        pack.extend(constants);
    }
    let mut pack_loops = Vec::new();
    set(&mut pack, OUT, dest(at.p));
    items(g, keys.len(), &mut pack, &mut pack_loops, |p, from| {
        for (s, &w) in keys.iter().enumerate() {
            let section = (from + s) % 2;
            match on {
                ExpOn::Math => p.extend(sync::take(at.sems.ready, Before::PACKER)),
                ExpOn::Pack => {
                    p.extend(sync::take(at.sems.ready, Before::EVERYTHING));
                    exponential(p, section, w);
                    p.push(backend::wait_for_sfpu(Before::EVERYTHING).unwrap());
                }
            }
            drain(p, OUT, section, w);
        }
    });
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    pack.extend(sync::post_after(Unit::Packer, at.stored));
    set(&mut pack, OUT, dest(at.o));
    set(&mut pack, OUT_L, dest(at.l));
    items(g, each, &mut pack, &mut pack_loops, |p, from| {
        for (s, w) in columns.iter().copied().chain([1]).enumerate() {
            let out = if s < columns.len() { OUT } else { OUT_L };
            p.extend(sync::take(at.sems.ready, Before::PACKER));
            drain(p, out, (from + s) % 2, w);
        }
    });
    // Later packs read `Dst` from row 0, as does this thread's Vector Unit.
    pack.push(offset(0));
    pack.push(backend::wait_for_packer(Before::CONFIG).unwrap());
    set(&mut pack, PACK_ROW, row_word(0));
    pack.push(crate::datapath::gpr_settled());
    pack.push(backend::write_word(PACK_ROW, offset_word.addr32()).unwrap());
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    for t in 0..3 {
        crate::code::check(&loops[t], code[t].len() as u32).map_err(|e| error(e.to_string()))?;
    }
    Ok((code, loops))
}

/// `out = a (kind) b` over `tiles` tiles, `b` a tile each or, with `per`, one a run of `per`.
fn binary(kind: u32, tiles: usize, slots: [u64; 3], per: Option<usize>) -> Result<Step> {
    binary_with(kind, tiles, slots, per, None)
}

/// [`binary`] on `sems`, whose starting values the caller sets, or its own.
fn binary_with(
    kind: u32,
    tiles: usize,
    [a, b, out]: [u64; 3],
    per: Option<usize>,
    sems: Option<sk::SfpuSemaphores>,
) -> Result<Step> {
    let (operands, code) = code_for_rows(kind, [0.0; 2], Broadcast::None, 32)
        .ok_or_else(|| error(format!("no program for kind {kind:#x}")))?;
    let planned = sk::plan_layout(tiles, operands).map_err(error)?;
    let layout = sk::Layout {
        tiles,
        a_at: a,
        b_at: Some(b),
        b_once: per.is_some(),
        b_per: per,
        c_at: None,
        out_at: out,
        sems: sems.unwrap_or(planned.sems),
        init: planned.init,
    };
    let (roles, loops) = sk::roles_code(&layout, operands, &code);
    Ok(Step::Kernel {
        roles: Arc::new(roles),
        init: layout.init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    })
}

/// A job's gather lists, by which `session::linked_groups` cuts a chain's blocks into lists: as many as the
/// fullest unit's entries leave room for. The first block reads the queries too, and by the widest
/// block a list would hold a third as many.
pub(crate) const GATHER: &str = "bounded attention gather";

/// A job of `kernels` in order, the first after `gather` and the last before `writes`.
fn job(gather: Vec<[u32; 8]>, kernels: Vec<Step>, writes: Vec<[u32; 8]>) -> Job {
    let list = |what, entries| Step::List { what, entries };
    let last = kernels.len() - 1;
    let (mut gather, mut writes) = (Some(gather), Some(writes));
    let mut job = Vec::with_capacity(3 * kernels.len());
    for (i, kernel) in kernels.into_iter().enumerate() {
        let read = gather.take().unwrap_or_default();
        let write = (i == last).then(|| writes.take()).flatten();
        job.push(list(GATHER, read));
        job.push(kernel);
        job.push(list("bounded attention scatter", write.unwrap_or_default()));
    }
    share_semaphore_init(&mut job);
    job
}

/// `n` tiles of a tile row of `t` from `at`, read to consecutive FP32 slots from `slot`, or written
/// from them.
fn row_run(
    t: &DramTensor,
    at: [usize; 2],
    n: usize,
    slot: u64,
    write: bool,
) -> Result<[[u32; 8]; 3]> {
    let r = block_ref(t, at, [32, n * 32], "a tile row")?.encode();
    let head = match write {
        false => [
            record::READ_RUN,
            0,
            n as u32,
            slot as u32,
            0,
            n as u32,
            0,
            0,
        ],
        true => [record::WRITE_RUN, 0, n as u32, slot as u32, 0, 0, 0, 0],
    };
    Ok([head, r[0], r[1]])
}

/// The constant tiles every chain reads, in GDDR ([`fixed_columns`], and ones in the keys' and values'
/// dtype): made in L1 instead by each unit's mover, a datum at a time, they held its reads up 30 us an
/// op, of a decode step's 66-110 (card 0, `1798056599`).
#[derive(Clone, Copy, Debug)]
pub struct Fixed<'a> {
    pub columns: &'a DramTensor,
    pub ones: &'a DramTensor,
}

/// Tiles of [`fixed_columns`].
const FIXED_TILES: usize = 33;

/// [`Fixed::columns`], row-major, and its dims: tile `c < 32` holds ones in its column `c`, the last is
/// the identity.
pub fn fixed_columns() -> (Vec<f32>, [usize; 2]) {
    let mut v = vec![0.0; 32 * 32 * FIXED_TILES];
    for (row, v) in v.chunks_mut(32 * FIXED_TILES).enumerate() {
        (0..32).for_each(|c| v[32 * c + c] = 1.0);
        v[32 * (FIXED_TILES - 1) + row] = 1.0;
    }
    (v, [32, 32 * FIXED_TILES])
}

/// The jobs of chain or merge `n` dealt to unit `n % units`, in rounds.
fn deal(lists: Vec<Vec<Job>>, units: usize) -> Vec<Job> {
    let units = units.max(1);
    let mut per_unit: Vec<Vec<Job>> = vec![Vec::new(); units];
    for (n, jobs) in lists.into_iter().enumerate() {
        per_unit[n % units].extend(jobs);
    }
    let depth = per_unit.iter().map(Vec::len).max().unwrap_or(0);
    let mut laid: Vec<Job> = vec![Vec::new(); depth * units];
    for (u, jobs) in per_unit.into_iter().enumerate() {
        for (r, job) in jobs.into_iter().enumerate() {
            laid[r * units + u] = job;
        }
    }
    laid
}

/// Units that share one's reads of the keys and values: it reads them from GDDR, the others copy them
/// from its L1. 960 rows over 263,040 keys (card 0): 46.9 ms alone (`1798094379`), 27.9 in fours
/// (`1798098157`); twos and eights timed within 1.5% of fours (`1798094405`, `1798094418`).
const SHARED: usize = 4;

/// The credit words of the copies ([`tt_isa::dm::CREDITS`]): a reader's count of the blocks its holder
/// has read, and a holder's of the copies taken of each half's.
const READY: u32 = 0;
const FREED: [u32; 2] = [1, 2];

/// Ops of this process by the role that exponentiates: what a gate reads to know which one did.
static OPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub fn ops_on(on: ExpOn) -> u64 {
    OPS[on as usize].load(std::sync::atomic::Ordering::Relaxed)
}

/// Blocks copied from another unit's L1 in this process: what a gate reads to know that units shared.
static COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn copies() -> u64 {
    COPIES.load(std::sync::atomic::Ordering::Relaxed)
}

/// What is done to every copy, for a gate: two faults that must show, and a delay that must not.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyFault {
    /// It reads a unit that holds other keys.
    WrongHolder = 1,
    /// It does not wait for its holder's reads.
    BeforeReady = 2,
    /// It is taken long after its holder's reads, whose next ones must still wait for it.
    Late = 3,
}

static FAULT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[doc(hidden)]
pub fn probe_copies(fault: Option<CopyFault>) {
    FAULT.store(
        fault.map_or(0, |f| f as u8),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Times a late copy ([`CopyFault::Late`]) first reads its block from GDDR.
const LATE: usize = 6;

fn faulty(fault: CopyFault) -> bool {
    FAULT.load(std::sync::atomic::Ordering::Relaxed) == fault as u8
}

/// A unit's part in a group whose units read the same keys and values, block for block.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Part {
    Alone,
    /// Reads them, for the units at these tiles as well.
    Holder(Vec<(u8, u8)>),
    /// Copies them from the unit at `from`, crediting its `holder`: one unit, but for a gate's fault.
    Reader {
        holder: (u8, u8),
        from: (u8, u8),
    },
}

/// What one unit reads of the keys and values: each block's place, and the half it lands in.
type Reads = Vec<(Block, usize)>;

/// Each unit's part: the units whose `reads` are the same in groups of `most`, the first the holder.
/// Nobody shares where `tiles` does not name every unit's tile.
fn parts(reads: &[Reads], tiles: &[(u8, u8)], most: usize) -> Vec<Part> {
    let mut parts = vec![Part::Alone; reads.len()];
    if tiles.len() < reads.len() || most < 2 {
        return parts;
    }
    let mut same: std::collections::HashMap<&Reads, Vec<usize>> = std::collections::HashMap::new();
    for (u, r) in reads.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
        same.entry(r).or_default().push(u);
    }
    for group in same.values().flat_map(|units| units.chunks(most)) {
        if let [holder, readers @ ..] = group {
            if !readers.is_empty() {
                parts[*holder] = Part::Holder(readers.iter().map(|&u| tiles[u]).collect());
            }
            for &u in readers {
                let (holder, from) = (tiles[*holder], tiles[*holder]);
                parts[u] = Part::Reader { holder, from };
            }
        }
    }
    if faulty(CopyFault::WrongHolder) {
        let holders: Vec<usize> = (0..parts.len())
            .filter(|&u| matches!(parts[u], Part::Holder(_)))
            .collect();
        for (u, part) in parts.iter_mut().enumerate() {
            if let Part::Reader { from, .. } = part {
                let other = holders.iter().find(|&&h| reads[h] != reads[u]);
                *from = other.map_or(*from, |&h| tiles[h]);
            }
        }
    }
    parts
}

/// The kernels of a chain: one a block, and its quotient's unless its sums are a piece's.
fn kernels_of(chain: &Chain) -> usize {
    chain.blocks.len() + usize::from(chain.partial.is_none())
}

/// The half each kernel of each chain takes. A unit's next chain starts in the one its last chain
/// ended in, which ends the ownership region between them: its queries replace the last one's in
/// place.
fn halves_of(chains: &[Chain], units: usize, pipelined: bool) -> Vec<Vec<usize>> {
    let mut halves: Vec<Vec<usize>> = Vec::with_capacity(chains.len());
    for (n, chain) in chains.iter().enumerate() {
        let start = match n.checked_sub(units) {
            Some(before) => *halves[before].last().expect("a chain has blocks"),
            None => 0,
        };
        let half = |i| if pipelined { (start + i) % 2 } else { 0 };
        halves.push((0..kernels_of(chain)).map(half).collect());
    }
    halves
}

/// What each unit reads of the keys and values, and of a bias where it is `shared`: any other is the
/// unit's own to read.
fn reads_of(
    chains: &[Chain],
    halves: &[Vec<usize>],
    units: usize,
    shared: impl Fn(&Block) -> Option<[usize; 2]>,
) -> Vec<Reads> {
    let mut reads: Vec<Reads> = vec![Vec::new(); units.min(chains.len())];
    for (n, (chain, halves)) in chains.iter().zip(halves).enumerate() {
        let same = |b: &Block| Block {
            bias: shared(b).unwrap_or_default(),
            ..*b
        };
        reads[n % units].extend(chain.blocks.iter().map(same).zip(halves.iter().copied()));
    }
    reads
}

/// `chains` with as many kernels each: a shorter chain's longest block cut in two until it has as
/// many as the longest. Its sums are the same, added in the same order. `None` where a chain has no
/// block left to cut.
fn even(chains: &[Chain]) -> Option<Vec<Chain>> {
    let most = chains.iter().map(kernels_of).max()?;
    let mut out = chains.to_vec();
    for chain in &mut out {
        while kernels_of(chain) < most {
            let longest = chain.blocks.iter().map(|b| b.keys).max()?;
            let at = chain.blocks.iter().position(|b| b.keys == longest)?;
            let first = longest / 64 * 32;
            if first == 0 {
                return None;
            }
            let mut rest = chain.blocks[at];
            chain.blocks[at].keys = first;
            rest.keys -= first;
            for from in [&mut rest.k, &mut rest.v, &mut rest.bias] {
                from[0] += first;
            }
            chain.blocks.insert(at + 1, rest);
        }
    }
    Some(out)
}

/// A unit's counts in its credit words as its lists are built.
#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    ready: u32,
    freed: [u32; 2],
}

fn credit((x, y): (u8, u8), word: u32, by: u32) -> [u32; 8] {
    let word = tt_isa::dm::credit_word(word);
    [op::CREDIT, x as u32, y as u32, word, by, 0, 0, 0]
}

fn wait_credit(word: u32, count: u32) -> [u32; 8] {
    let word = tt_isa::dm::credit_word(word);
    [op::WAIT_CREDIT, word, count, 0, 0, 0, 0, 0]
}

/// The entries that bring one block to half `half`: `own`, the unit's own reads into it, and its keys and
/// values, by `gathers`, which read `slots` (address and bytes), or by copies of them.
///
/// A holder reads anything into a half, its `own` too, only once every copy of what it last read there
/// is taken: a shorter block's bias lies where a longer one's keys did. It credits its readers when
/// the reads have landed ([`op::CREDIT`] waits for them); a reader waits for that, copies, and
/// credits the half free. A reader's copy waits only for its holder's reads, a holder's reads only
/// for copies of blocks before, so the waits cannot cycle.
fn shared_reads(
    part: &Part,
    counts: &mut Counts,
    half: usize,
    own: Vec<[u32; 8]>,
    gathers: Vec<[u32; 8]>,
    slots: &[(u64, u64)],
) -> Vec<[u32; 8]> {
    let mut p = Vec::new();
    match part {
        Part::Alone => {
            p.extend(own);
            p.extend(gathers);
        }
        Part::Holder(readers) => {
            if counts.freed[half] > 0 {
                p.push(wait_credit(FREED[half], counts.freed[half]));
            }
            p.extend(own);
            p.extend(gathers);
            p.extend(readers.iter().map(|&at| credit(at, READY, 1)));
            counts.freed[half] += readers.len() as u32;
        }
        &Part::Reader { holder, from: unit } => {
            counts.ready += 1;
            p.extend(own);
            if faulty(CopyFault::Late) {
                // Into slots the copy then fills.
                (0..LATE).for_each(|_| p.extend(&gathers));
            }
            if !faulty(CopyFault::BeforeReady) {
                p.push(wait_credit(READY, counts.ready));
            }
            COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let max = tt_isa::noc::niu::MAX_REQUEST_BYTES as u64;
            for &(from, bytes) in slots {
                for off in (0..bytes).step_by(max as usize) {
                    let (at, len) = ((from + off) as u32, (bytes - off).min(max) as u32);
                    p.push([op::READ_L1, unit.0 as u32, unit.1 as u32, at, at, len, 0, 0]);
                }
            }
            p.push(credit(holder, FREED[half], 1));
        }
    }
    p
}

/// A unit's credit words back to zero, for its last list: a holder's once every copy is counted.
fn restore(at: (u8, u8), counts: Counts) -> Vec<[u32; 8]> {
    let mut p = Vec::new();
    if counts.ready > 0 {
        p.push(credit(at, READY, counts.ready.wrapping_neg()));
    }
    for (word, n) in FREED.into_iter().zip(counts.freed).filter(|&(_, n)| n > 0) {
        p.push(wait_credit(word, n));
        p.push(credit(at, word, n.wrapping_neg()));
    }
    p
}

/// Whether the tile row of `width` columns at `at` lies on whole tiles of `[rows, cols]`.
fn tile_row([r, c]: [usize; 2], width: usize, [rows, cols]: [usize; 2]) -> bool {
    r % 32 == 0 && c % 32 == 0 && r + 32 <= rows && c + width <= cols
}

/// `softmax((q K^T + bias) scale) V` for each chain's items over its blocks, in F32 at its `o` of `out_dims`: see
/// the module's documentation, and [`MAX_SCORE`] for what the caller answers for.
#[allow(clippy::too_many_arguments)]
pub fn attention_bounded(
    alloc: &mut DramAlloc,
    q: &DramTensor,
    segments: &[Segment<'_>],
    chains: &[Chain],
    fixed: Fixed<'_>,
    partials: Option<Partials<'_>>,
    [d, lb, dv]: [usize; 3],
    out_dims: [usize; 2],
    scale: f32,
    fidelity: Fidelity,
    units: usize,
    pipelined: bool,
    tiles: &[(u8, u8)],
    on: ExpOn,
) -> Result<Work> {
    q.expect("a bounded attention's queries", Elem::F32)?;
    let kv = segments.first().ok_or_else(|| error("no keys"))?.k.elem;
    let route = kv_route(kv).ok_or_else(|| error(format!("keys and values of {kv:?}")))?;
    for s in segments {
        s.k.expect("a bounded attention's keys", kv)?;
        s.v.expect("a bounded attention's values", kv)?;
        if let Some((b, by)) = s.bias {
            b.expect("a bounded attention's bias", kv)?;
            if scale < MASKED_SCALE {
                return Err(error(format!("a mask at a scale of {scale}")));
            }
            if by == Bias::None {
                return Err(error("a bias of no columns"));
            }
        }
    }
    fixed.columns.expect("the constant columns", Elem::F32)?;
    fixed.ones.expect("the constant ones", kv)?;
    let dims = [fixed.columns, fixed.ones].map(|t| [t.rows, t.cols]);
    if dims != [[32, 32 * FIXED_TILES], [32, 32]] {
        return Err(error(format!("constants of {dims:?}")));
    }
    let g = chains.first().map_or(0, |c| c.q.len());
    if !fits([d, lb, dv], g, kv) || !(scale.is_normal() && scale > 0.0) {
        return Err(error(format!(
            "{} chains of {g} items of {d} over blocks of {lb} keys, values of {dv}, scale {scale}, \
             in an arena that ends at {:#x}",
            chains.len(),
            crate::l1::arena().end,
        )));
    }
    let [kt, nt, dvt] = [d / 32, lb / 32, dv / 32];
    let mut written: Vec<[usize; 2]> = Vec::new();
    for c in chains {
        let state = c
            .partial
            .is_none_or(|i| partials.is_some_and(|p| p.holds(i, g, dv)));
        let whole = c.q.len() == g
            && c.o.len() == g
            && !c.blocks.is_empty()
            && c.blocks.iter().all(|b| {
                b.segment < segments.len() && b.keys > 0 && b.keys % 32 == 0 && b.keys <= lb
            })
            && c.q.iter().all(|&r| tile_row(r, d, [q.rows, q.cols]))
            && c.o.iter().all(|&r| tile_row(r, dv, out_dims));
        if !(state && whole) {
            return Err(error(format!("chain {c:?}")));
        }
        if c.partial.is_none() {
            written.extend(&c.o);
        }
    }
    written.sort_unstable();
    if written
        .windows(2)
        .any(|w| w[0][0] == w[1][0] && w[1][1] < w[0][1] + dv)
    {
        return Err(error("two items' results overlap"));
    }
    let at = plan([kt, nt, dvt], g, route.b_slot()).expect("checked by `fits`");
    let b_format = match route.packed_b() {
        Some(format) => record::gather_b_format(format.l1())
            .ok_or_else(|| error(format!("no gather reads a {format:?} `B`")))?,
        None => 0,
    };
    let bias_of = |s: &Segment<'_>| s.bias.map_or(Bias::None, |(_, by)| by);
    let eye = segments.iter().any(|s| bias_of(s) == Bias::Each);
    OPS[on as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut kernels = std::collections::HashMap::new();
    let mut kernel = |nt: usize, first: bool, bias: Bias, half: usize| -> Result<Step> {
        if let Some(k) = kernels.get(&(nt, first, bias, half)) {
            return Ok(Step::clone(k));
        }
        let (roles, loops) = block_roles(
            &at,
            half,
            [g, kt, nt, dvt],
            route,
            fidelity,
            scale,
            first,
            bias,
            on,
        )?;
        let step = Step::Kernel {
            roles: Arc::new(roles),
            init: at.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: pipelined.then_some(half as u8),
        };
        kernels.insert((nt, first, bias, half), step.clone());
        Ok(step)
    };
    // `O / L`, into the slots `P` leaves.
    let mut divide = binary_with(
        kind_sfpu::DIV,
        g * dvt,
        [at.o, at.l, at.p],
        Some(dvt),
        // Each block leaves these two at the zero they start from.
        Some(sk::SfpuSemaphores {
            unpacked: at.stored,
            computed: at.sems.ready,
            free: at.quotient_free,
        }),
    )?;
    if let Step::Kernel { init, .. } = &mut divide {
        init.clone_from(&at.init);
    }
    let out = DramTensor::alloc(alloc, out_dims[0], out_dims[1])?;
    let result = (|| {
        let unread = q.tensor_ref().encode();
        // `B`'s `[n, m]` tiles from `t` at `from`, read to `slot`; `A` is resident, so its
        // reference is never read.
        let gather = |t: &DramTensor, from: [usize; 2], [n, m]: [usize; 2], slot: u64| {
            // A bias's one tile of columns may be ragged.
            let extent = [n * 32, (m * 32).min(t.cols.saturating_sub(from[1]))];
            let r = block_ref(t, from, extent, "a block's keys, values or bias")?.encode();
            Ok::<_, TensorError>([
                [
                    record::GATHER,
                    (n as u32) << 8 | record::GATHER_A_RESIDENT | b_format,
                    at.q as u32,
                    slot as u32,
                    0,
                    1,
                    0,
                    m as u32,
                ],
                unread[0],
                unread[1],
                r[0],
                r[1],
            ])
        };
        let mut lists: Vec<Vec<Job>> = Vec::with_capacity(chains.len());
        let units = units.max(1);
        // Units that share are one linked op, whose jobs are all of as many kernels
        // (`session::linked_groups`): chains that are not are cut so, or nobody shares.
        // The bias's tile where every row takes one column of it: read, and shared, with the keys it
        // lies behind. One laid by column is on one GDDR channel, whoever reads it. Where
        // chains take columns of different tiles it is each unit's own, or fewer would share the keys.
        let tile = |b: &Block| b.bias[1] / 32 * 32;
        let is_one = |b: &Block| bias_of(&segments[b.segment]) == Bias::One;
        let mut masks = chains.iter().flat_map(|c| &c.blocks).filter(|b| is_one(b));
        let first = masks.next().map(tile);
        let one_tile = masks.all(|b| Some(tile(b)) == first);
        let one_column = |b: &Block| (one_tile && is_one(b)).then_some([b.bias[0], tile(b)]);
        let mut halves = halves_of(chains, units, pipelined);
        let mut parts = parts(&reads_of(chains, &halves, units, one_column), tiles, SHARED);
        let evened;
        let mut chains = chains;
        if parts.iter().any(|p| *p != Part::Alone) {
            match even(chains) {
                Some(cut) => {
                    evened = cut;
                    chains = &evened;
                    halves = halves_of(chains, units, pipelined);
                    parts =
                        self::parts(&reads_of(chains, &halves, units, one_column), tiles, SHARED);
                }
                None => parts.fill(Part::Alone),
            }
        }
        let mut counts = vec![Counts::default(); parts.len()];
        for (n, chain) in chains.iter().enumerate() {
            let nb = chain.blocks.len();
            let unit = n % units;
            // One job a chain: a linked op's job is cut into lists by itself, and only blocks of one
            // list overlap.
            let mut whole: Job = Vec::with_capacity(3 * (nb + 1));
            // The column of its tile that every one-column bias of the chain is.
            let one = |b: &&Block| bias_of(&segments[b.segment]) == Bias::One;
            let mut cols = chain.blocks.iter().filter(one).map(|b| b.bias[1] % 32);
            let col = cols.next().unwrap_or(0);
            if cols.any(|c| c != col) {
                return Err(error("a chain's blocks masked by different columns"));
            }
            for (b, block) in chain.blocks.iter().enumerate() {
                let s = &segments[block.segment];
                let nt = block.keys / 32;
                let half = halves[n][b];
                let mut reads = Vec::new();
                if b == 0 {
                    let column =
                        |c: usize, slot| row_run(fixed.columns, [0, 32 * c], 1, slot, false);
                    reads.extend(column(col, at.first)?);
                    if eye {
                        reads.extend(column(FIXED_TILES - 1, at.eye)?);
                    }
                    reads.extend(gather(fixed.ones, [0, 0], [1, 1], at.ones_b)?);
                    for (i, &r) in chain.q.iter().enumerate() {
                        let slot = at.q + (i * kt) as u64 * TILE_SLOT;
                        reads.extend(row_run(q, r, kt, slot, false)?);
                    }
                }
                let mut own = Vec::new();
                let mut keyed = Vec::new();
                let with_keys = one_column(block).is_some();
                if let Some((bias, _)) = s.bias {
                    let slot = at.k[half] + (kt * nt) as u64 * route.b_slot();
                    let [row, col] = block.bias;
                    let tile = [row, col / 32 * 32];
                    let to = if with_keys { &mut keyed } else { &mut own };
                    to.extend(gather(bias, tile, [nt, 1], slot)?);
                }
                keyed.extend(gather(s.k, block.k, [nt, kt], at.k[half])?);
                keyed.extend(gather(s.v, block.v, [nt, dvt], at.v[half])?);
                let bytes = |t: usize| (t * nt) as u64 * route.b_slot();
                let slots = [
                    (at.k[half], bytes(kt + usize::from(with_keys))),
                    (at.v[half], bytes(dvt)),
                ];
                let count = &mut counts[unit];
                reads.extend(shared_reads(&parts[unit], count, half, own, keyed, &slots));
                let mut steps = vec![kernel(nt, b == 0, bias_of(s), half)?];
                let mut writes = Vec::new();
                if b + 1 == nb {
                    match (chain.partial, partials) {
                        (Some(piece), Some(p)) => {
                            for i in 0..g {
                                let o = at.o + (i * dvt) as u64 * TILE_SLOT;
                                let l = at.l + i as u64 * TILE_SLOT;
                                writes.extend(p.writes([piece, i, g], dvt, [o, l])?);
                            }
                        }
                        _ => {
                            let mut divide = divide.clone();
                            if let Step::Kernel { half, .. } = &mut divide {
                                *half = pipelined.then_some(halves[n][nb] as u8);
                            }
                            steps.push(divide);
                            for (i, &r) in chain.o.iter().enumerate() {
                                let slot = at.p + (i * dvt) as u64 * TILE_SLOT;
                                writes.extend(row_run(&out, r, dvt, slot, true)?);
                            }
                        }
                    }
                }
                if b + 1 == nb && n + units >= chains.len() && parts[unit] != Part::Alone {
                    writes.extend(restore(tiles[unit], counts[unit]));
                }
                whole.extend(job(reads, steps, writes));
            }
            share_semaphore_init(&mut whole);
            lists.push(vec![whole]);
        }
        Ok(deal(lists, units))
    })();
    let jobs = match result {
        Ok(jobs) => jobs,
        Err(e) => {
            alloc.free(&out.placement);
            return Err(e);
        }
    };
    let mut reads = vec![q, fixed.columns, fixed.ones];
    for s in segments {
        reads.extend([s.k, s.v]);
        reads.extend(s.bias.map(|(b, _)| b));
    }
    let desc = crate::graph::OpDesc::new(
        "attention_bounded",
        reads,
        std::iter::once(&out).chain(partials.map(Partials::tensor)),
    );
    Ok(Work { out, jobs, desc })
}

/// Each merge's pieces added in order, `O / L` written at its items' rows of `out`: the items dealt
/// over `units` units, as many a job as even shares give.
pub fn attention_bounded_merge(
    partials: &DramTensor,
    out: &DramTensor,
    merges: &[Merge],
    dv: usize,
    units: usize,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    partials.expect("a bounded attention's pieces", Elem::F32)?;
    out.expect("a bounded attention's result", Elem::F32)?;
    let g = merges.first().map_or(0, |m| m.o.len());
    let n = merges.first().map_or(0, |m| m.pieces.len());
    let sound = |m: &Merge| {
        m.o.len() == g
            && m.pieces.len() == n
            && m.o.iter().all(|&r| tile_row(r, dv, [out.rows, out.cols]))
            && m.pieces.iter().all(|&p| (p + 1) * g * 32 <= partials.rows)
    };
    if g == 0 || n < 2 || partials.cols != partial_cols(dv) {
        return Err(error(format!("{} merges of {n} pieces", merges.len())));
    }
    if let Some(m) = merges.iter().find(|m| !sound(m)) {
        return Err(error(format!("merge {m:?}")));
    }
    let dvt = dv / 32;
    // Every item with the rows its pieces hold it at.
    let items: Vec<([usize; 2], Vec<usize>)> = merges
        .iter()
        .flat_map(|m| {
            m.o.iter().enumerate().map(|(i, &o)| {
                let at = m.pieces.iter().map(|p| (p * g + i) * 32);
                (o, at.collect())
            })
        })
        .collect();
    let mut lists = Vec::new();
    let mut plans = std::collections::HashMap::new();
    for items in crate::tensor::runs(items.len(), units, usize::MAX)
        .into_iter()
        .map(|r| &items[r])
    {
        let m = items.len();
        if m == 0 {
            continue;
        }
        if let std::collections::hash_map::Entry::Vacant(plan_of) = plans.entry(m) {
            let mut req = Requirements::new(1);
            let tiles = (m * (dvt + 1)) as u64 * TILE_SLOT;
            let [sum, next] = ["bounded merge sum", "bounded merge next"]
                .map(|n| req.scratch(n, tiles, tt_isa::dram::ALIGN, 0..1));
            let plan = req
                .plan(crate::l1::arena())
                .map_err(|e| error(format!("{e:?}")))?;
            let (sum, next) = (plan.addr(sum), plan.addr(next));
            let l = sum + (m * dvt) as u64 * TILE_SLOT;
            plan_of.insert((
                [sum, next],
                binary(kind::ADD, m * (dvt + 1), [sum, next, sum], None)?,
                binary(kind_sfpu::DIV, m * dvt, [sum, l, next], Some(dvt))?,
            ));
        }
        let ([sum, next], add, divide) = &plans[&m];
        // Every item's `O`, then every item's `L`.
        let state = |piece: usize, base: u64| -> Result<Vec<[u32; 8]>> {
            let mut v = Vec::with_capacity(6 * m);
            for (i, (_, at)) in items.iter().enumerate() {
                let o = base + (i * dvt) as u64 * TILE_SLOT;
                let l = base + (m * dvt + i) as u64 * TILE_SLOT;
                v.extend(row_run(partials, [at[piece], 0], dvt, o, false)?);
                v.extend(row_run(partials, [at[piece], dv], 1, l, false)?);
            }
            Ok(v)
        };
        let mut jobs = Vec::with_capacity(n - 1);
        for piece in 1..n {
            let mut reads = match piece {
                1 => state(0, *sum)?,
                _ => Vec::new(),
            };
            reads.extend(state(piece, *next)?);
            let mut steps = vec![add.clone()];
            let mut writes = Vec::new();
            if piece + 1 == n {
                steps.push(divide.clone());
                for (i, (o, _)) in items.iter().enumerate() {
                    let slot = next + (i * dvt) as u64 * TILE_SLOT;
                    writes.extend(row_run(out, *o, dvt, slot, true)?);
                }
            }
            jobs.push(job(reads, steps, writes));
        }
        lists.push(jobs);
    }
    let desc = crate::graph::OpDesc::new("attention_bounded merge", [partials, out], [out]);
    Ok((deal(lists, units), desc))
}

/// `O / L` of `sums` (`[items (dv + 32), 32]`: [`Partials::Beside`]'s tile rows, each summed over its
/// pieces) written at the merges' items' rows of `out`, on up to `units`: a job a tile where there are
/// as many units, each reading its item's weights, else a job an item.
pub fn attention_bounded_divide(
    sums: &DramTensor,
    out: &DramTensor,
    merges: &[Merge],
    dv: usize,
    units: usize,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    sums.expect("a bounded attention's sums", Elem::F32)?;
    out.expect("a bounded attention's result", Elem::F32)?;
    let items: Vec<[usize; 2]> = merges.iter().flat_map(|m| m.o.iter().copied()).collect();
    let fit = items.iter().all(|&r| tile_row(r, dv, [out.rows, out.cols]));
    if [sums.rows, sums.cols] != [items.len() * partial_cols(dv), 32] || !fit {
        return Err(error(format!("{} items' sums", items.len())));
    }
    let dvt = dv / 32;
    let n = if items.len() * dvt <= units { 1 } else { dvt };
    let mut req = Requirements::new(1);
    let [o, l, y] = [("sum", n), ("weight", 1), ("quotient", n)]
        .map(|(n, t)| req.scratch(n, t as u64 * TILE_SLOT, tt_isa::dram::ALIGN, 0..1));
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| error(format!("{e:?}")))?;
    let [o, l, y] = [o, l, y].map(|r| plan.addr(r));
    let divide = binary(kind_sfpu::DIV, n, [o, l, y], Some(n))?;
    let mut lists = Vec::with_capacity(items.len() * dvt / n);
    let parts = (0..items.len()).flat_map(|i| (0..dvt).step_by(n).map(move |first| (i, first)));
    for (i, first) in parts {
        let mut reads = Vec::new();
        let tiles = (0..n).map(|j| (first + j, o + j as u64 * TILE_SLOT));
        for (j, slot) in tiles.chain([(dvt, l)]) {
            reads.extend(row_run(
                sums,
                [(i * (dvt + 1) + j) * 32, 0],
                1,
                slot,
                false,
            )?);
        }
        let [row, col] = items[i];
        let writes = row_run(out, [row, col + 32 * first], n, y, true)?.to_vec();
        lists.push(vec![job(reads, vec![divide.clone()], writes)]);
    }
    let desc = crate::graph::OpDesc::new("attention_bounded divide", [sums, out], [out]);
    Ok((deal(lists, units), desc))
}

/// How `blocks` keys' blocks are cut into `pieces` contiguous runs, the longer first.
pub fn cut(blocks: usize, pieces: usize) -> Vec<std::ops::Range<usize>> {
    let (each, more) = (blocks / pieces, blocks % pieces);
    let mut at = 0;
    (0..pieces)
        .map(|p| {
            let start = at;
            at += each + usize::from(p < more);
            start..at
        })
        .collect()
}

/// What the card computes, step by step on the host's interpreter: for gates.
pub mod reference {
    use super::*;
    use crate::sfpu::interp::Vector;

    /// Whole tiles through `run`, padded with ones.
    fn tiles(n: usize, mut run: impl FnMut(std::ops::Range<usize>, usize) -> Vec<u32>) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for at in (0..n).step_by(1024) {
            let here = at..(at + 1024).min(n);
            let len = here.len();
            out.extend(run(here, 1024)[..len].iter().map(|&b| f32::from_bits(b)));
        }
        out
    }

    fn tile(x: &[f32], len: usize) -> Vec<u32> {
        let mut t: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
        t.resize(len, 1.0f32.to_bits());
        t
    }

    /// `e^(x scale)` of each datum ([`exp_code`]).
    pub fn exp(x: &[f32], scale: f32) -> Vec<f32> {
        let code = exp_code(scale, ExpOn::Math).expand();
        tiles(x.len(), |at, len| {
            let mut v = Vector::new();
            v.put_tile(0, &tile(&x[at], len));
            v.run(&code).unwrap_or_else(|e| panic!("exp: {e}"));
            v.tile(0).to_vec()
        })
    }

    fn binary(kind: u32, a: &[f32], b: &[f32]) -> Vec<f32> {
        assert_eq!(a.len(), b.len());
        let (_, code) = code_for_rows(kind, [0.0; 2], Broadcast::None, 32).unwrap();
        let code = code.expand();
        tiles(a.len(), |at, len| {
            let mut v = Vector::new();
            v.put_tile(sk::A_ROW as usize, &tile(&a[at.clone()], len));
            v.put_tile(sk::B_ROW as usize, &tile(&b[at], len));
            v.run(&code).unwrap_or_else(|e| panic!("{kind:#x}: {e}"));
            v.tile(sk::OUT_ROW as usize).to_vec()
        })
    }

    pub fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
        binary(kind::ADD, a, b)
    }

    pub fn divide(a: &[f32], b: &[f32]) -> Vec<f32> {
        binary(kind_sfpu::DIV, a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exponential's relative error over its whole domain, for a few scales: the cubic's
    /// ([`EXP_ERROR`]), and the reduction's rounding of `x scale log2 e` (half an ulp of the
    /// factor and one rounding of a product below 2^7, in `ln 2` of a base-2 exponent), and four
    /// roundings along the Horner chain.
    #[test]
    fn exp_is_within_its_bound() {
        let bound = EXP_ERROR
            + MAX_SCORE * 2f64.powi(-24)
            + std::f64::consts::LN_2 * 2f64.powi(-18)
            + 4.0 * 2f64.powi(-24);
        for scale in [1.0f32, 0.25, 0.08838835] {
            let n = 1 << 18;
            let top = MAX_SCORE / f64::from(scale);
            let x: Vec<f32> = (0..=n)
                .map(|i| (top * (2.0 * i as f64 / n as f64 - 1.0)) as f32)
                .collect();
            let mut worst = 0f64;
            for (&x, y) in x.iter().zip(reference::exp(&x, scale)) {
                let want = (f64::from(x) * f64::from(scale)).exp();
                worst = worst.max((f64::from(y) / want - 1.0).abs());
            }
            assert!(worst < bound, "scale {scale}: {worst:e} against {bound:e}");
            // Before the integer shift and addition; none where two row groups alternate freely.
            for (on, want) in [(ExpOn::Math, 2), (ExpOn::Pack, 0)] {
                let code = exp_code(scale, on);
                let nops = code.ins.iter().filter(|i| i.def().mnemonic() == "SFPNOP");
                assert_eq!(nops.count(), want, "{on:?}");
            }
            assert!(worst > 0.9e-4, "the cubic's own error is there: {worst:e}");
        }
    }

    /// The two roles' exponentials are the same bits, over the domain, past its ends and at zeros,
    /// subnormals and infinities.
    #[test]
    fn either_role_s_exponential_is_the_same_bits() {
        let run = |x: &[u32], scale, on| {
            let mut v = crate::sfpu::interp::Vector::new();
            v.put_tile(0, x);
            v.run(&exp_code(scale, on).expand()).unwrap();
            v.tile(0).to_vec()
        };
        for scale in [1.0f32, 0.25, 0.08838835] {
            let top = 2.5 * MAX_SCORE as f32 / scale;
            let special = [
                0.0,
                f32::from_bits(1),
                1e-39,
                MASKED,
                score_floor(scale),
                f32::MAX,
            ];
            let special = special
                .into_iter()
                .chain([f32::INFINITY])
                .flat_map(|x| [x, -x]);
            let spread = (0..=(1 << 16)).map(|i| top * (2.0 * i as f32 / 65536.0 - 1.0));
            let mut x: Vec<u32> = special.chain(spread).map(f32::to_bits).collect();
            x.resize(x.len().next_multiple_of(1024), 0);
            for x in x.chunks(1024) {
                let [a, b] = [ExpOn::Math, ExpOn::Pack].map(|on| run(x, scale, on));
                assert!(a == b, "scale {scale}");
            }
        }
    }

    /// A chunk of 960 rows of 16 heads has the pack role exponentiate, a drafted round and a step do not.
    #[test]
    fn an_op_with_an_item_a_unit_exponentiates_as_it_packs() {
        assert_eq!(exp_on(30 * 16, 120), ExpOn::Pack);
        for items in [3 * 5, 4 * 5, 4] {
            assert_eq!(exp_on(items, 120), ExpOn::Math);
        }
    }

    /// A key not seen weighs nothing beside one that is, whatever their scores.
    #[test]
    fn a_masked_score_is_the_floor() {
        for scale in [1.0f32, 0.25] {
            let top = (MAX_SCORE / f64::from(scale)) as f32;
            for s in [top, 0.0, -top, 1.7] {
                let y = f64::from(reference::exp(&[s + MASKED], scale)[0]);
                assert!(y > 0.0 && y <= 2f64.powf(EXP_FLOOR + 1.0), "{s}: {y:e}");
            }
        }
    }

    /// A shorter chain takes as many kernels as the longest, over the same keys in the same order.
    #[test]
    fn chains_are_evened_over_the_same_keys() {
        let block = |at: usize, keys| Block {
            segment: 0,
            keys,
            k: [at, 0],
            v: [at + 64, 0],
            bias: [at, 3],
        };
        let chain = |blocks: Vec<Block>, partial| Chain {
            q: vec![[0, 0]],
            o: vec![[0, 0]],
            blocks,
            partial,
        };
        let long = chain((0..5).map(|b| block(b * 288, 288)).collect(), Some(0));
        let short = chain((0..2).map(|b| block(b * 288, 288)).collect(), Some(1));
        let cut = even(&[long.clone(), short]).unwrap();
        assert_eq!(cut[0].blocks, long.blocks);
        assert_eq!(cut[1].blocks.len(), 5);
        let mut at = 0;
        for b in &cut[1].blocks {
            assert_eq!((b.k, b.v, b.bias), ([at, 0], [at + 64, 0], [at, 3]));
            assert!(b.keys >= 32 && b.keys % 32 == 0);
            at += b.keys;
        }
        assert_eq!(at, 576);
        let least = chain(vec![block(0, 32)], Some(1));
        assert!(even(&[long, least]).is_none());
    }

    /// Units reading the same blocks share; the credits a group sends each word are the ones taken
    /// back, and nobody waits for more than is sent.
    #[test]
    fn units_of_the_same_reads_share_them_in_groups() {
        let block = |k: usize| Block {
            segment: 0,
            keys: 256,
            k: [k, 0],
            v: [k, 0],
            bias: [0; 2],
        };
        let runs: [Reads; 2] =
            [0, 1000].map(|k| (0..5).map(|b| (block(k + b), b % 2)).collect::<Vec<_>>());
        let reads: Vec<Reads> = (0..11).map(|u| runs[u % 2].clone()).collect();
        let tiles: Vec<(u8, u8)> = (0..11).map(|u| (u, 2)).collect();
        assert!(parts(&reads, &[], 4).iter().all(|p| *p == Part::Alone));
        let parts = parts(&reads, &tiles, 4);
        assert_eq!(parts[0], Part::Holder(vec![(2, 2), (4, 2), (6, 2)]));
        assert_eq!(parts[8], Part::Holder(vec![(10, 2)]));
        assert_eq!(parts[9], Part::Alone);
        let mut sent = std::collections::HashMap::<(u32, u32), i64>::new();
        let mut most = std::collections::HashMap::<(u32, u32), i64>::new();
        for (u, part) in parts.iter().enumerate() {
            let mut counts = Counts::default();
            let gather = vec![[record::GATHER, 0, 0, 0, 0, 0, 0, 0]];
            let slots = [(0x2_0000, 40_000u64), (0x4_0000, 100)];
            let own = [record::READ_RUN, 0, 0, 0, 0, 0, 0, 0];
            let mut list: Vec<[u32; 8]> = Vec::new();
            for &(_, half) in &reads[u] {
                list.extend(shared_reads(
                    part,
                    &mut counts,
                    half,
                    vec![own],
                    gather.clone(),
                    &slots,
                ));
            }
            // A holder's reads into a half, its own too, follow its wait for the copies taken there:
            // five blocks in two halves wait three times.
            if let Part::Holder(_) = part {
                let waits = |e: &[u32; 8]| e[0] == op::WAIT_CREDIT;
                assert_eq!(list.iter().filter(|e| waits(e)).count(), 3);
                assert!(!list
                    .windows(2)
                    .any(|w| w[0][0] == record::READ_RUN && waits(&w[1])));
            }
            let read = list.iter().filter(|e| e[0] == record::GATHER).count();
            let copied: u32 = list
                .iter()
                .filter(|e| e[0] == op::READ_L1)
                .map(|e| e[5])
                .sum();
            match part {
                Part::Reader { .. } => assert_eq!((read, copied), (0, 5 * 40_100)),
                _ => assert_eq!((read, copied), (5, 0)),
            }
            list.extend(restore(tiles[u], counts));
            for e in list {
                match e[0] {
                    op::CREDIT if (e[4] as i32) > 0 => {
                        *sent.entry((e[1], e[3])).or_default() += i64::from(e[4]);
                    }
                    op::CREDIT => {
                        *most.entry((e[1], e[3])).or_default() = -i64::from(e[4] as i32);
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(sent, most);
    }

    /// The fastest of the shapes timed on the card is the one chosen, of a chunk over a short and a
    /// long cache; a step's few chains leave units for more keys a block, not more heads.
    #[test]
    fn the_shape_is_the_fastest_timed() {
        let of = |rows, keys: &[usize]| shape([128, 128], 16, rows, keys, Elem::BF16, 120);
        // 288 keys a block and 256 timed alike (a half-model chunk 34.37 ms both ways, `1798056157`).
        for keys in [8192, 65536] {
            let (g, lb) = of(30, &[keys]).unwrap();
            assert!(g == 8 && lb >= 256, "{keys}: {g} heads, {lb} keys");
        }
        let (g, lb) = of(1, &[8192, 32]).unwrap();
        assert!(g <= 8 && lb >= 256, "{g} heads, {lb} keys");
        // One query head's four sequences: 30 units each, and a block for each.
        let step = shape([128, 128], 1, 4, &[8192, 32], Elem::BF16, 120);
        assert_eq!(step, Some((1, 288)));
        assert_eq!(shape([100, 128], 16, 1, &[64], Elem::BF16, 120), None);
    }

    /// A round's tile rows are one chain where that was timed faster ([`shape_of_rows`]), and otherwise,
    /// as a single tile row always, exactly [`shape`]'s chains.
    #[test]
    fn a_round_s_rows_are_one_chain_where_that_is_faster() {
        let of = |stacks, deep, keys: usize| {
            shape_of_rows([128, 128], [1, deep], stacks, &[keys], Elem::BF16, 120).unwrap()
        };
        for (stacks, keys, lb) in [
            (3, 4800, 224),
            (4, 4800, 224),
            (3, 17280, 96),
            (4, 17280, 96),
            (1, 66240, 96),
            (4, 263040, 96),
        ] {
            assert_eq!(of(stacks, 5, keys), (5, 5, lb), "{stacks} over {keys}");
        }
        let shapes = [(1, 5, 4800), (2, 5, 4800), (1, 5, 17280), (2, 5, 17280)];
        let single = [4800, 17280, 66240, 263040].map(|keys| (4, 1, keys));
        for (stacks, deep, keys) in shapes.into_iter().chain(single) {
            let (g, lb) = shape([128, 128], 1, stacks * deep, &[keys], Elem::BF16, 120).unwrap();
            assert_eq!(of(stacks, deep, keys), (1, g, lb), "{stacks} over {keys}");
        }
        // Sixteen heads by thirty rows do not fit L1 together.
        let many = shape_of_rows([128, 128], [16, 30], 1, &[65536], Elem::BF16, 120).unwrap();
        assert_eq!((many.0, many.1), (1, 8));
    }

    /// Where every block has a unit, the longest block clear of the next product's first chunk of
    /// weights, not the longest that fits. The control is the block a size up, which reaches it.
    #[test]
    fn a_block_with_a_unit_to_itself_leaves_the_next_product_room() {
        let clear = |lb| leaves_room([128, lb, 128], 5, Elem::BF16);
        let room = with_room([128, 384, 128], 5, Elem::BF16);
        assert!(fits([128, 384, 128], 5, Elem::BF16) && !clear(384));
        assert!(clear(room) && !clear(room + 32), "{room}");
        assert_eq!(
            with_room([128, 96, 128], 5, Elem::BF16),
            96,
            "already clear"
        );
    }

    #[test]
    fn blocks_are_cut_whole_and_in_order() {
        assert_eq!(cut(13, 4), [0..4, 4..7, 7..10, 10..13]);
        assert_eq!(cut(3, 3), [0..1, 1..2, 2..3]);
    }
}
