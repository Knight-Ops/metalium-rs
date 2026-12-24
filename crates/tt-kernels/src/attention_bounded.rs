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
//!    exponentiates them there ([`exp_code`]), and the tile is packed to L1. The bias (a mask:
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
//! **Contract.** The performance contract (ADR 0008): deterministic, not bit for bit the softmax
//! composed. Each step's arithmetic is a product's of the engine or an SFPU program's of this
//! crate, so a gate predicts the result exactly from their models (`step397_attention_bounded`).
//! The caller answers for the bound: [`MAX_SCORE`], and at least one key seen by every row.

use std::sync::Arc;

use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::cfg::generated::thcon;
use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};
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

/// The registers [`exp_code`] reads, set once a kernel: nothing between two tiles writes them.
fn exp_constants(p: &mut Program, scale: f32) {
    p.constant(C1, EXP_C[0]);
    p.constant(C2, EXP_C[1]);
    p.constant(C3, EXP_C[2]);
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

/// `Dst` rows 0..64, `e^(x scale)` in place: `y = x scale log2 e`, `n = round(y)`, `g = n - y`,
/// `2^-g` by its cubic and `n` added to the exponent. Two row groups in turn, so that the
/// second's instruction fills the cycle the first's takes to land.
fn exp_rows(p: &mut Program, scale: f32) {
    let floor = score_floor(scale);
    p.for_each_two_row_groups(64, |p, o| {
        let both = |p: &mut Program, step: &dyn Fn(&mut Program, u32, [LReg; 3])| {
            for (o, r) in [o, o + 2].into_iter().zip(GROUPS) {
                step(p, o, r);
            }
        };
        both(p, &|p, o, [x, t, _]| {
            p.load(x, Format::Fp32, o);
            p.loadi(t, floor);
        });
        both(p, &|p, _, [x, t, _]| p.min_max(t, x));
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
pub fn exp_code(scale: f32) -> Code {
    let mut p = Program::new();
    exp_constants(&mut p, scale);
    exp_rows(&mut p, scale);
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
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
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
    k: u64,
    ones_b: u64,
    v: u64,
    p: u64,
    o: u64,
    l: u64,
    sems: MatmulSemaphores,
    cleared: Semaphore,
    loaded: Semaphore,
    stored: Semaphore,
    init: Vec<crate::runtime::SemaphoreInit>,
}

fn error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("bounded attention: {what}"))
}

fn plan([kt, nt, dvt]: [usize; 3], g: usize, kv_slot: u64) -> Option<Slots> {
    let mut req = Requirements::new(1);
    let mut take = |name, tiles: usize, slot: u64| {
        req.scratch(name, tiles as u64 * slot, tt_isa::dram::ALIGN, 0..1)
    };
    let q = take("bounded q", g * kt, TILE_SLOT);
    let first = take("bounded first column", 1, TILE_SLOT);
    let eye = take("bounded identity", 1, TILE_SLOT);
    // The bias's tiles follow the keys' as one more row of `K^T`.
    let k = take("bounded k", (kt + 1) * nt, kv_slot);
    let ones_b = take("bounded ones as values", 1, kv_slot);
    let v = take("bounded v", nt * dvt, kv_slot);
    let p = take("bounded p", g * nt.max(dvt), TILE_SLOT);
    let o = take("bounded o", g * dvt, TILE_SLOT);
    let l = take("bounded l", g, TILE_SLOT);
    let sems = MatmulSemaphores::declare(&mut req, 0..1);
    let cleared = req.semaphore("bounded cleared", 0, 0..1);
    let loaded = req.semaphore("bounded loaded", 0, 0..1);
    let stored = req.semaphore("bounded stored", 0, 0..1);
    let plan = req.plan(crate::l1::arena()).ok()?;
    Some(Slots {
        q: plan.addr(q),
        first: plan.addr(first),
        eye: plan.addr(eye),
        k: plan.addr(k),
        ones_b: plan.addr(ones_b),
        v: plan.addr(v),
        p: plan.addr(p),
        o: plan.addr(o),
        l: plan.addr(l),
        sems: MatmulSemaphores::planned(&plan, sems),
        cleared: plan.semaphore(cleared),
        loaded: plan.semaphore(loaded),
        stored: plan.semaphore(stored),
        init: plan.semaphore_init(),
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
const BLOCKS: [usize; 8] = [288, 256, 224, 192, 160, 128, 64, 32];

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
    (1..=groups)
        .rev()
        .filter(|g| groups % g == 0)
        .flat_map(|g| BLOCKS.map(|lb| (g, lb)))
        .filter(|&(g, lb)| fits([d, lb, dv], g, kv))
        .min_by_key(|&(g, lb)| cycles(g, lb))
}

const A_BASE: u32 = matmul::A_BASE_GPR;
const B_BASE: u32 = matmul::B_BASE_GPR;
const A_STRIDE: u32 = matmul::A_STRIDE_GPR;
const B_STRIDE: u32 = matmul::B_STRIDE_GPR;
const SLOT: u32 = 28;
const A_ROW: u32 = 29;
const A_ROW_STEP: u32 = 30;
const B_COL: u32 = 31;
const O_PRIOR: u32 = 40;
const ZERO: u32 = 41;
const L_PRIOR: u32 = 42;
const B_SLOT: u32 = 43;
const FIXED: u32 = 44;
/// The pack role's.
const OUT: u32 = 40;
const OUT_L: u32 = 41;

/// The roles of one block: see the module's documentation. `first` starts `O` and `L`; a later
/// block continues them.
#[allow(clippy::too_many_arguments)]
fn block_roles(
    at: &Slots,
    [g, kt, nt, dvt]: [usize; 4],
    route: SrcRoute,
    fidelity: Fidelity,
    scale: f32,
    first: bool,
    bias: Bias,
) -> Result<LoopedRoles> {
    let slots = route.slots();
    let fmts = route.src_formats();
    let slot = units(TILE_SLOT);
    let b_slot = units(slots.b);
    let add = |d: u32, a: u32, b: u32| encode::adddmareg(d, a, b).unwrap();
    let set =
        |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(backend::set_gpr(gpr, v).unwrap());
    let lowered = |items: Vec<Item>| crate::loops::lower_with(&items, false).words;
    let scores = matmul::pair_code((at.q, at.k), fmts, fidelity, true, LiveRows::All);
    let values = matmul::pair_code((at.p, at.v), fmts, fidelity, false, LiveRows::All);

    // Unpack. A run of `n` pairs from the bases in `A_BASE` and `B_BASE`, stepped by the strides.
    let run = |n: usize, ub: &[Instruction]| {
        let body = ub.iter().copied().chain(matmul::gpr_step());
        lowered(vec![Item::Repeat {
            times: n as u32,
            body: body.map(Item::I).collect(),
        }])
    };
    let settle = |p: &mut Vec<Instruction>| {
        p.push(crate::datapath::gpr_settled());
        p.extend(matmul::write_bases());
    };
    let drained = |p: &mut Vec<Instruction>, before: Before| {
        p.push(backend::wait_for_unpacker0(before).unwrap());
        p.push(backend::wait_for_unpacker1(before).unwrap());
    };
    let mut unpack = scores.prelude;
    set(&mut unpack, SLOT, slot);
    set(&mut unpack, B_SLOT, b_slot);
    set(&mut unpack, ZERO, 0);
    set(&mut unpack, A_STRIDE, units(slots.a));
    set(&mut unpack, B_STRIDE, units(nt as u64 * slots.b));
    set(&mut unpack, A_ROW_STEP, units(kt as u64 * slots.a));
    set(&mut unpack, A_ROW, units(at.q) - units(kt as u64 * slots.a));
    let e = if bias == Bias::Each { at.eye } else { at.first };
    set(&mut unpack, FIXED, units(e));
    let mut unpack_loops = Vec::new();
    let mut nest = |p: &[Instruction], start: usize, count: usize| {
        if count > 1 {
            unpack_loops.push(Loop {
                start: start as u32,
                len: (p.len() - start) as u32,
                count: count as u32,
            });
        }
    };
    let item = unpack.len();
    set(&mut unpack, B_COL, units(at.k) - b_slot);
    unpack.push(add(A_ROW, A_ROW_STEP, A_ROW));
    let tile = unpack.len();
    unpack.push(add(B_COL, B_SLOT, B_COL));
    drained(&mut unpack, Before::CONFIG);
    unpack.push(add(A_BASE, ZERO, A_ROW));
    unpack.push(add(B_BASE, ZERO, B_COL));
    settle(&mut unpack);
    unpack.extend(run(kt, &scores.ub));
    if bias != Bias::None {
        // The last step left `B` at the bias's tile of this column.
        drained(&mut unpack, Before::CONFIG);
        unpack.push(add(A_BASE, ZERO, FIXED));
        settle(&mut unpack);
        unpack.extend(scores.ub.iter().copied());
    }
    nest(&unpack, tile, nt);
    nest(&unpack, item, g);
    drained(&mut unpack, Before::EVERYTHING);
    // All of `P` is in L1.
    unpack.extend(sync::take(at.stored, Before::UNPACKER));
    unpack.extend(values.prelude);
    set(&mut unpack, A_ROW_STEP, units(nt as u64 * slots.a));
    set(&mut unpack, A_ROW, units(at.p) - units(nt as u64 * slots.a));
    set(&mut unpack, FIXED, units(at.ones_b));
    set(&mut unpack, O_PRIOR, units(at.o) - slot);
    set(&mut unpack, L_PRIOR, units(at.l) - slot);
    let reload = |p: &mut Vec<Instruction>, prior: u32| {
        if first {
            return;
        }
        p.extend(sync::take(at.cleared, Before::UNPACKER));
        p.extend(crate::datapath::thread_config());
        p.extend(crate::datapath::clear_unpacker0_adcs());
        let mut words = ConfigWords::new();
        // Any prior: the base is the GPR's, written below.
        crate::datapath::tile_unpack_config(&mut words, at.o);
        p.extend(crate::datapath::config_program(&words));
        p.extend(crate::datapath::unpack_datums_to_dst_gpr(
            prior,
            Some(SLOT),
            crate::datapath::TILE_DATUMS,
            0,
        ));
        p.extend(sync::post_after(Unit::Unpacker0, at.loaded));
        p.extend(crate::datapath::src_thread_config());
        p.extend(crate::datapath::clear_unpacker0_adcs());
        p.extend(crate::datapath::config_program(&values.words));
        p.extend(values.adc.iter().copied());
    };
    let item = unpack.len();
    set(&mut unpack, B_COL, units(at.v) - b_slot);
    set(&mut unpack, B_STRIDE, units(dvt as u64 * slots.b));
    unpack.push(add(A_ROW, A_ROW_STEP, A_ROW));
    let tile = unpack.len();
    reload(&mut unpack, O_PRIOR);
    unpack.push(add(B_COL, B_SLOT, B_COL));
    drained(&mut unpack, Before::CONFIG);
    unpack.push(add(A_BASE, ZERO, A_ROW));
    unpack.push(add(B_BASE, ZERO, B_COL));
    settle(&mut unpack);
    unpack.extend(run(nt, &values.ub));
    nest(&unpack, tile, dvt);
    // The tile of ones, read again for every key tile.
    reload(&mut unpack, L_PRIOR);
    set(&mut unpack, B_STRIDE, 0);
    drained(&mut unpack, Before::CONFIG);
    unpack.push(add(A_BASE, ZERO, A_ROW));
    unpack.push(add(B_BASE, ZERO, FIXED));
    settle(&mut unpack);
    unpack.extend(run(nt, &values.ub));
    nest(&unpack, item, g);
    drained(&mut unpack, Before::EVERYTHING);

    // Math: the same words for every tile of a phase.
    let repeat = |start: usize, p: &[Instruction], count: usize| Loop {
        start: start as u32,
        len: (p.len() - start) as u32,
        count: count as u32,
    };
    let mut math_loops = Vec::new();
    let mut math = matmul::math_prelude();
    math.extend(scores.math_mods);
    let mut constants = Program::new();
    exp_constants(&mut constants, scale);
    math.extend(constants.finish());
    let mut rows = Program::new();
    exp_rows(&mut rows, scale);
    let rows = rows.finish_code();
    assert!(rows.loops.is_empty(), "the exponential's rows are replayed");
    let tile = math.len();
    math.extend(sync::take(at.sems.free, Before::MATRIX));
    math.push(encode::zeroacc(3, 0, 0, 0).unwrap());
    math.extend(lowered(vec![Item::Repeat {
        times: (kt + usize::from(bias != Bias::None)) as u32,
        body: scores.pair_math,
    }]));
    math.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
    math.extend(rows.ins);
    math.extend(sync::post_after(Unit::Sfpu, at.sems.ready));
    math_loops.push(repeat(tile, &math, g * nt));
    // Phase 2's prelude clears `Dst`: only once the last of `P` has left it.
    math.extend(sync::take(at.sems.free, Before::MATRIX));
    math.extend(matmul::math_prelude());
    math.extend(values.math_mods);
    math.extend(sync::post_after(Unit::Matrix, at.sems.free));
    let tile = math.len();
    math.extend(sync::take(at.sems.free, Before::MATRIX));
    math.push(encode::zeroacc(3, 0, 0, 0).unwrap());
    if !first {
        math.extend(sync::post_after(Unit::Matrix, at.cleared));
        math.extend(sync::take(at.loaded, Before::MATRIX));
    }
    math.extend(lowered(vec![Item::Repeat {
        times: nt as u32,
        body: values.pair_math,
    }]));
    math.extend(sync::post_after(Unit::Matrix, at.sems.ready));
    math_loops.push(repeat(tile, &math, g * (dvt + 1)));

    // Pack: the configuration once, then each tile's destination from its GPR.
    let mut words = ConfigWords::new();
    crate::datapath::pack_config(&mut words, at.p + TILE_DATA);
    let mut pack = crate::datapath::config_program(&words);
    set(&mut pack, SLOT, slot);
    let one = |p: &mut Vec<Instruction>, out: u32| {
        p.push(backend::wait_for_packer(Before::CONFIG).unwrap());
        p.push(add(out, SLOT, out));
        p.push(crate::datapath::gpr_settled());
        let dest = thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32();
        p.push(backend::write_word(out, dest).unwrap());
        p.push(tt_isa::sfpu::nop());
        p.push(
            backend::stallwait(
                backend::block::PACKER | backend::block::CONFIG,
                backend::cond::CONFIG_BUSY,
            )
            .unwrap(),
        );
        p.extend(sync::take(at.sems.ready, Before::PACKER));
        p.extend(lowered(crate::datapath::pack_rows_items(
            crate::datapath::TILE_DST_ROWS,
        )));
        p.extend(sync::post_after(Unit::Packer, at.sems.free));
    };
    let dest = |slot0: u64| pack_dest_units(slot0 + TILE_DATA) - slot;
    let mut pack_loops = Vec::new();
    set(&mut pack, OUT, dest(at.p));
    let tile = pack.len();
    one(&mut pack, OUT);
    pack_loops.push(repeat(tile, &pack, g * nt));
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    pack.extend(sync::post_after(Unit::Packer, at.stored));
    set(&mut pack, OUT, dest(at.o));
    set(&mut pack, OUT_L, dest(at.l));
    let tile = pack.len();
    one(&mut pack, OUT);
    if dvt > 1 {
        pack_loops.push(repeat(tile, &pack, dvt));
    }
    one(&mut pack, OUT_L);
    if g > 1 {
        pack_loops.push(repeat(tile, &pack, g));
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    for t in 0..3 {
        crate::code::check(&loops[t], code[t].len() as u32).map_err(|e| error(e.to_string()))?;
    }
    Ok((code, loops))
}

/// `out = a (kind) b` over `tiles` tiles, `b` a tile each or, with `per`, one a run of `per`.
fn binary(kind: u32, tiles: usize, [a, b, out]: [u64; 3], per: Option<usize>) -> Result<Step> {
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
        sems: planned.sems,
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

/// A job of `kernels` in order, the first after `gather` and the last before `writes`.
fn job(gather: Vec<[u32; 8]>, kernels: Vec<Step>, writes: Vec<[u32; 8]>) -> Job {
    let list = |what, entries| Step::List { what, entries };
    let last = kernels.len() - 1;
    let (mut gather, mut writes) = (Some(gather), Some(writes));
    let mut job = Vec::with_capacity(3 * kernels.len());
    for (i, kernel) in kernels.into_iter().enumerate() {
        let read = gather.take().unwrap_or_default();
        let write = (i == last).then(|| writes.take()).flatten();
        job.push(list("bounded attention gather", read));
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
            "{} chains of {g} items of {d} over blocks of {lb} keys, values of {dv}, scale {scale}",
            chains.len()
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
    let mut kernels = std::collections::HashMap::new();
    let mut kernel = |nt: usize, first: bool, bias: Bias| -> Result<Step> {
        if let Some(k) = kernels.get(&(nt, first, bias)) {
            return Ok(Step::clone(k));
        }
        let (roles, loops) =
            block_roles(&at, [g, kt, nt, dvt], route, fidelity, scale, first, bias)?;
        let step = Step::Kernel {
            roles: Arc::new(roles),
            init: at.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        };
        kernels.insert((nt, first, bias), step.clone());
        Ok(step)
    };
    // `O / L`, into the slots `P` leaves.
    let divide = binary(kind_sfpu::DIV, g * dvt, [at.o, at.l, at.p], Some(dvt))?;
    let out = DramTensor::alloc(alloc, out_dims[0], out_dims[1])?;
    let result = (|| {
        let unread = q.tensor_ref().encode();
        // `B`'s `[n, m]` tiles from `t` at `from`, read to `slot`; `A` is resident, so its
        // reference is never read.
        let gather =
            |t: &DramTensor, from: [usize; 2], [n, m]: [usize; 2], slot: u64, flags: u32| {
                let extent = match flags & record::GATHER_B_UNPACK_TRANSPOSE {
                    0 => [n * 32, m * 32],
                    _ => [m * 32, (n * 32).min(t.cols.saturating_sub(from[1]))],
                };
                let r = block_ref(t, from, extent, "a block's keys, values or bias")?.encode();
                Ok::<_, TensorError>([
                    [
                        record::GATHER,
                        (n as u32) << 8 | record::GATHER_A_RESIDENT | b_format | flags,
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
        let transposed = 1 << 1 | record::GATHER_B_UNPACK_TRANSPOSE;
        let mut lists = Vec::with_capacity(chains.len());
        for chain in chains {
            let nb = chain.blocks.len();
            let mut jobs = Vec::with_capacity(nb);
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
                let mut reads = Vec::new();
                if b == 0 {
                    let column =
                        |c: usize, slot| row_run(fixed.columns, [0, 32 * c], 1, slot, false);
                    reads.extend(column(col, at.first)?);
                    if eye {
                        reads.extend(column(FIXED_TILES - 1, at.eye)?);
                    }
                    reads.extend(gather(fixed.ones, [0, 0], [1, 1], at.ones_b, 0)?);
                    for (i, &r) in chain.q.iter().enumerate() {
                        let slot = at.q + (i * kt) as u64 * TILE_SLOT;
                        reads.extend(row_run(q, r, kt, slot, false)?);
                    }
                }
                reads.extend(gather(s.k, block.k, [kt, nt], at.k, transposed)?);
                if let Some((bias, _)) = s.bias {
                    let slot = at.k + (kt * nt) as u64 * route.b_slot();
                    let [row, col] = block.bias;
                    let tile = [row, col / 32 * 32];
                    reads.extend(gather(bias, tile, [1, nt], slot, transposed)?);
                }
                reads.extend(gather(s.v, block.v, [nt, dvt], at.v, 0)?);
                let mut steps = vec![kernel(nt, b == 0, bias_of(s))?];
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
                            steps.push(divide.clone());
                            for (i, &r) in chain.o.iter().enumerate() {
                                let slot = at.p + (i * dvt) as u64 * TILE_SLOT;
                                writes.extend(row_run(&out, r, dvt, slot, true)?);
                            }
                        }
                    }
                }
                jobs.push(job(reads, steps, writes));
            }
            lists.push(jobs);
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
        let code = exp_code(scale).expand();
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
            let code = exp_code(scale);
            // Before the integer shift and addition: 26 instructions for two row groups.
            let nops = code.ins.iter().filter(|i| i.def().mnemonic() == "SFPNOP");
            assert_eq!(nops.count(), 2);
            assert!(worst > 0.9e-4, "the cubic's own error is there: {worst:e}");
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

    #[test]
    fn blocks_are_cut_whole_and_in_order() {
        assert_eq!(cut(13, 4), [0..4, 4..7, 7..10, 10..13]);
        assert_eq!(cut(3, 3), [0..1, 1..2, 2..3]);
    }
}
