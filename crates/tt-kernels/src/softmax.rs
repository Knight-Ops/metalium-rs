//! Attention's softmax over rows of any length, as one op
//! (`docs/guide/attention.md`): `p = softmax(scale x, masked)` over each row of `x`, bit for bit the
//! composition burn-tt's attention runs -- `SCALE_MASK_FILL`, the row maximum and its clamp,
//! `SUB_EXP`, the row sum and its clamp, `DIV` -- with the scores read three times and written
//! twice instead of eleven passes, and no row too long for it.
//!
//! A job is one tile row, on one unit, in three passes (`sfpu::softmax` has the math and why it
//! is the composition's bits):
//!
//! 1. [`Pass::Max`]: `x` and the mask in, `s = SCALE_MASK_FILL(x, mask)` out (into the output
//!    tensor, which holds `s` until pass 3 overwrites it), the maximum accumulated;
//! 2. [`Pass::Sum`]: `s` in, `SUB_EXP(s, max)`'s sum accumulated;
//! 3. [`Pass::Out`]: `s` in, `DIV(SUB_EXP(s, max), sum)` out, over `s` where it lies.
//!
//! Each pass streams the row in chunks of [`Layout::kq`] tiles, a kernel a chunk, the chunks in
//! alternate halves of L1 so the next chunk's reads and the last one's writes run under the
//! kernel (`Step::Kernel::half`). A statistic's unfolded accumulator stays in L1 between chunks
//! (packed raw, unpacked raw, as `reduce::continuation_roles` carries it through GDDR), and the
//! statistics stay in L1 for the passes after. A pass starts in the half the last one ended in,
//! so its blocks begin a new packet (`session::linking::execution_groups` joins only alternating halves):
//! B starts it only once NC has written the last pass's output, which pass 2 and 3 read back.

use tt_isa::backend::{self, Before, Gpr};
use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::Instruction;
use tt_isa::l1::SLOT_DATA;
use tt_isa::sync::{self, Semaphore, Unit};

use crate::code::{Code, Loop, LoopedRoles, Programs};
use crate::datapath::{
    pack_dest_units, pack_tile_from_dst, pack_tile_from_dst_gpr, state_id, tile_base_units,
    tile_unpack_prelude, unpack_datums_to_dst_gpr, unpack_tile_to_dst, TILE_DATUMS,
};
use crate::job::{read_run, write_run};
use crate::l1::{PlanError, Requirements};
use crate::memo::{KeptPrograms, Scalar};
use crate::runtime::SemaphoreInit;
use crate::sfpu::kernel::{A_ROW, B_ROW, C_ROW, OUT_ROW};
use crate::sfpu::softmax::{self as math, Statistic, MAX_ROW, SUM_ROW};
use crate::tensor::{DramAlloc, DramTensor, Elem, Result, Step, TensorError, Work};

/// Most tiles a chunk takes: six slots a tile (two halves of `x`, the mask and the output),
/// inside the data arena with room to spare.
pub const MAX_KQ: usize = 32;

/// One of a job's three passes over its row.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Pass {
    /// `s` out, the row maximum.
    Max,
    /// The row sum of `SUB_EXP(s, max)`.
    Sum,
    /// `DIV(SUB_EXP(s, max), sum)` out.
    Out,
    /// `e = SUB_EXP(s, max)` out, over `s`, and its row sum ([`Mode::Written`]).
    SumOut,
    /// `DIV(e, sum)` out, over `e` ([`Mode::Written`]).
    Div,
}

impl Pass {
    /// The statistic the pass accumulates, if any.
    fn statistic(self) -> Option<Statistic> {
        match self {
            Pass::Max => Some(Statistic::Max),
            Pass::Sum | Pass::SumOut => Some(Statistic::Sum),
            Pass::Out | Pass::Div => None,
        }
    }

    /// Whether the packer writes a tile out per tile in: `s`, `e`, or the output.
    fn writes_tiles(self) -> bool {
        self != Pass::Sum
    }

    /// The `Dst` row the packer writes a tile out from.
    fn out_row(self) -> u32 {
        match self {
            Pass::Max => C_ROW,
            Pass::SumOut => B_ROW,
            Pass::Sum | Pass::Out | Pass::Div => OUT_ROW,
        }
    }
}

/// How a job's passes reach the output.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Mode {
    /// `SUB_EXP` computed twice, its result never written: [`Pass::Max`], [`Pass::Sum`],
    /// [`Pass::Out`] (the scores written twice, read three times).
    Recompute,
    /// `SUB_EXP` computed once and written over `s`, then divided: [`Pass::Max`],
    /// [`Pass::SumOut`], [`Pass::Div`] (written three times, read three times), each link the
    /// kind's staged program, so it replays (`sfpu::ops::staged_at`).
    #[default]
    Written,
}

impl Mode {
    fn passes(self) -> [Pass; 3] {
        match self {
            Mode::Recompute => [Pass::Max, Pass::Sum, Pass::Out],
            Mode::Written => [Pass::Max, Pass::SumOut, Pass::Div],
        }
    }
}

/// The kernel's four semaphores: `unpacked` (T0 -> T1), `consumed` (T1 -> T0, the inputs read),
/// `computed` (T1 -> T2) and `free` (T2 -> T1, the packer has read what T1 wrote).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Semaphores {
    pub unpacked: Semaphore,
    pub consumed: Semaphore,
    pub computed: Semaphore,
    pub free: Semaphore,
}

/// Where a job's chunks live: each half's `x` (or `s`), mask and output slots, `kq` of each, and
/// one slot each for the accumulator carried between chunks and the two statistics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub kq: usize,
    pub x: [u32; 2],
    pub mask: [u32; 2],
    pub out: [u32; 2],
    pub acc: u32,
    pub max: u32,
    pub sum: u32,
    pub sems: Semaphores,
    pub init: Vec<SemaphoreInit>,
}

/// Plan a job's slots for chunks of `kq` tiles in the current arena (`crate::l1::arena`).
pub fn plan(kq: usize) -> std::result::Result<Layout, PlanError> {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    let run = kq as u64 * TILE_SLOT;
    let x = [
        req.scratch("softmax x, half 0", run, align, 0..1),
        req.scratch("softmax x, half 1", run, align, 0..1),
    ];
    let mask = [
        req.scratch("softmax mask, half 0", run, align, 0..1),
        req.scratch("softmax mask, half 1", run, align, 0..1),
    ];
    let out = [
        req.scratch("softmax out, half 0", run, align, 0..1),
        req.scratch("softmax out, half 1", run, align, 0..1),
    ];
    let acc = req.scratch("softmax accumulator", TILE_SLOT, align, 0..1);
    let max = req.scratch("softmax maximum", TILE_SLOT, align, 0..1);
    let sum = req.scratch("softmax sum", TILE_SLOT, align, 0..1);
    let unpacked = req.semaphore("softmax unpacked", 0, 0..1);
    let consumed = req.semaphore("softmax consumed", 1, 0..1);
    let computed = req.semaphore("softmax computed", 0, 0..1);
    let free = req.semaphore("softmax free", 1, 0..1);
    let plan = req.plan(crate::l1::arena())?;
    Ok(Layout {
        kq,
        x: x.map(|b| plan.addr(b)),
        mask: mask.map(|b| plan.addr(b)),
        out: out.map(|b| plan.addr(b)),
        acc: plan.addr(acc),
        max: plan.addr(max),
        sum: plan.addr(sum),
        sems: Semaphores {
            unpacked: plan.semaphore(unpacked),
            consumed: plan.semaphore(consumed),
            computed: plan.semaphore(computed),
            free: plan.semaphore(free),
        },
        init: plan.semaphore_init(),
    })
}

/// The largest chunk (at most [`MAX_KQ`], at most the row's `ct` tiles) whose layout fits the
/// current arena.
fn layout_for(ct: usize) -> Result<Layout> {
    (1..=MAX_KQ.min(ct))
        .rev()
        .find_map(|kq| plan(kq).ok())
        .ok_or_else(|| shape_error("not even a one-tile chunk fits the data arena"))
}

fn shape_error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("softmax rows: {what}"))
}

/// GPRs the roles keep their addresses in, as `sfpu::kernel`'s looped roles do (clear of
/// `datapath::SCRATCH_GPR`, the matmul's 24..28, `local_movement`'s 12..16 and the guard's
/// 61..64).
const X_GPR: Gpr = Gpr::R32;
const MASK_GPR: Gpr = Gpr::R33;
const UNPACK_STRIDE_GPR: Gpr = Gpr::R36;
const OUT_GPR: Gpr = Gpr::R37;
const PACK_STRIDE_GPR: Gpr = Gpr::R39;

/// The role programs of one chunk: `pass` over `tiles` tiles staged in half `h`; `first` the
/// pass's first chunk (no accumulator to carry in), `last` its last (the statistic folded and
/// kept). Each role's per-tile block is stored once and repeated (`crate::code::Loop`), so a
/// program does not grow with the chunk.
pub fn roles(
    l: &Layout,
    pass: Pass,
    h: usize,
    tiles: usize,
    [first, last]: [bool; 2],
    scale: f32,
) -> LoopedRoles {
    assert!((1..=l.kq).contains(&tiles) && h < 2);
    // What each kernel unpacks once, first: the statistics the pass reads, and the accumulator
    // a later chunk continues from.
    let stats: Vec<(u32, u32)> = match pass {
        Pass::Max => vec![],
        Pass::Sum | Pass::SumOut => vec![(l.max, MAX_ROW)],
        Pass::Out => vec![(l.max, MAX_ROW), (l.sum, SUM_ROW)],
        Pass::Div => vec![(l.sum, SUM_ROW)],
    };
    let carried = (pass.statistic().is_some() && !first).then_some((l.acc, OUT_ROW));
    let mut once = stats.clone();
    once.extend(carried);
    let stats: Vec<u32> = stats.iter().map(|&(_, row)| row).collect();
    crate::code::looped([
        unpack_role(l, pass, h, tiles, &once),
        math_role(l.sems, pass, tiles, [first, last], scale, &stats),
        pack_role(l, pass, h, tiles, last),
    ])
    .unwrap_or_else(|(t, e)| panic!("softmax roles' loops, role {t}: {e}"))
}

/// A tile's slot, as the roles' addresses step.
fn stride() -> u32 {
    tile_base_units(TILE_SLOT)
}

/// The unpack role: `once`'s tiles, each to its row of `Dst`, then the chunk's.
fn unpack_role(l: &Layout, pass: Pass, h: usize, tiles: usize, once: &[(u32, u32)]) -> Code {
    let s = l.sems;
    let mut unpack = tile_unpack_prelude(l.x[h]);
    for &(at, row) in once {
        unpack.extend(unpack_tile_to_dst(at, row));
    }
    if !once.is_empty() {
        unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    }
    let before = |at: u32| tile_base_units(at) - stride();
    unpack.extend(backend::set_gpr(UNPACK_STRIDE_GPR, stride()));
    unpack.extend(backend::set_gpr(X_GPR, before(l.x[h])));
    unpack.extend(backend::set_gpr(MASK_GPR, before(l.mask[h])));
    let block = unpack.len();
    unpack.extend(sync::take(s.consumed, Before::UNPACKER));
    let step = Some(UNPACK_STRIDE_GPR);
    unpack.extend(unpack_datums_to_dst_gpr(X_GPR, step, TILE_DATUMS, A_ROW));
    if pass == Pass::Max {
        unpack.extend(unpack_datums_to_dst_gpr(MASK_GPR, step, TILE_DATUMS, B_ROW));
    }
    unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    let loops = Vec::from_iter(repeated(block, &unpack, tiles));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    Code { ins: unpack, loops }
}

/// What a role wrote from `start` on as a loop of `count`, if it runs more than once.
fn repeated(start: usize, ins: &[Instruction], count: usize) -> Option<Loop> {
    (count > 1).then(|| Loop::since(start, ins, count))
}

/// The math role: `pass` over the chunk's tiles, once the statistics in `stats`' rows are unpacked.
fn math_role(
    s: Semaphores,
    pass: Pass,
    tiles: usize,
    [first, last]: [bool; 2],
    scale: f32,
    stats: &[u32],
) -> Code {
    let mut m = Code::plain(vec![state_id()]);
    if !stats.is_empty() || pass.statistic().is_some() && !first {
        m.ins.extend(sync::take(s.unpacked, Before::SFPU));
        m.ins.extend(math::statistics(stats));
    }
    let tile = |m: &mut Code, first_tile: bool| {
        m.ins.extend(sync::take(s.unpacked, Before::SFPU));
        if pass.writes_tiles() {
            m.ins.extend(sync::take(s.free, Before::SFPU));
        }
        m.append(&match pass {
            Pass::Max => math::scale_mask_max(scale, first_tile),
            Pass::Sum => math::sub_exp_sum(first_tile),
            Pass::Out => math::sub_exp_div(),
            Pass::SumOut => math::sub_exp_sum_out(first_tile),
            Pass::Div => math::div_by_sum(),
        });
        m.ins.extend(sync::post_after(Unit::Sfpu, s.consumed));
        if pass.writes_tiles() {
            m.ins.extend(sync::post_after(Unit::Sfpu, s.computed));
        }
    };
    // A statistic's first tile is copied, the rest combined in.
    let copies = first && pass.statistic().is_some();
    if copies {
        tile(&mut m, true);
    }
    let rest = tiles - usize::from(copies);
    if rest > 0 {
        let (block, outer) = (m.ins.len(), m.loops.len());
        tile(&mut m, false);
        if let Some(whole) = repeated(block, &m.ins, rest) {
            m.loops.insert(outer, whole);
        }
    }
    if let Some(of) = pass.statistic() {
        if last {
            m.ins.extend(math::finish(of));
        }
        m.ins.extend(sync::take(s.free, Before::SFPU));
        m.ins.extend(sync::post_after(Unit::Sfpu, s.computed));
    }
    m
}

/// The pack role: a tile out per tile in, if the pass writes them, then its statistic: `last`, where
/// the passes after read it, or where the next chunk continues it.
fn pack_role(l: &Layout, pass: Pass, h: usize, tiles: usize, last: bool) -> Code {
    let s = l.sems;
    let mut pack = vec![state_id()];
    let mut loops = Vec::new();
    if pass.writes_tiles() {
        let first = pack_dest_units(l.out[h] + SLOT_DATA);
        pack.extend(backend::set_gpr(PACK_STRIDE_GPR, stride()));
        pack.extend(backend::set_gpr(OUT_GPR, first - stride()));
        let block = pack.len();
        pack.extend(sync::take(s.computed, Before::PACKER));
        let step = Some(PACK_STRIDE_GPR);
        pack.extend(pack_tile_from_dst_gpr(OUT_GPR, step, pass.out_row()));
        pack.extend(sync::post_after(Unit::Packer, s.free));
        loops.extend(repeated(block, &pack, tiles));
    }
    if let Some(of) = pass.statistic() {
        let to = match (last, of) {
            (false, _) => l.acc,
            (true, Statistic::Max) => l.max,
            (true, Statistic::Sum) => l.sum,
        };
        pack.extend(sync::take(s.computed, Before::PACKER));
        pack.extend(pack_tile_from_dst(to + SLOT_DATA, OUT_ROW));
        pack.extend(sync::post_after(Unit::Packer, s.free));
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING));
    Code { ins: pack, loops }
}

/// [`roles`] as a kernel's programs: they name only L1 addresses, so every job of every op with the
/// same chunk shares them.
fn programs(
    l: &Layout,
    pass: Pass,
    half: usize,
    tiles: usize,
    ends: [bool; 2],
    scale: f32,
) -> Programs {
    /// What decides a chunk's programs: `l` is the chunk length's own.
    #[derive(PartialEq, Eq, Hash)]
    struct Chunk {
        kq: usize,
        pass: Pass,
        half: usize,
        tiles: usize,
        ends: [bool; 2],
        /// The first pass scales; no other reads it.
        scale: Option<Scalar>,
    }
    static KEPT: KeptPrograms<Chunk, Programs> = KeptPrograms::new("softmax rows programs");
    let chunk = Chunk {
        kq: l.kq,
        pass,
        half,
        tiles,
        ends,
        scale: (pass == Pass::Max).then(|| scale.into()),
    };
    KEPT.get_or_build(chunk, l, |keep, c, l| {
        let scale = c.scale.map_or(1.0, Scalar::get);
        keep.programs(roles(l, c.pass, c.half, c.tiles, c.ends, scale))
    })
}

/// Whether [`softmax_rows`] takes `x` (`[rows, cols]`) with `mask` (`[mask_rows, cols]`, repeated
/// down `x` every `mask_rows` rows): F32 scores and a `Bool` mask, both whole tiles, the mask's
/// rows dividing `x`'s.
pub fn fits(x: &DramTensor, mask: &DramTensor) -> bool {
    x.elem == Elem::F32
        && mask.elem == Elem::Bool
        && x.rows % 32 == 0
        && x.cols % 32 == 0
        && x.rows > 0
        && x.cols > 0
        && mask.cols == x.cols
        && mask.rows % 32 == 0
        && mask.rows > 0
        && x.rows % mask.rows == 0
}

/// `softmax(scale x, masked)` over each row of `x`: `mask` (`true` where a position is not
/// attended) is `[mask_rows, cols]`, read for rows `r % mask_rows` of `x` (a GQA group's or a
/// chunk's causal block). The output is `[rows, cols]` F32, bit for bit the composition's. One job
/// a tile row; refused unless [`fits`].
pub fn softmax_rows(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    mask: &DramTensor,
    scale: f32,
    mode: Mode,
) -> Result<Work> {
    if !fits(x, mask) {
        return Err(shape_error(format!(
            "x {:?} [{}, {}] with mask {:?} [{}, {}]: F32 scores and a Bool mask, whole tiles, \
             the mask's rows dividing the scores'",
            x.elem, x.rows, x.cols, mask.elem, mask.rows, mask.cols
        )));
    }
    let [rt, ct] = x.grid();
    let mrt = mask.rows / 32;
    let l = layout_for(ct)?;
    let out = DramTensor::alloc_elem(alloc, x.rows, x.cols, Elem::F32)?;
    let (xr, mr, or) = (x.tensor_ref(), mask.tensor_ref(), out.tensor_ref());
    let read = |first: usize, count: usize, at: u32, t: &tt_isa::dm::record::TensorRef| {
        read_run(t, first..first + count, ct, at)
    };
    let chunks = ct.div_ceil(l.kq);
    let mut jobs = Vec::with_capacity(rt);
    for i in 0..rt {
        let mut steps = Vec::with_capacity(9 * chunks);
        // Each pass starts in the half the last ended in: a new packet (module documentation).
        let mut h = 0;
        for pass in mode.passes() {
            for c in 0..chunks {
                if c > 0 {
                    h ^= 1;
                }
                let j0 = c * l.kq;
                let n = l.kq.min(ct - j0);
                let mut gather = Vec::new();
                match pass {
                    Pass::Max => {
                        gather.extend(read(i * ct + j0, n, l.x[h], &xr));
                        gather.extend(read((i % mrt) * ct + j0, n, l.mask[h], &mr));
                    }
                    _ => gather.extend(read(i * ct + j0, n, l.x[h], &or)),
                }
                let scatter = if pass.writes_tiles() {
                    write_run(l.out[h], &or, i * ct + j0..i * ct + j0 + n).to_vec()
                } else {
                    Vec::new()
                };
                let programs = programs(&l, pass, h, n, [c == 0, c + 1 == chunks], scale);
                steps.extend([
                    Step::List {
                        what: "softmax rows gather",
                        entries: gather,
                    },
                    Step::kernel(programs, l.init.clone(), Some(h as u8)),
                    Step::List {
                        what: "softmax rows scatter",
                        entries: scatter,
                    },
                ]);
            }
        }
        jobs.push(steps);
    }
    // The passes after the first read back what the first wrote to `out` (the masked, scaled
    // scores), in place.
    let desc = crate::graph::OpDesc::new("softmax_rows", [x, mask, &out], [&out]);
    Ok(Work { out, jobs, desc })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chunk_of_the_largest_size_fits_the_arena() {
        let l = plan(MAX_KQ).expect("the largest chunk fits");
        assert_eq!(l.kq, MAX_KQ);
    }

    /// Each role's program is the same length whatever the chunk's tiles (the per-tile block is
    /// repeated), and every combination of pass and ends builds with valid loops.
    #[test]
    fn programs_do_not_grow_with_the_chunk() {
        let l = plan(MAX_KQ).unwrap();
        for pass in [Pass::Max, Pass::Sum, Pass::Out, Pass::SumOut, Pass::Div] {
            for ends in [[true, false], [false, false], [false, true], [true, true]] {
                let lens = |n: usize| roles(&l, pass, 1, n, ends, 0.125).0.map(|r| r.len());
                assert_eq!(lens(3), lens(MAX_KQ), "{pass:?} {ends:?}");
            }
        }
    }
}
