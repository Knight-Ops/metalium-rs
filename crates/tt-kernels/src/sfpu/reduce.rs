//! Reductions over one dimension on the SFPU (`isa-coverage.md` R1).
//!
//! A `[rows, cols]` tensor reduced over its columns (`Axis::Cols`, Burn's
//! `dim = 1`) gives `[rows, 1]`; over its rows (`Axis::Rows`, `dim = 0`),
//! `[1, cols]`. Each output tile is made from a line of input tiles -- a tile
//! row, or a tile column -- in three steps on the math thread:
//!
//! 1. **accumulate**: each input tile, unpacked to `Dst` rows 0..64, is
//!    combined lanewise into an accumulator tile at rows 128..192 (the first
//!    copied there). The last tile along the reduced dimension of a ragged
//!    tensor has its padding lanes replaced by the operation's identity first
//!    (`-inf` for a maximum, `0` for a sum), by the lane's column (or row)
//!    index from `LReg[15]` -- so padding never needs filling.
//! 2. **finish**: the accumulator folded within the tile. Over columns: each
//!    tile row's 32 values -- two faces, two column halves, eight lanes each --
//!    combined lanewise, then across the eight lanes by seven rotations
//!    (`SFPSHFT2`), and the row's result stored into every one of its
//!    columns: an output tile whose every column is the answer, ready to be
//!    broadcast. Over rows: each column's 32 values -- eight row groups --
//!    combined lanewise, then across the four lane rows by `SFPTRANSP`, the
//!    result in row 0.
//! 3. the packer writes the accumulator out.
//!
//! A maximum is exact whatever the order: the total order of `SFPGT`, in which
//! a positive NaN is above everything (so it propagates, and every NaN the
//! SFPU's arithmetic makes is one) and a negative NaN below everything. A sum
//! over columns is computed in the tree order above, not Flex's left to right:
//! its error is the standard `(n - 1) u sum |x|` bound, stated against Flex in
//! the gate.
//!
//! A **sum over rows** is Flex's exactly, so it is not a tree: each column
//! from `+0.0`, adding its rows one at a time, top to bottom, tile after tile
//! ([`accumulate_in_order`]). A load holds four rows of eight columns; one
//! `SFPTRANSP` puts each of the four rows into row 0 of its own register, and
//! they are added into the running sum in order. The sum lives in row 0 of
//! `L4`, which is on the transpose's diagonal and so survives it. Rows past
//! the data are not added at all -- adding `+0.0` would turn a `-0.0` sum
//! positive -- and there is no finishing fold.

mod chunks;
mod math;
mod products;
mod reference;

use tt_isa::backend::{self, add_gprs, set_gpr, Before, Gpr};
use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::Instruction;
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};
use tt_isa::sync::{self, Semaphore, Unit};

use crate::code::{Code, Loop};
use crate::datapath::{
    pack_dest_units, pack_tile_from_dst, pack_tile_from_dst_gpr, state_id, tile_base_units,
    tile_unpack_prelude, unpack_datums_to_dst_gpr, unpack_tile_to_dst, TILE_DATUMS,
};
use crate::job::slot;
use crate::l1::{PlanError, Requirements};
use crate::runtime::SemaphoreInit;

use super::kernel::{A_ROW, OUT_ROW};
use super::{interp, kernel, Format};

use math::accumulate_with;
use products::middle_counts;

pub use chunks::{
    chunk_requirements, chunk_roles, continuation_roles, plan_chunk_layout, Chunk, ChunkLayout,
    ROW_CHUNK,
};
pub(in crate::sfpu) use math::sum_rows_in_order;
pub use math::{
    accumulate, accumulate_in_order, accumulate_products_in_order, accumulate_products_of_column,
    accumulate_rows, accumulate_squares, accumulate_squares_in_order, finish, finish_rows,
    row_offsets, ProductsFault,
};
pub(crate) use math::{combine, products_fault};
#[cfg(any(test, feature = "test-probes"))]
pub use math::{probe_products_lane_zero, probe_products_reversed};
pub use products::{
    lane_runs, products_lanes_requirements, products_prior, products_requirements, roles_products,
    roles_products_lanes, LaneRun, LanesChunk, ProductsLayout,
};
pub use reference::{reference, reference_split, split_depth};

/// What a reduction computes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Max,
    /// Direct multiplication, with one final fold after all input chunks.
    Prod,
    /// Conjunction of canonical Boolean words.
    All,
    /// Disjunction of canonical Boolean words.
    Any,
    /// OR the raw bits of F32 storage, with zero-bit padding. Used after
    /// masking to one selected datum per row, preserving zeros/NaN payloads.
    /// This is a bit fold, not a floating-point arithmetic reduction.
    BitOr,
    SumI32,
    ProdI32,
    MinI32,
    MaxI32,
}

impl ReduceOp {
    /// The identity a padding lane is replaced by.
    fn identity(self) -> u32 {
        match self {
            ReduceOp::Sum => 0,
            ReduceOp::Max => 0xff80_0000,
            ReduceOp::Prod => 0x3f80_0000,
            ReduceOp::All => 1,
            ReduceOp::Any | ReduceOp::BitOr => 0,
            ReduceOp::SumI32 => 0,
            ReduceOp::ProdI32 => 1,
            ReduceOp::MinI32 => i32::MAX as u32,
            ReduceOp::MaxI32 => i32::MIN as u32,
        }
    }

    /// Physical element type consumed and produced by this reduction.
    pub fn elem(self) -> crate::tensor::Elem {
        match self {
            Self::All | Self::Any => crate::tensor::Elem::Bool,
            Self::SumI32 | Self::ProdI32 | Self::MinI32 | Self::MaxI32 => crate::tensor::Elem::I32,
            _ => crate::tensor::Elem::F32,
        }
    }

    /// Whether any order of combining gives the same bits: a choice by a total order
    /// ([`ReduceOp::Max`]'s `SFPGT`), a bit fold or integer arithmetic modulo 2^32.
    pub fn any_order(self) -> bool {
        !matches!(self, Self::Sum | Self::Prod)
    }

    pub(crate) fn format(self) -> Format {
        match self {
            Self::Max
            | Self::All
            | Self::Any
            | Self::BitOr
            | Self::SumI32
            | Self::ProdI32
            | Self::MinI32
            | Self::MaxI32 => Format::Int32,
            _ => Format::Fp32,
        }
    }
}

/// Which dimension is reduced.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// Over rows (Burn's `dim = 0`): `[rows, cols] -> [1, cols]`.
    Rows,
    /// Over columns (`dim = 1`): `[rows, cols] -> [rows, 1]`.
    Cols,
}

/// The reduce kernel's semaphores, numbered as a matmul's and an element-wise
/// kernel's are on the ones they share (zero, one, zero), so all three
/// alternate with no setup run.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReduceSemaphores {
    /// T0 -> T1: an input tile is in `Dst`.
    pub unpacked: Semaphore,
    /// T1 -> T0: the math has read it; the next may be unpacked over it.
    pub consumed: Semaphore,
    /// T1 -> T2: an output tile is finished.
    pub computed: Semaphore,
    /// T2 -> T1: the packer has read the accumulator.
    pub packed: Semaphore,
}

/// Where a run of `outputs` output tiles, each from `per` input tiles, lives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub outputs: usize,
    pub per: usize,
    pub in_at: u32,
    pub out_at: u32,
    pub sems: ReduceSemaphores,
    pub init: Vec<SemaphoreInit>,
}

/// Where a [`Layout`] is, as a part of a key.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LayoutKey {
    outputs: usize,
    per: usize,
    in_at: u32,
    out_at: u32,
    sems: ReduceSemaphores,
}

impl Layout {
    /// What of it a run's programs name: all but how its semaphores start.
    pub(crate) fn key(&self) -> LayoutKey {
        let &Layout {
            outputs,
            per,
            in_at,
            out_at,
            sems,
            init: _,
        } = self;
        LayoutKey {
            outputs,
            per,
            in_at,
            out_at,
            sems,
        }
    }

    /// This layout with its slots `by` bytes on, its semaphores where they
    /// were: the second half of a double-buffered pair.
    pub fn shifted(&self, by: u32) -> Layout {
        Layout {
            in_at: self.in_at + by,
            out_at: self.out_at + by,
            ..self.clone()
        }
    }
}

pub fn plan_layout(outputs: usize, per: usize) -> Result<Layout, PlanError> {
    plan_layout_in(outputs, per, crate::l1::arena())
}

/// [`plan_layout`] in `arena`: half the data arena, for a run double-buffered
/// with the next (`crate::matmul::half_arena`, then [`Layout::shifted`]).
pub fn plan_layout_in(
    outputs: usize,
    per: usize,
    arena: tt_isa::l1::Region,
) -> Result<Layout, PlanError> {
    let req = std::sync::Arc::new(requirements(outputs, per));
    let plan = req.plan(arena)?;
    Ok(Layout::placed(
        outputs,
        per,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// What a run of `outputs` output tiles, each from `per` input tiles, needs: the inputs' and the
/// outputs' slots, and the four semaphores ([`Layout::placed`] reads them back).
pub fn requirements(outputs: usize, per: usize) -> Requirements {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    req.scratch(
        "reduce inputs",
        (outputs * per) as u64 * TILE_SLOT,
        align,
        0..1,
    );
    req.scratch("reduce outputs", outputs as u64 * TILE_SLOT, align, 0..1);
    declare_semaphores(&mut req);
    req
}

fn declare_semaphores(req: &mut Requirements) {
    req.semaphore("reduce unpacked", 0, 0..1);
    req.semaphore("reduce consumed", 1, 0..1);
    req.semaphore("reduce computed", 0, 0..1);
    req.semaphore("reduce packed", 1, 0..1);
}

impl Layout {
    /// A run of `outputs` output tiles, each from `per` input tiles, where its [`requirements`]
    /// (or a chunk's, [`chunk_requirements`]) were placed.
    pub fn placed(outputs: usize, per: usize, l1: &crate::l1::Placed) -> Layout {
        Layout {
            outputs,
            per,
            in_at: l1.addr("reduce inputs"),
            out_at: l1.addr("reduce outputs"),
            sems: ReduceSemaphores {
                unpacked: l1.semaphore("reduce unpacked"),
                consumed: l1.semaphore("reduce consumed"),
                computed: l1.semaphore("reduce computed"),
                packed: l1.semaphore("reduce packed"),
            },
            init: l1.semaphore_init(),
        }
    }
}

/// The math programs of one output tile: per input, in order, then the
/// finishing one.
pub fn math_programs(
    op: ReduceOp,
    axis: Axis,
    per: usize,
    last_valid: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    let inputs = (0..per)
        .map(|n| {
            let valid = (n + 1 == per && last_valid < 32).then_some(last_valid);
            accumulate(op, axis, n == 0, valid)
        })
        .collect();
    (inputs, finish(op, axis))
}

/// [`math_programs`] of a reduction over columns computing only the row groups of each tile's
/// first `rows` rows ([`row_offsets`]): a decode head's score row is 4 of the 32. A reduction
/// over columns never moves a value between rows, so those rows keep their bits; the others
/// are left as they were, padding.
pub fn math_programs_rows(
    op: ReduceOp,
    per: usize,
    last_valid: u32,
    rows: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    let inputs = (0..per)
        .map(|n| {
            let valid = (n + 1 == per && last_valid < 32).then_some(last_valid);
            accumulate_with(op, Axis::Cols, n == 0, valid, false, rows)
        })
        .collect();
    (inputs, finish_rows(op, Axis::Cols, rows))
}

/// The three role programs of a run over `layout`.
pub fn roles(
    layout: &Layout,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
) -> [Vec<Instruction>; 3] {
    assert_eq!(inputs.len(), layout.per);
    roles_at(layout, inputs, finish, |k, n| {
        slot(layout.in_at, k * layout.per + n)
    })
}

/// [`roles`], with output `k`'s input `n` unpacked from `input(k, n)`.
pub fn roles_at(
    layout: &Layout,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
    input: impl Fn(usize, usize) -> u32,
) -> [Vec<Instruction>; 3] {
    let s = layout.sems;
    let mut unpack = tile_unpack_prelude(layout.in_at);
    let mut math = vec![state_id()];
    let mut pack = vec![state_id()];
    for k in 0..layout.outputs {
        for (n, program) in inputs.iter().enumerate() {
            unpack.extend(sync::take(s.consumed, Before::UNPACKER));
            unpack.extend(unpack_tile_to_dst(input(k, n), A_ROW));
            unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));

            math.extend(sync::take(s.unpacked, Before::SFPU));
            if n == 0 {
                math.extend(sync::take(s.packed, Before::SFPU));
            }
            math.extend_from_slice(program);
            math.extend(sync::post_after(Unit::Sfpu, s.consumed));
        }
        math.extend_from_slice(finish);
        math.extend(sync::post_after(Unit::Sfpu, s.computed));

        pack.extend(sync::take(s.computed, Before::PACKER));
        pack.extend(pack_tile_from_dst(
            slot(layout.out_at, k) + SLOT_DATA,
            OUT_ROW,
        ));
        pack.extend(sync::post_after(Unit::Packer, s.packed));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    pack.push(backend::wait_for_packer(Before::EVERYTHING));
    [unpack, math, pack]
}

/// [`roles`] as the role slots hold them, with each role's block repeats
/// ([`roles_code_at`]).
pub fn roles_code(
    layout: &Layout,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
) -> crate::code::LoopedRoles {
    assert_eq!(inputs.len(), layout.per);
    roles_code_at(layout, inputs, finish, |k, n| {
        slot(layout.in_at, k * layout.per + n)
    })
}

/// [`roles_at`], with an output's middle inputs -- the same math program,
/// read from consecutive slots -- one block repeated, and the outputs one
/// block repeated around it, their addresses stepped in GPRs
/// (`docs/guide/traced-execution.md`): a program's size does not grow with
/// the inputs an output reduces, or the outputs. The unpacker and packer see
/// the same addresses, in the same order, as [`roles_at`] gives them, and the
/// math runs the same programs. [`roles_at`]'s programs where the inputs do not
/// have that shape.
pub fn roles_code_at(
    layout: &Layout,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
    input: impl Fn(usize, usize) -> u32,
) -> crate::code::LoopedRoles {
    roles_looped(layout, inputs, finish, &input)
        .unwrap_or_else(|| (roles_at(layout, inputs, finish, input), Default::default()))
}

/// GPRs [`roles_looped`] keeps its addresses in: clear of the ones
/// `sfpu::kernel`'s notes name, as its own are.
const FIRST_GPR: Gpr = Gpr::R32;
const FIRST_STRIDE_GPR: Gpr = Gpr::R33;
const MID_GPR: Gpr = Gpr::R34;
const GAP_GPR: Gpr = Gpr::R35;
const SLOT_GPR: Gpr = Gpr::R36;
const OUT_GPR: Gpr = Gpr::R37;
const PACK_SLOT_GPR: Gpr = Gpr::R39;

fn roles_looped(
    layout: &Layout,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
    input: &impl Fn(usize, usize) -> u32,
) -> Option<crate::code::LoopedRoles> {
    let (outputs, per) = (layout.outputs, inputs.len());
    // A first input, then a middle (any number, one program) and a last when there are more:
    // with one or two inputs, only the outputs repeat (a reduction one or two tiles wide, a
    // flash combine's blocks: its program would otherwise grow with its rows).
    if per == 0 || per > 2 && inputs[1..per - 1].iter().any(|p| *p != inputs[1]) {
        return None;
    }
    let strides = output_strides(outputs, per, input)?;
    let repeats = (outputs > 1).then_some(outputs);
    crate::code::looped([
        unpack_outputs(layout, per, strides, repeats, input),
        math_outputs(layout.sems, inputs, finish, repeats),
        pack_outputs(layout.sems, layout.out_at, repeats),
    ])
    .ok()
}

/// How far on an output's first input is from the last output's, and its second from the slot before
/// the one after the last output's last. `None` where an output's inputs after its first are not
/// consecutive slots, or the outputs not one distance apart.
fn output_strides(
    outputs: usize,
    per: usize,
    input: &impl Fn(usize, usize) -> u32,
) -> Option<[u32; 2]> {
    let aligned = |a: u32| a % 16 == 0;
    let consecutive = (0..outputs).all(|k| {
        (1..per - 1).all(|n| input(k, n + 1) == input(k, n) + SLOT_BYTES)
            && (0..per).all(|n| aligned(input(k, n)))
    });
    if !consecutive {
        return None;
    }
    if outputs <= 1 {
        return Some([0, 0]);
    }
    let distance = |n: usize| -> Option<u32> {
        let d = input(1, n).checked_sub(input(0, n))?;
        (1..outputs - 1)
            .all(|k| input(k + 1, n).checked_sub(input(k, n)) == Some(d))
            .then_some(d)
    };
    let gap = if per > 1 {
        distance(1)?.checked_sub(per as u32 * SLOT_BYTES - SLOT_BYTES)?
    } else {
        0
    };
    Some([distance(0)?, gap])
}

/// The unpack role of [`roles_looped`]: each output's `per` inputs, the outputs `repeats` times over.
fn unpack_outputs(
    layout: &Layout,
    per: usize,
    [first_stride, gap]: [u32; 2],
    repeats: Option<usize>,
    input: &impl Fn(usize, usize) -> u32,
) -> Code {
    let s = layout.sems;
    let slot = tile_base_units(SLOT_BYTES);
    let mut unpack = Code::plain(tile_unpack_prelude(layout.in_at));
    let set = |p: &mut Code, gpr: Gpr, v: u32| p.ins.extend(set_gpr(gpr, v));
    set(&mut unpack, SLOT_GPR, slot);
    set(&mut unpack, FIRST_GPR, tile_base_units(input(0, 0)));
    set(&mut unpack, FIRST_STRIDE_GPR, tile_base_units(first_stride));
    if per > 1 {
        // The middle steps before it reads: a slot back.
        set(&mut unpack, MID_GPR, tile_base_units(input(0, 1)) - slot);
        set(&mut unpack, GAP_GPR, tile_base_units(gap));
    }
    let output = unpack.ins.len();
    let read = |p: &mut Code, gpr: Gpr, step: Option<Gpr>| {
        p.ins.extend(sync::take(s.consumed, Before::UNPACKER));
        p.ins
            .extend(unpack_datums_to_dst_gpr(gpr, step, TILE_DATUMS, A_ROW));
        p.ins.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    };
    read(&mut unpack, FIRST_GPR, None);
    for count in middle_counts(per) {
        let middle = unpack.ins.len();
        read(&mut unpack, MID_GPR, Some(SLOT_GPR));
        (unpack.loops).push(Loop::since(middle, &unpack.ins, count));
    }
    if per > 1 {
        read(&mut unpack, MID_GPR, Some(SLOT_GPR));
    }
    // On to the next output: written, so stepped after.
    (unpack.ins).push(add_gprs(FIRST_GPR, FIRST_STRIDE_GPR, FIRST_GPR));
    if per > 1 {
        unpack.ins.push(add_gprs(MID_GPR, GAP_GPR, MID_GPR));
    }
    if let Some(outputs) = repeats {
        (unpack.loops).insert(0, Loop::since(output, &unpack.ins, outputs));
    }
    (unpack.ins).push(backend::wait_for_unpacker0(Before::EVERYTHING));
    unpack
}

/// The math role of an output made from `inputs`' programs and `finish`, `repeats` times over.
fn math_outputs(
    s: ReduceSemaphores,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
    repeats: Option<usize>,
) -> Code {
    let mut math = Code::plain(vec![state_id()]);
    let output = math.ins.len();
    math_inputs(&mut math, s, inputs);
    math.ins.extend_from_slice(finish);
    math.ins.extend(sync::post_after(Unit::Sfpu, s.computed));
    if let Some(outputs) = repeats {
        (math.loops).insert(0, Loop::since(output, &math.ins, outputs));
    }
    math
}

/// Adds an output's inputs, each one's program run as its tile lands: a first, middle ones which are
/// one program, stored once, and a last.
fn math_inputs(math: &mut Code, s: ReduceSemaphores, inputs: &[Vec<Instruction>]) {
    let compute = |m: &mut Vec<Instruction>, n: usize| {
        m.extend(sync::take(s.unpacked, Before::SFPU));
        if n == 0 {
            m.extend(sync::take(s.packed, Before::SFPU));
        }
        m.extend_from_slice(&inputs[n]);
        m.extend(sync::post_after(Unit::Sfpu, s.consumed));
    };
    compute(&mut math.ins, 0);
    for count in middle_counts(inputs.len()) {
        let middle = math.ins.len();
        compute(&mut math.ins, 1);
        math.loops.push(Loop::since(middle, &math.ins, count));
    }
    if inputs.len() > 1 {
        compute(&mut math.ins, inputs.len() - 1);
    }
}

/// The pack role: each output to its slot from `at` on, a slot apart, `repeats` times over.
fn pack_outputs(s: ReduceSemaphores, at: u32, repeats: Option<usize>) -> Code {
    let slot = tile_base_units(TILE_SLOT);
    let mut pack = vec![state_id()];
    pack.extend(set_gpr(PACK_SLOT_GPR, slot));
    pack.extend(set_gpr(OUT_GPR, pack_dest_units(at + SLOT_DATA) - slot));
    let output = pack.len();
    pack.extend(sync::take(s.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr(
        OUT_GPR,
        Some(PACK_SLOT_GPR),
        OUT_ROW,
    ));
    pack.extend(sync::post_after(Unit::Packer, s.packed));
    let loops = Vec::from_iter(repeats.map(|outputs| Loop::since(output, &pack, outputs)));
    pack.push(backend::wait_for_packer(Before::EVERYTHING));
    Code { ins: pack, loops }
}

#[cfg(test)]
mod tests;
