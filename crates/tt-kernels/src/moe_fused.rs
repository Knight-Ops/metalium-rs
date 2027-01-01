//! Fused L1-resident grouped MoE expert-page stage (Slice 1 of the prefill co-design plan).
//!
//! For each 32-row expert page `p` on its owning unit `u`:
//! 1. **Phase 0 (gather `A`):** Read `pid[p]`, `wp[p]`, `page_rows[p]`, and gather page `p`'s 32
//!    token rows from `dense_x` via `SelectRowsWord::dense` + `op::TILIZE` directly into `a_page`
//!    (eliminating the standalone `x.select(0, pages.rows)` op and its GDDR round-trip).
//! 2. **Phase 1 (`gate`):** Multiply `a_page @ gate[e]` (`GATHER_INDEXED`, `GatherFlags::A_RESIDENT`)
//!    directly into `g_page` in L1 (zero GDDR writes).
//! 3. **Phase 2 (`up`):** Multiply `a_page @ up[e]` (`GATHER_INDEXED`, `GatherFlags::A_RESIDENT`)
//!    directly into `u_page` in L1 (zero GDDR writes; `a_page` is still resident in L1).
//! 4. **Phase 3 (`swiglu * wp`):** Compute `h_page[j] = (silu(g_page[j]) * u_page[j]) * wp_col0`
//!    in L1 (zero GDDR reads or writes), packing `h_page` as F32 (bit-exact oracle) or BF16
//!    (performance contract, rounded via [`crate::bf16::quantize_code`]).
//! 5. **Phase 4 (`down`):** Multiply `h_page @ down[e]` (`GATHER_INDEXED`, `GatherFlags::A_RESIDENT`)
//!    and write dense output rows via [`tensor::dense_row_writes`] into the `DenseRows` table
//!    consumed unchanged by [`Session::combine_dense`](crate::session::Session::combine_dense).
//!
//! Pages of one expert lie on neighbouring units, and all but the first of up to eight copy its weights from the
//! unit before ([`share`]).
//!
//! Zero `tt-isa` or `tt-firmware` changes: every phase runs on existing checked mover records
//! and role kernels. Where a shape does not fit `crate::l1::arena()`, returns
//! `Err(TensorError::Shape(_))` so callers fall back cleanly to the unfused path.

mod share;

use std::sync::Arc;
use tt_isa::backend::Gpr;
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};

use tt_isa::dm::{fill, record, words, TILE_SLOT};
use tt_isa::format::TileFormat;

use crate::between_units::At;
use crate::code::Programs;
use crate::datapath::tile_base_units;
use crate::job::{gather_of_block, push_block, read_tile, slot, unread_row, Entry, ListNames};
use crate::l1::{Placed, Requirements};
use crate::matmul::{
    self, Arithmetic, BlockKernel, MatmulSemaphores, Out, PackLayout, ResidentBlock,
};
use crate::memo::KeptPrograms;
use crate::probe::Probe;
use crate::sfpu::kernel::{SfpuSemaphores, A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
use crate::sfpu::{self, Format, LReg, Program};
use crate::sfpu_roles::{Role, SfpuRoles};
use crate::tensor::{
    self, DramAlloc, DramTensor, Elem, Job, Result, Routed, RowsWrite, Step, TensorError, Work,
};
use share::PageShare;

#[cfg(any(test, feature = "test-probes"))]
pub use share::probe_page_copies;
pub use share::CopyFault;
pub(crate) use share::SHARED;

/// The most tiles `SelectRowsWord::dense` + `op::TILIZE` stages at once in Phase 0 (8 tiles = 32 KiB).
const TILIZE_WIDTH: usize = 8;

/// GPRs for Phase 3's fused `swiglu * wp_col0` kernel (disjoint from `datapath::SCRATCH_GPR`
/// and matmul's 24..28).
const A_GPR: Gpr = Gpr::R32;
const B_GPR: Gpr = Gpr::R33;
const C_GPR: Gpr = Gpr::R34;
const UNPACK_STRIDE_GPR: Gpr = Gpr::R35;
const OUT_GPR: Gpr = Gpr::R36;
const PACK_STRIDE_GPR: Gpr = Gpr::R37;

/// What a gate leaves out of Phase 3, which must show in its **results** (`probe_moe_fused`).
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MoeFault {
    /// The product with the page's weights.
    SkipWeights,
    /// The product with `up`'s page: `silu(g) * wp`.
    DropUp,
}

/// `probe_moe_fused`'s setting.
static FAULT: Probe<MoeFault> = Probe::unset();

/// Phase 3 with `fault` in it, or as it is (`None`, the default): a gate's negative controls.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_moe_fused(fault: Option<MoeFault>) {
    FAULT.set(fault);
}

fn fault() -> Option<MoeFault> {
    FAULT.get()
}

/// The math SFPU program for `out = (silu(a) * b) * c`, where `c` has already been
/// column-broadcast into `C_ROW`. Matches `SILU_MUL` followed by `MUL` bit for bit:
/// - `SILU_MUL`: `sigmoid(a)` -> `L7`, `t = a * L7`, `m = t * b`, stored in `OUT_ROW`
/// - `MUL`: `m * c`, stored in `OUT_ROW`.
///
/// Leaves `C_ROW` untouched.
fn swiglu_mul_col_math(out: Out, fault: Option<MoeFault>) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        sfpu::ops::sigmoid_program(p, SPILL_ROW + o);
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.mul(LReg::L0, LReg::L7, LReg::L2);
        if fault != Some(MoeFault::DropUp) {
            p.load(LReg::L1, Format::Fp32, B_ROW + o);
            p.mul(LReg::L2, LReg::L1, LReg::L2);
        }
        if fault != Some(MoeFault::SkipWeights) {
            p.load(LReg::L1, Format::Fp32, C_ROW + o);
            p.mul(LReg::L2, LReg::L1, LReg::L2);
        }
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    let code = p.finish_code();
    if out.quantized() {
        code.then(crate::bf16::quantize_code(OUT_ROW, sfpu::Scope::TILE))
    } else {
        code
    }
}

/// What decides the programs of Phase 3 (`swiglu_mul_col`): `ft` tiles of `g` and `u` (F32 slots), one
/// tile of `wp` whose column 0 weights every column, and `h` in slots of `h_slot` packed as `out`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SwigluMulCol {
    ft: usize,
    g: u32,
    u: u32,
    wp: u32,
    h: u32,
    h_slot: u32,
    out: Out,
    sems: SfpuSemaphores,
    fault: Option<MoeFault>,
}

impl SwigluMulCol {
    /// The three roles, wholly in L1.
    fn roles(&self) -> Result<crate::code::LoopedRoles> {
        let (f32_stride, h_stride) = (tile_base_units(TILE_SLOT), tile_base_units(self.h_slot));
        // The tiles after the first, which brings `wp`'s with it.
        let rest = Some(self.ft - 1);
        let mut roles = SfpuRoles::new(self.g, self.sems);

        roles.unpack.set(UNPACK_STRIDE_GPR, f32_stride);
        roles.unpack.read_from(A_GPR, self.g, f32_stride);
        roles.unpack.read_from(B_GPR, self.u, f32_stride);
        roles.unpack.read_at(C_GPR, self.wp);
        let next = |unpack: &mut Role| {
            unpack.unpack(A_GPR, Some(UNPACK_STRIDE_GPR), A_ROW);
            unpack.unpack(B_GPR, Some(UNPACK_STRIDE_GPR), B_ROW);
        };
        roles.unpacks(None, |unpack| {
            unpack.unpack(C_GPR, None, C_ROW);
            next(unpack);
        });
        roles.unpacks(rest, next);

        let mut bcast = Program::with_policy(sfpu::LoopPolicy::Unrolled);
        bcast.broadcast_col0(C_ROW);
        let body = swiglu_mul_col_math(self.out, self.fault);
        roles.computes(None, |math| {
            math.code(&bcast.finish_code());
            math.code(&body);
        });
        roles.computes(rest, |math| math.code(&body));

        let format = match self.out {
            Out::Bf16 | Out::Bf16Unrounded => tt_isa::tile::L1Format::Bf16,
            Out::Bfp8 => tt_isa::tile::L1Format::Bfp8,
            Out::Fp32 | Out::Bf16AsFp32 => tt_isa::tile::L1Format::Fp32,
        };
        roles.pack.set(PACK_STRIDE_GPR, h_stride);
        roles.pack.write_from(OUT_GPR, self.h, h_stride);
        roles.packs(Some(self.ft), |pack| {
            pack.pack(OUT_GPR, Some(PACK_STRIDE_GPR), OUT_ROW, format);
        });
        roles
            .finish("moe_fused swiglu*wp")
            .map_err(TensorError::Shape)
    }

    fn programs(self) -> Result<Programs> {
        static KEPT: KeptPrograms<SwigluMulCol, Programs> =
            KeptPrograms::new("expert gate programs");
        KEPT.get_or_try_build(self, (), |keep, k, ()| Ok(keep.programs(k.roles()?)))
    }
}

/// Candidate block widths for gate/up in `1..=max_nb`, preferring divisors of `ft` (so `ft`
/// splits evenly without uneven remainder kernels) and then remaining widths descending.
fn nb_gu_candidates(ft: usize, max_nb: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(max_nb);
    for c in (1..=max_nb).rev() {
        if ft % c == 0 {
            out.push(c);
        }
    }
    for c in (1..=max_nb).rev() {
        if ft % c != 0 {
            out.push(c);
        }
    }
    out
}

/// The sizes a page's plan of L1 depends on.
struct Sizes {
    /// Tiles across the hidden width, and across one expert's.
    ht: usize,
    ft: usize,
    /// The bytes of a slot of `h`, of gate and up, and of down.
    h_slot: u32,
    b_slot_gu: u32,
    b_slot_down: u32,
    write: RowsWrite,
}

/// Where a page's tiles lie in L1, and how wide its products' blocks are.
struct Layout {
    /// Columns of tiles of a gate's or an up's block, and of a down's.
    nb_gu: usize,
    nb_down: usize,
    pid: u32,
    wp: u32,
    row_idx: u32,
    /// The rows gathered of `x`, not yet tiles.
    rows: u32,
    a: u32,
    g: u32,
    u: u32,
    h: u32,
    b_gu: u32,
    b_down: u32,
    out_down: u32,
    products: MatmulSemaphores,
    swiglu: SfpuSemaphores,
}

/// A page's layout, and what it was planned from.
type Planned = (Layout, Requirements, crate::l1::Plan);

/// The slots [`Elem`] tiles of `h` take.
fn h_slot(elem: Elem) -> u32 {
    match elem {
        Elem::BF16 => TileFormat::BF16.l1_slot(),
        _ => SLOT_BYTES,
    }
}

impl Sizes {
    /// The columns of tiles gathered and tilized at once.
    fn tilized(&self) -> usize {
        1 << TILIZE_WIDTH.min(self.ht).ilog2()
    }

    /// The widest block of gate and up that leaves room for phases 0 to 3's pages and that `admitted` takes.
    /// (`h` lives in phases 3 and 4, apart from the ring of gate and up in 1 and 2.)
    fn gate_width(&self, admitted: impl Fn(usize) -> bool) -> Option<usize> {
        let (ht, ft) = (self.ht, self.ft);
        let fixed = 2 * TILE_SLOT + (ht + 2 * ft) as u64 * TILE_SLOT + 512;
        let room = |cols: usize| {
            fixed + cols as u64 * ht as u64 * u64::from(self.b_slot_gu) <= crate::l1::arena().len()
        };
        nb_gu_candidates(ft, ft.min(8))
            .into_iter()
            .find(|&cols| room(cols) && admitted(cols))
    }

    /// The page's plan with the widest blocks of down that fit, that `admitted` takes and whose rows the
    /// packer can lay side by side. Powers of two, so that `Untilize` blocks stay aligned within 32
    /// columns of tiles.
    fn plan(&self, nb_gu: usize, admitted: impl Fn(usize) -> bool) -> Option<Planned> {
        let fixed = TILE_SLOT + self.ft as u64 * u64::from(self.h_slot) + 512;
        let per_col = self.ft as u64 * u64::from(self.b_slot_down) + TILE_SLOT;
        let most = match self.write {
            RowsWrite::FaceRows => self.ht.min(tensor::FACE_ROWS_RUN),
            RowsWrite::Untilize => self.ht.min(32),
        };
        (0..=most.ilog2())
            .rev()
            .map(|log| 1usize << log)
            .filter(|&cols| fixed + cols as u64 * per_col <= crate::l1::arena().len())
            .filter(|&cols| admitted(cols))
            .find_map(|cols| self.plan_of(nb_gu, cols))
    }

    fn plan_of(&self, nb_gu: usize, nb_down: usize) -> Option<Planned> {
        let (ht, ft) = (self.ht as u64, self.ft as u64);
        let tilize_bytes = self.tilized() as u64 * 32 * 128 + 64;
        let ring_gu = nb_gu as u64 * ht * u64::from(self.b_slot_gu);
        let ring_down = nb_down as u64 * ft * u64::from(self.b_slot_down);
        let mut req = Requirements::new(5);
        let pid = req.scratch("moe_fused pid", TILE_SLOT, 64, 0..5);
        let wp = req.scratch("moe_fused wp", TILE_SLOT, 64, 0..4);
        let row_idx = req.scratch("moe_fused row_idx", TILE_SLOT, 64, 0..1);
        let tilize = req.scratch("moe_fused tilize", tilize_bytes, 64, 0..1);
        let a = req.scratch("moe_fused a_page", ht * TILE_SLOT, 64, 0..3);
        let g = req.scratch("moe_fused g_page", ft * TILE_SLOT, 64, 1..4);
        let u = req.scratch("moe_fused u_page", ft * TILE_SLOT, 64, 2..4);
        let h = req.scratch("moe_fused h_page", ft * u64::from(self.h_slot), 64, 3..5);
        let b_gu = req.scratch("moe_fused b_ring_gu", ring_gu, 64, 1..3);
        // Before down's ring, so that its output sits low in the arena: the packer's stride limit is on
        // the address.
        let out_down = req.scratch("moe_fused out_down", nb_down as u64 * TILE_SLOT, 64, 4..5);
        let b_down = req.scratch("moe_fused b_ring_down", ring_down, 64, 4..5);
        let products = MatmulSemaphores::declare(&mut req, 1..5);
        let unpacked = req.semaphore("moe_fused sf unpacked", 0, 3..4);
        let computed = req.semaphore("moe_fused sf computed", 0, 3..4);
        let free = req.semaphore("moe_fused sf free", 1, 3..4);
        let plan = req.plan(crate::l1::arena()).ok()?;
        let out_down = plan.addr(out_down);
        if self.write == RowsWrite::Untilize
            && !matmul::untilized_fits(out_down + SLOT_DATA, nb_down)
        {
            return None;
        }
        let layout = Layout {
            nb_gu,
            nb_down,
            pid: plan.addr(pid),
            wp: plan.addr(wp),
            row_idx: plan.addr(row_idx),
            rows: plan.addr(tilize) + SLOT_DATA,
            a: plan.addr(a),
            g: plan.addr(g),
            u: plan.addr(u),
            h: plan.addr(h),
            b_gu: plan.addr(b_gu),
            b_down: plan.addr(b_down),
            out_down,
            products: MatmulSemaphores::planned(&plan, products),
            swiglu: SfpuSemaphores {
                unpacked: plan.semaphore(unpacked),
                computed: plan.semaphore(computed),
                free: plan.semaphore(free),
            },
        };
        Some((layout, req, plan))
    }
}

/// Whether a fused grouped MoE stage for the given geometry and formats fits in the current L1
/// arena. The program cache may still refuse its kernels ([`moe_grouped_fused`]).
pub fn fits(
    h_cols: usize,
    ff: usize,
    b_fmt_gu: TileFormat,
    b_fmt_down: TileFormat,
    h_elem: Elem,
    dense_out_how: RowsWrite,
) -> bool {
    let sizes = Sizes {
        ht: h_cols.div_ceil(32),
        ft: ff / 32,
        h_slot: h_slot(h_elem),
        b_slot_gu: b_fmt_gu.l1_slot(),
        b_slot_down: b_fmt_down.l1_slot(),
        write: dense_out_how,
    };
    if sizes.ht == 0 || sizes.ft == 0 || ff % 32 != 0 {
        return false;
    }
    let planned = |nb_gu| sizes.plan(nb_gu, |_| true);
    sizes.gate_width(|_| true).and_then(planned).is_some()
}

/// Pages of 32 tokens, and the expert each goes through ([`crate::session::Session::moe_grouped_fused`]).
#[derive(Clone, Copy, Debug)]
pub struct Experts<'a> {
    /// `[1, 32 pages]` I32: the row of `x` in each row of the pages, and `[32 pages, 1]`, its weight.
    pub page_rows: &'a DramTensor,
    pub wp: &'a DramTensor,
    /// A page a row: its expert (I32).
    pub pid: &'a DramTensor,
    /// The experts' weights side by side (`gate`, `up`) or one under another (`down`), each `block`
    /// tiles of them.
    pub gate: &'a DramTensor,
    pub up: &'a DramTensor,
    pub down: &'a DramTensor,
    pub block: usize,
    /// `pid`s from this one on name no expert: their pages hold no tokens, and read no weights
    /// (`record::GATHER_INDEXED`).
    pub skip: Option<usize>,
}

/// What [`moe_grouped_fused`] is asked for: pages of 32 rows of `x`, each through one expert.
#[derive(Clone, Copy)]
pub(crate) struct GroupedMoe<'a> {
    /// The `DenseRows::slots()` of `x` (`[x_rows, hidden]` F32).
    pub(crate) dense_x: &'a DramTensor,
    pub(crate) x_rows: usize,
    pub(crate) of: Experts<'a>,
    /// How `gate` and `up` are multiplied, and how `down` is.
    pub(crate) how_gu: Arithmetic,
    pub(crate) how_down: Arithmetic,
    /// What `silu(g) * u * wp` is packed as.
    pub(crate) h_out: Out,
    pub(crate) write: RowsWrite,
    /// Which pages take their weights from the page before ([`crate::route::jobs::shared_pages`]), and the tiles
    /// of the units, as many as run the op.
    pub(crate) shared: Option<(&'a DramTensor, &'a [At])>,
}

impl GroupedMoe<'_> {
    fn h_elem(&self) -> Elem {
        match self.h_out {
            Out::Bf16 | Out::Bf16Unrounded => Elem::BF16,
            Out::Bfp8 => Elem::BFP8,
            Out::Fp32 | Out::Bf16AsFp32 => Elem::F32,
        }
    }

    fn pages(&self) -> usize {
        self.of.page_rows.cols / 32
    }

    /// The experts there are.
    fn bound(&self) -> usize {
        self.of.gate.grid()[1] / self.of.block.max(1)
    }

    fn sizes(&self) -> Sizes {
        Sizes {
            ht: self.of.gate.grid()[0],
            ft: self.of.block,
            h_slot: h_slot(self.h_elem()),
            b_slot_gu: self.how_gu.route.b_slot(),
            b_slot_down: self.how_down.route.b_slot(),
            write: self.write,
        }
    }

    fn check(&self) -> Result<()> {
        self.check_elements()?;
        self.check_shapes()
    }

    fn check_elements(&self) -> Result<()> {
        let (route_gu, route_down) = (self.how_gu.route, self.how_down.route);
        let edge = |p: Option<TileFormat>| p.map_or(Elem::F32, Elem::Packed);
        self.of
            .gate
            .expect("moe_fused gate", edge(route_gu.packed_b()))?;
        self.of
            .up
            .expect("moe_fused up", edge(route_gu.packed_b()))?;
        self.of
            .down
            .expect("moe_fused down", edge(route_down.packed_b()))?;
        self.dense_x.expect("moe_fused dense_x", Elem::F32)?;
        self.of.page_rows.expect("moe_fused page_rows", Elem::I32)?;
        self.of.wp.expect("moe_fused wp", Elem::F32)?;
        self.of.pid.expect("moe_fused pid", Elem::I32)?;
        if route_gu.packed_a().is_some() {
            return Err(TensorError::Shape(
                "moe_fused expects F32 dense_x input (a_page is F32)".into(),
            ));
        }
        let of_h = (self.h_elem() == Elem::BF16).then_some(TileFormat::BF16);
        if route_down.packed_a() != of_h {
            return Err(TensorError::Shape(
                "moe_fused down route does not match h_page element type".into(),
            ));
        }
        Ok(())
    }

    fn check_shapes(&self) -> Result<()> {
        let &GroupedMoe {
            dense_x,
            x_rows,
            of:
                Experts {
                    page_rows,
                    wp,
                    pid,
                    gate,
                    up,
                    down,
                    block,
                    ..
                },
            ..
        } = self;
        let [gr, gc] = gate.grid();
        let [dr, dc] = down.grid();
        let (ht, bound, pages) = (gr, self.bound(), self.pages());
        if block == 0
            || ht == 0
            || bound == 0
            || pages == 0
            || page_rows.rows != 1
            || page_rows.cols != pages * 32
            || wp.rows != pages * 32
            || wp.cols != 1
            || pid.rows < pages
            || x_rows == 0
            || x_rows > i32::MAX as usize
            || dense_x.grid() != [x_rows, ht.div_ceil(32)]
            || up.grid() != [gr, gc]
            || gc % block != 0
            || dr % block != 0
            || dc != ht
            || dr / block != bound
        {
            return Err(TensorError::Shape(format!(
                "moe_fused shape mismatch: x_rows={x_rows}, pages={pages}, block={block}, \
                 gate={:?}, up={:?}, down={:?}, dense_x={:?}, page_rows={:?}, wp={:?}, pid={:?}",
                gate.grid(),
                up.grid(),
                down.grid(),
                dense_x.grid(),
                page_rows.grid(),
                wp.grid(),
                pid.grid()
            )));
        }
        if let Some(s) = self.of.skip.filter(|&s| s == 0 || s > bound) {
            return Err(TensorError::Shape(format!(
                "moe_fused skip {s} outside 1..={bound}"
            )));
        }
        let first @ (g, u, d) = (
            gate.tensor_ref().first,
            up.tensor_ref().first,
            down.tensor_ref().first,
        );
        if first != (0, 0, 0) {
            return Err(TensorError::Shape(format!(
                "moe_fused expects zero-offset expert weights, got first=({g}, {u}, {d})"
            )));
        }
        Ok(())
    }

    /// The widest blocks of the page's products that fit L1 and the program cache, and its plan.
    fn layout(&self) -> Result<Layout> {
        let sizes = self.sizes();
        let (h, ff) = (sizes.ht * 32, sizes.ft * 32);
        let arena_len = crate::l1::arena().len();
        let taken = |phase| move |cols| self.product_block(phase, cols).admitted();
        let nb_gu = sizes
            .gate_width(|cols| taken(Phase::Gate)(cols) && taken(Phase::Up)(cols))
            .ok_or_else(|| {
                TensorError::Shape(format!(
                    "moe_fused: H={h} ff={ff} does not fit gate/up ring and program cache in \
                     {arena_len}-byte arena"
                ))
            })?;
        let planned = sizes.plan(nb_gu, taken(Phase::Down));
        let (layout, req, plan) = planned.ok_or_else(|| {
            TensorError::Shape(format!(
                "moe_fused: H={h} ff={ff} does not fit down ring, program cache, or untilize \
                 stride in {arena_len}-byte arena"
            ))
        })?;
        // `SelectRowsWord::dense` and `op::TILIZE` take only the regions a list may name.
        let listed = |at: u32, len| tt_isa::l1::LISTED.contains(at.into(), len);
        if !listed(layout.row_idx, TILE_SLOT)
            || !listed(layout.rows, sizes.tilized() as u64 * 32 * 128)
            || !listed(layout.a, sizes.ht as u64 * TILE_SLOT)
        {
            return Err(TensorError::Shape(
                "moe_fused: tilize buffers outside LISTED L1 region".into(),
            ));
        }
        let _ = Placed::new(Arc::new(req), plan, 0);
        Ok(layout)
    }

    /// A block of `cols` columns of one of the page's products, at no plan's slots yet.
    fn product_block(&self, phase: Phase, cols: usize) -> ResidentBlock {
        let base = crate::l1::address(crate::l1::arena().base);
        let Sizes { ht, ft, .. } = self.sizes();
        let (weights, how, kt) = match phase {
            Phase::Gate => (self.of.gate, self.how_gu, ht),
            Phase::Up => (self.of.up, self.how_gu, ht),
            Phase::Down => (self.of.down, self.how_down, ft),
        };
        ResidentBlock {
            kt,
            cols,
            a_at: base,
            b_at: base,
            out_at: base,
            route: how.route,
            fidelity: how.fidelity,
            b_by_column: weights.placement.layout() == tensor::Layout::ByColumn,
            pack: match (phase, self.write) {
                (Phase::Down, RowsWrite::Untilize) => PackLayout::Rows,
                _ => PackLayout::Tiles,
            },
            sems: MatmulSemaphores::UNPLANNED,
        }
    }
}

/// The page's products.
#[derive(Clone, Copy)]
enum Phase {
    Gate,
    Up,
    Down,
}

/// One of a page's products, as every page runs it.
struct Product<'a> {
    weights: &'a DramTensor,
    /// The reference of the resident operand, never read.
    a: [Entry; 2],
    /// Which blocks of `weights` a page's expert picks.
    routed: Routed,
    names: ListNames,
    /// Its blocks: the first column of each, and its kernel.
    blocks: Vec<(usize, ResidentBlock, BlockKernel)>,
}

impl<'a> Product<'a> {
    /// `asked`'s product of `phase` at `at`, `n` columns of tiles in blocks of `width`.
    fn new(asked: &GroupedMoe<'a>, at: &Layout, phase: Phase) -> Self {
        let Sizes { ht, ft, .. } = asked.sizes();
        let (weights, n, width, reads) = match phase {
            Phase::Gate => (asked.of.gate, ft, at.nb_gu, "moe_fused gate"),
            Phase::Up => (asked.of.up, ft, at.nb_gu, "moe_fused up"),
            Phase::Down => (asked.of.down, ht, at.nb_down, "moe_fused down"),
        };
        let mut blocks: Vec<(usize, ResidentBlock, BlockKernel)> = Vec::new();
        for j0 in (0..n).step_by(width) {
            let (a_at, b_at, out_at) = match phase {
                Phase::Gate => (at.a, at.b_gu, slot(at.g, j0)),
                Phase::Up => (at.a, at.b_gu, slot(at.u, j0)),
                Phase::Down => (at.h, at.b_down, at.out_down),
            };
            let block = ResidentBlock {
                a_at,
                b_at,
                out_at,
                sems: at.products,
                ..asked.product_block(phase, width.min(n - j0))
            };
            let kernel = match blocks.last() {
                Some((_, before, kernel)) if *before == block => kernel.clone(),
                _ => block.kernel(),
            };
            blocks.push((j0, block, kernel));
        }
        let of_x = |cols| unread_row(asked.dense_x, cols * 32);
        let (a, routed, writes) = match phase {
            Phase::Gate => (of_x(ht), Routed::Columns, "moe_fused gate l1"),
            Phase::Up => (of_x(ht), Routed::Columns, "moe_fused up l1"),
            Phase::Down => (of_x(ft), Routed::Rows, "moe_fused down dense"),
        };
        Product {
            weights,
            a,
            routed,
            names: ListNames { reads, writes },
            blocks,
        }
    }
}

/// Build the fused grouped MoE expert-page stage over the pages asked for.
///
/// Returns a `Work` whose output is the `[pages * 32 * 32, ht.div_ceil(32) * 32]` F32 dense table
/// consumed directly by [`crate::session::Session::combine_dense`].
pub(crate) fn moe_grouped_fused(
    alloc: &mut DramAlloc,
    asked: &GroupedMoe<'_>,
    units: usize,
) -> Result<Work> {
    asked.check()?;
    let layout = asked.layout()?;
    let (Sizes { ht, ft, h_slot, .. }, pages) = (asked.sizes(), asked.pages());
    let swiglu = SwigluMulCol {
        ft,
        g: layout.g,
        u: layout.u,
        wp: layout.wp,
        h: layout.h,
        h_slot,
        out: asked.h_out,
        sems: layout.swiglu,
        fault: fault(),
    };
    let [gate, up, down] =
        [Phase::Gate, Phase::Up, Phase::Down].map(|phase| Product::new(asked, &layout, phase));
    let swiglu = swiglu.programs()?;
    // The dense output table, laid out as `matmul_grouped_dense`'s.
    let c = DramTensor::alloc_elem(alloc, pages * 32 * 32, ht.div_ceil(32) * 32, Elem::F32)?;
    let stages = PageStages {
        asked,
        at: &layout,
        gate,
        up,
        swiglu,
        down,
        out: &c,
    };
    let units = units.max(1).min(pages);
    // A job a page, where units share: units that wait on each other queue their jobs in rounds.
    let rounds = match asked.shared {
        Some(_) => pages.div_ceil(units),
        None => 1,
    };
    let mut jobs: Vec<Job> = vec![Vec::new(); units * rounds];
    for p in 0..pages {
        let round = p / units % rounds;
        stages.push(&mut jobs[round * units + page_unit(p, units)], p)?;
    }
    let &GroupedMoe {
        dense_x,
        of:
            Experts {
                page_rows,
                wp,
                pid,
                gate,
                up,
                down,
                ..
            },
        ..
    } = asked;
    let desc = crate::graph::OpDesc::new(
        "moe_grouped_fused",
        [
            dense_x,
            page_rows,
            wp,
            gate,
            up,
            down,
            asked.shared.map_or(pid, |(s, _)| s),
        ],
        [&c],
    );
    Ok(Work { out: c, jobs, desc })
}

/// What every page runs, one phase after another.
struct PageStages<'a> {
    asked: &'a GroupedMoe<'a>,
    at: &'a Layout,
    gate: Product<'a>,
    up: Product<'a>,
    swiglu: Programs,
    down: Product<'a>,
    out: &'a DramTensor,
}

impl PageStages<'_> {
    /// Page `p`'s phases at the end of `job`.
    fn push(&self, job: &mut Job, p: usize) -> Result<()> {
        let tiles = self.asked.shared.map_or(&[][..], |(_, tiles)| tiles);
        let mut share = PageShare::of(p, self.asked.pages(), self.weight_blocks(), tiles);
        let mut lead = self.gather_page(p);
        if tiles.is_empty() {
            job.push(Step::List {
                what: "moe_fused gather a_page",
                entries: std::mem::take(&mut lead),
            });
        }
        // Linked units' jobs are whole blocks: there the page is gathered with its first weights.
        // `a_page @ gate[e] -> g_page` and `a_page @ up[e] -> u_page`: no GDDR writes.
        for product in [&self.gate, &self.up] {
            for block in &product.blocks {
                self.push_block(
                    job,
                    product,
                    block,
                    &mut share,
                    std::mem::take(&mut lead),
                    Vec::new(),
                );
            }
        }
        // `swiglu(g_page, u_page) * wp -> h_page`: no GDDR reads or writes.
        let sems = self.at.swiglu;
        let init = [(sems.unpacked, 0), (sems.computed, 0), (sems.free, 1)];
        let init = init.map(|(sem, n)| (sem, n, 15)).to_vec();
        let names = ListNames {
            reads: "moe_fused swiglu*wp",
            writes: "moe_fused swiglu*wp l1",
        };
        let kernel = Step::kernel(self.swiglu.clone(), init, None);
        let released = share.released().into_iter().collect();
        push_block(job, names, released, [kernel].into_iter(), Vec::new());
        // `h_page @ down[e] -> the dense table`.
        for block in &self.down.blocks {
            let writes = self.write_down(p, block.0, block.1.cols)?;
            self.push_block(job, &self.down, block, &mut share, Vec::new(), writes);
        }
        // The unit's last page: its credit words back to zero.
        if !tiles.is_empty() && p + tiles.len() >= self.asked.pages() {
            let Some(Step::List { entries, .. }) = job.last_mut() else {
                unreachable!("a block ends with its writes");
            };
            entries.extend(share.restore(tiles[page_unit(p, tiles.len())]));
        }
        Ok(())
    }

    /// The blocks of weights a page's products read.
    fn weight_blocks(&self) -> usize {
        let of = |product: &Product<'_>| product.blocks.len();
        of(&self.gate) + of(&self.up) + of(&self.down)
    }

    /// The tensor that names each page's expert.
    fn named(&self) -> &DramTensor {
        self.asked.shared.map_or(self.asked.of.pid, |(s, _)| s)
    }

    /// Phase 0: `pid`'s, `wp`'s and `page_rows`' tiles for page `p`, and its 32 rows of `x`, tilized into
    /// `a_page`.
    fn gather_page(&self, p: usize) -> Vec<Entry> {
        let (asked, at, ht) = (self.asked, self.at, self.asked.sizes().ht);
        let pid = self.named();
        let pid_ct = pid.grid()[1];
        let mut reads = vec![record::ReadRun {
            first: ((p / 32) * pid_ct) as u32,
            count: 1,
            at: at.pid,
            flags: record::ReadRunFlags::empty(),
            ct: pid_ct as u32,
            rt: 0,
        }
        .encode()];
        reads.extend(pid.tensor_ref().encode());
        reads.push(read_tile(asked.of.wp.tile(p, 0), at.wp, 0));
        reads.push(read_tile(asked.of.page_rows.tile(0, p), at.row_idx, 1));
        let of_x = asked.dense_x.tensor_ref().encode();
        let mut j0 = 0;
        while j0 < ht {
            let cols = asked.sizes().tilized().min(32 - (j0 % 32)).min(ht - j0);
            reads.push(
                record::SelectRows {
                    idx_at: at.row_idx,
                    count: 32,
                    bound: asked.x_rows as u32,
                    j0: (j0 / 32) as u32,
                    cols: cols as u32,
                    stage_at: at.rows,
                    word: record::SelectRowsWord::dense(j0 as u32 % 32),
                }
                .encode(),
            );
            reads.extend(of_x);
            reads.extend((0..cols).map(|k| {
                words::Tilize {
                    op: words::TilizeOp::Tilize,
                    block: at.rows + k as u32 * 128,
                    stride: cols as u32 * 128,
                    slot: slot(at.a, j0 + k) + SLOT_DATA,
                    valid: fill::param(32, 32),
                }
                .encode()
            }));
            j0 += cols;
        }
        reads
    }

    /// One block of a product with the weights of `share`'s page's expert, which the card looks up, after what
    /// `lead` reads.
    fn push_block(
        &self,
        job: &mut Job,
        product: &Product<'_>,
        (first, block, (programs, mop)): &(usize, ResidentBlock, BlockKernel),
        share: &mut PageShare,
        lead: Vec<Entry>,
        writes: Vec<Entry>,
    ) {
        let (p, pages, bound) = (share.page(), self.asked.pages(), self.asked.bound());
        let skip = (self.asked.of.skip).filter(|&s| p + 1 < pages || s == bound);
        // Where `pid`'s tile holds page `p`'s expert.
        let q = p % 32;
        let expert = self.at.pid + ((q / 16 * 512 + q % 16 * 16) * 4) as u32;
        let mut gather = gather_of_block(block, *first, product.a, product.weights).to_vec();
        record::Gather::edit(&mut gather[0], |g| g.op = record::GatherOp::Indexed);
        let by = record::IndexedBy {
            idx_at: expert,
            r: 0,
            block: self.asked.of.block as u32,
            bound: bound as u32,
            mode: match product.routed {
                Routed::Columns => record::GATHER_INDEXED_COLUMNS,
                Routed::Rows => record::GATHER_INDEXED_ROWS,
            },
            skip: skip.map_or(0, |s| s as u32),
        };
        gather.push(by.encode());
        let mut reads: Vec<Entry> = share.released().into_iter().collect();
        reads.extend(lead);
        let ring = (block.kt * block.cols) as u32 * block.route.b_slot();
        let alone = expert + SLOT_DATA + 4;
        reads.extend(share.reads(gather, alone, (block.b_at, ring)));
        let kernel = Step::Kernel {
            programs: programs.clone(),
            init: vec![(block.sems.ready, 0, 15), (block.sems.free, 1, 15)],
            mop: Box::new(*mop),
            half: None,
        };
        push_block(job, product.names, reads, [kernel].into_iter(), writes);
    }

    /// Page `p`'s `cols` columns of tiles from `j0`, written as rows of the dense table.
    fn write_down(&self, p: usize, j0: usize, cols: usize) -> Result<Vec<Entry>> {
        let c_ref = self.out.tensor_ref();
        let [c0, c1] = c_ref.encode();
        let head = record::Scatter {
            out_at: self.at.out_down + SLOT_DATA,
            stride: SLOT_BYTES,
            i0: 0,
            rows: 1,
            j0: j0 as u32,
            cols: cols as u32,
        }
        .encode();
        // `dense_row_writes` turns a job's scatters into row writes.
        let mut job = [vec![Step::List {
            what: "moe_fused down out",
            entries: vec![head, c0, c1],
        }]];
        tensor::dense_row_writes(&mut job, c_ref, p, self.out, self.asked.write)?;
        match job[0].pop() {
            Some(Step::List { entries, .. }) => Ok(entries),
            _ => unreachable!("the one list it was given"),
        }
    }
}

/// The unit that runs page `p` of `units`: the pages in turn from the last unit to the first.
///
/// Every page costs its unit a gather, its kernels and its writes, used or not, so what is left over
/// of a round falls on some units as one page more. With every unit reading, GDDR serves the units
/// by position: a page takes ~1,000 us in the grid's top row, where unit 0 is, and ~740 in the
/// bottom one (`docs/learnings/silicon-operating-notes.md`, "Units reading GDDR together are served
/// unevenly"). So the last units take the pages left over. The used pages come first, so a unit gets
/// at most one more of them than another, however many there are.
fn page_unit(p: usize, units: usize) -> usize {
    units - 1 - p % units
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfpu::interp::Vector;
    use crate::sfpu::ops::kind_sfpu;

    /// [`page_unit`]: every page on a unit there is, no unit more than one page ahead of another at
    /// any number of used pages (a prefix), and a page left over never on an earlier unit than one
    /// without.
    #[test]
    fn the_pages_left_over_go_to_the_last_units() {
        for units in [1usize, 2, 7, 8, 64, 120] {
            let mut dealt = vec![0usize; units];
            for p in 0..3 * units + 2 {
                dealt[page_unit(p, units)] += 1;
                assert!(dealt.is_sorted(), "{p} on {units}: {dealt:?}");
                assert!(
                    dealt[units - 1] - dealt[0] <= 1,
                    "{p} on {units}: {dealt:?}"
                );
            }
        }
    }

    /// `swiglu_mul_col_math` equals `SILU_MUL` followed by `MUL` with column 0 broadcast, bit for
    /// bit, across normals, signed zeros, infinities, NaNs and subnormals.
    #[test]
    fn swiglu_mul_col_math_matches_unfused_bits() {
        let mut g = [0f32; 1024];
        let mut u = [0f32; 1024];
        let mut wp = [0f32; 1024];
        let special = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -2.5,
            10.0,
            -10.0,
            1e-38,
            -1e-40,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            3.25,
            -0.125,
            42.0,
        ];
        for i in 0..1024 {
            g[i] = special[i % special.len()];
            u[i] = special[(i * 7 + 3) % special.len()];
            if i % 32 == 0 {
                wp[i] = special[(i / 32 + 1) % special.len()];
            }
        }
        // Broadcast column 0 into wp_full (what `broadcast_col0` does).
        let mut wp_full = [0f32; 1024];
        for r in 0..32 {
            for c in 0..32 {
                wp_full[r * 32 + c] = wp[r * 32];
            }
        }
        let to_tile = |vals: &[f32; 1024]| -> Vec<u32> {
            let mut t = vec![0u32; 1024];
            for r in 0..32 {
                for c in 0..32 {
                    let face = (r / 16) * 2 + (c / 16);
                    t[face * 256 + (r % 16) * 16 + (c % 16)] = vals[r * 32 + c].to_bits();
                }
            }
            t
        };
        let (gt, ut, wpt) = (to_tile(&g), to_tile(&u), to_tile(&wp_full));

        // Oracle: `SILU_MUL` then `MUL`.
        let (_, silu_mul) =
            sfpu::ops::code_for(kind_sfpu::SILU_MUL, [0.0, 0.0], sfpu::ops::Broadcast::None)
                .unwrap();
        let (_, mul) =
            sfpu::ops::code_for(crate::kind::MUL, [0.0, 0.0], sfpu::ops::Broadcast::None).unwrap();
        let mut v_ref = Vector::new();
        v_ref.put_tile(A_ROW as usize, &gt);
        v_ref.put_tile(B_ROW as usize, &ut);
        v_ref.run(&silu_mul.expand()).unwrap();
        let silu_out = v_ref.tile(OUT_ROW as usize);
        v_ref.put_tile(A_ROW as usize, &silu_out);
        v_ref.put_tile(B_ROW as usize, &wpt);
        v_ref.run(&mul.expand()).unwrap();
        let want = v_ref.tile(OUT_ROW as usize);

        // Fused program with `broadcast_col0` on `C_ROW`.
        let mut v_got = Vector::new();
        v_got.put_tile(A_ROW as usize, &gt);
        v_got.put_tile(B_ROW as usize, &ut);
        v_got.put_tile(C_ROW as usize, &to_tile(&wp));
        let mut bp = Program::with_policy(sfpu::LoopPolicy::Unrolled);
        bp.broadcast_col0(C_ROW);
        let bp_ins = bp.finish_code().expand();
        v_got.run(&bp_ins).unwrap();
        let fused = swiglu_mul_col_math(Out::Fp32, None);
        v_got.run(&fused.expand()).unwrap();
        let got = v_got.tile(OUT_ROW as usize);
        assert_eq!(
            got, want,
            "swiglu_mul_col must match SILU_MUL + MUL bit for bit"
        );

        // Negative control: `skip_wp` must differ.
        let mut v_bad = Vector::new();
        v_bad.put_tile(A_ROW as usize, &gt);
        v_bad.put_tile(B_ROW as usize, &ut);
        v_bad.put_tile(C_ROW as usize, &to_tile(&wp));
        v_bad.run(&bp_ins).unwrap();
        v_bad
            .run(&swiglu_mul_col_math(Out::Fp32, Some(MoeFault::SkipWeights)).expand())
            .unwrap();
        assert_ne!(v_bad.tile(OUT_ROW as usize), want);
    }
}
