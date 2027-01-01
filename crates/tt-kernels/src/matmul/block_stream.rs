//! A 2-D block streamed over `K` in chunks: its L1, its kernels with every output written out and
//! looped, and the choice among them, cached.

use super::form::{Arithmetic, KernelForm};
use super::items::{finish_output, matmul_items_continuing, out_format, Continuation};
use super::layout::{Layout, Slots};
use super::pair_order::{pair_code, PairCode};
use super::prelude::math_prelude;
use super::probes::{skip_reload, with_throttle_override};
use super::reload::ReloadSemaphores;
use super::retarget::{gpr_step, write_bases, A_BASE_GPR, A_STRIDE_GPR, B_BASE_GPR, B_STRIDE_GPR};
use super::src_route::SrcFormats;
use super::subblocked::{
    block_stream_kernel_subblocked, dst_mutation, DstMutation, SUBBLOCKED_BUILT,
};
use super::{MatmulSemaphores, Out, OutputTile, TILE_DST_ROWS};
use crate::code::{Code, Loop, Programs};
use crate::datapath::{config_program, src_thread_config, tile_base_units as units};
use crate::emit;
use crate::job::slot;
use crate::loops::Item;
use crate::memo::KeptPrograms;
use tt_isa::backend::{Before, ConfigWord, ConfigWords, Gpr};
use tt_isa::cfg::generated::thcon;
use tt_isa::constant;
use tt_isa::dm::TILE_SLOT;
use tt_isa::format::TileFormat;
use tt_isa::isa::Instruction;
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};
use tt_isa::sync::{self, Unit};

/// The L1 of a 2-D blocked product streamed over `K` ([`block_stream_layout`],
/// `docs/guide/matmul.md`): a job's `mb x nb` output tiles, its `K` in chunks of at
/// most `kq` tiles. Chunk `c` gathers `A`'s `mb x kq` tiles and `B`'s `kq x nb` into input half
/// `c % 2`, reloads each output's partial from output set `1 - c % 2` (none for the first chunk)
/// and packs it into set `c % 2`: [`StreamLayout`](super::StreamLayout)'s halves, for a block. The sets alternate as
/// the inputs do because a unit's chunks are double-buffered and a chunk's gather is only ordered
/// after the scatter two chunks back, so a partial packed in place could land on slots the last
/// job's final scatter still reads.
#[derive(Clone, Debug)]
pub(crate) struct BlockStreamLayout {
    /// `[mb, kq, nb]`: the block's output tiles and the longest chunk.
    pub tiles: [usize; 3],
    pub a_at: [u32; 2],
    pub b_at: [u32; 2],
    /// `A`'s and `B`'s tiles apart ([`SrcRoute::slots`](super::SrcRoute::slots)).
    pub slots: Slots,
    /// Each set's first output slot (its first byte: the packer writes past the header).
    pub out: [u32; 2],
    pub sems: MatmulSemaphores,
    pub reload: ReloadSemaphores,
    pub init: Vec<crate::runtime::SemaphoreInit>,
    /// `B`'s order in its half: by column (tile `(kk, j)` of a chunk of `count` `K` tiles at slot
    /// `j count + kk`), as the gather takes a `B` laid by column a column a request
    /// (`record::RefMarks::L1_BY_COLUMN`, `record::BSpan`); else by row (`kk cols + j`, a tile a read).
    pub b_by_column: bool,
    /// `A`'s one tile row read from a stack of this many rows a tile (`tensor::stack_rows`), its
    /// tiles a [`tt_isa::dm::TILE_SLOT`] apart from the start of its half, and how many of `K` the
    /// first of them holds before the chunk's own.
    pub a_stacked: Option<[usize; 2]>,
}

impl BlockStreamLayout {
    /// Where `A` tile `q` of a half is, row-major over the chunk, from the half's start. A
    /// stacked one's rows are `rows` of a face's, so the unpacker, which reads two faces from here
    /// on, takes them as the tile's first and the next tiles' as its later ones: rows past those the
    /// product has.
    pub fn a_offset(&self, q: usize) -> u32 {
        let Some([rows, before]) = self.a_stacked else {
            return q as u32 * self.slots.a;
        };
        let q = before + q;
        let (tile, row) = ((q * rows / 32) as u32, (q * rows % 32) as u32);
        let line = crate::tensor::packed_row_bytes(TileFormat::BF16);
        tile * SLOT_BYTES + (row / 16) * 32 * line + (row % 16) * line
    }

    /// Where `B` tile `(kk, j)` of a chunk of `count` `K` tiles and `cols` columns sits in its half,
    /// in slots ([`BlockStreamLayout::b_by_column`]).
    pub fn b_index(&self, kk: usize, j: usize, count: usize, cols: usize) -> usize {
        match self.b_by_column {
            true => j * count + kk,
            false => kk * cols + j,
        }
    }

    /// Output tile `(i, j)` of a block `cols` wide: its slot in set `h`, header included, row-major
    /// as `record::SCATTER` writes a block out.
    pub fn out_slot(&self, h: usize, cols: usize, i: usize, j: usize) -> u32 {
        slot(self.out[h], i * cols + j)
    }

    /// Chunk `c` of a block of `rows x cols` output tiles, its `count` `K` tiles, as the
    /// gather stages it (`record::GATHER`: `A` tile `(i, kk)` at `a_at + (i count + kk)`
    /// slots, `B` tile `(kk, j)` at `b_at` plus [`BlockStreamLayout::b_index`]): its layout, its
    /// outputs row-major, and their priors when it continues.
    pub fn chunk(&self, c: usize, [rows, count, cols]: [usize; 3]) -> (Layout, Option<Vec<u32>>) {
        let [mb, kq, nb] = self.tiles;
        assert!(
            (1..=mb).contains(&rows) && (1..=kq).contains(&count) && (1..=nb).contains(&cols),
            "a chunk of {rows} x {count} x {cols} tiles in a {mb} x {kq} x {nb} layout"
        );
        let h = c % 2;
        let (a_at, b_at) = (self.a_at[h], self.b_at[h]);
        let mut outputs = Vec::with_capacity(rows * cols);
        let mut priors = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                let pairs = (0..count)
                    .map(|kk| {
                        (
                            a_at + self.a_offset(i * count + kk),
                            b_at + self.b_index(kk, j, count, cols) as u32 * self.slots.b,
                        )
                    })
                    .collect();
                outputs.push(OutputTile {
                    pairs,
                    out: self.out_slot(h, cols, i, j) + SLOT_DATA,
                });
                priors.push(self.out_slot(1 - h, cols, i, j));
            }
        }
        let layout = Layout {
            a_at,
            b_at,
            outputs,
            sems: self.sems,
            init: self.init.clone(),
        };
        (layout, (c > 0).then_some(priors))
    }
}

/// [`BlockStreamLayout`] for `[mb, kq, nb]` and each operand's tiles its slot apart
/// ([`SrcRoute::slots`](super::SrcRoute::slots)), planned in the current arena (`crate::l1::arena`).
pub(crate) fn block_stream_layout(
    tiles: [usize; 3],
    slots: Slots,
) -> Result<BlockStreamLayout, crate::runtime::RunError> {
    use crate::l1::PlanError;
    let req = std::sync::Arc::new(block_stream_requirements(tiles, slots, false));
    let bytes = block_stream_bytes(tiles, slots);
    let plan = req.plan(crate::l1::arena()).map_err(|e| match e {
        PlanError::DoesNotFit { .. } | PlanError::TooManyPages { .. } => {
            crate::runtime::RunError::DoesNotFit {
                what: "a K-streamed blocked matmul",
                bytes,
                limit: crate::l1::arena().len(),
            }
        }
        e => panic!("the blocked matmul's own requirements are invalid: {e}"),
    })?;
    Ok(BlockStreamLayout::placed(
        tiles,
        slots,
        false,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// What a [`BlockStreamLayout`] of `[mb, kq, nb]` needs: two halves of `A`'s and `B`'s rings, two
/// output sets and four semaphores ([`BlockStreamLayout::placed`] reads them back). With `b_top`, a
/// product of one tile row (a decode step's), both of `B`'s halves lie against the arena's end
/// ([`crate::l1::Requirements::against_end`]), above what the small ops between two products plan, so
/// that a unit can read them ahead under those ops (`tile_op::lower`).
pub(crate) fn block_stream_requirements(
    [mb, kq, nb]: [usize; 3],
    slots: Slots,
    b_top: bool,
) -> crate::l1::Requirements {
    use crate::l1::{Requirements, Ring};
    use tt_isa::dm::TILE_SLOT;
    let mut req = Requirements::new(1);
    for name in BLOCK_A {
        req.cb(name, Ring::input(slots.a, mb * kq), 0..1);
    }
    if !b_top {
        for name in BLOCK_B {
            req.cb(name, Ring::input(slots.b, kq * nb), 0..1);
        }
    }
    for name in BLOCK_OUT {
        req.cb(name, Ring::output(TILE_SLOT, mb * nb), 0..1);
    }
    if b_top {
        let b = req.cb(BLOCK_B_TOP, Ring::input(slots.b, 2 * kq * nb), 0..1);
        req.against_end(b);
    }
    MatmulSemaphores::declare(&mut req, 0..1);
    ReloadSemaphores::declare(&mut req);
    req
}

/// Both of `B`'s halves, one after the other, of a product of one tile row.
const BLOCK_B_TOP: &str = "matmul B, both halves";

const BLOCK_A: [&str; 2] = ["matmul A, half 0", "matmul A, half 1"];
const BLOCK_B: [&str; 2] = ["matmul B, half 0", "matmul B, half 1"];
const BLOCK_OUT: [&str; 2] = ["matmul out, set 0", "matmul out, set 1"];

impl BlockStreamLayout {
    /// The layout of `tiles` where its [`block_stream_requirements`] were placed.
    pub fn placed(
        tiles: [usize; 3],
        slots: Slots,
        b_top: bool,
        l1: &crate::l1::Placed,
    ) -> BlockStreamLayout {
        let [_, kq, nb] = tiles;
        let b_at = match b_top {
            true => {
                let b = l1.addr(BLOCK_B_TOP);
                let upper = b + (kq * nb) as u32 * slots.b;
                // The first chunk's half is the upper one, which fewer of the ops before reach: the
                // product waits for the first chunk's reads, and computes it under the second's.
                [upper, b]
            }
            false => BLOCK_B.map(|b| l1.addr(b)),
        };
        BlockStreamLayout {
            tiles,
            a_at: BLOCK_A.map(|a| l1.addr(a)),
            b_at,
            slots,
            out: BLOCK_OUT.map(|o| l1.addr(o)),
            sems: MatmulSemaphores::placed(l1),
            reload: ReloadSemaphores::placed(l1),
            init: l1.semaphore_init(),
            b_by_column: false,
            a_stacked: None,
        }
    }
}

/// The bytes of a [`block_stream_layout`]'s slots: two halves of `A` and `B` and two output sets.
pub(crate) fn block_stream_bytes([mb, kq, nb]: [usize; 3], slots: Slots) -> u64 {
    2 * ((kq * mb) as u64 * u64::from(slots.a)
        + (mb * nb) as u64 * tt_isa::dm::TILE_SLOT
        + (kq * nb) as u64 * u64::from(slots.b))
}

/// The three role programs of a [`BlockStreamLayout`] chunk: every output tile of the block over
/// the chunk's pairs, continuing from `priors` when given.
pub(crate) fn block_stream_kernel(
    layout: &Layout,
    priors: Option<&[u32]>,
    reload: ReloadSemaphores,
    how: Arithmetic,
    form: KernelForm,
) -> [Vec<Instruction>; 3] {
    let items = matmul_items_continuing(
        &layout.outputs,
        layout.sems,
        how.route.src_formats(),
        how.fidelity,
        priors.map(|priors| Continuation {
            priors,
            sems: reload,
        }),
        form,
    );
    items.map(|items| crate::loops::lower_with(&items, false).words)
}

/// GPRs the looped block kernel ([`block_stream_kernel_looped`]) steps its addresses with, beside
/// [`A_BASE_GPR`]..[`B_STRIDE_GPR`]: a slot, `A`'s row of the block and its step, `B`'s column, the
/// prior partial, zero, and the packer's output.
pub(super) const SLOT_GPR: Gpr = Gpr::R28;
pub(super) const A_ROW_GPR: Gpr = Gpr::R29;
pub(super) const A_ROW_STEP_GPR: Gpr = Gpr::R30;
pub(super) const B_COL_GPR: Gpr = Gpr::R31;
pub(super) const PRIOR_GPR: Gpr = Gpr::R40;
pub(super) const ZERO_GPR: Gpr = Gpr::R41;
pub(super) const OUT_GPR: Gpr = Gpr::R42;
/// `B`'s slot, which `B`'s column steps by ([`BlockStreamLayout::slots`]).
pub(super) const B_SLOT_GPR: Gpr = Gpr::R43;

/// [`block_stream_kernel`] with each output tile's block of each role stored once and repeated
/// by the role runner (`crate::code::Loop`; `docs/guide/matmul.md`): its
/// addresses -- `A`'s row and `B`'s column, the prior partial, the output -- stepped in GPRs, so a
/// role's program does not grow with the block. The unpack role repeats an output a column inside
/// a row; the math and pack roles an output a tile. Every output takes its pairs in the same order
/// from the same slots, so the products are [`block_stream_kernel`]'s. `None` where the loops do not
/// fit the runner's header.
pub(crate) fn block_stream_kernel_looped(
    layout: &BlockStreamLayout,
    c: usize,
    tiles: [usize; 3],
    how: Arithmetic,
    form: KernelForm,
) -> Option<crate::code::LoopedRoles> {
    // A stacked `A`'s tiles are not one step apart.
    if layout.a_stacked.is_some() {
        return None;
    }
    let Arithmetic { route, fidelity } = how;
    let fmts = route.src_formats();
    let at = (layout.a_at[c % 2], layout.b_at[c % 2]);
    let pair = pair_code(at, fmts, fidelity, form.b_transposed, form.live);
    crate::code::looped([
        looped_unpack(layout, c, tiles, fmts, &pair),
        looped_math(layout, c, tiles, &pair, form),
        looped_pack(layout, c, tiles, form.out),
    ])
    .ok()
}

fn lowered(items: Vec<Item>) -> Vec<Instruction> {
    crate::loops::lower_with(&items, false).words
}

/// [`block_stream_kernel_looped`]'s unpack role: an output a column inside a row.
fn looped_unpack(
    layout: &BlockStreamLayout,
    c: usize,
    [rows, count, cols]: [usize; 3],
    fmts: SrcFormats,
    pair: &PairCode,
) -> Code {
    let set = |p: &mut Vec<Instruction>, gpr: Gpr, v: u32| p.extend(emit::set_gpr(gpr, v));
    let h = c % 2;
    let continuing = c > 0;
    let (a_at, b_at) = (layout.a_at[h], layout.b_at[h]);
    let slot = units(TILE_SLOT);

    // The strides `gpr_step` adds, and each stepped GPR a step before its first use (the blocks add
    // first).
    let mut unpack = pair.prelude.clone();
    set(&mut unpack, A_STRIDE_GPR, units(layout.slots.a));
    // `B`'s step to the next `K` tile and to the next column ([`BlockStreamLayout::b_index`]).
    let (b_kstep, b_slot) = match layout.b_by_column {
        true => (1, count as u32),
        false => (cols as u32, 1),
    };
    let b_slot = units(b_slot * layout.slots.b);
    set(&mut unpack, B_STRIDE_GPR, units(b_kstep * layout.slots.b));
    set(&mut unpack, SLOT_GPR, slot);
    set(&mut unpack, B_SLOT_GPR, b_slot);
    set(&mut unpack, ZERO_GPR, 0);
    let a_row_step = units(count as u32 * layout.slots.a);
    set(&mut unpack, A_ROW_STEP_GPR, a_row_step);
    set(&mut unpack, A_ROW_GPR, fmts.a_base(a_at) - a_row_step);
    let prior0 = layout.out_slot(1 - h, cols, 0, 0);
    if continuing {
        set(&mut unpack, PRIOR_GPR, units(prior0) - slot);
    }
    let row_block = unpack.len();
    set(&mut unpack, B_COL_GPR, fmts.b_base(b_at) - b_slot);
    unpack.push(emit::add_gprs(A_ROW_GPR, A_ROW_STEP_GPR, A_ROW_GPR));
    let col_block = unpack.len();
    if continuing {
        unpack.extend(reload_stepped_prior(layout.reload, prior0, pair));
    }
    // This output's first pair: `A`'s row and `B`'s column, as `gpr_retarget` sets them.
    unpack.push(emit::add_gprs(B_COL_GPR, B_SLOT_GPR, B_COL_GPR));
    unpack.push(emit::wait_for_unpacker0(Before::CONFIG));
    unpack.push(emit::wait_for_unpacker1(Before::CONFIG));
    // `ADDDMAREG` names its result first.
    unpack.push(emit::add_gprs(A_BASE_GPR, ZERO_GPR, A_ROW_GPR));
    unpack.push(emit::add_gprs(B_BASE_GPR, ZERO_GPR, B_COL_GPR));
    unpack.push(crate::datapath::gpr_settled());
    unpack.extend(write_bases());
    let step = pair.ub.iter().copied().chain(gpr_step());
    unpack.extend(lowered(vec![Item::Repeat {
        times: count as u32,
        body: step.map(Item::I).collect(),
    }]));
    let mut loops = vec![Loop::since(col_block, &unpack, cols)];
    if rows > 1 {
        loops.push(Loop::since(row_block, &unpack, rows));
    }
    unpack.push(emit::wait_for_unpacker0(Before::EVERYTHING));
    unpack.push(emit::wait_for_unpacker1(Before::EVERYTHING));
    Code { ins: unpack, loops }
}

/// The prior partial the unpack role steps to in [`PRIOR_GPR`] put in `Dst`, once that is cleared.
/// `any` is one of the priors' slots, which all share its configuration.
fn reload_stepped_prior(reload: ReloadSemaphores, any: u32, pair: &PairCode) -> Vec<Instruction> {
    let mut unpack: Vec<Instruction> = sync::take(reload.cleared, Before::UNPACKER).into();
    if skip_reload() {
        unpack.extend(sync::post_after(Unit::Unpacker0, reload.loaded));
        return unpack;
    }
    unpack.extend(crate::datapath::tile_unpack_prelude(any));
    unpack.extend(crate::datapath::unpack_datums_to_dst_gpr(
        PRIOR_GPR,
        Some(SLOT_GPR),
        crate::datapath::TILE_DATUMS,
        0,
    ));
    unpack.extend(sync::post_after(Unit::Unpacker0, reload.loaded));
    // The whole Src configuration again: `UnpackToDst` leaves different state behind.
    unpack.extend(src_thread_config());
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    unpack.extend(config_program(&pair.words));
    unpack.extend(pair.adc.iter().copied());
    unpack
}

/// [`block_stream_kernel_looped`]'s math role: the same words every output.
fn looped_math(
    layout: &BlockStreamLayout,
    c: usize,
    [rows, count, cols]: [usize; 3],
    pair: &PairCode,
    form: KernelForm,
) -> Code {
    let mut math = math_prelude();
    math.extend(pair.math_mods.iter().copied());
    let block = math.len();
    math.extend(sync::take(layout.sems.free, Before::MATRIX));
    math.push(crate::datapath::CLEAR_DST);
    if c > 0 {
        math.extend(sync::post_after(Unit::Matrix, layout.reload.cleared));
        math.extend(sync::take(layout.reload.loaded, Before::MATRIX));
    }
    math.extend(lowered(vec![Item::Repeat {
        times: count as u32,
        body: pair.pair_math.clone(),
    }]));
    if form.out.quantized() {
        math.push(emit::wait_for_matrix(Before::EVERYTHING));
    }
    let finish = finish_output(form.out, &[0], form.live, layout.sems.ready);
    math.extend(lowered(finish));
    let loops = vec![Loop::since(block, &math, rows * cols)];
    Code { ins: math, loops }
}

/// [`block_stream_kernel_looped`]'s pack role: the whole configuration once, then each output's
/// destination from its GPR.
fn looped_pack(
    layout: &BlockStreamLayout,
    c: usize,
    [rows, _, cols]: [usize; 3],
    out: Out,
) -> Code {
    let slot = units(TILE_SLOT);
    let out0 = layout.out_slot(c % 2, cols, 0, 0) + SLOT_DATA;
    let mut pw = ConfigWords::new();
    crate::datapath::pack_config(&mut pw, out0);
    with_throttle_override(&mut pw);
    emit::built(pw.set(thcon::THCON_SEC0_REG1_Out_data_format, out_format(out)));
    let mut pack = config_program(&pw);
    pack.extend(emit::set_gpr(SLOT_GPR, slot));
    let first = crate::datapath::pack_dest_units(out0);
    pack.extend(emit::set_gpr(OUT_GPR, first - slot));
    let block = pack.len();
    pack.push(emit::wait_for_packer(Before::CONFIG));
    pack.push(emit::add_gprs(OUT_GPR, SLOT_GPR, OUT_GPR));
    pack.push(crate::datapath::gpr_settled());
    pack.push(emit::write_word(
        OUT_GPR,
        constant!(ConfigWord::of(thcon::THCON_SEC0_REG1_L1_Dest_addr)),
    ));
    pack.push(tt_isa::sfpu::nop());
    pack.push(emit::wait_for_config(Before::PACKER));
    pack.extend(sync::take(layout.sems.ready, Before::PACKER));
    pack.extend(lowered(crate::datapath::pack_rows_items(TILE_DST_ROWS)));
    pack.extend(sync::post_after(Unit::Packer, layout.sems.free));
    let loops = vec![Loop::since(block, &pack, rows * cols)];
    pack.push(emit::wait_for_packer(Before::EVERYTHING));
    Code { ins: pack, loops }
}

/// Whether a blocked product's roles repeat an output's block ([`block_stream_kernel_looped`]) rather
/// than write every output out ([`block_stream_kernel`]): on by default.
static BLOCK_LOOPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Turn [`block_stream_kernel_looped`] on or off, process-wide (a gate's comparison). The program
/// cache keys on it.
pub fn set_block_loops(on: bool) {
    BLOCK_LOOPS.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A host test's own [`set_block_loops`], on its own thread: tests run side by side in one
    /// process.
    pub(crate) static LOOPS_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A blocked product's chunk's programs, and the `Dst` plan they were built with
/// where they hold subblocks (a run of them starts `free` at its sections:
/// [`subblock_init`](super::subblocked::subblock_init)).
pub(crate) type BlockPrograms = (Programs, Option<crate::tile_op::dst::DstPlan>);

/// A blocked product's chunk's programs and their loops: [`block_stream_kernel_subblocked`]'s for
/// `dst`'s row plan where given and built, else [`block_stream_kernel_looped`]'s where
/// [`set_block_loops`] has them on and they fit, else [`block_stream_kernel`]'s.
pub(crate) fn block_stream_programs(
    layout: &BlockStreamLayout,
    c: usize,
    tiles: [usize; 3],
    how: Arithmetic,
    form: KernelForm,
    dst: Option<&crate::tile_op::dst::RowPlan>,
) -> BlockPrograms {
    #[derive(PartialEq, Eq, Hash)]
    struct Key {
        tiles: [usize; 3],
        layout: [usize; 3],
        /// Where its rings and output sets are: a shape is laid two ways ([`block_stream_requirements`]).
        at: [[u32; 2]; 3],
        sems: MatmulSemaphores,
        b_by_column: bool,
        a_stacked: Option<[usize; 2]>,
        half: usize,
        continues: bool,
        how: Arithmetic,
        form: KernelForm,
        looped: bool,
        dst: Option<crate::tile_op::dst::RowPlan>,
        mutation: DstMutation,
    }
    static KEPT: KeptPrograms<Key, BlockPrograms> = KeptPrograms::new("blocked matmul programs");
    assert!(
        !(layout.b_by_column && form.b_transposed),
        "a transposed `B` is read a tile at a time, by row"
    );
    #[cfg(test)]
    let looped = LOOPS_HERE
        .get()
        .unwrap_or_else(|| BLOCK_LOOPS.load(std::sync::atomic::Ordering::Relaxed));
    #[cfg(not(test))]
    let looped = BLOCK_LOOPS.load(std::sync::atomic::Ordering::Relaxed);
    let key = Key {
        tiles,
        layout: layout.tiles,
        at: [layout.a_at, layout.b_at, layout.out],
        sems: layout.sems,
        b_by_column: layout.b_by_column,
        a_stacked: layout.a_stacked,
        half: c % 2,
        continues: c > 0,
        how,
        form,
        looped,
        dst: dst.cloned(),
        mutation: dst_mutation(),
    };
    // Of the chunk's number, only its half and whether it continues one are read.
    let value = KEPT.get_or_build(key, (layout, c), |keep, k, (layout, c)| {
        let &Key {
            tiles, how, form, ..
        } = k;
        let subblocked = k.dst.as_ref().and_then(|plan| {
            block_stream_kernel_subblocked(layout, c, tiles, how, form, plan)
                .map(|built| (built, plan.plan))
        });
        let held = subblocked.as_ref().map(|(_, plan)| *plan);
        let built = subblocked
            .map(|(built, _)| built)
            .or_else(|| {
                k.looped
                    .then(|| block_stream_kernel_looped(layout, c, tiles, how, form))
                    .flatten()
            })
            .unwrap_or_else(|| {
                let (l, priors) = layout.chunk(c, tiles);
                let roles = block_stream_kernel(&l, priors.as_deref(), layout.reload, how, form);
                (roles, Default::default())
            });
        (keep.programs(built), held)
    });
    if value.1.is_some() {
        SUBBLOCKED_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    value
}
