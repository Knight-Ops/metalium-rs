//! The blocked kernel that holds its outputs in `Dst` subblocks under half-sync, its negative
//! controls, and the switch that turns it on.

use super::block_stream::{
    BlockStreamLayout, A_ROW_GPR, A_ROW_STEP_GPR, B_COL_GPR, B_SLOT_GPR, OUT_GPR, PRIOR_GPR,
    SLOT_GPR, ZERO_GPR,
};
use super::form::{Arithmetic, KernelForm};
use super::items::{finish_output, pack_as};
use super::pair_order::{pair_code, pair_order, PairCode, PairEnd, PairOrder, TilesPair};
use super::prelude::{math_prelude, math_setup};
use super::probes::{accumulated_half, pack_is_replayed, skip_reload, with_throttle_override};
use super::reload::{no_tiles, PriorLoad};
use super::retarget::{moved_bases, write_bases, A_BASE_GPR, A_STRIDE_GPR, B_BASE_GPR};
use super::src_route::SrcFormats;
use super::{MatmulSemaphores, Out, TILE_DST_ROWS};
use crate::choice::Choice;
use crate::code::{Code, Loop};
use crate::datapath::{config_program, pack_dest_units, tile_base_units as units};
use crate::emit;
use crate::loops::Item;
use crate::probe::Probe;
use crate::tile_op::dst::{DstPlan, RowPlan, Subblock};
use std::ops::Range;
use tt_isa::backend::{Before, ConfigWord, ConfigWords, Gpr};
use tt_isa::cfg::generated::{global, thcon, thread};
use tt_isa::constant;
use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::Instruction;
use tt_isa::l1::SLOT_DATA;
use tt_isa::sync::{self, Unit};

/// GPRs the subblocked kernel ([`block_stream_kernel_subblocked`]) adds: column 0 of `B`'s rows,
/// and for each of a row plan's (at most two) subblock widths `w`, `w` slots of `B` (one subblock
/// to the next) and the step from a subblock's last `B` tile of one `K` step to its first of the
/// next. The pack role's `Dst` rows, one a tile of a section.
const B_COL0_GPR: Gpr = Gpr::R44;
const B_WIDTH_GPR: [Gpr; 2] = [Gpr::R45, Gpr::R46];
const B_KSTEP_GPR: [Gpr; 2] = [Gpr::R47, Gpr::R48];
/// A `B` by column ([`BlockStreamLayout::b_by_column`]): the subblock's first column at the
/// current `K` tile, which the next `K` tile's base is a slot past. Its other columns are a column
/// further each, so no step from the last back to the first is negative.
const B_KROW_GPR: Gpr = Gpr::R49;
const PACK_ROW_GPR: Gpr = Gpr::R50;
/// The unpack role's steps over a stacked `A` ([`BlockStreamLayout::a_offset`]) beside
/// [`A_STRIDE_GPR`], one tile to the next in a face: to the tile's other pair of faces, and to the
/// next tile of the stack.
const A_FACES_GPR: Gpr = Gpr::R51;
const A_TILE_GPR: Gpr = Gpr::R52;

/// A negative control of the subblocked kernel (`step246_dst_subblocks`), process-wide and set
/// before any product's programs are built: the program caches key on it. Each makes the products
/// wrong; the gates watch them fail.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DstMutation {
    /// The kernel as built.
    None,
    /// Each subblock clears all of `Dst` (`ZEROACC` mode 3), the half the packer drains too.
    ClearBoth,
    /// Section 1's tiles start one tile into section 0's, so consecutive subblocks overlap.
    Overlap,
}

static DST_MUTATION: Probe<DstMutation> = Probe::unset();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_dst_mutation(m: DstMutation) {
    DST_MUTATION.set(m);
}

pub(super) fn dst_mutation() -> DstMutation {
    #[cfg(test)]
    if let Some(m) = MUTATION_HERE.get() {
        return m;
    }
    DST_MUTATION.get().unwrap_or(DstMutation::None)
}

#[cfg(test)]
thread_local! {
    /// A host test's own `probe_dst_mutation`, on its own thread.
    pub(crate) static MUTATION_HERE: std::cell::Cell<Option<DstMutation>> = const { std::cell::Cell::new(None) };
}

/// [`block_stream_kernel_looped`] with its outputs held in `Dst` subblocks under half-sync
/// (`docs/learnings/dataflow-compiler.md`, H2; [`crate::tile_op::dst`]): each block row is cut into
/// `plan`'s subblocks of `w` <= 4 output tiles; the math role accumulates a subblock in one half of
/// `Dst` while the pack role drains the one before from the other (`ready`/`free` start at `(0,
/// 2)`, the run's `init` says so: [`subblock_init`]); each `K` step unpacks `A`'s tile into `SrcB`
/// once and holds it across the subblock's `w` tiles of `B`, which pass through `SrcA`. Each
/// output takes its pairs in ascending `K`, each pair's `MVMUL`s the tiles order's, at its tile's
/// rows (`DEST_TARGET_REG_CFG_MATH_Offset`), so its bits are [`block_stream_kernel_looped`]'s.
///
/// A first chunk's half is cleared tile by tile in sixteen-row blocks (`ZEROACC` mode 1, as
/// `matrix_eltwise` clears an FP32 half; never one-row, divergence rows 51-52). A continuing chunk
/// reloads each tile's prior at its rows instead, every row of them ([`PriorLoad`]). The pack role
/// packs each tile from its rows (`DEST_TARGET_REG_CFG_PACK_SEC0_Offset`). The roles' programs repeat
/// one period of block rows ([`RowPlan::rows_a_period`]). `None` for a pair order that is not the
/// tiles order, or where a role does not fit its slot or the program cache.
///
/// [`block_stream_kernel_looped`]: super::block_stream::block_stream_kernel_looped
pub(crate) fn block_stream_kernel_subblocked(
    layout: &BlockStreamLayout,
    c: usize,
    [rows, count, cols]: [usize; 3],
    how: Arithmetic,
    form: KernelForm,
    plan: &RowPlan,
) -> Option<crate::code::LoopedRoles> {
    assert_eq!(plan.cols(), cols, "a row plan of the block's columns");
    let fmts = how.route.src_formats();
    if pair_order().resolve(fmts) != PairOrder::Tiles {
        return None;
    }
    let half = c % 2;
    let first = (layout.a_at[half], layout.b_at[half]);
    let pair = pair_code(first, fmts, how.fidelity, form.b_transposed, form.live);
    let mut widths: Vec<usize> = plan.subblocks.iter().map(|s| s.w).collect();
    widths.sort_unstable_by(|a, b| b.cmp(a));
    widths.dedup();
    assert!(
        widths.len() <= 2,
        "a balanced row plan has at most two widths"
    );
    let kernel = Subblocked {
        layout,
        plan,
        half,
        continuing: c > 0 && accumulated_half().is_none(),
        pack_half: accumulated_half().unwrap_or(half),
        accumulates: c > 0 && accumulated_half().is_some(),
        setup: true,
        replayed: pack_is_replayed(),
        rows,
        count,
        fmts,
        form,
        mutation: dst_mutation(),
        widths,
        tiles: pair.tiles(),
        pair,
    };
    kernel.roles()
}

/// One chunk of a block whose partial sums stay in L1, where the packer adds each chunk's to them
/// ([`accumulating_kernel`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Accumulated {
    /// The chunk's `[rows, K, columns]` in tiles.
    pub tiles: [usize; 3],
    pub a_at: u32,
    pub b_at: u32,
    /// The first slot of the sums, row-major, FP32.
    pub sums_at: u32,
    pub slots: super::Slots,
    /// [`BlockStreamLayout::b_by_column`].
    pub b_by_column: bool,
    /// [`KernelForm::b_transposed`]: each tile of `B` is turned by the unpacker.
    pub b_transposed: bool,
    /// Whether the block starts with this chunk, which writes its sums over what lies there.
    pub first: bool,
    /// Whether its unpack and math roles configure their units. The kernel before one that does not has to be another
    /// chunk of the same route, fidelity and shape of operands, and `B` turned alike.
    pub setup: bool,
    /// For a block's last chunk, whose sums go back to `Dst` and are packed as the result over their own slots: what
    /// it packs. It may not start before the chunk ahead of it has packed.
    pub result: Option<Out>,
}

/// The roles of `chunk`, on semaphores that start as [`subblock_init`] says, and the family by which one may
/// start while another still runs ([`crate::code::Programs::overlapped`]). Each chunk's sums are rounded
/// on their own, then added: not the bits of [`block_stream_kernel_subblocked`]. `None` as there.
pub(crate) fn accumulating_kernel(
    chunk: &Accumulated,
    how: Arithmetic,
    (sems, reload): (MatmulSemaphores, super::ReloadSemaphores),
) -> Option<(crate::code::LoopedRoles, u16)> {
    let [rows, count, cols] = chunk.tiles;
    let fmts = how.route.src_formats();
    // The packer walks whole block rows from one address.
    let walked = cols <= crate::datapath::pack_run_tiles(TILE_SLOT as u32);
    if pair_order().resolve(fmts) != PairOrder::Tiles || !walked {
        return None;
    }
    let layout = BlockStreamLayout {
        tiles: chunk.tiles,
        a_at: [chunk.a_at; 2],
        b_at: [chunk.b_at; 2],
        slots: chunk.slots,
        out: [chunk.sums_at; 2],
        sems,
        reload,
        init: Vec::new(),
        b_by_column: chunk.b_by_column,
        a_stacked: None,
    };
    let plan = RowPlan::choose(cols, DstPlan::HALF);
    let form = KernelForm {
        b_transposed: chunk.b_transposed,
        out: chunk.result.unwrap_or(Out::Fp32),
        ..KernelForm::PLAIN
    };
    let pair = pair_code(
        (chunk.a_at, chunk.b_at),
        fmts,
        how.fidelity,
        form.b_transposed,
        form.live,
    );
    let mut widths: Vec<usize> = plan.subblocks.iter().map(|s| s.w).collect();
    widths.dedup();
    Subblocked {
        layout: &layout,
        plan: &plan,
        half: 0,
        continuing: chunk.result.is_some(),
        pack_half: 0,
        accumulates: !chunk.first && chunk.result.is_none(),
        replayed: chunk.result.is_none(),
        setup: chunk.setup || chunk.result.is_some(),
        rows,
        count,
        fmts,
        form,
        mutation: DstMutation::None,
        widths,
        tiles: pair.tiles(),
        pair,
    }
    .roles()
    .map(|roles| (roles, super::weight_stream::family(fmts)))
}

/// The configuration of [`Subblocked::pack_replayed`]: `tiles` tiles from `first` on, added to what lies there or not.
fn replayed_words(first: u32, tiles: usize, accumulates: bool) -> ConfigWords {
    let mut words = ConfigWords::new();
    let (slot, fp32) = (TILE_SLOT as u32, tt_isa::tile::L1Format::Fp32);
    emit::built(crate::datapath::pack_tiles_config(
        &mut words,
        first.into(),
        0,
        tiles as u32,
        slot,
        fp32,
    ));
    with_throttle_override(&mut words);
    if accumulates {
        emit::built(words.set(thcon::THCON_SEC0_REG1_Pack_L1_Acc, 1));
    }
    words
}

/// One chunk of a block, as [`block_stream_kernel_subblocked`] computes it.
struct Subblocked<'a> {
    layout: &'a BlockStreamLayout,
    plan: &'a RowPlan,
    /// The half its operands and results are in; its priors are in the other.
    half: usize,
    continuing: bool,
    /// The half its results are packed to, and whether they are added to what it holds
    /// (`probe_accumulate`): else `half`, overwritten.
    pack_half: usize,
    accumulates: bool,
    /// Whether its tiles are packed from one replayed body ([`Subblocked::pack_replayed`]).
    replayed: bool,
    /// [`Accumulated::setup`]; set for every other kernel.
    setup: bool,
    rows: usize,
    /// Its `K` tiles.
    count: usize,
    fmts: SrcFormats,
    form: KernelForm,
    mutation: DstMutation,
    /// The plan's subblock widths, the wider first: at most two.
    widths: Vec<usize>,
    pair: PairCode,
    tiles: TilesPair,
}

/// A role's block rows at the end of `code`: `of` makes the program of some of them, which one period
/// repeats and the rows left over end.
fn block_rows(
    code: &mut Code,
    rows: usize,
    period: usize,
    of: impl Fn(Range<usize>) -> Vec<Instruction>,
) {
    let (periods, left) = (rows / period, rows % period);
    if periods > 0 {
        let start = code.ins.len();
        code.ins.extend(of(0..period));
        if periods > 1 {
            code.loops.push(Loop::since(start, &code.ins, periods));
        }
    }
    code.ins.extend(of(0..left));
}

fn lowered(items: Vec<Item>) -> Vec<Instruction> {
    crate::loops::lower_with(&items, false).words
}

fn set(p: &mut Vec<Instruction>, gpr: Gpr, value: u32) {
    p.extend(emit::set_gpr(gpr, value));
}

impl Subblocked<'_> {
    /// Its role programs; `None` where one does not fit its slot or the program cache.
    fn roles(&self) -> Option<crate::code::LoopedRoles> {
        let roles = [self.unpack(), self.math(), self.pack()];
        let fits = |role: &Code| {
            role.stored().is_ok_and(|(words, _)| {
                words.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                    && crate::program_cache::admitted(words.len())
            })
        };
        if !roles.iter().all(fits) {
            return None;
        }
        let [unpack, math, pack] = roles;
        Some((
            [unpack.ins, math.ins, pack.ins],
            [unpack.loops, math.loops, pack.loops],
        ))
    }

    /// The first `Dst` row of tile `t` of a section.
    fn row_of(&self, section: usize, t: usize) -> u32 {
        let dst = self.plan.plan;
        match (self.mutation, section) {
            (DstMutation::Overlap, 1) => dst.row(0, t) + crate::tile_op::dst::TILE_ROWS,
            _ => dst.row(section, t),
        }
    }

    /// Those of a subblock `w` wide.
    fn rows_of(&self, section: usize, w: usize) -> impl Iterator<Item = u32> + '_ {
        (0..w).map(move |t| self.row_of(section, t))
    }

    /// The first prior's slot, the others a slot apart.
    fn prior(&self) -> u32 {
        self.layout.out_slot(1 - self.half, self.plan.cols(), 0, 0)
    }

    fn unpack(&self) -> Code {
        let mut code = Code::plain(match self.setup {
            true => self.pair.prelude.clone(),
            false => Vec::new(),
        });
        self.set_unpack_gprs(&mut code.ins);
        let load = || PriorLoad::new(&self.pair.words, &self.pair.adc, self.prior());
        let priors = self.continuing.then(load);
        block_rows(&mut code, self.rows, self.plan.rows_a_period(), |rows| {
            rows.flat_map(|r| self.unpack_row(r, priors.as_ref()))
                .collect()
        });
        code.ins.push(emit::wait_for_unpacker0(Before::EVERYTHING));
        code.ins.push(emit::wait_for_unpacker1(Before::EVERYTHING));
        code
    }

    /// The GPR that takes `A` past the chunk's tile `q`.
    fn a_step(&self, q: usize) -> Gpr {
        match self.layout.a_stacked {
            Some([rows, before]) if (before + q + 1) * rows % 32 == 0 => A_TILE_GPR,
            Some([rows, before]) if (before + q + 1) * rows % 16 == 0 => A_FACES_GPR,
            _ => A_STRIDE_GPR,
        }
    }

    /// The addresses the unpack role steps, and their steps.
    fn set_unpack_gprs(&self, p: &mut Vec<Instruction>) {
        let layout = self.layout;
        let slot = units(TILE_SLOT);
        let a_steps: std::collections::BTreeMap<Gpr, u32> = (0..self.count)
            .map(|q| {
                let bytes = layout.a_offset(q + 1) - layout.a_offset(q);
                (self.a_step(q), bytes)
            })
            .collect();
        for (&gpr, &bytes) in &a_steps {
            set(p, gpr, units(bytes));
        }
        // `B`'s column step, in slots ([`BlockStreamLayout::b_index`]): a subblock's columns are
        // that far apart, a subblock `w` of them; its next `K` tile is a slot past the current one's
        // first column (by column, from [`B_KROW_GPR`]) or a row less its `w - 1` columns past its
        // last (by row).
        let by_column = layout.b_by_column;
        let col = if by_column { self.count as u32 } else { 1 };
        set(p, SLOT_GPR, slot);
        set(p, B_SLOT_GPR, units(col * layout.slots.b));
        set(p, ZERO_GPR, 0);
        set(p, B_COL0_GPR, self.fmts.b_base(layout.b_at[self.half]));
        for (x, &w) in self.widths.iter().enumerate() {
            set(p, B_WIDTH_GPR[x], units(w as u32 * col * layout.slots.b));
            let kstep = if by_column {
                1
            } else {
                self.plan.cols() - w + 1
            };
            set(p, B_KSTEP_GPR[x], units(kstep as u32 * layout.slots.b));
        }
        let a_row_step = units(self.count as u32 * layout.slots.a);
        set(p, A_ROW_STEP_GPR, a_row_step);
        let a_first = layout.a_at[self.half] + layout.a_offset(0);
        // `ADDDMAREG` adds modulo 2^32, so a step longer than `A`'s own address comes out right.
        let a_row = self.fmts.a_base(a_first).wrapping_sub(a_row_step);
        set(p, A_ROW_GPR, a_row);
        if self.continuing {
            set(p, PRIOR_GPR, units(self.prior()) - slot);
        }
    }

    fn unpack_row(&self, r: usize, priors: Option<&PriorLoad>) -> Vec<Instruction> {
        let mut p = vec![
            emit::add_gprs(A_ROW_GPR, A_ROW_STEP_GPR, A_ROW_GPR),
            emit::add_gprs(B_COL_GPR, ZERO_GPR, B_COL0_GPR),
        ];
        for (_, Subblock { w, .. }, section) in self.plan.row(r) {
            if let Some(priors) = priors {
                let sems = self.layout.reload;
                p.extend(if skip_reload() {
                    no_tiles(sems)
                } else {
                    priors.tiles([PRIOR_GPR, SLOT_GPR], self.rows_of(section, w), sems)
                });
            }
            let width = self.widths.iter().position(|&x| x == w);
            let width = width.expect("one of the plan's widths");
            p.extend(self.first_pair(B_WIDTH_GPR[width]));
            p.extend(lowered(self.k_steps(w, B_KSTEP_GPR[width])));
        }
        p
    }

    /// Both bases at a subblock's first pair, `A`'s row and `B`'s next column, which goes on by the
    /// subblock's `width`. In an accumulating chunk a tile of the subblock before may still be on its way
    /// ([`moved_bases`]); after a reload none may, which writes more of the configuration than the bases.
    fn first_pair(&self, width: Gpr) -> Vec<Instruction> {
        let waits = self.continuing || !self.replayed;
        let mut p = Vec::new();
        if waits {
            p.extend([
                emit::wait_for_unpacker0(Before::CONFIG),
                emit::wait_for_unpacker1(Before::CONFIG),
            ]);
        }
        p.extend([
            emit::add_gprs(A_BASE_GPR, ZERO_GPR, A_ROW_GPR),
            emit::add_gprs(B_BASE_GPR, ZERO_GPR, B_COL_GPR),
        ]);
        if self.layout.b_by_column {
            p.push(emit::add_gprs(B_KROW_GPR, ZERO_GPR, B_COL_GPR));
        }
        p.push(crate::datapath::gpr_settled());
        match waits {
            true => p.extend(write_bases()),
            false => p.extend(moved_bases()),
        }
        p.push(emit::add_gprs(B_COL_GPR, width, B_COL_GPR));
        p
    }

    /// A subblock's `K` steps, each `A`'s tile, then `B`'s `w`, `B`'s base a slot on between them;
    /// then both bases on to the next step, `B`'s by `kstep`. Nothing waits for an unpacker here: that would
    /// keep the next tile out of the `Src` bank the last one leaves free ([`moved_bases`]). A reload behind
    /// the last step is held by [`PriorLoad::tiles`]' handshake instead.
    fn k_steps(&self, w: usize, kstep: Gpr) -> Vec<Item> {
        let mut tiles = vec![self.tiles.unpack_b];
        for _ in 1..w {
            tiles.extend([
                emit::add_gprs(B_BASE_GPR, B_SLOT_GPR, B_BASE_GPR),
                // The `WRCFG` reads the sum, not the GPR's old value (card 0,
                // `step246`, 1793338787: the next tile unpacked from this one's base).
                crate::datapath::gpr_settled(),
                emit::write_word(
                    B_BASE_GPR,
                    constant!(ConfigWord::of(thcon::THCON_SEC0_REG3_Base_address)),
                ),
                tt_isa::sfpu::nop(),
                self.tiles.unpack_b,
            ]);
        }
        let mut on = if self.layout.b_by_column {
            // Both read the `K` row's first column: neither waits on the other's sum.
            vec![
                emit::add_gprs(B_BASE_GPR, kstep, B_KROW_GPR),
                emit::add_gprs(B_KROW_GPR, kstep, B_KROW_GPR),
            ]
        } else {
            vec![emit::add_gprs(B_BASE_GPR, kstep, B_BASE_GPR)]
        };
        on.push(crate::datapath::gpr_settled());
        on.extend(moved_bases());
        let unpack_a = Item::I(self.tiles.unpack_a);
        let a_on = |q: usize| Item::I(emit::add_gprs(A_BASE_GPR, self.a_step(q), A_BASE_GPR));
        if self.layout.a_stacked.is_some() {
            // `A`'s step, which differs, right after its own unpack, which has waited for the last
            // write of its base: the rest is one body, recorded once.
            let rest = Item::Shared {
                key: 0,
                body: [tiles, on].concat(),
            };
            return (0..self.count)
                .flat_map(|q| [unpack_a.clone(), a_on(q), rest.clone()])
                .collect();
        }
        let mut step = vec![unpack_a];
        step.extend(tiles.into_iter().map(Item::I));
        step.push(a_on(0));
        step.extend(on.into_iter().map(Item::I));
        vec![Item::Repeat {
            times: self.count as u32,
            body: step,
        }]
    }

    fn math(&self) -> Code {
        // The chunk before an accumulating one may still be packed from `Dst`: each of its subblocks clears its own
        // tiles, once they are free.
        let (overlaps, sems) = (self.replayed, self.layout.sems);
        let mut code = Code::plain(match (self.setup, overlaps) {
            (false, _) => Vec::new(),
            (true, true) => math_setup(),
            (true, false) => math_prelude(),
        });
        if self.setup {
            code.ins.extend(&self.pair.math_mods);
            code.ins.extend(&self.tiles.end_mods);
        }
        let subblocks: usize = (0..self.rows).map(|r| self.plan.row(r).len()).sum();
        if overlaps && subblocks % self.plan.plan.sections() as usize != 0 {
            // The chunk before ended in the section that this one starts in: until it is packed, the free
            // one is the other.
            for _ in 0..self.plan.plan.sections() {
                code.ins.extend(sync::take(sems.free, Before::MATRIX));
            }
            for _ in 0..self.plan.plan.sections() {
                code.ins.extend(sync::post_after(Unit::Matrix, sems.free));
            }
        }
        // A period's subblocks lowered together: the tiles order's unit is recorded once a period and
        // replayed for every pair after.
        block_rows(&mut code, self.rows, self.plan.rows_a_period(), |rows| {
            let subblocks = rows.flat_map(|r| self.plan.row(r));
            lowered(
                subblocks
                    .flat_map(|(_, s, at)| self.math_subblock(s.w, at))
                    .collect(),
            )
        });
        // Later programs on this thread take `Dst` from row 0.
        code.ins.push(emit::wait_for_matrix(Before::EVERYTHING));
        code.ins.push(math_offset(0));
        code
    }

    fn math_subblock(&self, w: usize, section: usize) -> Vec<Item> {
        let sems = self.layout.sems;
        let mut head = sync::take(sems.free, Before::MATRIX).to_vec();
        if self.mutation == DstMutation::ClearBoth {
            head.push(crate::datapath::CLEAR_DST);
        } else if !self.continuing {
            // Each tile's 64 FP32 rows, eight at a time: sixteen 16-bit rows a `ZEROACC`.
            // A continuing chunk's reload writes every row of its tiles instead.
            for first in self.rows_of(section, w) {
                for q in 0..dst_tile_blocks() {
                    head.push(crate::datapath::clear_dst_block(first / 8 + q));
                }
            }
        }
        if self.continuing {
            // The unpack role loads the priors to the section while no `MVMUL` runs: an
            // `UnpackToDst` under another subblock's `MVMUL`s gave wrong products on silicon
            // (`silicon-operating-notes.md`).
            head.extend(sync::post_after(Unit::Matrix, self.layout.reload.cleared));
            head.extend(sync::take(self.layout.reload.loaded, Before::MATRIX));
        }
        let mut p: Vec<Item> = head.into_iter().map(Item::I).collect();
        // The subblock's tiles are one after another from the section's first, and `A`'s stays for all.
        let first = self
            .rows_of(section, w)
            .next()
            .expect("a subblock has a tile");
        p.extend([math_offset(first), self.tiles.reset].map(Item::I));
        if self.form.out.quantized() {
            p.push(Item::I(self.tiles.after_sfpu));
        }
        let ends = (1..=w).map(|t| if t < w { PairEnd::KeepA } else { PairEnd::Step });
        p.push(Item::Repeat {
            times: self.count as u32,
            body: self.tiles.pairs(ends),
        });
        let out = self.form.out;
        if out.quantized() {
            // From row 0 of `Dst`: the tiles' rows are the quantize's own addresses.
            p.push(Item::I(emit::wait_for_matrix(Before::EVERYTHING)));
            p.push(Item::I(math_offset(0)));
        }
        let rows: Vec<u32> = self.rows_of(section, w).collect();
        p.extend(finish_output(out, &rows, self.form.live, sems.ready));
        p
    }

    /// [`Subblocked::pack`] with its tiles from one replayed body (`datapath::pack_tile_body`): the packer's own
    /// counters go from tile to tile, and only a subblock's half of `Dst` is set. Where the counters reach no further
    /// they start again, from the address of the block row they have come to.
    fn pack_replayed(&self) -> Code {
        use crate::datapath::{pack_tile_body, pack_tiles_from_first_row, pack_tiles_setup};
        let first = self.layout.out_slot(self.pack_half, self.plan.cols(), 0, 0) + SLOT_DATA;
        let cols = self.plan.cols();
        let reach = crate::datapath::pack_run_tiles(TILE_SLOT as u32) / cols;
        let words = replayed_words(first, self.rows.min(reach) * cols, self.accumulates);
        let mut code = Code::plain(config_program(&words));
        code.ins.extend(pack_tiles_setup());
        let gpr = |section: usize| {
            Gpr::new(PACK_ROW_GPR.index() + section as u32).expect("the GPR after `PACK_ROW_GPR`")
        };
        for section in 0..self.plan.plan.sections() as usize {
            set(
                &mut code.ins,
                gpr(section),
                pack_row_word(&words, self.row_of(section, 0)),
            );
        }
        let pack_rows = |rows: Range<usize>| {
            let mut items = Vec::new();
            for (_, Subblock { w, .. }, section) in rows.flat_map(|r| self.plan.row(r)) {
                items.extend(sync::take(self.layout.sems.ready, Before::PACKER).map(Item::I));
                // The subblock before has left the packer ([`sync::post_after`]).
                items.extend(
                    [
                        emit::write_word(gpr(section), constant!(ConfigWord::of(PACK_ROW))),
                        tt_isa::sfpu::nop(),
                        emit::wait_for_config(Before::PACKER),
                        pack_tiles_from_first_row(),
                    ]
                    .map(Item::I),
                );
                items.push(Item::Repeat {
                    times: w as u32,
                    body: pack_tile_body().into_iter().map(Item::I).collect(),
                });
                items.extend(
                    sync::post_after(Unit::Packer, self.layout.sems.free)
                        .into_iter()
                        .map(Item::I),
                );
            }
            lowered(items)
        };
        for start in (0..self.rows).step_by(reach) {
            if start > 0 {
                let at = self.layout.out_slot(self.pack_half, cols, start, 0) + SLOT_DATA;
                code.ins.push(emit::wait_for_packer(Before::CONFIG));
                set(&mut code.ins, OUT_GPR, pack_dest_units(at));
                code.ins.extend([
                    crate::datapath::gpr_settled(),
                    emit::write_word(
                        OUT_GPR,
                        constant!(ConfigWord::of(thcon::THCON_SEC0_REG1_L1_Dest_addr)),
                    ),
                ]);
                code.ins.extend(crate::datapath::pack_adcs_from_zero());
            }
            let rows = reach.min(self.rows - start);
            block_rows(&mut code, rows, self.plan.rows_a_period(), |rows| {
                pack_rows(start + rows.start..start + rows.end)
            });
        }
        // Later packs read `Dst` from row 0 (as `pack_config` writes it).
        code.ins.push(emit::wait_for_packer(Before::CONFIG));
        set(&mut code.ins, PACK_ROW_GPR, pack_row_word(&words, 0));
        code.ins.extend([
            crate::datapath::gpr_settled(),
            emit::write_word(PACK_ROW_GPR, constant!(ConfigWord::of(PACK_ROW))),
            emit::wait_for_packer(Before::EVERYTHING),
        ]);
        code
    }

    /// The whole configuration once, then each output's destination and `Dst` rows.
    fn pack(&self) -> Code {
        if self.replayed && !self.form.out.quantized() {
            return self.pack_replayed();
        }
        let slot = units(TILE_SLOT);
        let first = self.layout.out_slot(self.pack_half, self.plan.cols(), 0, 0) + SLOT_DATA;
        let mut words = ConfigWords::new();
        crate::datapath::pack_config(&mut words, first);
        with_throttle_override(&mut words);
        pack_as(&mut words, self.form.out);
        if self.accumulates {
            emit::built(words.set(thcon::THCON_SEC0_REG1_Pack_L1_Acc, 1));
        }
        let mut code = Code::plain(config_program(&words));
        let p = &mut code.ins;
        set(p, SLOT_GPR, slot);
        set(p, OUT_GPR, pack_dest_units(first) - slot);
        // Each row a tile starts at, in a GPR of its own.
        let dst = self.plan.plan;
        let mut rows: Vec<u32> = (0..dst.sections() as usize)
            .flat_map(|section| self.rows_of(section, dst.capacity()))
            .collect();
        rows.sort_unstable();
        rows.dedup();
        assert!(rows.len() <= 8);
        let gpr = |i| Gpr::new(i).expect("`PACK_ROW_GPR` and the seven after it exist");
        let gprs = (PACK_ROW_GPR.index()..).map(gpr);
        let gprs: Vec<(u32, Gpr)> = rows.into_iter().zip(gprs).collect();
        for &(row, gpr) in &gprs {
            set(p, gpr, pack_row_word(&words, row));
        }
        block_rows(&mut code, self.rows, self.plan.rows_a_period(), |rows| {
            rows.flat_map(|r| self.pack_row(r, &gprs)).collect()
        });
        // Later packs read `Dst` from row 0 (as `pack_config` writes it).
        let p = &mut code.ins;
        p.push(emit::wait_for_packer(Before::CONFIG));
        set(p, PACK_ROW_GPR, pack_row_word(&words, 0));
        p.push(crate::datapath::gpr_settled());
        p.push(emit::write_word(
            PACK_ROW_GPR,
            constant!(ConfigWord::of(PACK_ROW)),
        ));
        p.push(emit::wait_for_packer(Before::EVERYTHING));
        code
    }

    /// A block row's outputs packed, `gprs` the GPR of each `Dst` row a tile starts at.
    fn pack_row(&self, r: usize, gprs: &[(u32, Gpr)]) -> Vec<Instruction> {
        let mut p = Vec::new();
        for (_, Subblock { w, .. }, section) in self.plan.row(r) {
            p.extend(sync::take(self.layout.sems.ready, Before::PACKER));
            for row in self.rows_of(section, w) {
                let gpr = gprs.iter().find(|g| g.0 == row).expect("a tile's row").1;
                p.extend([
                    emit::wait_for_packer(Before::CONFIG),
                    emit::add_gprs(OUT_GPR, SLOT_GPR, OUT_GPR),
                    crate::datapath::gpr_settled(),
                    emit::write_word(
                        OUT_GPR,
                        constant!(ConfigWord::of(thcon::THCON_SEC0_REG1_L1_Dest_addr)),
                    ),
                    emit::write_word(gpr, constant!(ConfigWord::of(PACK_ROW))),
                    tt_isa::sfpu::nop(),
                    emit::wait_for_config(Before::PACKER),
                ]);
                p.extend(lowered(crate::datapath::pack_rows_items(TILE_DST_ROWS)));
            }
            p.extend(sync::post_after(Unit::Packer, self.layout.sems.free));
        }
        p
    }
}

/// The `Dst` row the packer reads from.
pub(super) const PACK_ROW: tt_isa::cfg::ConfigField = global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset;

/// [`PACK_ROW`]'s `Config` word of the packer's configuration `words` with `row` in it.
pub(super) fn pack_row_word(words: &ConfigWords, row: u32) -> u32 {
    let mut words = *words;
    emit::built(words.set(PACK_ROW, row));
    let mut all = words.words().iter();
    let word = all.find(|&&(at, _)| at == PACK_ROW.addr32());
    word.expect("the word was just written").1
}

/// The math role's `Dst` rows from `row` on.
pub(super) fn math_offset(row: u32) -> Instruction {
    crate::datapath::thread_entry(thread::DEST_TARGET_REG_CFG_MATH_Offset, row as u16)
}

/// `ZEROACC` sixteen-row blocks an FP32 tile's 64 rows take (eight FP32 rows each).
pub(crate) const fn dst_tile_blocks() -> u32 {
    TILE_DST_ROWS / 8
}

/// The semaphores' starting values for a run of the subblocked kernel: `init` with `free` at the
/// plan's sections (two, half-sync) instead of one.
pub(crate) fn subblock_init(
    init: &[crate::runtime::SemaphoreInit],
    sems: MatmulSemaphores,
    plan: DstPlan,
) -> Vec<crate::runtime::SemaphoreInit> {
    let mut found = false;
    let out = init
        .iter()
        .map(|&(s, v, m)| {
            if s == sems.free {
                found = true;
                (s, plan.sections(), m)
            } else {
                (s, v, m)
            }
        })
        .collect();
    assert!(found, "the run initialises its free semaphore");
    out
}

/// Chunk programs handed out subblocked in this process ([`block_stream_programs`](super::block_stream_programs), built
/// or cached), so a gate can tell the subblocked kernel ran rather than the one-tile kernel it falls
/// back to.
pub(super) static SUBBLOCKED_BUILT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[doc(hidden)]
pub fn subblocked_built() -> usize {
    SUBBLOCKED_BUILT.load(std::sync::atomic::Ordering::Relaxed)
}

static DST_SUBBLOCKS: Choice<bool> = Choice::unset(&[false, true]);

/// Turn the subblocked kernel on or off, process-wide. The program caches key on it.
pub fn set_dst_subblocks(on: bool) {
    DST_SUBBLOCKS.set(on);
}

/// Whether blocked products hold their outputs in `Dst` subblocks under half-sync
/// ([`block_stream_kernel_subblocked`]): [`set_dst_subblocks`]'s, else `TT_DST_SUBBLOCKS`, on when
/// unset.
pub fn dst_subblocks() -> bool {
    DST_SUBBLOCKS.get_or_set(|| crate::config::process().dst_subblocks)
}

/// The row plan a blocked product of `cols` output tiles a block row runs, when
/// [`dst_subblocks`] has them on: half-sync, the fewest even subblocks.
pub(crate) fn dst_row_plan(cols: usize) -> Option<RowPlan> {
    dst_subblocks().then(|| RowPlan::choose(cols, DstPlan::HALF))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{Fidelity, SrcRoute};
    use tt_isa::format::TileFormat;

    /// The packer's counters, started again at the block rows they do not reach, put every tile where a pack that sets
    /// each tile's own address does. **Negative control:** a block a row shorter.
    #[test]
    fn a_replayed_pack_puts_each_tile_where_its_own_address_is() {
        let fmts = SrcRoute::edges(TileFormat::BF16, TileFormat::BFP8)
            .unwrap()
            .src_formats();
        let pair = || {
            let at = (0x10_0000, 0x12_0000);
            pair_code(at, fmts, Fidelity::HiFi2, false, KernelForm::PLAIN.live)
        };
        let sems = sync::Semaphore::ALL;
        for (rows, cols) in [(8, 8), (11, 8), (4, 22), (7, 22), (17, 8), (3, 33), (2, 64)] {
            let layout = BlockStreamLayout {
                tiles: [rows, 1, cols],
                a_at: [0x10_0000; 2],
                b_at: [0x12_0000; 2],
                slots: super::super::Slots { a: 4096, b: 4096 },
                out: [0x2_0000; 2],
                sems: MatmulSemaphores {
                    ready: sems[0],
                    free: sems[1],
                },
                reload: super::super::ReloadSemaphores {
                    cleared: sems[2],
                    loaded: sems[3],
                },
                init: Vec::new(),
                b_by_column: true,
                a_stacked: None,
            };
            let plan = RowPlan::choose(cols, DstPlan::HALF);
            let mut widths: Vec<usize> = plan.subblocks.iter().map(|s| s.w).collect();
            widths.dedup();
            let of = |rows: usize, replayed: bool| {
                let kernel = Subblocked {
                    layout: &layout,
                    plan: &plan,
                    half: 0,
                    continuing: false,
                    pack_half: 0,
                    accumulates: true,
                    replayed,
                    setup: true,
                    rows,
                    count: 1,
                    fmts,
                    form: KernelForm::PLAIN,
                    mutation: DstMutation::None,
                    widths: widths.clone(),
                    tiles: pair().tiles(),
                    pair: pair(),
                };
                crate::code::transfers(&kernel.pack().expand()).0
            };
            assert_eq!(of(rows, true), of(rows, false), "[{rows}, {cols}]");
            assert_ne!(of(rows - 1, true), of(rows, false), "[{rows}, {cols}]");
        }
    }

    /// As `weight_stream`'s `what_the_roles_write_of_shared_words_agrees`, for the kernels that start while the one
    /// before still runs: a configuration word that the unpack and the pack role both write is the same from either.
    #[test]
    fn the_roles_of_an_accumulating_chunk_write_shared_words_alike() {
        let mut shared = 0;
        let formats = [TileFormat::FP32, TileFormat::BF16, TileFormat::BFP8];
        let pairs = formats
            .iter()
            .flat_map(|a| formats.iter().map(move |b| (*a, *b)));
        for route in pairs.filter_map(|(a, b)| SrcRoute::edges(a, b)) {
            let fmts = route.src_formats();
            let pair = pair_code(
                (0x10_0000, 0x12_0000),
                fmts,
                Fidelity::HiFi2,
                false,
                KernelForm::PLAIN.live,
            );
            for first in [true, false] {
                let words = replayed_words(0x14_0010, 42, !first);
                for &(at, value) in words.words() {
                    if let Some(&(_, unpack)) = pair.words.words().iter().find(|w| w.0 == at) {
                        assert_eq!(unpack, value, "word {at} for {route:?}");
                        shared += 1;
                    }
                }
            }
        }
        assert!(shared > 0, "the roles share no word: nothing was compared");
    }
}
