//! Batched products: many products of tensors' blocks as one op.

use std::num::NonZeroUsize;

use tt_isa::dm::record::TensorRef;

use super::block_model::{
    blocked_paths_model, chunk_plan, other_form, planned_product, BlockStreamShape,
};
use super::block_stream::block_stream_plan;
use super::measured::BlockSource;
use super::probes::LOWERING_BATCHED;
use super::reads::BlockStream;
use crate::graph::OpDesc;
use crate::matmul::{Arithmetic, BlockStreamLayout, Fidelity, Out, PackLayout, SrcRoute};
use crate::tensor::alloc::DramAlloc;
use crate::tensor::error::{Result, TensorError};
use crate::tensor::work::{blocks, Job, Work};
use crate::tensor::{DramTensor, Elem};
use crate::tile_op::distribute::Overlap;
use crate::tile_op::matmul::{Plan, Schedule, Side};

/// One operand of a [`BatchedProduct`] product: the block of a tensor
/// whose top-left element is `at` (a multiple of 32 on both axes), read
/// transposed or not. Its extent is the product's `[m, k]` or `[k, n]`
/// (transposed: `[k, m]`, `[n, k]`) of the tensor's elements.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub at: [usize; 2],
    pub transposed: bool,
}

/// Whether a block of `extent` elements at `at` in `t` is one
/// [`BatchedProduct`] reads where it lies: inside `t`, starting on a
/// tile and, where it does not end on one, ending at `t`'s own edge.
pub fn block_fits(t: &DramTensor, [r0, c0]: [usize; 2], [r, c]: [usize; 2]) -> bool {
    r0 + r <= t.rows
        && c0 + c <= t.cols
        && r0 % 32 == 0
        && c0 % 32 == 0
        && (r % 32 == 0 || r0 + r == t.rows)
        && (c % 32 == 0 || c0 + c == t.cols)
}

/// [`block_ref`] for an operand laid out a block per whole tile rows, each
/// block's tail rows its own zero padding: the block must start on a tile and
/// its tile rows lie inside `t`, but may end inside it.
fn padded_block_ref(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    what: &str,
) -> Result<TensorRef> {
    let ([r0, c0], [r, c]) = (at, extent);
    let fits = r0 % 32 == 0
        && r0 + r.div_ceil(32) * 32 <= t.grid()[0] * 32
        && block_fits(t, [0, c0], [t.rows, c]);
    if !fits {
        return Err(TensorError::Shape(format!(
            "{what}: a padded [{r}, {c}] block at [{r0}, {c0}] of a [{}, {}] tensor is not \
             whole tile rows inside it",
            t.rows, t.cols
        )));
    }
    let mut x = t.tensor_ref();
    x.first += ((r0 / 32) * t.grid()[1] + c0 / 32) as u32;
    Ok(x)
}

/// A block of `extent` elements at `at` in `t`, as a record names it: the
/// tensor's ref with its first tile moved to the block's, the row stride
/// kept. Refused unless the block starts on a tile and, where it does not end
/// on one, ends at the tensor's own edge -- a ragged edge inside the tensor
/// would read its neighbour's elements as padding.
pub(crate) fn block_ref(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    what: &str,
) -> Result<TensorRef> {
    let ([r0, c0], [r, c]) = (at, extent);
    if !block_fits(t, at, extent) {
        return Err(TensorError::Shape(format!(
            "{what}: a [{r}, {c}] block at [{r0}, {c0}] of a [{}, {}] tensor is not whole tiles \
             inside it",
            t.rows, t.cols
        )));
    }
    let mut x = t.tensor_ref();
    x.first += ((r0 / 32) * t.grid()[1] + c0 / 32) as u32;
    Ok(x)
}

/// `op(A_i) @ op(B_i)` for every `i` of `items` -- blocks of `a` and `b`,
/// each `[m, k] @ [k, n]` after its transposes -- as one op: the products'
/// jobs together, each product's output written from tile row `i mt` (`mt`
/// the tile rows of `m`) of one `[items.len() mt 32, n]` tensor -- the stacked
/// `[items.len() m, n]` when `m` is whole tiles; otherwise each product's last
/// tile row ends in padding rows of its own ([`Session::matmul_dram_batched`]
/// compacts them). A batched matmul of resident operands, and of views into
/// them (a head's columns of a projection), with no copy: each block is
/// gathered where it lies. Every product is [`matmul_dram`]'s, bit for bit,
/// including accumulator reloads across K blocks.
///
/// [`Session::matmul_dram_batched`]: crate::session::Session::matmul_dram_batched
/// [`matmul_dram`]: super::matmul_dram
#[derive(Clone, Copy)]
pub(crate) struct BatchedProduct<'a> {
    pub a: &'a DramTensor,
    pub b: &'a DramTensor,
    /// Which operands are laid out a block per whole tile rows, each block's tail rows zero
    /// ([`Session::matmul_dram_batched`] makes them): such a block may end inside the tensor, since
    /// what follows it to the tile boundary is its own zero padding, not a neighbour's elements.
    ///
    /// [`Session::matmul_dram_batched`]: crate::session::Session::matmul_dram_batched
    pub padded: [bool; 2],
    pub items: &'a [(Block, Block)],
    /// `[m, k, n]` of each.
    pub mkn: [usize; 3],
    pub how: Arithmetic,
}

/// Where a [`BatchedProduct`]'s jobs run, and how they are cut.
#[derive(Clone, Copy)]
pub(crate) struct BatchedJobs {
    /// The units all the products share.
    pub units: usize,
    pub allow_mop: bool,
    /// A job's compute overlaps its moves, its runs staged in alternating halves.
    pub pipeline: bool,
    /// `K` is blocked to at most this many tiles.
    pub max_k_tiles: Option<NonZeroUsize>,
    /// A transposed `B` is transposed by the kernel's unpacker, where the route's can.
    pub unpack_b: bool,
    pub block_stream: BlockStream,
}

/// One product of a batch: its blocks, and which are read transposed.
type Item = ([TensorRef; 2], [bool; 2]);

/// The batch being lowered: `PROBE_SKIP_BATCHED_A` applies to what is lowered here, and only here.
struct Lowering;

impl Lowering {
    fn begin() -> Self {
        LOWERING_BATCHED.with(|b| b.set(true));
        Lowering
    }
}

impl Drop for Lowering {
    fn drop(&mut self) {
        LOWERING_BATCHED.with(|b| b.set(false));
    }
}

impl BatchedProduct<'_> {
    pub(crate) fn work(&self, alloc: &mut DramAlloc, on: BatchedJobs) -> Result<Work> {
        let _lowering = Lowering::begin();
        let Arithmetic { route, fidelity } = self.how;
        let [m, k, n] = self.mkn;
        (self.a).expect("a matmul", Elem::of_operand(route.packed_a()))?;
        (self.b).expect("a matmul", Elem::of_operand(route.packed_b()))?;
        let batch = self.items.len();
        if [batch, m, k, n].contains(&0) {
            return Err(TensorError::Shape(format!(
                "{batch} x [{m}, {k}] @ [{k}, {n}]: nothing to compute"
            )));
        }
        let tiles = self.tiles();
        let per_item = on.units.div_ceil(batch).max(1);
        let (staging, need, [mc, kc, nc]) = chunk_plan(
            self.mkn,
            route,
            fidelity,
            per_item,
            on.pipeline,
            on.max_k_tiles,
        )?;
        crate::l1::note_planned(crate::l1::Planned { top: 0, need });
        let items = self.blocks()?;
        let [mc, nc] = blocks([tiles[0], tiles[2]], [mc, nc], per_item);
        let block = [mc, kc, nc];
        let other_us = blocked_paths_model(tiles, block, per_item);
        // Each product as 2-D blocks with `K` streamed (`docs/guide/matmul.md`), where
        // the mode asks for them and the model beats this plan's on the units each product gets:
        // attention's `P V` over a long prefix otherwise reads `P` once an output column and `V` once
        // an output row, with every partial through GDDR (one output tile a job, `Schedule::KBlocks`).
        if on.max_k_tiles.is_none() {
            let mode = on.block_stream;
            let stream = block_stream_plan(mode, tiles, per_item, other_us, route, fidelity);
            if let Some(stream) = stream {
                return self.block_stream_work(alloc, on, items, per_item, stream);
            }
        }
        let plan = Plan {
            tiles,
            m,
            block: [mc, nc],
            k_block: kc,
            staging,
            units: on.units,
            route,
            fidelity,
            allow_mop: on.allow_mop,
            // Whole tiles: attention's products are not the decode weights' reads
            // (`docs/guide/matmul.md`), and their padding claims stay as they were.
            thin: 0,
            resident_a: false,
            b_by_column: false,
            col_runs: None,
            unpack_b: on.unpack_b && route.unpacks_transposed_b(),
            packed_a: None,
            stream_k: false,
            busy: Vec::new(),
            deal: None,
            out: Out::Fp32,
            pack: PackLayout::Tiles,
            share: None,
        };
        let c = self.alloc_result(alloc)?;
        let mut jobs = Vec::new();
        let mut desc = OpDesc::new("batched matmul", [self.a, self.b], [&c]);
        // No measurement asks a batched product's question.
        let by = match (on.max_k_tiles, on.block_stream) {
            (Some(_), _) => BlockSource::Forced,
            (None, BlockStream::Measured) => BlockSource::Unmeasured,
            (None, _) => BlockSource::Planner,
        };
        let ran = other_form(tiles, block);
        desc.products = planned_product(tiles, [batch, per_item], ran, by, Some(other_us), route);
        for (i, ([ra, rb], transposed)) in items.into_iter().enumerate() {
            let access = plan.push_jobs(&mut jobs, [ra, rb, self.result_of(&c, i)], transposed)?;
            desc = desc.with_tile(access);
        }
        Ok(Work { out: c, jobs, desc })
    }

    /// Each product in the blocks of `stream`, on `per_item` units.
    fn block_stream_work(
        &self,
        alloc: &mut DramAlloc,
        on: BatchedJobs,
        items: Vec<Item>,
        per_item: usize,
        (shape, layout): (BlockStreamShape, BlockStreamLayout),
    ) -> Result<Work> {
        let Arithmetic { route, fidelity } = self.how;
        let c = self.alloc_result(alloc)?;
        let mut jobs: Vec<Job> = Vec::new();
        let mut desc = OpDesc::new("batched matmul", [self.a, self.b], [&c]);
        let batch = items.len();
        for (i, ([ra, rb], [ta, tb])) in items.into_iter().enumerate() {
            let side = |at, transposed, packed| Side {
                at,
                transposed,
                elem: Elem::of_operand(packed),
                // Whole tiles: attention's products are not the decode weights' reads.
                live_rows: false,
            };
            let mut op = crate::tile_op::matmul(
                side(ra, ta, route.packed_a()),
                side(rb, tb, route.packed_b()),
                self.mkn,
                route,
                fidelity,
                on.unpack_b && route.unpacks_transposed_b(),
                None,
                Schedule::BlockStream {
                    tiles: layout.tiles,
                    stacked: None,
                },
                Out::Fp32,
                PackLayout::Tiles,
            )?;
            op.results[0].layout = crate::tile_op::Layout::Tiles(self.result_of(&c, i));
            let (made, access) = op.jobs_described(per_item, Overlap::Off, 0)?;
            jobs.extend(made);
            desc = desc.with_tile(access);
        }
        let by = match on.block_stream {
            BlockStream::Fixed(_) => BlockSource::Forced,
            BlockStream::Measured => BlockSource::Unmeasured,
            BlockStream::Off | BlockStream::Auto => BlockSource::Planner,
        };
        let ran = ("block stream", shape.tiles);
        let model_us = Some(shape.us);
        desc.products = planned_product(self.tiles(), [batch, per_item], ran, by, model_us, route);
        Ok(Work { out: c, jobs, desc })
    }

    /// `[M, K, N]` tiles of each product.
    fn tiles(&self) -> [usize; 3] {
        self.mkn.map(|n| n.div_ceil(32))
    }

    /// Each product's blocks where they lie.
    fn blocks(&self) -> Result<Vec<Item>> {
        let [m, k, n] = self.mkn;
        let place = |t, padded, block: &Block, [rows, cols]: [usize; 2], what| {
            let extent = match block.transposed {
                true => [cols, rows],
                false => [rows, cols],
            };
            match padded {
                true => padded_block_ref(t, block.at, extent, what),
                false => block_ref(t, block.at, extent, what),
            }
        };
        let [padded_a, padded_b] = self.padded;
        let of = |(a, b): &(Block, Block)| {
            let left = "a batched matmul's left operand";
            let right = "a batched matmul's right operand";
            let refs = [
                place(self.a, padded_a, a, [m, k], left)?,
                place(self.b, padded_b, b, [k, n], right)?,
            ];
            Ok((refs, [a.transposed, b.transposed]))
        };
        self.items.iter().map(of).collect()
    }

    fn alloc_result(&self, alloc: &mut DramAlloc) -> Result<DramTensor> {
        let [m, _, n] = self.mkn;
        let rows = match self.items.len() {
            1 => m,
            batch => batch * m.div_ceil(32) * 32,
        };
        DramTensor::alloc(alloc, rows, n)
    }

    /// Product `i`'s tile rows of the result `c`.
    fn result_of(&self, c: &DramTensor, i: usize) -> TensorRef {
        let [mt, _, nt] = self.tiles();
        let mut at = c.tensor_ref();
        at.first += (i * mt * nt) as u32;
        at
    }
}

/// [`BatchedProduct::work`] with its fields one by one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_dram_batched_limited(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    items: &[(Block, Block)],
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
    max_k_tiles: Option<NonZeroUsize>,
    padded: [bool; 2],
    unpack_b: bool,
    block_stream: BlockStream,
) -> Result<Work> {
    let product = BatchedProduct {
        a,
        b,
        padded,
        items,
        mkn,
        how: Arithmetic { route, fidelity },
    };
    let on = BatchedJobs {
        units,
        allow_mop,
        pipeline,
        max_k_tiles,
        unpack_b,
        block_stream,
    };
    product.work(alloc, on)
}
