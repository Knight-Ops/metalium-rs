//! Matrix products whose operands and result live in GDDR.

use tt_isa::format::TileFormat;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::packed_rows::{stack_height, stacks, STACKS};
use super::product::{Operand, Product};
use super::work::{blocks, Work};
use super::{DramTensor, Elem};
use crate::matmul::{Arithmetic, PackLayout, Staging};
use crate::tile_op::distribute::Overlap;
use crate::tile_op::matmul::{result_elem, Plan, Schedule, TileProduct};
use block_model::{blocked_paths_model, chunk_plan, other_form, planned_product, BlockStreamShape};
use block_stream::{block_question, block_stream_plan, measured_fits};
use k_blocks::packed_k_block;
use measured::{
    block_source, measured_choice, thin_measured_choice, thin_source, BlockQuestion, BlockSource,
    Measured,
};
use probes::probing_skip_weights;
use reads::{thin_rows, BlockStream, Reads, Reuse};
use thin::{thin_runs, thin_share, ThinChoice, ThinQuestion};

pub(super) mod batched;
pub(super) mod block_model;
pub(super) mod block_stream;
pub(super) mod choices_file;
pub(super) mod grouped;
pub(super) mod k_blocks;
pub(super) mod measured;
pub(super) mod probes;
pub(super) mod reads;
pub(super) mod routed;
pub(super) mod thin;

/// What a list that reads a product's `B` ahead of it is called: the session puts it in a unit's
/// trace stream ahead of the wait that orders the unit after the ops before the product
/// (`tile_op::matmul::Plan::push_prefetched_jobs`).
pub const PREFETCH: &str = "weight prefetch";

/// What a list that reads a product's `B` ahead on a unit that runs the ops before the product
/// is called (`docs/guide/matmul.md`): its `GATHER` carries
/// [`record::GatherFlags::PREFETCH`](tt_isa::dm::record::GatherFlags::PREFETCH), so the ops' own drains leave its reads
/// in flight, and the job's gather list ends with the `WAIT` that drains them. The capture moves it back in the unit's
/// stream to just after the last weight-streaming product, or towards the last one the unit took
/// part in (`Session::set_prefetch_anchor`); the capture's own run, and any run that is not
/// captured, read it where the job is.
pub const BUSY_PREFETCH: &str = "busy weight prefetch";

/// Where a product's jobs run, and how they read its operands ([`matmul_dram`]).
#[derive(Clone, Copy)]
pub(crate) struct ProductJobs<'a> {
    /// The units the product's own jobs are dealt over.
    pub units: usize,
    /// A job's compute overlaps its moves, its runs staged in alternating halves.
    pub pipeline: bool,
    /// `K` is blocked to at most this many tiles.
    pub max_k_tiles: Option<std::num::NonZeroUsize>,
    pub reads: Reads<'a>,
    /// Units at or past `units`, below `spread`, that each take one job of the product whose `B`
    /// their own list reads ahead ([`PREFETCH`], `tile_op::matmul::Plan::push_prefetched_jobs`),
    /// where the product is one row with a packed `A` and its `K` whole or streamed (such a job is
    /// in the first half when pipelined).
    pub prefetch: &'a [usize],
    /// The units the jobs are dealt over where some of `prefetch` take one.
    pub spread: usize,
    /// By unit, the highest address the ops before the product plan, for a first job's `B` read
    /// ahead ([`BUSY_PREFETCH`]).
    pub busy: &'a [Option<u64>],
    /// The units' tiles, for the ones that share reads.
    pub tiles: &'a [(u8, u8)],
    /// The in-span columns' weights by unit (`tile_op::distribute::dealt_runs`).
    pub deal: Option<&'a [u32]>,
    /// The result is written here (a tensor the caller holds, or a column view of one,
    /// [`DramTensor::cols_view`]), `[m, n]` of the result's element. The work's `out` then names its
    /// slots and owns none of them.
    pub into: Option<&'a DramTensor>,
}

impl<'a> ProductJobs<'a> {
    /// On `units`, nothing read ahead or shared, into a new tensor.
    #[cfg(test)]
    pub(crate) fn on(units: usize, reads: Reads<'a>) -> Self {
        ProductJobs {
            units,
            pipeline: false,
            max_k_tiles: None,
            reads,
            prefetch: &[],
            spread: units,
            busy: &[],
            tiles: &[],
            deal: None,
            into: None,
        }
    }
}

/// `op(A) @ op(B)`, all in GDDR: the data mover gathers each block's tiles into L1 (transposing
/// where needed), the resident roles compute it, and the mover writes the output tiles back.
/// Nothing but descriptors, programs and semaphores crosses PCIe.
///
/// Chunked by [`matmul::plan_in`]. When `K` fits, the output blocks are made
/// small enough for `units` tiles to share ([`blocks`]). Otherwise each output
/// tile is one [`Job`], continuing its FP32 accumulator across resident K
/// blocks in the original Matrix Unit traversal order.
///
/// Returns the work, and `Some(spread)` when its jobs are dealt over `spread` units (job `j` to unit
/// `j % spread`), else `None` (over `units`, `prefetch` unused).
///
/// [`matmul::plan_in`]: crate::matmul::plan_in
/// [`Job`]: super::work::Job
pub(crate) fn matmul_dram(
    alloc: &mut DramAlloc,
    product: Product<'_>,
    on: ProductJobs<'_>,
) -> Result<(Work, Option<usize>)> {
    check_product(product, &on)?;
    let Arithmetic { route, fidelity } = product.how;
    let (units, reads) = (on.units, on.reads);
    let dims = product.mkn();
    let tiles = dims.map(|n| n.div_ceil(32));
    let (staging, floor, chunk) =
        chunk_plan(dims, route, fidelity, units, on.pipeline, on.max_k_tiles)?;
    let [mc, kc, nc] = chunk;
    // A packed `A` takes a few slots, not `K`'s: its K blocks are as few as fit.
    let kc = match reads.packed_a {
        Some(_) if kc < tiles[1] => packed_k_block(tiles[1], on.max_k_tiles, route, fidelity)?,
        _ => kc,
    };
    let planned = Planned {
        tiles,
        chunk: [mc, kc, nc],
        staging,
        floor,
    };
    if on.max_k_tiles.is_some() {
        return chunked_work(alloc, product, on, planned, BlockSource::Forced);
    }
    if reads.packed_a.is_some() {
        return chunked_work(alloc, product, on, planned, BlockSource::Planner);
    }
    // Several tile rows: 2-D blocks with `K` streamed, where the mode asks for them and the
    // modelled time beats this plan's.
    let transposed = product.transposed();
    let question = block_question(tiles, planned.chunk, transposed, units, route, fidelity);
    let pick = BlockPick::of(product, &on, &question);
    let other_us = question.other_us();
    match block_stream_plan(pick.mode, tiles, units, other_us, route, fidelity) {
        Some(stream) => Ok((block_stream_work(alloc, product, on, pick, stream)?, None)),
        None => {
            let by = match pick.by {
                // The block that was forced fits no block stream: what runs is the planner's.
                BlockSource::Forced => BlockSource::Planner,
                by => by,
            };
            chunked_work(alloc, product, on, planned, by)
        }
    }
}

/// Refuse operands and a result that `product` cannot read or write as `on` says.
fn check_product(product: Product<'_>, on: &ProductJobs<'_>) -> Result<()> {
    let (Product { a, b, .. }, reads, route) = (product, on.reads, product.how.route);
    (a.tensor).expect("a matmul", Elem::of_operand(route.packed_a()))?;
    (b.tensor).expect("a matmul", Elem::of_operand(route.packed_b()))?;
    // A transposed packed `B` only where the kernel's unpacker transposes it: the mover
    // transposes FP32 datums alone.
    if route.packed_b().is_some()
        && b.transposed
        && !(reads.unpack_b && route.unpacks_transposed_b())
    {
        return Err(TensorError::Shape(
            "a packed `B` is read transposed only by the unpacker, which is off or not on this \
             route: store its transpose"
                .into(),
        ));
    }
    // A packed `A` is read untransposed and as whole tiles, or -- BF16 only -- as its last tile
    // row's live rows or as a packed row ([`pack_row`]).
    let packed_row_ok = route.packed_a() == Some(TileFormat::BF16);
    if route.packed_a().is_some()
        && (a.transposed || ((reads.thin || reads.packed_a.is_some()) && !packed_row_ok))
    {
        return Err(TensorError::Shape(format!(
            "a packed `A` ({:?}) is read untransposed and as whole tiles{}",
            route.packed_a(),
            if packed_row_ok {
                ""
            } else {
                ", or as its live rows or a packed row in BF16 only"
            }
        )));
    }
    let ([m, k], [kb, n]) = (a.dims(), b.dims());
    if k != kb {
        return Err(TensorError::Shape(format!(
            "[{m}, {k}] @ [{kb}, {n}]: inner dimensions differ"
        )));
    }
    if reads.packed_a.is_some() && (m != 1 || a.transposed) {
        return Err(TensorError::Shape(format!(
            "a packed `A` is one row read as it is, not [{m}, {k}] transposed {}",
            a.transposed
        )));
    }
    let Some(t) = on.into else {
        return Ok(());
    };
    let elem = result_elem(reads.out);
    if [t.rows, t.cols] != [m, n] || t.elem != elem {
        return Err(TensorError::Shape(format!(
            "a [{m}, {n}] {elem:?} product into a [{}, {}] {:?} tensor",
            t.rows, t.cols, t.elem
        )));
    }
    Ok(())
}

/// The product's own plan ([`chunk_plan`]), of `K` whole or in blocks through GDDR.
struct Planned {
    /// `[M, K, N]` tiles of the product.
    tiles: [usize; 3],
    /// And of a chunk.
    chunk: [usize; 3],
    staging: Staging,
    /// What the arena must keep for the chunk ([`crate::matmul::plan_floor`]).
    floor: u64,
}

/// The block a product is asked to stream `K` in, how its units share their reads, and who chose it.
#[derive(Clone, Copy)]
struct BlockPick {
    mode: BlockStream,
    reuse: Reuse,
    by: BlockSource,
}

impl BlockPick {
    /// The mode's as it is asked, or under [`BlockStream::Measured`] what was measured for the product.
    fn of(product: Product<'_>, on: &ProductJobs<'_>, question: &BlockQuestion) -> Self {
        let Reads {
            block_stream: mode,
            reuse,
            ..
        } = on.reads;
        let asked = |by| BlockPick { mode, reuse, by };
        match mode {
            BlockStream::Fixed(_) => return asked(BlockSource::Forced),
            BlockStream::Off | BlockStream::Auto => return asked(BlockSource::Planner),
            BlockStream::Measured => {}
        }
        // A one-tile-row product measured to stream `K` in blocks (review D1), `A` unshared.
        let thin = ThinQuestion::of(product, on.units).map(|q| (q, thin_measured_choice(&q)));
        let thin = thin.filter(|(_, known)| known.is_known());
        let (block, reuse) = match thin {
            Some((_, Measured::Choice(ThinChoice::Block(block)))) => (Some(block), Reuse::Off),
            Some((_, Measured::Choice(ThinChoice::PulledBlock(block, holders)))) => {
                let b_holders = None;
                (Some(block), Reuse::Pull { holders, b_holders })
            }
            _ => (None, reuse),
        };
        // A measured product runs its winner where it fits; one not measured yet, `Auto`'s.
        let (mode, reuse) = match (block, measured_choice(question)) {
            (Some(block), _) => (BlockStream::Fixed(block), reuse),
            (None, Measured::Choice(c)) if measured_fits(question, c.block) => {
                (BlockStream::Fixed(c.block), c.reuse)
            }
            (None, Measured::Without) => (BlockStream::Off, reuse),
            (None, _) => (mode, reuse),
        };
        let by = match thin {
            Some((q, _)) => thin_source(&q),
            // A measured block that does not fit here leaves the mode as asked.
            None if mode == BlockStream::Measured => BlockSource::Unmeasured,
            None => block_source(question),
        };
        BlockPick { mode, reuse, by }
    }
}

/// `product` in the blocks of `stream`, each job streaming its `K`.
fn block_stream_work(
    alloc: &mut DramAlloc,
    product: Product<'_>,
    on: ProductJobs<'_>,
    pick: BlockPick,
    (shape, layout): (BlockStreamShape, crate::matmul::BlockStreamLayout),
) -> Result<Work> {
    let route = product.how.route;
    let (units, reads, reuse) = (on.units, on.reads, pick.reuse);
    let [m, k, n] = product.mkn();
    let tiles = [m, k, n].map(|n| n.div_ceil(32));
    let side = |of: Operand<'_>| crate::tile_op::matmul::Side {
        at: of.tensor.tensor_ref(),
        transposed: of.transposed,
        elem: of.tensor.elem,
        live_rows: reads.thin,
    };
    // `A`'s stack, where the blocks take whole tiles of it (`Session::stack_for`).
    let stack = reads
        .stacked_a
        .zip(stack_height(m))
        .filter(|_| matches!(reuse, Reuse::Off | Reuse::Auto) && stacks(layout.tiles[1]));
    let whole = TileProduct {
        unpack_b: reads.unpack_b && route.unpacks_transposed_b(),
        out: reads.out,
        ..TileProduct::new(side(product.a), side(product.b), [m, k, n], product.how)
    };
    let mut op = whole.cut(Schedule::BlockStream {
        tiles: layout.tiles,
        stacked: stack.map(|(s, rows)| (s.tensor_ref(), rows)),
    })?;
    op.share = crate::tile_op::reuse::share(reuse, on.tiles);
    if let (1, Some(share)) = (tiles[0], &mut op.share) {
        // As a whole-`K` one-row product's ([`thin_share`]).
        share.early = share.b_holders.is_none() && share.multicast.is_none();
    }
    // `B` read ahead under the ops since the last weights (`tile_op::lower`).
    if op.share.as_ref().is_none_or(|s| s.early) {
        op.ahead = on.busy.to_vec();
    }
    STACKS.fetch_add(
        u64::from(stack.is_some()),
        std::sync::atomic::Ordering::Relaxed,
    );
    op.reads = vec![
        crate::graph::Declared::of_tensor(stack.map_or(product.a.tensor, |(s, _)| s)),
        crate::graph::Declared::of_tensor(product.b.tensor),
    ];
    let mut work = op.build_into(alloc, units, Overlap::Off, on.into)?;
    work.desc.name = "matmul";
    let ran = ("block stream", shape.tiles);
    work.desc.products = planned_product(tiles, [1, units], ran, pick.by, Some(shape.us), route);
    Ok(work)
}

/// `product` as `planned`, `by` whom.
fn chunked_work(
    alloc: &mut DramAlloc,
    product: Product<'_>,
    on: ProductJobs<'_>,
    planned: Planned,
    by: BlockSource,
) -> Result<(Work, Option<usize>)> {
    let Arithmetic { route, fidelity } = product.how;
    let (units, reads) = (on.units, on.reads);
    let Planned { tiles, staging, .. } = planned;
    let ([mt, kt, nt], [mc, kc, nc]) = (tiles, planned.chunk);
    let [m, _, n] = product.mkn();
    // The plan's block is what runs, so the arena must keep it (`matmul::plan_floor`) -- except
    // where a packed `A`'s `K` is blocked: its blocks are `packed_k_block`'s, noted where they are
    // placed (`tile_op::allocate`), and its jobs a column each, whatever the plan's width; and a smaller arena keeps `K`
    // blocked (`docs/guide/l1-residency.md`: `down` at 8192, 8960 and 14,336 laid
    // out and timed alike past the plan's floor).
    if !(reads.packed_a.is_some() && kc < kt) {
        crate::l1::note_planned(crate::l1::Planned {
            top: 0,
            need: planned.floor,
        });
    }
    let col_runs = thin_runs(tiles, [kc, nc], staging, units);
    let share = match reads.packed_a {
        Some(_) => None,
        None => thin_share(ThinQuestion::of(product, units), reads.reuse, on.tiles),
    };
    let [mc, nc] = blocks([mt, nt], [mc, nc], units);
    let c = match on.into {
        Some(t) => t.alias(),
        None => DramTensor::alloc_elem(alloc, m, n, result_elem(reads.out))?,
    };
    let plan = Plan {
        tiles,
        m,
        block: [mc, nc],
        k_block: kc,
        staging,
        units,
        route,
        fidelity,
        // No `MOP`: with its loops replayed the math role is backend-bound, and its `MOP`
        // measured no faster end to end on silicon (divergence row AE), while ttsim's FIFO
        // overflows under one (row 68). `step36_mop` and `step37_loops` keep the expander gated.
        allow_mop: false,
        thin: if reads.thin {
            thin_rows(m, product.a.transposed)
        } else {
            0
        },
        resident_a: reads.resident_a && staging == Staging::Slots,
        b_by_column: false,
        col_runs,
        unpack_b: reads.unpack_b && route.unpacks_transposed_b(),
        packed_a: reads.packed_a.map(DramTensor::tensor_ref),
        // Only where `K` would be blocked: a whole `K` is one batch a column, and each chunk
        // batch's own reload, pack and retire (~3 us a chunk, profile `1792358552`) cost a unit
        // of several columns more than the compute they hide.
        stream_k: reads.stream_k
            && reads.packed_a.is_some()
            && mt == 1
            && staging == Staging::Slots
            && kc < kt,
        busy: on.busy.to_vec(),
        deal: on.deal.map(<[u32]>::to_vec),
        out: reads.out,
        pack: PackLayout::Tiles,
        share,
    };
    let refs = [product.a.tensor, product.b.tensor, &c].map(DramTensor::tensor_ref);
    let mut jobs = Vec::new();
    let prefetch = prefetch_units(&on, &plan);
    let accesses = match prefetch {
        Some(ahead) => {
            plan.push_prefetched_jobs(&mut jobs, refs, product.transposed(), ahead, on.spread)?
        }
        None => vec![plan.push_jobs(&mut jobs, refs, product.transposed())?],
    };
    // A packed `A` is read from its packed row, and `A` itself not at all
    // (`record::GatherFlags::A_RESIDENT`).
    let a_read = reads.packed_a.unwrap_or(product.a.tensor);
    // Under `PROBE_SKIP_WEIGHTS` a product with a packed `A` gathers nothing: it reads no `B`.
    let b_read = reads.packed_a.is_none() || !probing_skip_weights();
    let read = std::iter::once(a_read).chain(b_read.then_some(product.b.tensor));
    let mut desc = (accesses.into_iter()).fold(
        crate::graph::OpDesc::new("matmul", read, [&c]),
        crate::graph::OpDesc::with_tile,
    );
    // A packed row's plan is its own, which no model was asked about.
    let modelled = reads.packed_a.is_none() && on.max_k_tiles.is_none();
    let block = [mc, kc, nc];
    let model_us = modelled.then(|| blocked_paths_model(tiles, block, units));
    let ran = other_form(tiles, block);
    desc.products = planned_product(tiles, [1, units], ran, by, model_us, route);
    let spread = prefetch.map(|_| on.spread);
    Ok((Work { out: c, jobs, desc }, spread))
}

/// The units that read a job's `B` of `plan` ahead ([`ProductJobs::prefetch`]), if the product takes any.
fn prefetch_units<'a>(on: &ProductJobs<'a>, plan: &Plan) -> Option<&'a [usize]> {
    let most = on.reads.prefetch_units[usize::from(plan.stream_k)];
    let ahead = &on.prefetch[..on.prefetch.len().min(most)];
    let [mt, kt, _] = plan.tiles;
    let read_ahead = match plan.stream_k {
        true => on.reads.stream_prefetch,
        false => plan.k_block >= kt,
    };
    let past_own = |&u: &usize| (on.units..on.spread).contains(&u);
    (!ahead.is_empty()
        && plan.packed_a.is_some()
        && mt == 1
        && read_ahead
        && ahead.iter().all(past_own))
    .then_some(ahead)
}
