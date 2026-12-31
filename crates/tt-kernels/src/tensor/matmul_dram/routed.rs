//! Routed products: each row's `B` blocks chosen by an index on the card.

use std::sync::atomic::{AtomicBool, Ordering};

use tt_isa::dm::record::{GatherFlags, GatherWord};
use tt_isa::dm::{record, words};
use tt_isa::l1::SLOT_DATA;

use super::block_model::chunk_plan;
use super::k_blocks::{packed_k_block, stream_chunk_fits, stream_chunks};
use super::probes::probing_skip_block_gathers;
use super::thin::thin_runs;
use crate::graph::{OpDesc, TileDesc};
use crate::job::{names, read_run, records, rewrite_lists, write_bytes, Entry};
use crate::matmul::{self, Arithmetic};
use crate::tensor::alloc::DramAlloc;
use crate::tensor::error::{Result, TensorError};
use crate::tensor::packed_rows::packed_row_bytes;
use crate::tensor::padding::Pad;
use crate::tensor::work::{Job, Step};
use crate::tensor::{DramTensor, Elem};
use crate::tile_op::distribute::Overlap;
use crate::tile_op::matmul::{result_elem, Schedule, Side, TileProduct};

/// How an index on the card moves a product's `B` ([`record::GATHER_INDEXED`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Routed {
    /// `B`'s column blocks: `[1, K] @ [K, experts block]`, the result `[1, k block]`, block `r`
    /// of it from `B`'s block `ids[r]` (a mixture-of-experts layer's `gate` or `up`).
    Columns,
    /// `B`'s row blocks: `[1, k block] @ [experts block, N]`, the result `[1, N]`, `A`'s block
    /// `r` against `B`'s block `ids[r]` (its `down`).
    Rows,
}

/// A weight matrix whose expert blocks live in host memory pinned read-only for the card
/// (`Transport::host_memory_read_only`), gathered by [`record::GATHER_HOST`]: expert `v`'s
/// block begins at `base + v * stride`, and there are `experts` of them.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HostWeight {
    /// Host address of expert 0's first tile (a pinned segment's IOVA / NoC host address).
    pub base: u64,
    /// Bytes of one expert's block (`tiles_per_block * slot_bytes`).
    pub stride: u32,
    /// Experts the segment holds (index values `0..experts` are valid).
    pub experts: usize,
}

/// The blocks of `B` a routed product multiplies by: blocks of `block` tiles (columns or rows,
/// `mode`), the ones `ids[row, 0..k]` (an I32 tensor) names on the card. A product of several rows
/// takes those of the rows of `ids` from `row` on.
#[derive(Copy, Clone, Debug)]
pub struct Routes<'a> {
    pub ids: &'a DramTensor,
    pub row: usize,
    pub k: usize,
    pub block: usize,
    pub mode: Routed,
}

/// How the card runs a product that finds `B`'s blocks by index.
#[derive(Copy, Clone, Debug)]
pub(crate) struct IndexedJobs {
    pub how: Arithmetic,
    pub out: matmul::Out,
    pub units: usize,
    /// Where each job reads the indices' tile: a tile slot no layout of the job uses (the caller keeps
    /// it out of the arena).
    pub slot: u32,
}

/// The blocks of a product's `B` that indices on the card choose ([`record::GATHER_INDEXED`]).
#[derive(Clone, Copy)]
pub(crate) struct ChosenBlocks<'a> {
    /// The indices, I32.
    pub ids: &'a DramTensor,
    /// Where a job reads the indices' tile: a slot no layout of the job uses (the caller keeps it out
    /// of the arena).
    pub slot: u32,
    pub mode: Routed,
    /// Tiles of a block, along `mode`.
    pub tiles: usize,
    /// When set, `B`'s blocks are read from read-only host memory ([`HostWeight`])
    /// instead of GDDR.
    pub host: Option<HostWeight>,
}

/// Rows of `A`, each against the blocks of a matrix that its own indices choose
/// ([`crate::session::Session::matmul_routed`]). A row's product is the plain one over the matrix's
/// first `k` blocks, its column runs (or `K` chunks) cut at the blocks, each `GATHER` then a
/// [`record::GATHER_INDEXED`] of its block's index, so the card reads the chosen blocks. Each output
/// tile's `K` chain is the plain product's over the chosen blocks: ascending, through FP32 partials.
#[derive(Clone, Copy)]
pub(crate) struct RoutedProduct<'a> {
    /// `[1..=`[`ROUTED_ROWS_MAX`]`, K]`.
    pub a: &'a DramTensor,
    /// `a`'s row as [`pack_row`] lays it out, or its rows as [`pack_rows`] does: what is read.
    pub packed: &'a DramTensor,
    /// Row `i` of `a` takes the blocks `ids[row + i, 0..k]`.
    pub routes: &'a Routes<'a>,
    pub on: IndexedJobs,
    /// When set, `B`'s expert blocks are read from read-only host memory
    /// ([`HostWeight`]) instead of GDDR; `b` supplies geometry and format only.
    pub host: Option<HostWeight>,
}

/// The most rows a [`RoutedProduct`] takes: one tile row of `A` and of the result.
pub const ROUTED_ROWS_MAX: usize = 32;

/// What [`RoutedProduct::against`] built: each product's result, in the order of its matrices, and
/// the one op's jobs and description.
pub(crate) struct JoinedWork {
    pub outs: Vec<DramTensor>,
    pub jobs: Vec<Job>,
    pub desc: crate::graph::OpDesc,
}

impl RoutedProduct<'_> {
    /// The products of `a` against each of the matrices `bs`, of one shape and format, as **one op**
    /// (`docs/guide/mixture-of-experts.md`): a mixture-of-experts layer's `gate` and `up`, or its
    /// `down` alone. `a` is read from `packed`, packed once for all of them.
    ///
    /// Product `p`'s result is `[rows, N]`, its row `i` by the jobs that the one-row product of that
    /// row alone makes (the same tile op, schedule, `K` chains and fidelity: bit for bit its result,
    /// ADR 0005). The rows' jobs, and the products', follow one another over the units, continuing a
    /// unit's halves from the jobs before (`TileOp::jobs_described`'s `first`). Each of several rows
    /// lands in its own row of the shared output tiles ([`scatter_one_row_to_row`]). Rows past them
    /// are not written (the result's padding undefined).
    ///
    /// The products are the op's **ordered parts** (`graph::OpDesc::parts`): none reads or writes what
    /// another writes, which their declarations say and the capture holds the moves to
    /// (`barriers::check_parts`), so nothing inside the op needs a barrier.
    pub(crate) fn against(&self, alloc: &mut DramAlloc, bs: &[&DramTensor]) -> Result<JoinedWork> {
        let bound = self.check(bs)?;
        let (rows, n) = (self.a.rows, self.result_cols(bs[0]));
        let elem = result_elem(self.on.out);
        let outs = (bs.iter())
            .map(|_| DramTensor::alloc_elem(alloc, rows, n, elem))
            .collect::<Result<Vec<_>>>()?;
        let aliased = PARTS_ALIASED.load(Ordering::Relaxed);
        let mut jobs: Vec<Job> = Vec::new();
        // The row of `A` each job reads.
        let mut row_of = Vec::new();
        let mut parts = Vec::with_capacity(bs.len());
        for (p, b) in bs.iter().enumerate() {
            // The negative control: every product after the first writes the first one's result.
            let c = if aliased { &outs[0] } else { &outs[p] };
            // `A` is read from its packed rows, and itself not at all; each job reads its index tile.
            let mut part = OpDesc::new("routed matmul", [self.packed, *b, self.routes.ids], [c]);
            for row in 0..rows {
                let (made, access) = self.row_jobs(row, b, bound, c, jobs.len())?;
                if row == 0 {
                    part = part.with_tile(access);
                }
                row_of.extend(std::iter::repeat_n(row, made.len()));
                jobs.extend(made);
            }
            parts.push(part);
        }
        // Each product's jobs of one row read the same bytes: a break only where the row changes.
        break_between(&mut jobs, &row_of, self.on.units, "routed rows' break");
        let desc = match parts.len() {
            1 => parts.remove(0),
            _ => OpDesc::ordered("routed matmul", parts),
        };
        Ok(JoinedWork { outs, jobs, desc })
    }

    /// Refuse operands no routed product has. The blocks of each of `bs`.
    fn check(&self, bs: &[&DramTensor]) -> Result<usize> {
        let a = self.a;
        let &Routes {
            ids,
            row: first,
            k,
            block,
            mode,
        } = self.routes;
        let Some(b) = bs.first() else {
            return Err(TensorError::Shape("a routed op of no products".into()));
        };
        let alike = |other: &&DramTensor| {
            [other.rows, other.cols] == [b.rows, b.cols]
                && other.format() == b.format()
                && other.elem == b.elem
        };
        if !bs.iter().all(alike) {
            return Err(TensorError::Shape(
                "routed products in one op: every matrix of one shape and format".into(),
            ));
        }
        if !(1..=ROUTED_ROWS_MAX).contains(&a.rows) || first + a.rows > ids.rows {
            return Err(TensorError::Shape(format!(
                "a routed matmul of rows: {} rows of `A` (1 to {ROUTED_ROWS_MAX}) with indices \
                 {first}..{} of {}",
                a.rows,
                first + a.rows,
                ids.rows
            )));
        }
        let route = self.on.how.route;
        a.expect("a routed matmul", Elem::of_operand(route.packed_a()))?;
        b.expect("a routed matmul", Elem::of_operand(route.packed_b()))?;
        ids.expect("a routed matmul's indices", Elem::I32)?;
        let refuse = |why: String| Err(TensorError::Shape(format!("a routed matmul: {why}")));
        if a.cols % 32 != 0 || b.rows % 32 != 0 || (b.cols % 32 != 0 && mode == Routed::Columns) {
            return refuse(format!(
                "[{}, {}] @ [{}, {}]: one tile row, whole tiles",
                a.rows, a.cols, b.rows, b.cols
            ));
        }
        if k == 0 || k > ids.cols.min(32) || block == 0 {
            return refuse(format!(
                "indices {first}, 0..{k} of [{}, {}] in blocks of {block} tiles",
                ids.rows, ids.cols
            ));
        }
        let [br, bc] = b.grid();
        let bound = match mode {
            Routed::Columns if b.rows == a.cols && bc % block == 0 => bc / block,
            Routed::Rows if a.cols == k * block * 32 && br % block == 0 => br / block,
            _ => {
                return refuse(format!(
                    "{mode:?} of [{}, {}] @ [{}, {}], {k} blocks of {block} tiles",
                    a.rows, a.cols, b.rows, b.cols
                ))
            }
        };
        if k > bound {
            return refuse(format!("{k} of {bound} blocks"));
        }
        if let Some(hw) = self.host {
            if hw.experts == 0
                || hw.experts > record::MAX_EXTENT as usize
                || hw.stride == 0
                || !tt_isa::dm::host_window(hw.base)
            {
                return refuse("names an unusable host weight segment".into());
            }
        }
        let packed_row = packed_rows_slots(a.cols / 32);
        let packed = self.packed.placement.tiles();
        if a.rows > 1 && packed < a.rows * packed_row {
            return Err(TensorError::Shape(format!(
                "a routed matmul of {} rows: their packed rows take {} tiles, not {packed}",
                a.rows,
                a.rows * packed_row
            )));
        }
        Ok(bound)
    }

    /// The columns of a product's result: `k` blocks', or `b`'s.
    fn result_cols(&self, b: &DramTensor) -> usize {
        match self.routes.mode {
            Routed::Columns => self.routes.k * self.routes.block * 32,
            Routed::Rows => b.cols,
        }
    }

    /// The jobs of the product of row `row` of `a` against `b`, of `bound` blocks, writing its row of
    /// `c`, the `first`-th on of their op.
    fn row_jobs(
        &self,
        row: usize,
        b: &DramTensor,
        bound: usize,
        c: &DramTensor,
        first: usize,
    ) -> Result<(Vec<Job>, TileDesc)> {
        let route = self.on.how.route;
        let kt = self.a.cols / 32;
        let nt = self.result_cols(b).div_ceil(32);
        let packed = match self.a.rows {
            1 => self.packed.tensor_ref(),
            _ => packed_row_of(self.packed, row, kt).tensor_ref(),
        };
        let whole = |t: &DramTensor, packed| Side {
            at: t.tensor_ref(),
            transposed: false,
            elem: Elem::of_operand(packed),
            live_rows: false,
        };
        // A host-resident B is laid row-major by tile (its GDDR tensor is geometry only), so
        // the plan must read it interleaved into L1.
        let mut b_at = b.tensor_ref();
        if self.host.is_some() {
            b_at.col_tiles = 0;
        }
        let b_side = Side {
            at: b_at,
            transposed: false,
            elem: Elem::of_operand(route.packed_b()),
            live_rows: false,
        };
        let a = whole(self.a, route.packed_a());
        let product = TileProduct {
            packed_a: Some(packed),
            out: self.on.out,
            ..TileProduct::new(a, b_side, [1, kt * 32, nt * 32], self.on.how)
        };
        let mut op = product.cut(self.schedule([kt, nt])?)?;
        op.results[0].layout = crate::tile_op::Layout::Tiles(c.tensor_ref());
        let (mut jobs, access) = op.jobs_described(self.on.units, Overlap::Off, first)?;
        let chosen = ChosenBlocks {
            ids: self.routes.ids,
            slot: self.on.slot,
            mode: self.routes.mode,
            tiles: self.routes.block,
            host: self.host,
        };

        chosen.route(
            &mut jobs,
            NamedBy {
                row: self.routes.row + row,
                bound,
                skip: None,
                read_once: false,
            },
        )?;
        if self.a.rows > 1 {
            let mirrored = ROWS_SWAPPED.load(Ordering::Relaxed);
            let to = if mirrored { self.a.rows - 1 - row } else { row };
            scatter_one_row_to_row(&mut jobs, c, to)?;
        }
        Ok((jobs, access))
    }

    /// How a one-row product of `kt` by `nt` tiles is cut so that no gather crosses a block.
    fn schedule(&self, [kt, nt]: [usize; 2]) -> Result<Schedule> {
        let Arithmetic { route, fidelity } = self.on.how;
        let block = self.routes.block;
        let dims = [1, kt * 32, nt * 32];
        let (staging, _, [_, kc, nc]) =
            chunk_plan(dims, route, fidelity, self.on.units, false, None)?;
        match self.routes.mode {
            // Each output column's `K` chain is the plain product's whatever the cut: column runs cut
            // at the blocks, `K` whole where it fits, or one column a job, `K` streamed.
            Routed::Columns if kc >= kt => {
                let even = || {
                    let starts = (0..nt).step_by(nc.max(1));
                    starts.map(|j| j..(j + nc).min(nt)).collect()
                };
                let runs = thin_runs([1, kt, nt], [kc, nc], staging, self.on.units);
                let runs = runs.unwrap_or_else(even);
                let cut: Vec<_> = (runs.into_iter())
                    .flat_map(|run| cut_at_blocks(run, block))
                    .collect();
                let width = cut.iter().map(ExactSizeIterator::len).max().unwrap_or(1);
                Ok(Schedule::Blocks {
                    block: [1, width],
                    cols: Some(cut),
                    staging,
                    resident_a: false,
                    b_by_column: false,
                    allow_mop: false,
                })
            }
            Routed::Columns => {
                let limit = packed_k_block(kt, None, route, fidelity)?;
                let (kq, _) = stream_chunks(kt, limit, route, fidelity)?;
                Ok(Schedule::Stream { kq, cols: None })
            }
            // `K` in chunks that divide a block, so each chunk's gather lies in one: the largest whose
            // layout and programs fit, an even number of them (a unit's columns alternate halves).
            Routed::Rows => (1..=block)
                .rev()
                .filter(|d| block % d == 0 && (kt / d) % 2 == 0)
                .find(|&d| stream_chunk_fits(kt, d, route, fidelity).is_some())
                .map(|kq| Schedule::Stream { kq, cols: None })
                .ok_or_else(|| {
                    TensorError::Shape(format!(
                        "a routed matmul: no chunk of a {block}-tile block streams {kt} K tiles"
                    ))
                }),
        }
    }
}

/// The tile columns `run` in pieces that each lie in one block of `block`.
fn cut_at_blocks(run: std::ops::Range<usize>, block: usize) -> Vec<std::ops::Range<usize>> {
    let mut pieces = Vec::new();
    let mut j = run.start;
    while j < run.end {
        let end = run.end.min((j / block + 1) * block);
        pieces.push(j..end);
        j = end;
    }
    pieces
}

/// End a unit's run of blocks with an empty list called `what` where its next job reads another `A`,
/// `a_of` saying which each of `jobs` reads.
///
/// Job `g` runs on unit `g % units` after job `g - units`. A job holding its `A` in one slot for all
/// its blocks ([`record::GatherFlags::A_RESIDENT`]) first reads it there, while the job before on the unit
/// may still be computing from that slot (the run's slot-reuse waits keep a gather off the two halves'
/// slots only): harmless when that job's `A` is the same bytes, a race when it is another's (seen on
/// ttsim: the earlier row's result wrong). The empty list starts another run, whose reader waits for
/// the kernels of the last (`Session`'s ownership regions).
pub(super) fn break_between(jobs: &mut [Job], a_of: &[usize], units: usize, what: &'static str) {
    let units = units.max(1);
    for g in units..jobs.len() {
        if a_of[g] != a_of[g - units] && holds_a(&jobs[g]) {
            jobs[g].insert(0, Step::list(what, []));
        }
    }
}

static PARTS_ALIASED: AtomicBool = AtomicBool::new(false);

/// A negative control for a joined routed op ([`RoutedProduct::against`]): every product after the
/// first writes the first one's result, and says so, so its parts write one tensor from different
/// units with no barrier between them. Refused at submission (`graph::OpDesc::part_conflict`), or,
/// with that check off (`graph::probe_parts_undeclared`), at the capture's end
/// (`barriers::check_parts`). **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_joined_parts_aliased(on: bool) {
    PARTS_ALIASED.store(on, Ordering::Relaxed);
}

/// Whether any of `job`'s gathers holds its `A` resident ([`record::GatherFlags::A_RESIDENT`]): read
/// into its slot once, before the blocks that use it.
pub(crate) fn holds_a(job: &Job) -> bool {
    let holds = |r: &[Entry]| {
        matches!(
            r[0][0],
            record::GATHER | record::GATHER_INDEXED | record::GATHER_HOST
        ) && GatherWord::from_bits(r[0][1]).contains(GatherFlags::A_RESIDENT)
    };
    job.iter().any(|step| match step {
        Step::List { entries, .. } => records(entries).any(holds),
        Step::Kernel { .. } | Step::Transfer { .. } => false,
    })
}

static ROWS_SWAPPED: AtomicBool = AtomicBool::new(false);

/// A negative control for a [`RoutedProduct`] of several rows: each row's output written to the mirrored row's
/// place (row `i` of `t` to row `t - 1 - i`). **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_routed_rows_swapped(on: bool) {
    ROWS_SWAPPED.store(on, Ordering::Relaxed);
}

/// The tiles one packed row of `kt` tiles takes ([`packed_row_tensor`]).
fn packed_rows_slots(kt: usize) -> usize {
    kt.div_ceil(32)
}

/// Row `i`'s packed row in `packed`, a [`pack_rows`] result of `kt`-tile rows: a view of its tiles.
fn packed_row_of(packed: &DramTensor, i: usize, kt: usize) -> DramTensor {
    let s = packed_rows_slots(kt);
    let tiles = packed.placement.borrowed_tiles(i * s, s);
    DramTensor::over(tiles, [kt, 32], packed.elem, Pad::Undefined)
}

/// A one-row product's jobs, built to write `c`'s first tile row whole (each [`record::SCATTER`]
/// of `c` one tile row from slots `stride` apart, the product's row in row 0 of each), made to
/// write only row `r` of `c` (`r < 32`): each scatter becomes, a tile column, two writes of row 0's
/// face-rows (faces 0 and 1) to row `r`'s (faces `2 (r / 16)` and `2 (r / 16) + 1`, row `r % 16`),
/// from the same slots on the same writer, so the other rows' outputs in the same tiles are left
/// as they are. Refused by name where a record names `c` in any other way (a partial's reload), or
/// a scatter is not one tile row.
fn scatter_one_row_to_row(jobs: &mut [Job], c: &DramTensor, r: usize) -> Result<()> {
    let to = c.tensor_ref();
    let nt = c.grid()[1];
    let row_bytes = packed_row_bytes(c.format());
    let face = 16 * row_bytes;
    let r = r as u32;
    rewrite_lists(jobs, |record, out| {
        if !names(record, &to) {
            out.extend(record);
            return Ok(());
        }
        let row = record::Scatter::of(&record[0])
            .filter(|s| s.i0 == 0 && s.rows == 1 && (s.j0 + s.cols) as usize <= nt);
        let Some(row) = row else {
            let kind = record[0][0];
            return Err(TensorError::Shape(format!(
                "a routed matmul of rows: its record {kind:#x} names its result other than \
                 as one tile row's scatter"
            )));
        };
        let [at, stride, j0, cols] = [row.out_at, row.stride, row.j0, row.cols];
        for j in 0..cols {
            let tile = c.tile(0, (j0 + j) as usize);
            for half in 0..2 {
                let from = at + j * stride + half * face;
                let place = SLOT_DATA + (2 * (r / 16) + half) * face + (r % 16) * row_bytes;
                let turn = (j0 + j + half) as usize;
                out.push(write_bytes(from, tile, place..place + row_bytes, turn));
            }
        }
        Ok(())
    })
}

/// What names a job's blocks, and how it reads them ([`ChosenBlocks::route`]).
#[derive(Clone, Copy)]
pub(super) struct NamedBy {
    /// The row of the indices.
    pub row: usize,
    /// The blocks `B` has: an index at or past it stops the mover.
    pub bound: usize,
    /// An index at or past it reads nothing ([`super::grouped::GroupedProduct`]).
    pub skip: Option<usize>,
    /// The first job alone reads the indices: the jobs run on one unit, in order, and the slot is
    /// outside the arena.
    pub read_once: bool,
}

impl ChosenBlocks<'_> {
    /// Make each `GATHER` of `jobs` a [`record::GATHER_INDEXED`] of the block it reads (`B`'s first
    /// blocks stand for the chosen ones), each job reading the index's tile before its first.
    pub(super) fn route(&self, jobs: &mut [Job], by: NamedBy) -> Result<()> {
        let ct = self.ids.grid()[1];
        let (tile, q) = ((by.row / 32) * ct, by.row % 32);
        let read = read_run(&self.ids.tensor_ref(), tile..tile + 1, ct, self.slot);
        // Row `q` of the slot's tile, read as row 0 of an `idx_at` moved by its place in the face
        // layout (as `SELECT_ROWS` reads a row of indices).
        let idx_at = self.slot + ((q / 16 * 512 + q % 16 * 16) * 4) as u32;
        let along = match self.mode {
            Routed::Columns => record::GATHER_INDEXED_COLUMNS,
            Routed::Rows => record::GATHER_INDEXED_ROWS,
        };
        let skip = by.skip.map_or(0, |s| s as u32);
        let mut unread = true;
        for job in jobs {
            unread |= !by.read_once;
            rewrite_lists(std::slice::from_mut(job), |gather, out| {
                if gather[0][0] != record::GATHER {
                    out.extend(gather);
                    return Ok(());
                }
                if probing_skip_block_gathers() {
                    out.push(words::Wait::MOVES.encode());
                    return Ok(());
                }
                let (rank, gather) = self.within_block(gather)?;
                if std::mem::take(&mut unread) {
                    out.extend(read);
                }
                out.extend(gather);
                let by = record::IndexedBy {
                    idx_at,
                    r: rank,
                    block: self.tiles as u32,
                    bound: self.host.map_or(by.bound as u32, |hw| hw.experts as u32),
                    mode: along,
                    skip,
                };
                out.push(by.encode());
                if let Some(hw) = self.host {
                    out.push([
                        hw.base as u32,
                        (hw.base >> 32) as u32,
                        hw.stride,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ]);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Which block of `B` the `GATHER` reads, and it as a `GATHER_INDEXED` that reads its place in the
    /// block.
    fn within_block(&self, gather: &[Entry]) -> Result<(u32, Vec<Entry>)> {
        let wrong = |why: &str| TensorError::Shape(format!("a routed matmul's gather {why}"));
        let block = self.tiles as u32;
        let Some(mut head) = record::Gather::of(&gather[0]) else {
            return Err(wrong("is no gather"));
        };
        if head
            .word
            .intersects(GatherFlags::B_TRANSPOSED | GatherFlags::B_RESIDENT | GatherFlags::PREFETCH)
        {
            return Err(wrong("reads a transposed, resident or prefetched B"));
        }
        head.op = record::GatherOp::Indexed;
        let mut placed = gather.to_vec();
        let rank = match self.mode {
            Routed::Columns => {
                let j0 = head.j0;
                if j0 % block + head.cols > block {
                    return Err(wrong("crosses a block's columns"));
                }
                head.j0 = j0 % block;
                j0 / block
            }
            Routed::Rows => {
                let mut b = record::TensorRef::decode([gather[3], gather[4]])
                    .map_err(|e| wrong(&format!("names no B ({e})")))?;
                let tile_row = b.first / b.ct;
                if tile_row % block + head.word.kt() > block {
                    return Err(wrong("crosses a block's rows"));
                }
                b.first = (tile_row % block) * b.ct + b.first % b.ct;
                [placed[3], placed[4]] = b.encode();
                record::RefMarks::of(&gather[3]).add_to(&mut placed[3]);
                tile_row / block
            }
        };
        placed[0] = head.encode();
        if self.host.is_some() {
            placed[0][0] = record::GATHER_HOST;
        }
        Ok((rank, placed))
    }
}
